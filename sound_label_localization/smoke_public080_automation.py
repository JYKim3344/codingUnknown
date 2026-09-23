#!/usr/bin/env python3
"""제출 판단의 중복·한도·마감 경계를 검사한다. 계정·네트워크 접근은 없다."""

from datetime import datetime, timezone
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from run_public080_automation import submission_gate
import run_public080_automation as A


def main():
    current = datetime(2026, 9, 22, 8, tzinfo=timezone.utc)
    metadata = {"deadline": "2026-09-23T14:59:59Z", "maxDailySubmissions": 5}
    sha = "a" * 64
    filename = "submission_t07_dir1152.csv"
    row = {"file_name": "another.csv", "date": "2026-09-22 05:00:00",
           "description": "another model"}
    assert submission_gate([row] * 4, filename, sha, metadata, current)[0] == "submit"
    assert submission_gate([row] * 5, filename, sha, metadata, current)[0] == "quota"
    tomorrow = current.replace(day=23)
    assert submission_gate([row] * 5, filename, sha, metadata, tomorrow)[0] == "submit"
    ended = current.replace(day=24)
    assert submission_gate([], filename, sha, metadata, ended)[0] == "deadline"
    existing = {**row, "file_name": filename, "description": f"SHA256 {sha}"}
    assert submission_gate([existing], filename, sha, metadata, current)[0] == "existing"
    try:
        submission_gate([{**existing, "description": "different hash"}],
                        filename, sha, metadata, current)
    except ValueError:
        pass
    else:
        raise AssertionError("Unverified duplicate submission accepted")
    print("PASS: available slot, quota, UTC date rollover, deadline, duplicate, hash conflict")
    check_upload_recovery(current, metadata, filename, sha)


def check_upload_recovery(current, metadata, filename, sha):
    class FakeApi:
        def __init__(self):
            self.records = []
            self.uploads = 0
            self.fail_reply = False
            self.record_on_server = True

        def authenticate(self):
            pass

        def competition_submissions(self, competition):
            return self.records

        def competition_submit(self, path, description, competition, quiet=True):
            self.uploads += 1
            if self.record_on_server:
                self.records.append(SimpleNamespace(ref="fake", file_name=Path(path).name,
                    date=current, description=description, status="SubmissionStatus.COMPLETE",
                    public_score="0.77400"))
            if self.fail_reply:
                raise ConnectionError("Simulated response loss")

    api = FakeApi()
    sdk = ModuleType("kaggle.api.kaggle_api_extended")
    sdk.KaggleApi = lambda: api
    response = SimpleNamespace(raise_for_status=lambda: None, json=lambda: metadata)
    requests = ModuleType("requests")
    requests.post = lambda *args, **kwargs: response
    fake_modules = {"kaggle": ModuleType("kaggle"), "kaggle.api": ModuleType("kaggle.api"),
                    "kaggle.api.kaggle_api_extended": sdk, "requests": requests}
    with tempfile.TemporaryDirectory(prefix="submission_recovery_") as temporary:
        root = Path(temporary)
        release = root / "release"
        release.mkdir()
        manifest = {"submission": str(root / filename), "submission_sha256": sha}
        with patch.dict(sys.modules, fake_modules), patch.object(A, "ROOT", root), \
             patch.object(A, "OUT", root / "out"), patch.object(A, "RELEASE", release), \
             patch.object(A, "now", lambda: current), \
             contextlib.redirect_stdout(io.StringIO()):
            A.submit_and_score(manifest)
            A.submit_and_score(manifest)
            assert api.uploads == 1
            assert json.loads((root / "out/automation_status.json").read_text())["stage"] == "scored"
            # 서버 접수 후 응답만 유실된 경우에도 재시작하면 조회만 한다.
            api.records.clear()
            (release / "submission_intent.json").unlink()
            api.fail_reply = True
            try:
                A.submit_and_score(manifest)
            except ConnectionError:
                pass
            A.submit_and_score(manifest)
            assert api.uploads == 2
            # 서버 기록조차 확인할 수 없으면 다시 보내지 않는다.
            api.records.clear()
            A.submit_and_score(manifest)
            assert api.uploads == 2
            assert json.loads((root / "out/automation_status.json").read_text())["stage"] == \
                "submission_response_uncertain"
            (root / "out/automatic_submission_disabled.json").write_text("{}")
            (release / "submission_intent.json").unlink()
            A.submit_and_score(manifest)
            assert api.uploads == 2
            assert json.loads((root / "out/automation_status.json").read_text())["stage"] == \
                "automatic_submission_disabled"
    print("PASS: one upload across restart, lost response recovery, uncertain upload not retried")
    print("PASS: cancellation blocks automatic upload")


if __name__ == "__main__":
    main()
