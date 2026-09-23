#!/usr/bin/env python3
"""승인된 1152 epoch 후속 실험을 확인·전량 학습·제출·채점까지 이어간다.

검증 탈락, 마감, 제출 한도, 불명확한 업로드 응답에서는 추가 제출을 하지 않는다.
같은 실행기를 다시 켜도 잠금과 제출 이력으로 중복 실행·업로드를 방지한다.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "session_20260922"
COMPETITION = "2026-csu-sw-ai-challenge"
RELEASE = ROOT / "output" / "releases" / "t07_dir1152"
SELECTION = ROOT / "output" / "gpu1152_confirmation" / "selection.json"


def now():
    return datetime.now(timezone.utc)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def status(stage, **details):
    record = {"stage": stage, "updated_utc": now().isoformat(),
              "pid": os.getpid(), "target_public": .8, **details}
    save(OUT / "automation_status.json", record)
    print(json.dumps(record, ensure_ascii=False), flush=True)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def submission_disabled():
    marker = OUT / "automatic_submission_disabled.json"
    if marker.exists():
        status("automatic_submission_disabled", automatic_submission_enabled=False,
               cancellation_record=str(marker))
        return True
    return False


def validate_release(release=RELEASE, root=ROOT):
    manifest = json.loads((release / "manifest.json").read_text())
    path = Path(manifest["submission"])
    if path.resolve().parent != root.resolve():
        raise ValueError("Unexpected submission path")
    if digest(path) != manifest["submission_sha256"]:
        raise ValueError("Submission hash mismatch")
    if not 0 < manifest["total_mmac_conv2d_linear"] < 100:
        raise ValueError("MAC budget exceeded")
    for member in manifest["members"]:
        if digest(member["checkpoint"]) != member["sha256"]:
            raise ValueError("Checkpoint hash mismatch")
    for name, expected in manifest["code_hashes"].items():
        if digest(root / name) != expected:
            raise ValueError(f"Code hash mismatch: {name}")
    for name, expected in manifest["data_hashes"].items():
        if digest(root / "data" / name) != expected:
            raise ValueError(f"Data manifest hash mismatch: {name}")
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["id", "sound_class", "azimuth"]:
            raise ValueError("Invalid CSV columns")
        rows = list(reader)
    with (root / "data/sample_submission.csv").open(newline="") as handle:
        ids = [row["id"] for row in csv.DictReader(handle)]
    with (root / "data/train.csv").open(newline="") as handle:
        train = list(csv.DictReader(handle))
    classes = {row["sound_class"] for row in train}
    angles = {int(row["azimuth"]) for row in train}
    if len(rows) != 5000 or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Invalid row count or duplicate IDs")
    if [row["id"] for row in rows] != ids:
        raise ValueError("Sample ID order mismatch")
    if not all(row["sound_class"] in classes and int(row["azimuth"]) in angles
               for row in rows):
        raise ValueError("Invalid class or angle")
    return manifest


def submission_record(item):
    return {key: str(getattr(item, key, "")) for key in
            ["ref", "file_name", "date", "description", "status", "public_score"]}


def submission_gate(records, filename, sha256, metadata, current):
    matching = [row for row in records if row["file_name"] == filename]
    if matching:
        if any(sha256 not in row["description"] for row in matching):
            raise ValueError("Submission name already exists with an unverified hash")
        return "existing", matching[0]
    deadline = datetime.fromisoformat(metadata["deadline"].replace("Z", "+00:00"))
    if current >= deadline:
        return "deadline", None
    today = current.astimezone(timezone.utc).date()
    count = 0
    for row in records:
        date = datetime.fromisoformat(row["date"])
        if date.tzinfo is None:
            date = date.replace(tzinfo=timezone.utc)
        count += date.astimezone(timezone.utc).date() == today
    if count >= int(metadata["maxDailySubmissions"]):
        return "quota", None
    return "submit", None


def submit_and_score(manifest, wait_for_quota=False):
    # 취소 기록은 CLI --submit보다 우선한다. 사용자 재승인 없이 해제하지 않는다.
    if submission_disabled():
        return
    # 학습 자식 프로세스 종료 후에만 계정 접근을 시작한다.
    os.environ.setdefault("KAGGLE_CONFIG_DIR", str(ROOT.parent))
    from kaggle.api.kaggle_api_extended import KaggleApi
    import requests
    api = KaggleApi()
    api.authenticate()
    path = Path(manifest["submission"])
    sha = manifest["submission_sha256"]
    receipt = RELEASE / "kaggle_submission.json"
    intent = RELEASE / "submission_intent.json"
    while True:
        if submission_disabled():
            return
        response = requests.post(
            "https://www.kaggle.com/api/i/competitions.CompetitionService/GetCompetition",
            json={"competitionName": COMPETITION}, timeout=30)
        response.raise_for_status()
        metadata = response.json()
        save(OUT / "competition_metadata_latest.json", metadata)
        records = [submission_record(item) for item in api.competition_submissions(COMPETITION)]
        save(OUT / "submissions_before_t07.json", records)
        action, existing = submission_gate(records, path.name, sha, metadata, now())
        if action == "existing":
            break
        if action == "deadline":
            status("deadline_reached", submission=str(path))
            return
        if action == "quota":
            status("waiting_for_submission_quota", submission=str(path))
            if not wait_for_quota:
                return
            time.sleep(30)
            continue
        if intent.exists():
            # 접수 직후 네트워크가 끊겨도 동일 파일을 자동 재전송하지 않는다.
            status("submission_response_uncertain", submission=str(path),
                   reason="Intent exists but no matching server record; reconcile before retry")
            return
        save(intent, {"sha256": sha, "file": path.name, "created_utc": now().isoformat()})
        message = ("T07: fixed c27 class pair, direction_attn_1152ep; "
                   "frozen R0/R1 gate passed; 98.588072 Conv2d/Linear MMAC; no TTA. "
                   f"SHA256 {sha}.")
        if submission_disabled():
            return
        status("submitting", submission=str(path), sha256=sha)
        api.competition_submit(str(path), message, COMPETITION, quiet=True)
        break
    # 업로드 응답이 정상이어도 실제 COMPLETE와 점수를 받아야 성공으로 기록한다.
    for _ in range(120):
        records = [submission_record(item) for item in api.competition_submissions(COMPETITION)]
        matches = [row for row in records if row["file_name"] == path.name
                   and sha in row["description"]]
        if matches:
            item = matches[0]
            save(receipt, {**item, "sha256": sha, "queried_utc": now().isoformat()})
            state = item["status"].rsplit(".", 1)[-1].upper()
            if state == "COMPLETE":
                score = float(item["public_score"])
                best = max(float(row["public_score"]) for row in records
                           if row["status"].endswith("COMPLETE") and row["public_score"])
                status("scored", public_score=score, best_public_score=best,
                       target_achieved=best >= .8, submission=str(path), receipt=str(receipt))
                return
            if state in {"ERROR", "CANCELLED", "FAILED"}:
                status("submission_failed", server_record=item)
                return
        time.sleep(15)
    status("scoring_pending", submission=str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true", help="승인 범위 내 실제 Kaggle 제출")
    parser.add_argument("--wait-for-quota", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cancellation = OUT / "automatic_submission_disabled.json"
    if cancellation.exists():
        args.submit = False
        # 제출 부모만 종료한 뒤에도 원래 학습 자식이 살아 있으면 중복 학습하지 않는다.
        for pid in json.loads(cancellation.read_text()).get("continuing_training_pids", []):
            process = Path("/proc") / str(pid)
            try:
                command = (process / "cmdline").read_bytes().split(b"\0")
                if (b"run_public080_gpu.py" in command
                        and (process / "cwd").resolve() == ROOT):
                    print(f"Existing training pipeline pid={pid}; automatic submission disabled",
                          flush=True)
                    return
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                pass
    lock = (OUT / "automation.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another automation process is already running")
    try:
        if not (RELEASE / "manifest.json").exists():
            status("training_and_confirmation", log=str(OUT / "direction_pipeline.log"))
            environment = dict(os.environ, V9_WORKERS="10", OPENBLAS_NUM_THREADS="1")
            with (OUT / "direction_pipeline.log").open("a") as log:
                result = subprocess.run([sys.executable, "-u", "run_public080_gpu.py"],
                                        cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
            if SELECTION.exists() and not json.loads(SELECTION.read_text())["passed"]:
                status("rejected_on_confirmation", selection=str(SELECTION))
                return
            if result.returncode:
                raise RuntimeError(f"Direction pipeline failed: {result.returncode}")
        selection = json.loads(SELECTION.read_text())
        if not (selection["passed"] and min(selection["per_fold_delta"]) >= 0
                and selection["comparison"]["observed_delta"] >= .001):
            raise ValueError("Frozen validation gate did not pass")
        manifest = validate_release()
        status("ready", submission=manifest["submission"], selection=str(SELECTION))
        if args.submit:
            submit_and_score(manifest, args.wait_for_quota)
    except BaseException as error:
        status("error", error_type=type(error).__name__, error=str(error))
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
