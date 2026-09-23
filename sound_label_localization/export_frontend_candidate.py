#!/usr/bin/env python3
"""검증된 분류 후보의 제출 CSV와 재현 기록을 만든다. Kaggle 업로드는 하지 않는다."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import fusion
import multires_frontend as M
import spatial_guided_frontend as G
import statistics_frontend as S

X, T = S.X, S.X.T
ROOT = X.PROJECT_ROOT
CANDIDATES = {
    "r84_dual_stats": (S, "dual", "statistics_study", "run_statistics_study.py"),
    "r82_dual_window": (M, "dual", "multires_study", "run_multires_study.py"),
    "r83_spatial_guided": (G, "dual", "spatial_guided_study", "run_spatial_guided_study.py"),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=sorted(CANDIDATES))
    parser.add_argument("--name", required=True)
    parser.add_argument("--direction", choices=["t06", "h1"], default="t06")
    parser.add_argument("--allow-exploratory", action="store_true",
                        help="사전 확인 기준을 통과하지 않은 후보도 CSV 생성")
    parser.add_argument("--reuse-release", type=Path,
                        help="동일 가중치의 이전 release에서 test 분류 확률을 재사용")
    args = parser.parse_args()
    torch.set_num_threads(4)
    F, mode, study, runner = CANDIDATES[args.candidate]
    if args.candidate == "r83_spatial_guided" and args.direction != "t06":
        raise ValueError("공간 유도 후보는 T06 방향 조건과 함께 사용해야 한다")
    selection_path = ROOT / "output" / study / f"{args.candidate}_selection.json"
    selection = json.loads(selection_path.read_text())
    if not selection.get("passed") and not args.allow_exploratory:
        raise ValueError(f"확인 평가를 통과하지 않은 후보: {args.candidate}")
    if not args.name.replace("_", "").isalnum():
        raise ValueError("name은 영문자·숫자·밑줄만 허용한다")
    csv_path = ROOT / f"submission_{args.name}.csv"
    release = ROOT / "output/releases" / args.name
    if csv_path.exists() or release.exists():
        raise FileExistsError("기존 제출 또는 release가 있다")

    model_path = ROOT / "output/improve" / args.candidate / "full_model.pt"
    provenance_path = model_path.with_name("full_provenance.json")
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    model = F.FrontendStudent(mode).to(T.DEVICE)
    model.load_state_dict(checkpoint)
    model.eval()
    total_mmac = 36.9328 + F.mmac(mode) + 29.239304
    if total_mmac >= 100:
        raise ValueError(f"MMAC 제한 초과: {total_mmac}")

    prior_csv = ROOT / "submission_t06_dir576.csv"
    prior = pd.read_csv(prior_csv)
    prior_release = ROOT / "output/releases/t06_dir576_verified"
    prior_manifest = json.loads((prior_release / "manifest.json").read_text())
    for member in prior_manifest["members"]:
        if sha256(Path(member["checkpoint"])) != member["sha256"]:
            raise ValueError(f"기준 모델 가중치 변경: {member['source']}")
    with np.load(prior_release / "test_predictions.npz", allow_pickle=False) as data:
        ids = data["ids"].astype(str)
        stereo_prob = data["stereo_prob"].copy()
        old_student_prob = data["student_prob"].copy()
    if not np.array_equal(ids, prior.id.astype(str).to_numpy()):
        raise ValueError("기준 제출과 예측 ID 순서 불일치")
    names = np.asarray(T.SOUND_CLASSES)
    control = names[fusion.geometric_blend(stereo_prob, old_student_prob, .55).argmax(1)]
    if not np.array_equal(control, prior.sound_class.to_numpy()):
        raise ValueError("보관된 확률로 기준 제출 클래스를 재현하지 못함")

    if args.direction == "h1":
        commit = subprocess.check_output(["git", "rev-parse", "origin/SON"],
                                         cwd=ROOT, text=True).strip()
        source = f"{commit}:sound_label_localization/work/out/h1_submission.csv"
        direction_csv = subprocess.check_output(["git", "show", source], cwd=ROOT)
        direction = pd.read_csv(io.BytesIO(direction_csv))
        if not direction.id.equals(prior.id) or not direction.sound_class.equals(prior.sound_class):
            raise ValueError("h1 제출의 ID 또는 기준 클래스가 T06과 다름")
        direction_source = source
        direction_sha256 = hashlib.sha256(direction_csv).hexdigest()
    else:
        direction_csv = prior_csv.read_bytes()
        direction = prior
        direction_source = str(prior_csv)
        direction_sha256 = sha256(prior_csv)

    frame = T.test_run.reset_index(drop=True)
    if not np.array_equal(ids, frame.id.astype(str).to_numpy()):
        raise ValueError("test ID 순서 불일치")
    if args.reuse_release is not None:
        cached = json.loads((args.reuse_release / "manifest.json").read_text())
        if cached["candidate"] != args.candidate or cached["model_sha256"] != sha256(model_path):
            raise ValueError("재사용 release의 후보 또는 가중치가 다름")
        with np.load(args.reuse_release / "test_predictions.npz", allow_pickle=False) as data:
            if not np.array_equal(data["ids"].astype(str), ids):
                raise ValueError("재사용 release의 ID가 다름")
            if not np.array_equal(data["stereo_prob"], stereo_prob):
                raise ValueError("재사용 release의 기준 분류 확률이 다름")
            student_prob = data["student_prob"].copy()
    else:
        if F is G:
            G.PROFILE = model.spatial_profile.detach().cpu()
            G.CONDITION = dict(zip(ids, direction.azimuth.to_numpy(dtype=int)))
        dataset = F.FrontendDataset(frame, T.test_audio, False,
                                    X.engine.resolve_config(F.CONFIG)[0])
        loader = DataLoader(dataset, batch_size=64, num_workers=0, shuffle=False)
        predictions = []
        with torch.inference_mode():
            for batch in loader:
                probability = model(batch["features"].to(T.DEVICE)).softmax(-1)
                predictions.append(probability.cpu().numpy())
        student_prob = np.concatenate(predictions)
    if student_prob.shape != stereo_prob.shape or not np.isfinite(student_prob).all():
        raise ValueError("후보 예측의 shape 또는 유한성 오류")
    if not np.allclose(student_prob.sum(1), 1., atol=2e-6):
        raise ValueError("후보 예측의 확률 합 오류")

    classes = names[fusion.geometric_blend(stereo_prob, student_prob, .55).argmax(1)]
    submission = pd.DataFrame({"id": ids, "sound_class": classes,
                               "azimuth": direction.azimuth.to_numpy()})
    checks = fusion.check_submission(submission, T.sample, names)
    if not all(checks.values()):
        raise ValueError(checks)
    release.mkdir(parents=True)
    submission.to_csv(csv_path, index=False)
    (release / "direction_reference.csv").write_bytes(direction_csv)
    np.savez(release / "test_predictions.npz", ids=ids, stereo_prob=stereo_prob,
             student_prob=student_prob)
    source_names = ["export_frontend_candidate.py", "statistics_frontend.py",
                    "multires_frontend.py", "spatial_guided_frontend.py",
                    "class_frontend.py", "fusion.py", "run_class_frontend_study.py", runner]
    source_names = list(dict.fromkeys(source_names))
    manifest = {
        "candidate": args.candidate, "mode": mode, "class_weight": .55,
        "confirmation_passed": bool(selection.get("passed")),
        "exploratory": bool(not selection.get("passed")),
        "direction_source": direction_source,
        "direction_source_sha256": direction_sha256,
        "baseline_predictions_sha256": sha256(prior_release / "test_predictions.npz"),
        "model_sha256": sha256(model_path),
        "reused_probabilities_from": str(args.reuse_release) if args.reuse_release else None,
        "model_provenance": json.loads(provenance_path.read_text()),
        "selection": selection, "selection_sha256": sha256(selection_path),
        "source_sha256": {name: sha256(ROOT / name) for name in source_names},
        "total_mmac_conv2d_linear": total_mmac,
        "feature_extraction_not_in_conv_linear_count": True,
        "checks": checks, "rows": len(submission),
        "label_changes_vs_t06": int((classes != prior.sound_class.to_numpy()).sum()),
        "submission_sha256": sha256(csv_path), "kaggle_uploaded": False,
    }
    for name in source_names:
        destination = release / "source" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / name).read_bytes())
    (release / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(json.dumps({"csv": str(csv_path), "rows": len(submission),
                      "mmac": total_mmac, "sha256": manifest["submission_sha256"],
                      "label_changes_vs_t06": manifest["label_changes_vs_t06"]}), flush=True)


if __name__ == "__main__":
    main()
