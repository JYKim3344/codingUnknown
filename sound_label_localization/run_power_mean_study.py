#!/usr/bin/env python3
"""입력 또는 시간 attention 학생 후보를 동결한 기준으로 평가한다.

R0와 확인 단계를 분리해 다른 작업의 기준 방향 모델 학습과 충돌하지 않는다.
Kaggle 제출은 수행하지 않는다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("V9_WORKERS", "10")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch

import improve_experiments as X
import evaluate_oof as E

ROOT = X.PROJECT_ROOT / "output" / "power_mean_study"
CANDIDATE = "student_mel128_power"
BASELINE = "student_mel128"
PARTNER = "stereo_mel64"
DIRECTION = "direction_attn_576ep"
MIN_DELTA = .002
RELEASE_NAME = "t09_power_mean"


def configure_study(study):
    global ROOT, CANDIDATE, MIN_DELTA, RELEASE_NAME
    if study == "class_attention":
        ROOT = X.PROJECT_ROOT / "output" / "class_attention_study"
        CANDIDATE = "student_mel128_classattn"
        MIN_DELTA = .003
        RELEASE_NAME = "t10_class_attention"
    ROOT.mkdir(parents=True, exist_ok=True)
    contract_path = ROOT / "contract.json"
    if contract_path.exists():
        return
    # 값은 CLI로 최적화하지 않고 후보별 한 번만 사전 동결한다.
    frame, fold_of = X.folds()
    save("contract.json", {
        "candidate": CANDIDATE, "baseline": BASELINE,
        "spec": X.EXPERIMENTS[CANDIDATE], "teacher_input": "original logmean, unchanged",
        "class_partner": PARTNER, "class_weight": .55, "direction": DIRECTION,
        "r0_min_joint_delta": MIN_DELTA,
        "confirmation": f"R1 nonnegative and combined delta >= {MIN_DELTA}; fixed settings",
        "fold0_fit_ids": frame[fold_of != 0].id.tolist(),
        "fold0_validation_ids": frame[fold_of == 0].id.tolist(),
        "test_used_for_selection": False})


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(name, value):
    path = ROOT / name
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def verify_contract():
    contract = json.loads((ROOT / "contract.json").read_text())
    assert contract["candidate"] == CANDIDATE and contract["baseline"] == BASELINE
    assert contract["class_partner"] == PARTNER and contract["direction"] == DIRECTION
    assert contract["class_weight"] == .55 and contract["r0_min_joint_delta"] == MIN_DELTA
    assert contract["test_used_for_selection"] is False
    assert contract["spec"] == json.loads(json.dumps(X.EXPERIMENTS[CANDIDATE]))
    assert X.EXPERIMENTS[BASELINE] == {
        key: value for key, value in X.EXPERIMENTS[CANDIDATE].items()
        if key not in ("mono_mode", "class_attention")}
    frame, fold_of = X.folds()
    assert frame[fold_of != 0].id.tolist() == contract["fold0_fit_ids"]
    assert frame[fold_of == 0].id.tolist() == contract["fold0_validation_ids"]


def train_fold(fold):
    X.run_experiment(CANDIDATE, [fold])
    frame, fold_of = X.folds()
    fit, val = frame[fold_of != fold], frame[fold_of == fold]
    assert set(fit.id).isdisjoint(val.id)
    directory = X.IMPROVE_ROOT / CANDIDATE
    prediction = directory / f"fold{fold}_pred.npz"
    with np.load(prediction, allow_pickle=False) as data:
        probability = data["class_prob"]
        assert probability.shape == (len(val), len(X.T.SOUND_CLASSES))
        assert np.isfinite(probability).all() and (probability >= 0).all()
        assert np.allclose(probability.sum(1), 1., atol=2e-6)
        if "ids" in data:
            assert np.array_equal(data["ids"].astype(str), val.id.to_numpy(dtype=str))
    checkpoint = directory / f"fold{fold}_model.pt"
    save(f"fold{fold}_provenance.json", {
        "candidate": CANDIDATE, "spec": X.EXPERIMENTS[CANDIDATE],
        "seed": X.SEED + fold, "fit_ids": fit.id.tolist(), "val_ids": val.id.tolist(),
        "checkpoint": str(checkpoint), "checkpoint_sha256": digest(checkpoint),
        "prediction_sha256": digest(prediction),
        "code_sha256": {name: digest(X.PROJECT_ROOT / name) for name in
                        ["improve_experiments.py", "run_power_mean_study.py"]}})


def evaluate(folds):
    baseline = E.assemble([PARTNER, BASELINE], DIRECTION, folds, .55)
    candidate = E.assemble([PARTNER, CANDIDATE], DIRECTION, folds, .55)
    return {"folds": folds, "baseline": E.metrics(baseline),
            "candidate": E.metrics(candidate),
            "comparison": E.paired_bootstrap(candidate, baseline)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=["power", "class_attention"], default="power")
    parser.add_argument("--stage", choices=["r0", "fit1", "confirm"], default="r0")
    args = parser.parse_args()
    assert torch.cuda.is_available(), "kaggle GPU 환경이 필요하다"
    configure_study(args.study)
    verify_contract()
    if args.stage == "r0":
        train_fold(0)
        report = evaluate([0])
        passed = report["comparison"]["observed_delta"] >= MIN_DELTA
        report["passed"] = passed
        save("r0.json", report)
        save("selection.json", {"stage": "R0", "passed": passed,
                               "next": "confirm" if passed else "stop"})
        print(json.dumps(report), flush=True)
        return
    r0 = json.loads((ROOT / "r0.json").read_text())
    assert r0["passed"], "R0 기준 미달 후보의 후속 학습은 하지 않는다"
    if args.stage == "fit1":
        # 기준 방향 모델을 기다리는 동안 클래스 학습만 먼저 끝낼 수 있다.
        train_fold(1)
        print("Fold1 student ready. Direction baseline confirmation pending.", flush=True)
        return
    # 기존 방향 학습 작업과 같은 경로에 동시에 쓰지 않는다.
    assert (X.IMPROVE_ROOT / DIRECTION / "fold1_pred.npz").exists(), \
        "기준 방향 모델 fold1이 완료된 후 확인 단계를 실행하세요"
    train_fold(1)
    r1, combined = evaluate([1]), evaluate([0, 1])
    passed = (r1["comparison"]["observed_delta"] >= 0 and
              combined["comparison"]["observed_delta"] >= MIN_DELTA)
    selection = {"stage": "confirmation", "passed": passed,
                 "r0": r0, "r1": r1, "combined": combined}
    save("selection.json", selection)
    print(json.dumps(selection), flush=True)
    if not passed:
        return
    X.run_full(CANDIDATE)
    subprocess.run([
        sys.executable, str(X.PROJECT_ROOT / "export_direction_candidate.py"),
        "--name", RELEASE_NAME, "--source", DIRECTION,
        "--class-member", PARTNER, "--class-member", CANDIDATE,
        "--recipe", str(ROOT / "contract.json")], check=True, cwd=X.PROJECT_ROOT)


if __name__ == "__main__":
    main()
