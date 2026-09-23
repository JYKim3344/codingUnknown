#!/usr/bin/env python3
"""T06 방향 모델의 하이퍼파라미터 스윕 — 학습 스케줄러와 고정 기준 평가.

기준은 Public 0.77353을 받은 T06이다. 클래스 `stereo_mel64` + `student_mel128`,
기하평균 비중 0.55/0.45, `expected` 디코딩을 **동결**하고 방향 모델만 바꾼다.
따라서 라벨 예측은 T06과 같고 azimuth만 달라진다(깨끗한 A/B).

평가 지표는 세 층이다.

- **주지표(선택용)**: 클래스 고정 상태의 공식 Joint macro-F1과 방향 ±5°.
  과거 방향 축 A/B에서 Public 부호와 가장 잘 맞은 지표다.
- **보조(Public 닮음 보정)**: 학습셋 유사도 하위 40%/20% 구간의 Joint.
  로컬-Public 격차 0.113 중 0.075를 설명하지만, 이 지표로 여러 후보 중
  최댓값을 고르면 c16에서처럼 선택 편향이 이긴다. **탈락·부호 확인용으로만** 쓴다.
- **가드**: 클래스x각도 층 보존 paired bootstrap 95% 구간과 seed 잡음 바닥.

test 오디오는 읽지 않는다. Kaggle 제출도 하지 않는다.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("V9_WORKERS", "5")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

import evaluate_oof as E
import hard_subset as H
import improve_experiments as X

ROOT = X.PROJECT_ROOT / "output" / "direction_hp_study"
SESSION = X.PROJECT_ROOT / "output" / "session_20260923"
BASELINE = "direction_attn_576ep"
CLASS_PAIR = ["stereo_mel64", "student_mel128"]
CLASS_WEIGHT = 0.55
PYTHON = sys.executable
# 실측 결과 3개 동시 실행의 처리량이 단독의 1.14배뿐이다(CPU 증강 포화).
# 576ep 1회가 약 106분이라 등록한 11개 중 6개만 576ep 그대로 돌린다.
# 288ep 선별은 "짧은 일정의 LR/WD 순위가 긴 일정에도 유지된다"는 검증 안 된
# 가정이 들어가므로 쓰지 않는다. 에포크 축은 576->1152가 +0.00049로 포화라 제외.
SELECTED = ["dhp_lr1000", "dhp_lr2200", "dhp_wd1e3",
            "dhp_ema9999", "dhp_sigma09", "dhp_drop25", "dhp_hit"]
# 16:57 추가: 팀원 h1(Public 0.77660)의 기대 적중 손실을 576ep 기준에 얹은 7번째 후보.


# -----------------------------------------------------------------------------
# 사전 동결
# -----------------------------------------------------------------------------
def freeze_contract():
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "contract.json"
    if path.exists():
        return json.loads(path.read_text())
    frame, fold_of = X.folds()
    contract = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "baseline_direction": BASELINE,
        "baseline_public": 0.77353,
        "baseline_submission": "submission_t06_dir576.csv",
        "class_pair": CLASS_PAIR, "class_weight": CLASS_WEIGHT, "decode": "expected",
        "frozen": "클래스 모델·비중·디코딩·증강·입력 해상도. 방향 하이퍼파라미터만 바꾼다.",
        "seed_candidates": sorted(X.DIRECTION_HP_SEEDS),
        "sweep_registered": sorted(X.DIRECTION_HP_SWEEP),
        "sweep_candidates": SELECTED,
        "sweep_overrides": {n: {k: v for k, v in X.EXPERIMENTS[n].items()
                                if X.EXPERIMENTS[BASELINE].get(k) != v} for n in SELECTED},
        "primary_metric": "joint (클래스 고정, fold 0 -> fold 1 확인)",
        "secondary_metric": "학습셋 유사도 하위 40% joint — 부호·탈락 판정 전용",
        "promotion_rule": {
            "r0": "fold0 joint 차이 >= 2 * sigma_seed (sigma_seed는 seed 후보 3건으로 실측)",
            "r1": "fold1 joint 차이 비음수",
            "combined": "두 fold 합친 paired bootstrap 95% 하한 > 0",
            "veto": "하위40% joint 차이가 음수면 탈락",
        },
        "seed_used_for_selection": False,
        "public_used_for_selection": False,
        "test_used_for_selection": False,
        "fold0_validation_ids": frame[fold_of == 0].id.astype(str).tolist(),
        "fold1_validation_ids": frame[fold_of == 1].id.astype(str).tolist(),
    }
    path.write_text(json.dumps(contract, indent=2, ensure_ascii=False), encoding="utf-8")
    return contract


# -----------------------------------------------------------------------------
# 학습 스케줄러 — 동시 실행 수를 제한한다
# -----------------------------------------------------------------------------
def train(names, folds, jobs, workers):
    SESSION.mkdir(parents=True, exist_ok=True)
    pending, running = list(names), []
    while pending or running:
        while pending and len(running) < jobs:
            name = pending.pop(0)
            done = all((X.IMPROVE_ROOT / name / f"fold{f}_pred.npz").exists() for f in folds)
            if done:
                print(f"건너뜀 {name}: 예측이 이미 있다", flush=True)
                continue
            log = (SESSION / f"{name}.log").open("a")
            env = {**os.environ, "V9_WORKERS": str(workers),
                   "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
            process = subprocess.Popen(
                [PYTHON, "-u", "improve_experiments.py", name,
                 "--folds", ",".join(str(f) for f in folds)],
                cwd=X.PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
            running.append((name, process, log, time.time()))
            print(f"시작 {name} pid={process.pid}", flush=True)
        time.sleep(10)
        for entry in list(running):
            name, process, log, started = entry
            if process.poll() is None:
                continue
            running.remove(entry)
            log.close()
            minutes = (time.time() - started) / 60
            status = "완료" if process.returncode == 0 else f"실패({process.returncode})"
            print(f"{status} {name} {minutes:.1f}분", flush=True)


# -----------------------------------------------------------------------------
# 평가
# -----------------------------------------------------------------------------
def similarity_of_ids():
    frame, fold_of = X.folds()
    sim = H.similarity(frame, fold_of)
    return dict(zip(frame.id.astype(str), sim)), sim


def subset(part, keep):
    out = {k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in part.items()}
    return out


def evaluate(name, folds, lookup, thresholds):
    part = E.assemble(CLASS_PAIR, name, folds, CLASS_WEIGHT)
    sim = np.array([lookup[i] for i in part["ids"]])
    row = {"name": name, "folds": list(folds), "metrics": E.metrics(part)}
    for label, cut in thresholds.items():
        row[label] = E.metrics(subset(part, sim <= cut))["joint"]
    return part, row


def report(names, folds, out_name):
    lookup, sim_all = similarity_of_ids()
    thresholds = {"hard20": float(np.quantile(sim_all, 0.2)),
                  "hard40": float(np.quantile(sim_all, 0.4))}
    base_part, base_row = evaluate(BASELINE, folds, lookup, thresholds)
    rows = [{**base_row, "delta": 0.0, "comparison": None}]
    for name in names:
        if not all((X.IMPROVE_ROOT / name / f"fold{f}_pred.npz").exists() for f in folds):
            continue
        part, row = evaluate(name, folds, lookup, thresholds)
        row["delta"] = row["metrics"]["joint"] - base_row["metrics"]["joint"]
        row["delta_hard40"] = row["hard40"] - base_row["hard40"]
        row["delta_hard20"] = row["hard20"] - base_row["hard20"]
        row["delta_azimuth_5"] = row["metrics"]["azimuth_5"] - base_row["metrics"]["azimuth_5"]
        row["comparison"] = E.paired_bootstrap(part, base_part)
        row["override"] = {k: v for k, v in X.EXPERIMENTS[name].items()
                           if X.EXPERIMENTS[BASELINE].get(k) != v}
        rows.append(row)

    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / out_name
    path.write_text(json.dumps({"folds": list(folds), "baseline": BASELINE,
                                "thresholds": thresholds, "rows": rows},
                               indent=2, ensure_ascii=False), encoding="utf-8")
    header = (f"{'후보':<14}{'Joint':>13}{'Δ':>12}{'±5°':>9}{'Δ±5°':>8}"
              f"{'Δ하위40':>11}{'Δ하위20':>11}{'CI95 하한':>12}{'변경':>0}")
    print(f"\nfold {list(folds)} / 기준 {BASELINE} (Public 0.77353)")
    print(header)
    print("-" * 104)
    for row in rows:
        m = row["metrics"]
        low = row["comparison"]["ci95_low"] if row["comparison"] else 0.0
        change = "" if row["name"] == BASELINE else json.dumps(
            row.get("override", {}), ensure_ascii=False)
        print(f"{row['name']:<14}{m['joint']:>13.9f}{row['delta']:>+12.6f}"
              f"{m['azimuth_5']:>9.3f}{row.get('delta_azimuth_5', 0.0):>+8.3f}"
              f"{row.get('delta_hard40', 0.0):>+11.6f}{row.get('delta_hard20', 0.0):>+11.6f}"
              f"{low:>+12.6f}  {change}")
    print(f"\n저장: {path}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs="*", default=None)
    parser.add_argument("--report", nargs="*", default=None)
    parser.add_argument("--folds", default="0")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    freeze_contract()
    folds = [int(f) for f in args.folds.split(",") if f != ""]
    if args.train is not None:
        names = args.train or SELECTED
        train(names, folds, args.jobs, args.workers)
    if args.report is not None:
        names = args.report or [*sorted(X.DIRECTION_HP_SEEDS), *SELECTED]
        report(names, folds, args.out or f"report_fold{''.join(map(str, folds))}.json")


if __name__ == "__main__":
    main()
