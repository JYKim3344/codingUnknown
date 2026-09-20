#!/usr/bin/env python3
"""누수 개입 실험 — 검증셋은 고정하고 학습셋에서만 '닮은 클립'을 제거한다.

관측 연구로는 판별이 안 된다. 학습셋 유사도와 자기 fold 유사도가 r=0.937로 거의
같은 것을 재기 때문이다(유사도는 분할이 아니라 클립의 성질이다). 그래서 개입한다.

  A. 학습 9,600 전부                      <- 기존 k_base fold 0
  B. 9,600 에서 검증과 유사도 > 임계인 것 제거
  C. 9,600 에서 무작위로 같은 수 제거      <- 학습량 대조군

B가 C보다 뚜렷이 낮으면 로컬 OOF에 누수가 있다는 뜻이고, 그러면 계열 분할로
Public을 예측하는 지표를 만들 수 있다. B ~= C면 격차는 진짜 분포 이동이다.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

import fusion
import improve_experiments as X

NAMES = fusion.class_names()
RECIPE = dict(kind="class_kd", epochs=48, config_name="v4+mel128", width=70,
              kd_weight=0.0, label_smoothing=0.05,
              aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0)))


def neighbours(frame, fit_index, val_index, threshold):
    """검증 클립과 유사도가 임계를 넘는 학습 클립의 위치."""
    import source_groups as SG

    vectors = torch.from_numpy(SG.fingerprint(frame, X.T.train_audio, X.T.DEVICE)).to(X.T.DEVICE)
    fit_vectors = vectors[fit_index]
    val_vectors = vectors[val_index]
    best = torch.full((len(fit_index),), -2.0, device=X.T.DEVICE)
    for start in range(0, len(fit_index), 512):
        end = min(start + 512, len(fit_index))
        best[start:end] = (fit_vectors[start:end] @ val_vectors.T).max(1).values
    return best.cpu().numpy()


def train_and_score(fit_frame, val_frame, label, log, seed=X.SEED):
    started = time.time()
    model = X.train_class_kd([], fit_frame, seed, RECIPE["epochs"], log, label,
                             config_name=RECIPE["config_name"], width=RECIPE["width"],
                             kd_weight=0.0, label_smoothing=RECIPE["label_smoothing"],
                             **RECIPE["aug"])
    probs = X.predict_class_kd(model, val_frame, X.T.train_audio, "train",
                               RECIPE["config_name"])
    true = val_frame["sound_class"].astype(str).to_numpy()
    accuracy = float((NAMES[probs.argmax(1)] == true).mean() * 100)
    log(f"  {label}: 학습 {len(fit_frame):,} 정확도 {accuracy:.3f}% "
        f"({X.engine.format_seconds(time.time() - started)})")
    return accuracy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=0.60)
    parser.add_argument("--fold", type=int, default=0)
    args = parser.parse_args()

    output = X.PROJECT_ROOT / "output" / "leak_test"
    output.mkdir(parents=True, exist_ok=True)
    log = X.make_logger(output / "leak.log")
    frame, fold_of = X.folds()
    fold_of = np.asarray(fold_of)
    fit_index = np.where(fold_of != args.fold)[0]
    val_index = np.where(fold_of == args.fold)[0]
    val_frame = frame.iloc[val_index].reset_index(drop=True)

    similarity = neighbours(frame, fit_index, val_index, args.threshold)
    drop = similarity > args.threshold
    log(f"=== 누수 개입 실험 fold {args.fold}, 임계 {args.threshold} "
        f"{time.strftime('%Y-%m-%d %H:%M:%S')} ===")
    log(f"학습 {len(fit_index):,} 중 검증과 유사도 > {args.threshold}: {int(drop.sum()):,}개 "
        f"({drop.mean() * 100:.1f}%)")

    kept = frame.iloc[fit_index[~drop]].reset_index(drop=True)
    rng = np.random.default_rng(X.SEED)
    random_keep = np.ones(len(fit_index), bool)
    random_keep[rng.choice(len(fit_index), int(drop.sum()), replace=False)] = False
    control = frame.iloc[fit_index[random_keep]].reset_index(drop=True)

    b = train_and_score(kept, val_frame, f"B-유사제거{int(drop.sum())}", log)
    c = train_and_score(control, val_frame, f"C-무작위제거{int(drop.sum())}", log)
    log(f"\nB(유사 제거) {b:.3f}%  C(무작위 제거) {c:.3f}%  차이 {b - c:+.3f}%p")
    log("차이가 크게 음수면 누수, 0 근처면 진짜 분포 이동이다.")


if __name__ == "__main__":
    main()
