#!/usr/bin/env python3
"""학습셋 유사도가 낮은 부분집합에서만 채점한다.

로컬 OOF가 부풀려진 원인을 찾은 결과다. 검증 표본을 "그 표본이 속하지 않은 fold의
학습 표본과 얼마나 닮았는가"로 5등분하면 클래스 정확도가 87.54% -> 93.50%로 단조
증가한다(±5°는 94.17% -> 96.67%). 즉 **로컬 OOF의 상당 부분이 학습 음원과 닮은
표본에서 나온 점수**이고, test는 미학습 원천 음원이므로 그 쪽이 아니다.

유사도는 train만으로 계산한다. 모노 log-mel(48밴드)에서 밴드별 시간평균을 빼
HRTF 채색을 지운 뒤 코사인 유사도를 쓴다. test 오디오는 쓰지 않는다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchaudio

import candidates
import fusion
import improve_experiments as X

PROJECT_ROOT = Path(__file__).resolve().parent
CACHE = PROJECT_ROOT / "output" / "hard_subset" / "train_similarity.npy"
NAMES = fusion.class_names()


def similarity(frame, fold_of) -> np.ndarray:
    """표본별 '다른 fold(=학습쪽) 표본과의 최대 유사도'."""
    if CACHE.exists():
        return np.load(CACHE)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    waves = np.zeros((len(frame), 32000), dtype=np.float32)
    for i, name in enumerate(frame["filename"]):
        wave, rate = X.T.load_audio(X.T.train_audio / str(name))
        wave = X.T.prepare_waveform(wave, rate, 16000, 32000, random_crop=False)
        waves[i] = wave.mean(0).numpy()
    tensor = torch.from_numpy(waves).to(X.T.DEVICE)
    mel = torchaudio.transforms.MelSpectrogram(16000, n_fft=512, hop_length=256,
                                               n_mels=48).to(X.T.DEVICE)
    with torch.no_grad():
        spec = torch.log(mel(tensor) + 1e-6)
    spec = spec - spec.mean(dim=2, keepdim=True)        # HRTF 채색 제거
    spec = spec.reshape(len(frame), -1)
    spec = spec - spec.mean(1, keepdim=True)
    spec = spec / spec.norm(dim=1, keepdim=True)
    folds = torch.from_numpy(np.asarray(fold_of)).to(X.T.DEVICE)
    best = torch.full((len(frame),), -1.0, device=X.T.DEVICE)
    for start in range(0, len(frame), 512):
        end = min(start + 512, len(frame))
        block = spec[start:end] @ spec.T
        block[folds[start:end, None] == folds[None, :]] = -2.0
        best[start:end] = block.max(1).values
    result = best.cpu().numpy()
    np.save(CACHE, result)
    return result


def score(student, direction, up, sim, fold_of, quantiles=(0.2, 0.4, 1.0),
          azimuth_weight=0.10, class_weight=0.55):
    parts = candidates.load_oof_parts(student, direction, up)
    n = len(sim)
    true_class = np.empty(n, dtype=object)
    true_azimuth = np.zeros(n)
    pred_class = np.empty(n, dtype=object)
    pred_azimuth = np.zeros(n)
    for fold, part in enumerate(parts):
        prob, azimuth = fusion.fuse(part, azimuth_weight, class_weight,
                                    "geometric", "expected")
        mask = fold_of == fold
        true_class[mask] = part["true_class"]
        true_azimuth[mask] = part["true_azimuth"]
        pred_class[mask] = NAMES[prob.argmax(1)]
        pred_azimuth[mask] = azimuth
    out = {}
    for q in quantiles:
        mask = sim <= np.quantile(sim, q) if q < 1.0 else np.ones(n, bool)
        key = "전체" if q >= 1.0 else f"하위{int(q * 100)}%"
        joint, _ = fusion.joint_macro_f1(true_class[mask], true_azimuth[mask],
                                         pred_class[mask], pred_azimuth[mask], NAMES)
        out[key] = joint
        out[key + "_클래스"] = float((pred_class[mask] == true_class[mask]).mean() * 100)
        out[key + "_±5"] = float((np.abs(pred_azimuth[mask] - true_azimuth[mask]) <= 5).mean() * 100)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--members", nargs=3, action="append", required=True)
    parser.add_argument("--labels", nargs="*", default=None)
    parser.add_argument("--class-weight", type=float, default=0.55)
    args = parser.parse_args()
    frame, fold_of = X.folds()
    sim = similarity(frame, fold_of)
    labels = args.labels or [f"{m[0]}|{m[1]}|{m[2]}" for m in args.members]
    rows = []
    for label, members in zip(labels, args.members):
        try:
            result = score(*members, sim, fold_of, class_weight=args.class_weight)
        except FileNotFoundError as error:
            print(f"건너뜀 {label}: {error}")
            continue
        rows.append({"구성": label, **result})
    table = pd.DataFrame(rows)
    columns = ["구성", "하위20%", "하위20%_클래스", "하위20%_±5",
               "하위40%", "전체", "전체_클래스"]
    print(table[[c for c in columns if c in table]].to_string(
        index=False, float_format=lambda v: f"{v:.5f}"))


if __name__ == "__main__":
    main()
