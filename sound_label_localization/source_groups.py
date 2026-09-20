#!/usr/bin/env python3
"""음원 계열로 묶은 5-fold 분할. 로컬 검증을 test 조건(미학습 원천 음원)에 맞춘다.

왜 필요한가
-----------
무작위 5-fold OOF는 joint 0.8746인데 Public은 0.7645다. 격차 0.11 중 0.075가
`hard_subset.py`가 보인 "학습셋 유사도" 때문이다. 검증 표본과 닮은 클립이 학습쪽에
남아 있으면 점수가 부풀려진다. 그 결과 로컬 OOF는 Public과 음의 상관(r=-0.386)을
보였고, 지금까지 후보 선별의 나침반이 고장난 상태였다.

무엇을 하는가
-------------
클래스 안에서 음색 지문(HRTF 채색을 지운 로그멜)으로 클립을 묶고, **덩어리 통째로**
fold에 배정한다. 검증 fold의 클립은 자기와 닮은 클립이 학습쪽에 없다. 각 fold의
(클래스 x 각도) 칸 수는 균형을 맞춘다.

test 오디오는 쓰지 않는다. train 라벨과 train 오디오만 쓴다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
CACHE = PROJECT_ROOT / "output" / "source_groups"
N_SPLITS = 5
SEED = 17


def fingerprint(frame, audio_dir, device) -> np.ndarray:
    """클립별 음색 지문. 밴드별 시간평균을 빼 방위각 의존 채색을 지운다."""
    import torchaudio
    import improve_experiments as X

    path = CACHE / "fingerprint.npy"
    if path.exists():
        return np.load(path)
    CACHE.mkdir(parents=True, exist_ok=True)
    waves = np.zeros((len(frame), 32000), dtype=np.float32)
    for i, name in enumerate(frame["filename"]):
        wave, rate = X.T.load_audio(audio_dir / str(name))
        waves[i] = X.T.prepare_waveform(wave, rate, 16000, 32000,
                                        random_crop=False).mean(0).numpy()
    mel = torchaudio.transforms.MelSpectrogram(16000, n_fft=512, hop_length=256,
                                               n_mels=48).to(device)
    with torch.no_grad():
        spec = torch.log(mel(torch.from_numpy(waves).to(device)) + 1e-6)
    spec = spec - spec.mean(dim=2, keepdim=True)
    flat = spec.reshape(len(frame), -1)
    flat = flat - flat.mean(1, keepdim=True)
    flat = flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-8)
    result = flat.cpu().numpy()
    np.save(path, result)
    return result


def cluster_within_class(vectors, labels, clusters_per_class: int) -> np.ndarray:
    """클래스마다 평균연결 응집 군집. 반환값은 전역 군집 번호다."""
    from sklearn.cluster import AgglomerativeClustering

    group = np.full(len(labels), -1, dtype=np.int64)
    offset = 0
    for name in pd.unique(labels):
        index = np.where(labels == name)[0]
        model = AgglomerativeClustering(n_clusters=clusters_per_class,
                                        metric="cosine", linkage="average")
        group[index] = model.fit_predict(vectors[index]) + offset
        offset += clusters_per_class
    return group


def assign_folds(frame, group, n_splits=N_SPLITS, seed=SEED) -> np.ndarray:
    """덩어리를 통째로 fold에 넣되 (클래스 x 각도) 칸 수 균형을 유지한다.

    큰 덩어리부터 넣고, 그 덩어리를 넣었을 때 칸별 개수의 불균형이 가장 작아지는
    fold를 고른다. 탐욕적이지만 칸이 200개뿐이라 충분히 고르게 나뉜다.
    """
    cells = list(zip(frame["sound_class"].astype(str), frame["azimuth"].astype(int)))
    cell_index = {cell: i for i, cell in enumerate(sorted(set(cells)))}
    cell_of = np.array([cell_index[c] for c in cells])
    counts = np.zeros((n_splits, len(cell_index)))
    fold_of = np.full(len(frame), -1, dtype=np.int64)
    rng = np.random.default_rng(seed)
    order = sorted(np.unique(group), key=lambda g: (-int((group == g).sum()), rng.random()))
    target = len(frame) / n_splits
    for g in order:
        members = np.where(group == g)[0]
        add = np.bincount(cell_of[members], minlength=len(cell_index))
        cost = []
        for k in range(n_splits):
            trial = counts.copy()
            trial[k] += add
            # 칸별 분산 + fold 크기 편차
            cost.append(float(trial.var(axis=0).sum())
                        + 0.01 * float(((trial.sum(1) - target) ** 2).sum()))
        pick = int(np.argmin(cost))
        counts[pick] += add
        fold_of[members] = pick
    return fold_of


def build(clusters_per_class: int = 75, force: bool = False):
    import improve_experiments as X

    path = CACHE / f"folds_{clusters_per_class}.npy"
    frame = X.T.train.reset_index(drop=True)
    if path.exists() and not force:
        return frame, np.load(path)
    vectors = fingerprint(frame, X.T.train_audio, X.T.DEVICE)
    group = cluster_within_class(vectors, frame["sound_class"].astype(str).to_numpy(),
                                 clusters_per_class)
    fold_of = assign_folds(frame, group)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, fold_of)
    np.save(CACHE / f"groups_{clusters_per_class}.npy", group)
    return frame, fold_of


def leakage_report(frame, fold_of, vectors, device) -> pd.DataFrame:
    """분할별로 '검증 표본이 학습쪽에서 찾는 최대 유사도'를 비교한다."""
    tensor = torch.from_numpy(vectors).to(device)
    folds = torch.from_numpy(np.asarray(fold_of)).to(device)
    best = torch.full((len(frame),), -2.0, device=device)
    for start in range(0, len(frame), 512):
        end = min(start + 512, len(frame))
        block = tensor[start:end] @ tensor.T
        block[folds[start:end, None] == folds[None, :]] = -2.0
        best[start:end] = block.max(1).values
    return best.cpu().numpy()


def main():
    import argparse

    import improve_experiments as X

    parser = argparse.ArgumentParser()
    parser.add_argument("--clusters", type=int, default=75)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    frame, fold_of = build(args.clusters, args.force)
    vectors = fingerprint(frame, X.T.train_audio, X.T.DEVICE)
    random_fold = X.engine.kfold_split(frame, N_SPLITS, SEED)

    grouped = leakage_report(frame, fold_of, vectors, X.T.DEVICE)
    random_sim = leakage_report(frame, random_fold, vectors, X.T.DEVICE)
    print(f"군집 {args.clusters}개/클래스")
    print(f"  fold 크기 {np.bincount(fold_of)}")
    print(f"  학습셋 최대 유사도 중앙값: 무작위 {np.median(random_sim):.4f} "
          f"-> 계열분할 {np.median(grouped):.4f}")
    print(f"  상위 10% 유사도: 무작위 {np.quantile(random_sim, 0.9):.4f} "
          f"-> 계열분할 {np.quantile(grouped, 0.9):.4f}")
    cell = frame.assign(fold=fold_of).groupby(["sound_class", "azimuth", "fold"]).size()
    full = cell.unstack("fold").fillna(0)
    print(f"  칸별 개수 최소 {full.values.min():.0f} 최대 {full.values.max():.0f} "
          f"(균형이면 12)")


if __name__ == "__main__":
    main()
