#!/usr/bin/env python3
"""방향 전용 모델을 합성 손상 조건에서 채점한다.

로컬 clean OOF의 방향 ±5°는 이미 94~95%로 천장에 가까워 후보를 가르지 못한다.
Private는 미학습 HRTF·실내 조건이므로, train만으로 만든 합성 손상에서 재본다.

손상은 전부 수식으로 만든다(외부 RIR·배경음 파일을 쓰지 않는다).
stress 조건은 실제 test 분포의 추정치가 아니라 강건성 가설 검증용이다.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

import fusion
import improve_experiments as X

engine, T = X.engine, X.T
TOLERANCE_WEIGHT = fusion.TOLERANCE_WEIGHT
PROJECT_ROOT = Path(__file__).resolve().parent
IMPROVE = PROJECT_ROOT / "output" / "improve"
ROLL_RUN = PROJECT_ROOT / "output" / "v9_direction_roll" / "run"

# 각 조건은 (이름, 잔향 rt60, DRR dB, 잡음 SNR dB). None이면 해당 손상 없음.
CONDITIONS = (
    ("clean",            None, None, None),
    ("reverb_rt0.3",     0.30,  8.0, None),
    ("reverb_rt0.6",     0.60,  5.0, None),
    ("noise_snr20",      None, None, 20.0),
    ("noise_snr10",      None, None, 10.0),
    ("reverb+noise",     0.45,  6.0, 15.0),
)


class StressDataset(Dataset):
    """검증 파형에 고정 seed로 손상을 걸고 5채널 특징을 뽑는다. 증강은 켜지 않는다."""

    def __init__(self, frame, rt60, drr_db, snr_db, seed):
        self.frame = frame.reset_index(drop=True)
        self.rt60, self.drr_db, self.snr_db, self.seed = rt60, drr_db, snr_db, seed
        self.config = dict(T.DEFAULT_FEATURE_CONFIG)
        self.azimuth_to_index = {a: i for i, a in enumerate(T.AZIMUTHS)}

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        waveform, sample_rate = T.load_audio(T.train_audio / str(row["filename"]))
        waveform = T.prepare_waveform(waveform, sample_rate, 16000, 32000, random_crop=False)
        # 표본마다 고정된 seed라 모델 사이 비교가 같은 손상 위에서 이뤄진다.
        rng = random.Random(self.seed * 1_000_003 + index)
        state = random.getstate()
        random.setstate(rng.getstate())
        torch.manual_seed(self.seed * 1_000_003 + index)
        if self.rt60 is not None:
            waveform = X.apply_reverb(waveform, (self.rt60, self.rt60),
                                      (self.drr_db, self.drr_db))
        if self.snr_db is not None:
            waveform = X.colored_stereo_noise(waveform, self.snr_db, self.snr_db)
        random.setstate(state)
        features = T.extract_spatial_features(waveform.clamp(-1.0, 1.0), 16000, self.config)
        return {"features": features, "id": str(row["id"]),
                "azimuth_idx": self.azimuth_to_index[int(row["azimuth"])]}


def load_model(source: str, path: Path):
    """방향 전용 SpatialCNN과 다중작업 V4Up을 모두 받는다.

    V4Up은 클래스·방향 머리를 함께 가지므로 잡음 증강이 방향 머리를 상하게
    하는지 여기서 확인한다. 두 모델 모두 forward가 (클래스, 방향)을 돌려준다.
    """
    if source.startswith("v4up"):
        model = X.Q.V4Up().to(T.DEVICE)
    else:
        slim = tuple(int(round(c * 0.95)) for c in T.DEFAULT_CHANNELS)
        model = engine.SpatialCNN(5, slim, 1, None).to(T.DEVICE)
    model.load_state_dict(torch.load(path, map_location=T.DEVICE, weights_only=True))
    return model


def fold_model_path(source: str, fold: int) -> Path:
    if source == "roll":
        return ROLL_RUN / f"direction_roll_fold{fold}_model.pt"
    return IMPROVE / source / f"fold{fold}_model.pt"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", default=["roll", "direction_roll_96ep"])
    parser.add_argument("--folds", default="0")
    parser.add_argument("--limit", type=int, default=0, help="fold당 표본 수 상한(0이면 전체)")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    folds = [int(f) for f in args.folds.split(",") if f != ""]

    frame = T.train.reset_index(drop=True)
    fold_of = engine.kfold_split(frame, engine.N_SPLITS, engine.SEED)
    rows = []
    for fold in folds:
        validation = frame[fold_of == fold].reset_index(drop=True)
        if args.limit:
            validation = validation.head(args.limit)
        truth = validation["azimuth"].astype(float).to_numpy()
        models = {}
        for source in args.sources:
            path = fold_model_path(source, fold)
            if not path.exists():
                print(f"건너뜀: {path} 없음")
                continue
            models[source] = load_model(source, path)
        truth_class = validation["sound_class"].astype(str).to_numpy()
        for name, rt60, drr, snr in CONDITIONS:
            loader = DataLoader(StressDataset(validation, rt60, drr, snr, args.seed),
                                shuffle=False, **engine.LOADER_OPTS)
            azimuth_probs = {source: [] for source in models}
            class_probs = {source: [] for source in models}
            with torch.inference_mode():
                for batch in loader:
                    features = batch["features"].to(T.DEVICE)
                    for source, model in models.items():
                        model.eval()
                        class_logit, azimuth_logit = model(features)
                        azimuth_probs[source].append(
                            torch.softmax(azimuth_logit, -1).cpu().numpy())
                        class_probs[source].append(
                            torch.softmax(class_logit, -1).cpu().numpy())
            for source in models:
                azimuth = engine.AZ[
                    (np.concatenate(azimuth_probs[source]) @ TOLERANCE_WEIGHT.T).argmax(1)]
                error = np.abs(azimuth - truth)
                row = {"fold": fold, "condition": name, "model": source,
                       "within_5": float((error <= 5).mean() * 100),
                       "within_10": float((error <= 10).mean() * 100),
                       "within_20": float((error <= 20).mean() * 100),
                       "mae": float(error.mean())}
                if source.startswith("v4up"):
                    # 방향 전용 모델의 클래스 머리는 학습되지 않았으므로 V4Up만 잰다.
                    predicted = engine.CLASS_NAMES[
                        np.concatenate(class_probs[source]).argmax(1)]
                    row["class_accuracy"] = float((predicted == truth_class).mean() * 100)
                rows.append(row)
                extra = (f"  클래스 {row['class_accuracy']:6.2f}%"
                         if "class_accuracy" in row else "")
                print(f"  fold{fold} {name:<14} {source:<22} "
                      f"±5 {row['within_5']:6.2f}%  ±10 {row['within_10']:6.2f}%  "
                      f"MAE {row['mae']:6.3f}°{extra}", flush=True)

    table = pd.DataFrame(rows)
    output = PROJECT_ROOT / "output" / "azimuth_stress"
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "stress_results.csv", index=False)
    print()
    print("조건별 평균 (fold 평균, expected 디코딩)")
    pivot = table.pivot_table(index="condition", columns="model", values="within_5")
    print(pivot.reindex([c[0] for c in CONDITIONS]).to_string(float_format=lambda v: f"{v:6.2f}"))
    print()
    print(f"기록: {output / 'stress_results.csv'}")


if __name__ == "__main__":
    main()
