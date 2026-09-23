#!/usr/bin/env python3
"""후보 구성(세 모델 결합) 전체를 합성 손상 조건에서 joint로 채점한다.

기존 `azimuth_stress_test.py`는 방향 모델 단독 ±5°만 재고 mel64 특징에 묶여 있다.
여기서는 (1) 구성원별 해상도를 각각 맞춰 주고, (2) 클래스·방위각을 결합한 뒤
공식 채점식 joint를 내며, (3) 학습에 쓰지 않은 손상 종류를 함께 넣는다.

승격 기준은 EXPERIMENTS.md가 정한 "stress 전 구간 우세 + clean 무손해"다.
학습에 쓴 것과 같은 종류의 손상(잡음·간섭)에서 이기는 것은 당연하므로,
판정은 **학습에 없던 손상**(저역통과·클리핑·스펙트럼 기울기·잔향·HRTF)에서 본다.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

import candidates
import fusion
import improve_experiments as X

engine, T = X.engine, X.T
PROJECT_ROOT = Path(__file__).resolve().parent
NAMES = fusion.class_names()

# (이름, 종류, 파라미터). 학습 증강과 같은 종류인지 seen 열에 적는다.
CONDITIONS = (
    ("clean",          "none",    {},                        "-"),
    ("noise_snr20",    "noise",   dict(snr=20.0),            "학습함"),
    ("noise_snr10",    "noise",   dict(snr=10.0),            "학습함"),
    ("interf_snr15",   "interf",  dict(snr=15.0),            "c11만"),
    ("reverb_rt0.3",   "reverb",  dict(rt60=0.30, drr=8.0),  "미학습"),
    ("reverb_rt0.6",   "reverb",  dict(rt60=0.60, drr=5.0),  "미학습"),
    ("reverb+noise",   "revnoise", dict(rt60=0.45, drr=6.0, snr=15.0), "미학습"),
    ("lowpass_4k",     "lowpass", dict(cutoff=4000.0),       "미학습"),
    ("clip_6db",       "clip",    dict(headroom_db=6.0),     "미학습"),
    ("tilt_6db",       "tilt",    dict(depth_db=6.0),        "미학습"),
    ("hrtf_mid",       "hrtf",    dict(scale=0.15, ild=5.0), "미학습"),
)


def _lowpass(wave, cutoff, rate=16000):
    spectrum = torch.fft.rfft(wave, dim=-1)
    freqs = torch.fft.rfftfreq(wave.shape[-1], 1.0 / rate)
    # 1차 저역통과에 해당하는 매끄러운 감쇠. 좌우에 같은 곡선이라 방향 단서는 남는다.
    gain = 1.0 / torch.sqrt(1.0 + (freqs / cutoff) ** 4)
    return torch.fft.irfft(spectrum * gain, n=wave.shape[-1], dim=-1)


def _tilt(wave, depth_db, rate=16000):
    spectrum = torch.fft.rfft(wave, dim=-1)
    freqs = torch.fft.rfftfreq(wave.shape[-1], 1.0 / rate)
    slope = torch.log2((freqs + 50.0) / 1000.0)
    gain = 10.0 ** (depth_db * slope / 20.0 / 4.0)
    return torch.fft.irfft(spectrum * gain, n=wave.shape[-1], dim=-1)


def _clip(wave, headroom_db):
    peak = wave.abs().max().clamp_min(1e-6)
    threshold = peak * (10.0 ** (-headroom_db / 20.0))
    return torch.clamp(wave, -threshold, threshold) / threshold * peak


class StressDataset(Dataset):
    """고정 seed로 손상을 걸고 두 해상도의 특징을 함께 돌려준다."""

    def __init__(self, frame, kind, params, seed, pool):
        self.frame = frame.reset_index(drop=True)
        self.kind, self.params, self.seed = kind, params, seed
        self.pool = pool.reset_index(drop=True)
        self.configs = {name: engine.resolve_config(name)[0]["feature"]
                        for name in ("v4", "v4+mel128")}
        self.base = dict(T.DEFAULT_FEATURE_CONFIG)
        self.azimuth_to_index = {a: i for i, a in enumerate(T.AZIMUTHS)}

    def __len__(self):
        return len(self.frame)

    def _load(self, filename):
        waveform, rate = T.load_audio(T.train_audio / str(filename))
        return T.prepare_waveform(waveform, rate, 16000, 32000, random_crop=False)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        waveform = self._load(row["filename"])
        rng = random.Random(self.seed * 1_000_003 + index)
        state = random.getstate()
        random.setstate(rng.getstate())
        torch.manual_seed(self.seed * 1_000_003 + index)
        kind, p = self.kind, self.params
        if kind == "noise":
            waveform = X.colored_stereo_noise(waveform, p["snr"], p["snr"])
        elif kind == "interf":
            other = self._load(self.pool.iloc[rng.randrange(len(self.pool))]["filename"])
            waveform = X.mix_interference(waveform, other, p["snr"], p["snr"])
        elif kind == "reverb":
            waveform = X.apply_reverb(waveform, (p["rt60"], p["rt60"]), (p["drr"], p["drr"]))
        elif kind == "revnoise":
            waveform = X.apply_reverb(waveform, (p["rt60"], p["rt60"]), (p["drr"], p["drr"]))
            waveform = X.colored_stereo_noise(waveform, p["snr"], p["snr"])
        elif kind == "lowpass":
            waveform = _lowpass(waveform, p["cutoff"])
        elif kind == "tilt":
            waveform = _tilt(waveform, p["depth_db"])
        elif kind == "clip":
            waveform = _clip(waveform, p["headroom_db"])
        elif kind == "hrtf":
            waveform = X.hrtf_perturb(waveform, int(row["azimuth"]),
                                      (1.0 - p["scale"], 1.0 + p["scale"]), p["ild"])
        random.setstate(state)
        waveform = waveform.clamp(-1.0, 1.0)
        item = {"id": str(row["id"]),
                "azimuth_idx": self.azimuth_to_index[int(row["azimuth"])]}
        for name, feature in self.configs.items():
            config = dict(self.base)
            config.update(feature)
            item[name] = T.extract_spatial_features(waveform, 16000, config)
        return item


def load_members(student, direction, up, fold):
    """후보 세 구성원의 fold 가중치를 올린다."""
    import try_cascade_b as B
    sspec = X.EXPERIMENTS[student]
    dspec = X.EXPERIMENTS[direction]
    scfg = sspec.get("config_name", "v4")
    dcfg = dspec.get("config_name", "v4")
    ucfg = candidates.UP_CONFIG.get(up, "v4")
    shape = X.student_input_shape(scfg)
    B.configure(use_hand=False)
    with X.mono_input_shape(shape):
        factory = X.MonoClassAttentionTCN if sspec.get("class_attention") else B.MonoTCN
        student_model = factory(0).to(T.DEVICE)
    student_model.load_state_dict(torch.load(
        X.IMPROVE_ROOT / student / f"fold{fold}_model.pt",
        map_location=T.DEVICE, weights_only=True))
    if dspec.get("feature_variant") or X.direction_in_channels(dspec) != 5:
        raise ValueError("이 stress 데이터셋은 표준 5채널 방향 입력만 지원한다")
    direction_model = X.build_direction_model(
        dspec["channels"], dspec.get("arch", "gap"), dspec.get("freq_keep", 1),
        time_stride=dspec.get("time_stride", 16)).to(T.DEVICE)
    direction_model.load_state_dict(torch.load(
        X.IMPROVE_ROOT / direction / f"fold{fold}_model.pt",
        map_location=T.DEVICE, weights_only=True))
    _, mels, frames = engine.input_shape_of(engine.resolve_config(ucfg)[0])
    up_model = X.StereoTCN((5, mels, frames)).to(T.DEVICE)
    up_model.load_state_dict(torch.load(
        X.IMPROVE_ROOT / up / f"fold{fold}_model.pt",
        map_location=T.DEVICE, weights_only=True))
    for m in (student_model, direction_model, up_model):
        m.eval()
    return (student_model, scfg), (direction_model, dcfg), (up_model, ucfg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--members", nargs=3, action="append", required=True,
                        metavar=("STUDENT", "DIRECTION", "UP"))
    parser.add_argument("--labels", nargs="*", default=None)
    parser.add_argument("--folds", default="0")
    parser.add_argument("--limit", type=int, default=600)
    parser.add_argument("--per-cell", type=int, default=0,
                        help="클래스×각도별 표본 수. 지정하면 limit 대신 균형 부분집합을 사용한다")
    parser.add_argument("--conditions", nargs="*", choices=[c[0] for c in CONDITIONS])
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "output" / "candidate_stress")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--class-weight", type=float, default=0.55)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    selected_conditions = [c for c in CONDITIONS if not args.conditions or c[0] in args.conditions]
    folds = [int(f) for f in args.folds.split(",") if f]
    labels = args.labels or [f"{m[0]}|{m[1]}|{m[2]}" for m in args.members]

    frame = T.train.reset_index(drop=True)
    fold_of = engine.kfold_split(frame, engine.N_SPLITS, engine.SEED)
    rows = []
    for fold in folds:
        validation = frame[fold_of == fold].reset_index(drop=True)
        pool = frame[fold_of != fold].reset_index(drop=True)
        if args.per_cell:
            validation = validation.groupby(["sound_class", "azimuth"], sort=False).head(
                args.per_cell).reset_index(drop=True)
        elif args.limit:
            validation = validation.head(args.limit)
        truth_class = validation["sound_class"].astype(str).to_numpy()
        truth_azimuth = validation["azimuth"].astype(float).to_numpy()
        loaded = {label: load_members(*members, fold)
                  for label, members in zip(labels, args.members)}
        modes = {label: X.EXPERIMENTS[members[0]].get("mono_mode", "logmean")
                 for label, members in zip(labels, args.members)}
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / f"fold{fold}_contract.json").write_text(json.dumps({
            "validation_ids": validation.id.tolist(), "pool_ids": pool.id.tolist(),
            "conditions": selected_conditions, "seed": args.seed, "members": args.members,
            "labels": labels, "class_weight": args.class_weight,
            "test_used": False}, indent=2), encoding="utf-8")
        for name, kind, params, seen in selected_conditions:
            loader = DataLoader(StressDataset(validation, kind, params, args.seed, pool),
                                shuffle=False, **engine.LOADER_OPTS)
            store = {label: {"student": [], "dir": [], "up": []} for label in labels}
            with torch.inference_mode():
                for batch in loader:
                    feats = {k: batch[k].to(T.DEVICE) for k in ("v4", "v4+mel128")}
                    for label, ((sm, scfg), (dm, dcfg), (um, ucfg)) in loaded.items():
                        store[label]["student"].append(torch.softmax(
                            sm(X.student_features(feats[scfg], modes[label])), -1).cpu().numpy())
                        store[label]["dir"].append(torch.softmax(
                            dm(feats[dcfg])[1], -1).cpu().numpy())
                        store[label]["up"].append(torch.softmax(
                            um(feats[ucfg]), -1).cpu().numpy())
            for label in labels:
                part = {k: np.concatenate(v) for k, v in store[label].items()}
                class_prob = fusion.geometric_blend(part["up"], part["student"],
                                                    args.class_weight)
                azimuth = fusion.decode_azimuth(part["dir"], "expected")
                pred_class = NAMES[class_prob.argmax(1)]
                joint, _ = fusion.joint_macro_f1(truth_class, truth_azimuth,
                                                 pred_class, azimuth, NAMES)
                error = np.abs(azimuth - truth_azimuth)
                rows.append({"fold": fold, "condition": name, "seen": seen, "model": label,
                             "joint": joint,
                             "class": float((pred_class == truth_class).mean() * 100),
                             "within_5": float((error <= 5).mean() * 100)})
                print(f"  fold{fold} {name:<14} {label:<24} joint {joint:.4f} "
                      f"클래스 {rows[-1]['class']:6.2f}%  ±5 {rows[-1]['within_5']:6.2f}%",
                      flush=True)

    table = pd.DataFrame(rows)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "stress_results.csv", index=False)
    order = [c[0] for c in selected_conditions]
    seen_of = {c[0]: c[3] for c in selected_conditions}
    for metric in ("joint", "class", "within_5"):
        pivot = table.pivot_table(index="condition", columns="model", values=metric)
        pivot = pivot.reindex(order)
        pivot.insert(0, "학습", [seen_of[c] for c in order])
        print(f"\n조건별 {metric} (fold 평균)")
        print(pivot.to_string(float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
