#!/usr/bin/env python3
"""저장된 fold 가중치로 방향 모델의 OOF 예측을 다시 만든다 — TTA 유무 모두.

계획서 §6.3 "실제 w80 TTA부터 검증"과 §9 저장 계약을 따른다.
기존 `output/improve/<name>/fold*_pred.npz`는 ID가 없고 TTA도 없어서,
여기서는 **ID·fold·각도격자·모델 해시**를 함께 저장한다. 새 학습은 하지 않는다.

  python oof_tta.py direction_attn_w80 --tta
  python oof_tta.py direction_attn --tta --folds 0

저장: output/oof_tta/<name>{_tta}/fold<k>.npz  (ids, az_prob, azimuth, fold)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

import improve_experiments as X

engine, T = X.engine, X.T
PROJECT_ROOT = Path(__file__).resolve().parent
OOF_TTA_ROOT = PROJECT_ROOT / "output" / "oof_tta"


def weight_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def direction_model(name: str, weight: Path):
    spec = X.EXPERIMENTS[name]
    if spec["kind"] != "direction":
        raise SystemExit(f"방향 실험이 아니다: {name} ({spec['kind']})")
    model = X.build_direction_model(
        spec["channels"], spec.get("arch", "gap"), spec.get("freq_keep", 1),
        X.direction_in_channels(spec), spec.get("time_stride", 16))
    model.load_state_dict(torch.load(weight, map_location=T.DEVICE, weights_only=True))
    return model.to(T.DEVICE).eval(), spec


def run(name: str, folds_to_run, use_tta: bool):
    spec = X.EXPERIMENTS[name]
    cfg = spec.get("config_name", "v4")
    frame, fold_of = X.folds()
    tag = f"{name}_tta" if use_tta else name
    output = OOF_TTA_ROOT / tag
    output.mkdir(parents=True, exist_ok=True)

    for fold in folds_to_run:
        weight = X.IMPROVE_ROOT / name / f"fold{fold}_model.pt"
        if not weight.exists():
            print(f"  fold {fold}: 가중치 없음 {weight} — 건너뜀")
            continue
        path = output / f"fold{fold}.npz"
        if path.exists():
            print(f"  fold {fold}: 이미 있음 {path.name} — 건너뜀")
            continue
        val = frame[fold_of == fold].reset_index(drop=True)
        model, _ = direction_model(name, weight)
        started = time.time()
        loader = X.plain_loader(val, T.train_audio, "train", cfg,
                                spec["aug"].get("linear_ild", False),
                                spec["aug"].get("gcc_phat", False),
                                spec.get("feature_variant"))
        az_prob = engine.predict(model, loader, use_tta)[1]
        np.savez(path,
                 ids=val["id"].astype(str).to_numpy().astype("U32"),
                 az_prob=az_prob.astype(np.float32),
                 azimuth=val["azimuth"].astype(int).to_numpy(),
                 sound_class=val["sound_class"].astype(str).to_numpy().astype("U32"),
                 fold=np.full(len(val), fold, dtype=np.int64),
                 angle_grid=np.asarray(T.AZIMUTHS, dtype=float))
        meta = {"experiment": name, "tta": use_tta, "fold": fold,
                "config_name": cfg, "rows": int(len(val)),
                "weight": str(weight.relative_to(PROJECT_ROOT)),
                "weight_sha256": weight_hash(weight),
                "split_seed": engine.SEED, "n_splits": engine.N_SPLITS,
                "mirror_index": list(T.MIRROR_IDX),
                "forward_passes": 2 if use_tta else 1,
                "time_stride": spec.get("time_stride", 16),
                "feature_variant": spec.get("feature_variant"),
                "in_channels": X.direction_in_channels(spec),
                "created": time.strftime("%Y-%m-%d %H:%M:%S")}
        (output / f"fold{fold}_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False))
        print(f"  fold {fold}: {len(val):,}행 {engine.format_seconds(time.time() - started)}"
              f"  -> {path.relative_to(PROJECT_ROOT)}")
        del model
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=sorted(X.EXPERIMENTS))
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--tta", action="store_true")
    args = parser.parse_args()
    folds_to_run = [int(f) for f in str(args.folds).split(",") if f != ""]
    print(f"=== {args.name} TTA={args.tta} folds={folds_to_run} ===")
    run(args.name, folds_to_run, args.tta)


if __name__ == "__main__":
    main()
