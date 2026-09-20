#!/usr/bin/env python3
"""클래스 분기 후보들을 한 표로 비교한다 — clean과 손상 조건 양쪽에서.

로컬 clean OOF는 Public과 음의 상관(r=-0.386)을 보였고, 지금까지 클래스 변경 6건이
전부 Public에 전달되지 않았다. 유일하게 성공한 c8은 **손상 전 구간 우세**를 만족한
후보였다. 그래서 클래스 후보도 clean 정확도만이 아니라 학습에 없던 손상에서
어떻게 버티는지를 함께 본다.

사용:
  python class_compare.py --models k_base k_kd stereo_mel64 --fold 0
  python class_compare.py --models ... --stress --limit 800
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import candidate_stress as CS
import fusion
import improve_experiments as X

engine, T = X.engine, X.T
NAMES = fusion.class_names()


def spec_of(name: str) -> dict:
    spec = X.EXPERIMENTS.get(name)
    if spec is None:
        raise SystemExit(f"모르는 실험 이름: {name}")
    return spec


def build(name: str, fold: int):
    """저장된 fold 가중치를 올려 (모델, 특징 설정, mono 여부)를 돌려준다."""
    spec = spec_of(name)
    kind = spec["kind"]
    config = spec.get("config_name", "v4")
    _, mels, frames = engine.input_shape_of(engine.resolve_config(config)[0])
    mono = spec.get("mono", False) or kind in ("student", "student_mt")
    if mono:
        import try_cascade_b as B
        B.configure(use_hand=False)
        with X.mono_input_shape((1, mels, frames)):
            model = (X.MonoSETCN((1, mels, frames)) if spec.get("se") and kind == "student"
                     else B.MonoTCN(0))
    else:
        model = X.build_class_model(spec.get("arch", "tcn"), (5, mels, frames),
                                    se=spec.get("se", False), width=spec.get("width"))
    model = model.to(T.DEVICE)
    model.load_state_dict(torch.load(X.IMPROVE_ROOT / name / f"fold{fold}_model.pt",
                                     map_location=T.DEVICE, weights_only=True))
    model.eval()
    return model, config, mono


def clean_table(names, fold, partner):
    frame, fold_of = X.folds()
    fold_of = np.asarray(fold_of)
    val = frame[fold_of == fold].reset_index(drop=True)
    true = val["sound_class"].astype(str).to_numpy()
    direction = np.load(X.IMPROVE_ROOT / "direction_attn" / f"fold{fold}_pred.npz")["az_prob"]
    azimuth = fusion.decode_azimuth(direction, "expected")
    true_azimuth = val["azimuth"].astype(float).to_numpy()
    partner_prob = np.load(X.IMPROVE_ROOT / partner / f"fold{fold}_pred.npz")["class_prob"]
    rows = []
    for name in names:
        path = X.IMPROVE_ROOT / name / f"fold{fold}_pred.npz"
        if not path.exists():
            print(f"건너뜀 {name}: 예측 없음")
            continue
        prob = np.load(path)["class_prob"]
        accuracy = float((NAMES[prob.argmax(1)] == true).mean() * 100)
        best = max(((float((NAMES[fusion.geometric_blend(partner_prob, prob, w).argmax(1)]
                            == true).mean() * 100), w)
                    for w in np.arange(0.35, 0.71, 0.05)), key=lambda t: t[0])
        joint, _ = fusion.joint_macro_f1(
            true, true_azimuth,
            NAMES[fusion.geometric_blend(partner_prob, prob, best[1]).argmax(1)],
            azimuth, NAMES)
        rows.append({"모델": name, "단독": accuracy, f"+{partner}": best[0],
                     "w": best[1], "joint": joint})
    return pd.DataFrame(rows)


def stress_table(names, fold, limit, seed):
    frame, fold_of = X.folds()
    fold_of = np.asarray(fold_of)
    val = frame[fold_of == fold].reset_index(drop=True).head(limit)
    pool = frame[fold_of != fold].reset_index(drop=True)
    true = val["sound_class"].astype(str).to_numpy()
    built = {n: build(n, fold) for n in names}
    import try_cascade_b as B
    rows = []
    for label, kind, params, seen in CS.CONDITIONS:
        loader = DataLoader(CS.StressDataset(val, kind, params, seed, pool),
                            shuffle=False, **engine.LOADER_OPTS)
        store = {n: [] for n in names}
        with torch.inference_mode():
            for batch in loader:
                feats = {k: batch[k].to(T.DEVICE) for k in ("v4", "v4+mel128")}
                for n, (model, config, mono) in built.items():
                    x = feats[config]
                    store[n].append(torch.softmax(
                        model(B.to_mono(x) if mono else x), -1).cpu().numpy())
        row = {"조건": label, "학습": seen}
        for n in names:
            row[n] = float((NAMES[np.concatenate(store[n]).argmax(1)] == true).mean() * 100)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--partner", default="stereo_mel64")
    parser.add_argument("--stress", action="store_true")
    parser.add_argument("--limit", type=int, default=800)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    table = clean_table(args.models, args.fold, args.partner)
    print("== clean (fold %d) ==" % args.fold)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if args.stress:
        print(f"\n== 손상 조건 (fold {args.fold}, {args.limit}개) ==")
        stress = stress_table(args.models, args.fold, args.limit, args.seed)
        print(stress.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        unseen = stress[stress["학습"] == "미학습"]
        print("\n미학습 손상 평균:")
        print(unseen[args.models].mean().to_string(float_format=lambda v: f"{v:.2f}"))


if __name__ == "__main__":
    main()
