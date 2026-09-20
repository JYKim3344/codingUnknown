#!/usr/bin/env python3
"""연산량 100 MMAC 안에서 최종 구성을 고른다 — 클래스 조합 x 방향(TTA 포함).

혼합 가중치는 **교차적합**으로 고른다(fold k의 가중치를 나머지 fold에서만 고름).
전체 OOF를 보고 손으로 고르면 그 OOF로 채점할 때 편향이 남기 때문이다.

방향 TTA는 저장된 fold 가중치에 그대로 걸어 예측을 새로 뽑는다(순전파 2회로 계산).

  python pick_final.py --class-pool k_speed k_speed64 stereo_mel64 stereo_mel128_slim \
      --direction direction_attn --direction direction_attn:tta
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import torch

import fusion
import improve_experiments as X

engine, T = X.engine, X.T
NAMES = fusion.class_names()
MIRROR = [list(T.AZIMUTHS).index(-a) for a in T.AZIMUTHS]
CACHE = X.PROJECT_ROOT / "output" / "tta_cache"


def member_mmac(name: str) -> float:
    spec = X.EXPERIMENTS[name]
    config = spec.get("config_name", "v4")
    shape = engine.input_shape_of(engine.resolve_config(config)[0])
    if spec["kind"] == "direction":
        model = X.build_direction_model(
            spec["channels"], spec.get("arch", "gap"), spec.get("freq_keep", 1),
            5 + bool(spec["aug"].get("linear_ild")) + bool(spec["aug"].get("gcc_phat")))
        return engine.count_mmac(model, shape)
    if spec.get("mono", False) or spec["kind"] in ("student", "student_mt"):
        import try_cascade_b as B
        B.configure(use_hand=False)
        with X.mono_input_shape((1,) + shape[1:]):
            model = B.MonoTCN(0)
        return engine.count_mmac(model, (1,) + shape[1:])
    model = X.build_class_model(spec.get("arch", "tcn"), (5,) + shape[1:],
                                se=spec.get("se", False), width=spec.get("width"),
                                time_stride=spec.get("time_stride", 8),
                                dilations=spec.get("dilations", (1, 2, 4)))
    return engine.count_mmac(model, (5,) + shape[1:])


def direction_probs(name: str, tta: bool, folds):
    """fold별 방위각 확률. tta면 저장 가중치로 좌우반전 평균을 새로 뽑는다."""
    if not tta:
        return [np.load(X.IMPROVE_ROOT / name / f"fold{f}_pred.npz")["az_prob"] for f in folds]
    CACHE.mkdir(parents=True, exist_ok=True)
    cached = CACHE / f"{name}_tta.npz"
    if cached.exists():
        stored = np.load(cached)
        return [stored[f"fold{f}"] for f in folds]
    spec = X.EXPERIMENTS[name]
    config = spec.get("config_name", "v4")
    frame, fold_of = X.folds()
    fold_of = np.asarray(fold_of)
    out = {}
    for fold in folds:
        val = frame[fold_of == fold].reset_index(drop=True)
        model = X.build_direction_model(spec["channels"], spec.get("arch", "gap"),
                                        spec.get("freq_keep", 1), 5).to(T.DEVICE)
        model.load_state_dict(torch.load(X.IMPROVE_ROOT / name / f"fold{fold}_model.pt",
                                         map_location=T.DEVICE, weights_only=True))
        model.eval()
        chunks = []
        with torch.inference_mode():
            for batch in X.plain_loader(val, T.train_audio, "train", config):
                features = batch["features"].to(T.DEVICE)
                first = torch.softmax(model(features)[1], -1)
                second = torch.softmax(model(T.mirror_features(features))[1], -1)[:, MIRROR]
                chunks.append(((first + second) / 2).cpu().numpy())
        out[f"fold{fold}"] = np.concatenate(chunks)
    np.savez(cached, **out)
    return [out[f"fold{f}"] for f in folds]


def blend(parts, weights):
    """기하평균 결합. 2개면 weights=[w], 3개면 앞 둘을 0.5로 섞고 그 위에 [w2]."""
    out = parts[0]
    if len(parts) >= 2:
        out = fusion.geometric_blend(parts[0], parts[1], weights[0])
    if len(parts) == 3:
        out = fusion.geometric_blend(out, parts[2], weights[1])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--class-pool", nargs="+", required=True)
    parser.add_argument("--direction", action="append", required=True,
                        help="이름 또는 이름:tta")
    parser.add_argument("--max-members", type=int, default=3)
    parser.add_argument("--budget", type=float, default=100.0)
    parser.add_argument("--top", type=int, default=12)
    args = parser.parse_args()

    folds = list(range(engine.N_SPLITS))
    frame, fold_of = X.folds()
    fold_of = np.asarray(fold_of)
    true_c = [frame[fold_of == f]["sound_class"].astype(str).to_numpy() for f in folds]
    true_a = [frame[fold_of == f]["azimuth"].astype(float).to_numpy() for f in folds]

    pool = {}
    for name in args.class_pool:
        paths = [X.IMPROVE_ROOT / name / f"fold{f}_pred.npz" for f in folds]
        if not all(p.exists() for p in paths):
            print(f"건너뜀 {name}: fold 예측이 모자란다")
            continue
        pool[name] = ([np.load(p)["class_prob"] for p in paths], member_mmac(name))

    directions = {}
    for entry in args.direction:
        name, _, tag = entry.partition(":")
        tta = tag == "tta"
        paths = [X.IMPROVE_ROOT / name / f"fold{f}_pred.npz" for f in folds]
        if not all(p.exists() for p in paths):
            print(f"건너뜀 {entry}: fold 예측이 모자란다")
            continue
        directions[entry] = (direction_probs(name, tta, folds),
                             member_mmac(name) * (2 if tta else 1))

    grid = np.round(np.arange(0.35, 0.71, 0.05), 3)
    rows = []
    for size in range(1, args.max_members + 1):
        for members in itertools.combinations(pool, size):
            class_mmac = sum(pool[m][1] for m in members)
            for dname, (dprob, dmmac) in directions.items():
                total = class_mmac + dmmac
                if total >= args.budget:
                    continue
                # 교차적합: fold k의 가중치를 나머지 fold에서만 고른다
                pc, pa, tc, ta = [], [], [], []
                for k in folds:
                    if size == 1:
                        weights = []
                    else:
                        options = ([[w] for w in grid] if size == 2
                                   else [[w1, w2] for w1 in grid for w2 in grid])
                        best, weights = -1.0, options[0]
                        for option in options:
                            sc, sa, sp = [], [], []
                            for f in folds:
                                if f == k:
                                    continue
                                probability = blend([pool[m][0][f] for m in members], option)
                                sc.append(true_c[f]); sa.append(true_a[f])
                                sp.append(NAMES[probability.argmax(1)])
                            score = fusion.joint_macro_f1(
                                np.concatenate(sc), np.concatenate(sa), np.concatenate(sp),
                                np.concatenate([fusion.decode_azimuth(dprob[f], "expected")
                                                for f in folds if f != k]), NAMES)[0]
                            if score > best:
                                best, weights = score, option
                    probability = blend([pool[m][0][k] for m in members], weights)
                    pc.append(NAMES[probability.argmax(1)])
                    pa.append(fusion.decode_azimuth(dprob[k], "expected"))
                    tc.append(true_c[k]); ta.append(true_a[k])
                joint, per = fusion.joint_macro_f1(np.concatenate(tc), np.concatenate(ta),
                                                  np.concatenate(pc), np.concatenate(pa), NAMES)
                accuracy = float((np.concatenate(pc) == np.concatenate(tc)).mean() * 100)
                error = np.abs(np.concatenate(pa) - np.concatenate(ta))
                rows.append((joint, total, accuracy, float((error <= 5).mean() * 100),
                             "+".join(members), dname))
    rows.sort(reverse=True)
    print(f"{'joint':>8s} {'MMAC':>7s} {'클래스':>7s} {'±5°':>7s}  방향 / 클래스 구성")
    for joint, total, accuracy, hit5, members, dname in rows[:args.top]:
        print(f"{joint:8.5f} {total:7.2f} {accuracy:7.3f} {hit5:7.3f}  {dname:22s} {members}")


if __name__ == "__main__":
    main()
