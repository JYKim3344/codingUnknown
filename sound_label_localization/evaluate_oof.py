#!/usr/bin/env python3
"""OOF 후보 평가 — 계획서 §5.1 필수 보고와 §5.3 paired bootstrap.

클래스 예측은 output/improve/<name>/fold*_pred.npz(행 순서),
방향 예측은 ID가 있는 output/oof_tta/<tag>/fold*.npz를 우선 쓰고 없으면 improve를 쓴다.
두 경로의 행 대응은 audit_a.py가 확인한 seed 17 분할을 그대로 쓴다.

  python evaluate_oof.py --class-pair stereo_mel64,student_mel128 \
      --direction direction_attn --label c27
  python evaluate_oof.py --class-pair stereo_mel64,stereo_mel128_slim \
      --direction direction_attn_w80_tta --label t02 \
      --baseline-direction direction_attn --baseline-class-pair stereo_mel64,stereo_mel128_slim
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import fusion
import improve_experiments as X

engine, T = X.engine, X.T
PROJECT_ROOT = Path(__file__).resolve().parent
OOF_TTA_ROOT = PROJECT_ROOT / "output" / "oof_tta"
OUTER6 = np.array([-80.0, -65.0, -55.0, 55.0, 65.0, 80.0])


def load_direction(tag: str, folds):
    """ID가 있는 oof_tta를 우선 쓰고, 없으면 improve의 행 순서 예측을 쓴다."""
    frame, fold_of = X.folds()
    out = {}
    source = "oof_tta"
    for fold in folds:
        path = OOF_TTA_ROOT / tag / f"fold{fold}.npz"
        if path.exists():
            data = np.load(path, allow_pickle=False)
            ids = data["ids"].astype(str)
            out[fold] = {"ids": ids, "az_prob": data["az_prob"]}
            continue
        path = X.IMPROVE_ROOT / tag / f"fold{fold}_pred.npz"
        if not path.exists():
            raise SystemExit(f"방향 예측이 없다: {tag} fold{fold}")
        source = "improve(행 순서)"
        val = frame[fold_of == fold].reset_index(drop=True)
        out[fold] = {"ids": val["id"].astype(str).to_numpy(),
                     "az_prob": np.load(path)["az_prob"]}
    return out, source


def load_class(name: str, folds):
    frame, fold_of = X.folds()
    out = {}
    for fold in folds:
        path = X.IMPROVE_ROOT / name / f"fold{fold}_pred.npz"
        if not path.exists():
            raise SystemExit(f"클래스 예측이 없다: {name} fold{fold}")
        val = frame[fold_of == fold].reset_index(drop=True)
        out[fold] = {"ids": val["id"].astype(str).to_numpy(),
                     "class_prob": np.load(path)["class_prob"]}
    return out


def assemble(class_pair, direction_tag, folds, weight):
    frame, fold_of = X.folds()
    first = load_class(class_pair[0], folds)
    second = load_class(class_pair[1], folds)
    direction, source = load_direction(direction_tag, folds)

    ids, pred_class, pred_az, true_class, true_az, fold_id = [], [], [], [], [], []
    for fold in folds:
        val = frame[fold_of == fold].reset_index(drop=True)
        reference = val["id"].astype(str).to_numpy()
        for part, tag in ((first[fold], class_pair[0]), (second[fold], class_pair[1]),
                          (direction[fold], direction_tag)):
            if not np.array_equal(part["ids"], reference):
                raise SystemExit(f"fold{fold} ID 순서 불일치: {tag}")
        class_prob = fusion.geometric_blend(first[fold]["class_prob"],
                                            second[fold]["class_prob"], weight)
        names = np.asarray(T.SOUND_CLASSES)
        ids.append(reference)
        pred_class.append(names[class_prob.argmax(1)])
        pred_az.append(fusion.decode_azimuth(direction[fold]["az_prob"], "expected"))
        true_class.append(val["sound_class"].astype(str).to_numpy())
        true_az.append(val["azimuth"].astype(float).to_numpy())
        fold_id.append(np.full(len(val), fold))
    return {"ids": np.concatenate(ids), "pred_class": np.concatenate(pred_class),
            "pred_az": np.concatenate(pred_az), "true_class": np.concatenate(true_class),
            "true_az": np.concatenate(true_az), "fold": np.concatenate(fold_id),
            "direction_source": source}


def metrics(part):
    names = np.asarray(T.SOUND_CLASSES)
    true_c, pred_c = part["true_class"], part["pred_class"]
    true_a, pred_a = part["true_az"], part["pred_az"]
    error = np.abs(pred_a - true_a)
    joint, per = fusion.joint_macro_f1(true_c, true_a, pred_c, pred_a, names)

    class_f1 = {}
    for label in names:
        tp = int(np.sum((true_c == label) & (pred_c == label)))
        fn = int(np.sum(true_c == label)) - tp
        fp = int(np.sum(pred_c == label)) - tp
        denominator = 2 * tp + fp + fn
        class_f1[str(label)] = 2 * tp / denominator if denominator else 0.0

    outer = np.isin(true_a, OUTER6)
    class_hit = true_c == pred_c
    within5 = error <= 5
    out = {
        "joint": joint, "f1_5": per[0], "f1_10": per[1], "f1_20": per[2],
        "class_accuracy": float(class_hit.mean() * 100),
        "class_macro_f1": float(np.mean(list(class_f1.values()))),
        "class_f1": class_f1,
        "azimuth_5": float(within5.mean() * 100),
        "azimuth_10": float((error <= 10).mean() * 100),
        "azimuth_20": float((error <= 20).mean() * 100),
        "azimuth_5_outer6": float(within5[outer].mean() * 100),
        "azimuth_5_center19": float(within5[~outer].mean() * 100),
        "mae": float(error.mean()),
        "errors_over_40": int((error > 40).sum()),
        # 오류 분해
        "both_correct": int((class_hit & within5).sum()),
        "class_only_fail": int((~class_hit & within5).sum()),
        "direction_only_fail": int((class_hit & ~within5).sum()),
        "both_fail": int((~class_hit & ~within5).sum()),
    }
    # oracle: 한 분기를 완벽하게 만들었을 때의 Joint (두 값은 겹치므로 합산 금지)
    out["oracle_joint_perfect_class"] = fusion.joint_macro_f1(
        true_c, true_a, true_c, pred_a, names)[0]
    out["oracle_joint_perfect_direction"] = fusion.joint_macro_f1(
        true_c, true_a, pred_c, true_a, names)[0]
    # 클래스별 방향 ±5°
    out["azimuth_5_by_class"] = {
        str(label): float(within5[true_c == label].mean() * 100) for label in names}
    return out


def joint_of(true_c, true_a, pred_c, pred_a, names):
    return fusion.joint_macro_f1(true_c, true_a, pred_c, pred_a, names)[0]


def paired_bootstrap(candidate, baseline, iterations=2000, seed=1701):
    """같은 ID의 후보−기준을 fold·(클래스x각도) 층을 보존해 재표집한다."""
    if not np.array_equal(candidate["ids"], baseline["ids"]):
        raise SystemExit("paired 비교는 같은 ID 순서가 필요하다")
    names = np.asarray(T.SOUND_CLASSES)
    true_c, true_a = candidate["true_class"], candidate["true_az"]
    strata = np.char.add(np.char.add(candidate["fold"].astype(str), "|"),
                         np.char.add(np.char.add(true_c, "|"), true_a.astype(int).astype(str)))
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    deltas = np.empty(iterations)
    for i in range(iterations):
        pick = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        deltas[i] = (joint_of(true_c[pick], true_a[pick], candidate["pred_class"][pick],
                              candidate["pred_az"][pick], names)
                     - joint_of(true_c[pick], true_a[pick], baseline["pred_class"][pick],
                                baseline["pred_az"][pick], names))
    observed = (joint_of(true_c, true_a, candidate["pred_class"], candidate["pred_az"], names)
                - joint_of(true_c, true_a, baseline["pred_class"], baseline["pred_az"], names))
    hit_c = (candidate["true_class"] == candidate["pred_class"]) & \
            (np.abs(candidate["pred_az"] - true_a) <= 5)
    hit_b = (baseline["true_class"] == baseline["pred_class"]) & \
            (np.abs(baseline["pred_az"] - true_a) <= 5)
    return {
        "observed_delta": float(observed),
        "ci95_low": float(np.percentile(deltas, 2.5)),
        "ci95_high": float(np.percentile(deltas, 97.5)),
        "prob_positive": float((deltas > 0).mean()),
        "newly_correct": int((hit_c & ~hit_b).sum()),
        "newly_wrong": int((~hit_c & hit_b).sum()),
        "iterations": iterations,
    }


def show(label, m):
    print(f"\n--- {label} ---")
    print(f"  Joint {m['joint']:.9f}   F1@5 {m['f1_5']:.6f}  @10 {m['f1_10']:.6f}  "
          f"@20 {m['f1_20']:.6f}")
    print(f"  클래스  정확도 {m['class_accuracy']:.4f}%  macro-F1 {m['class_macro_f1']:.6f}")
    print(f"  방향    ±5° {m['azimuth_5']:.4f}%  ±10° {m['azimuth_10']:.4f}%  "
          f"±20° {m['azimuth_20']:.4f}%  MAE {m['mae']:.4f}°  >40° {m['errors_over_40']}개")
    print(f"  외곽6 ±5° {m['azimuth_5_outer6']:.4f}%   중앙19 ±5° {m['azimuth_5_center19']:.4f}%")
    print(f"  오류분해  둘다정답 {m['both_correct']}  클래스만실패 {m['class_only_fail']}  "
          f"방향만실패 {m['direction_only_fail']}  둘다실패 {m['both_fail']}")
    print(f"  oracle   클래스완벽 {m['oracle_joint_perfect_class']:.9f}  "
          f"방향완벽 {m['oracle_joint_perfect_direction']:.9f}  (겹치므로 합산 금지)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--class-pair", required=True)
    parser.add_argument("--direction", required=True)
    parser.add_argument("--class-weight", type=float, default=0.55)
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--label", default="candidate")
    parser.add_argument("--baseline-class-pair")
    parser.add_argument("--baseline-direction")
    parser.add_argument("--baseline-label", default="baseline")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--save")
    args = parser.parse_args()

    folds = [int(f) for f in args.folds.split(",")]
    pair = args.class_pair.split(",")
    candidate = assemble(pair, args.direction, folds, args.class_weight)
    m_candidate = metrics(candidate)
    print(f"\n방향 예측 출처: {candidate['direction_source']}  fold={folds}")
    show(f"{args.label}  [{'+'.join(pair)} w={args.class_weight} | {args.direction}]",
         m_candidate)

    payload = {"label": args.label, "class_pair": pair, "direction": args.direction,
               "class_weight": args.class_weight, "folds": folds,
               "metrics": m_candidate}

    if args.baseline_direction:
        base_pair = (args.baseline_class_pair or args.class_pair).split(",")
        baseline = assemble(base_pair, args.baseline_direction, folds, args.class_weight)
        m_baseline = metrics(baseline)
        show(f"{args.baseline_label}  [{'+'.join(base_pair)} | {args.baseline_direction}]",
             m_baseline)
        print(f"\n--- 차이 ({args.label} − {args.baseline_label}) ---")
        for key in ("joint", "class_accuracy", "azimuth_5", "azimuth_5_outer6",
                    "azimuth_10", "azimuth_20", "mae"):
            delta = m_candidate[key] - m_baseline[key]
            unit = "" if key in ("joint", "mae") else "%p"
            print(f"  {key:20s} {delta:+.6f}{unit}")
        print(f"  {'errors_over_40':20s} "
              f"{m_candidate['errors_over_40'] - m_baseline['errors_over_40']:+d}개")
        boot = paired_bootstrap(candidate, baseline, args.bootstrap)
        print(f"\n  paired bootstrap ({boot['iterations']}회, fold·클래스x각도 층 보존)")
        print(f"    Joint 차이 {boot['observed_delta']:+.6f}  "
              f"95% [{boot['ci95_low']:+.6f}, {boot['ci95_high']:+.6f}]  "
              f"P(>0)={boot['prob_positive']:.3f}")
        print(f"    새로 맞힘 {boot['newly_correct']}  새로 틀림 {boot['newly_wrong']}")
        if boot["ci95_low"] <= 0 <= boot["ci95_high"]:
            print("    구간이 0을 포함한다 — 동률 입증이 아니라 불확실이다")
        payload["baseline"] = {"label": args.baseline_label, "class_pair": base_pair,
                               "direction": args.baseline_direction,
                               "metrics": m_baseline}
        payload["paired_bootstrap"] = boot

    if args.save:
        path = Path(args.save)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        print(f"\n  저장 {path}")


if __name__ == "__main__":
    main()
