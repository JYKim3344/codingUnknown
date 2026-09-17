#!/usr/bin/env python3
"""연산량을 늘리지 않는 결합·디코딩 규칙과 채점 도구.

c1~c3 notebook이 공통으로 쓴다. 모델 순전파를 추가하지 않으므로 MMAC은 변하지 않는다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
AZIMUTHS = np.array(
    [-80, -65, -55, -45, -40, -35, -30, -25, -20, -15, -10, -5, 0,
     5, 10, 15, 20, 25, 30, 35, 40, 45, 55, 65, 80], dtype=float)
TOLERANCES = (5.0, 10.0, 20.0)

# 후보 각도 x 격자 각도의 허용오차 포함 횟수. 채점식에서 그대로 유도한 것이라
# validation에 맞춰 고른 값이 아니다.
_DIFF = np.abs(AZIMUTHS[:, None] - AZIMUTHS[None, :])
TOLERANCE_WEIGHT = sum((_DIFF <= tol).astype(float) for tol in TOLERANCES)


def class_names(data_dir: Path | None = None) -> np.ndarray:
    data_dir = Path(data_dir) if data_dir else PROJECT_ROOT / "data"
    return np.asarray(pd.read_csv(data_dir / "class_map.csv")["sound_class"].astype(str))


def joint_macro_f1(true_class, true_azimuth, pred_class, pred_azimuth, names):
    """공식 채점식. δ∈{5,10,20}별 8클래스 macro-F1의 평균."""
    true_class = np.asarray(true_class)
    pred_class = np.asarray(pred_class)
    true_azimuth = np.asarray(true_azimuth, dtype=float)
    pred_azimuth = np.asarray(pred_azimuth, dtype=float)
    per_tolerance = []
    for tolerance in TOLERANCES:
        matched = (true_class == pred_class) & (np.abs(true_azimuth - pred_azimuth) <= tolerance)
        scores = []
        for label in names:
            tp = int(np.sum(matched & (true_class == label)))
            fn = int(np.sum(true_class == label)) - tp
            fp = int(np.sum(pred_class == label)) - tp
            denominator = 2 * tp + fp + fn
            scores.append(2 * tp / denominator if denominator else 0.0)
        per_tolerance.append(float(np.mean(scores)))
    return float(np.mean(per_tolerance)), per_tolerance


def decode_azimuth(azimuth_prob: np.ndarray, rule: str = "expected") -> np.ndarray:
    """rule='argmax'는 기존 방식, 'expected'는 채점식 기대 적중을 최대화하는 각도.

    'expected'는 후보 각도 a에 대해 Σ_δ P(|a - 참값| ≤ δ)를 최대화한다. 격자 간격이
    5~15°로 불균등해서 확률 최대 각도와 기대 적중 최대 각도가 달라질 수 있다.
    """
    if rule == "argmax":
        return AZIMUTHS[azimuth_prob.argmax(1)]
    if rule == "expected":
        return AZIMUTHS[(azimuth_prob @ TOLERANCE_WEIGHT.T).argmax(1)]
    raise ValueError(rule)


def blend(first: np.ndarray, second: np.ndarray, weight: float) -> np.ndarray:
    """산술 평균 결합. weight는 first의 비중."""
    return weight * first + (1.0 - weight) * second


def geometric_blend(first: np.ndarray, second: np.ndarray, weight: float) -> np.ndarray:
    """로그 확률의 가중 평균. 한 모델이 확신을 갖고 틀린 경우의 영향이 작다."""
    mixed = np.exp(weight * np.log(first + 1e-9) + (1.0 - weight) * np.log(second + 1e-9))
    return mixed / mixed.sum(1, keepdims=True)


def fuse(part: dict, azimuth_weight: float, class_weight: float,
         class_rule: str = "geometric", decode: str = "expected",
         direction_class_weight: float = 0.0):
    """한 fold(또는 test)의 예측을 최종 클래스 확률·각도로 바꾼다.

    direction_class_weight > 0이면 방향 모델의 보조 클래스 머리를 세 번째 구성원으로 더한다.
    그 머리는 이미 모델 안에 있으므로 순전파가 늘지 않는다.
    """
    mixer = geometric_blend if class_rule == "geometric" else blend
    class_prob = mixer(part["up_c"], part["student"], class_weight)
    if part.get("class_only_partner"):
        # V4Up 자리를 클래스 전용 모델이 대신하면 방위각 출력이 없다.
        # 이때 방위각은 방향 전용 모델 하나로만 정한다(azimuth_weight는 쓰이지 않는다).
        return class_prob, decode_azimuth(part["dir_a"], decode)
    if direction_class_weight > 0.0:
        if "dir_c" not in part:
            raise KeyError("방향 모델의 보조 클래스 예측(dir_c)이 없다.")
        class_prob = mixer(part["dir_c"], class_prob, direction_class_weight)
    azimuth_prob = blend(part["up_a"], part["dir_a"], azimuth_weight)
    return class_prob, decode_azimuth(azimuth_prob, decode)


def evaluate(parts, names, azimuth_weight, class_weight,
             class_rule="geometric", decode="expected", direction_class_weight=0.0):
    """여러 fold를 이어 붙여 joint와 보조 지표를 낸다."""
    true_class = np.concatenate([p["true_class"] for p in parts])
    true_azimuth = np.concatenate([p["true_azimuth"] for p in parts])
    fused = [fuse(p, azimuth_weight, class_weight, class_rule, decode,
                  direction_class_weight) for p in parts]
    class_prob = np.concatenate([f[0] for f in fused])
    azimuth = np.concatenate([f[1] for f in fused])
    pred_class = names[class_prob.argmax(1)]
    joint, per_tolerance = joint_macro_f1(true_class, true_azimuth, pred_class, azimuth, names)
    error = np.abs(azimuth - true_azimuth)
    return {
        "joint": joint,
        "f1_5": per_tolerance[0], "f1_10": per_tolerance[1], "f1_20": per_tolerance[2],
        "class_accuracy": float((pred_class == true_class).mean() * 100),
        "azimuth_5": float((error <= 5).mean() * 100),
        "azimuth_10": float((error <= 10).mean() * 100),
        "azimuth_20": float((error <= 20).mean() * 100),
    }


AZIMUTH_GRID = np.round(np.arange(0.10, 0.56, 0.05), 3)
CLASS_GRID = np.round(np.arange(0.25, 0.61, 0.05), 3)


def crossfit_weights(parts, names, class_rule="geometric", decode="expected",
                     azimuth_grid=AZIMUTH_GRID, class_grid=CLASS_GRID):
    """fold k의 가중치를 나머지 fold에서만 고른다. 선택 편향 없는 OOF 추정을 위한 것이다.

    반환: (fold별 (azimuth_weight, class_weight), 교차적합 OOF 지표)
    """
    picks = []
    for k in range(len(parts)):
        outer = [p for j, p in enumerate(parts) if j != k]
        picks.append(max(
            ((a, c) for a in azimuth_grid for c in class_grid),
            key=lambda wc: evaluate(outer, names, wc[0], wc[1], class_rule, decode)["joint"]))
    true_class = np.concatenate([p["true_class"] for p in parts])
    true_azimuth = np.concatenate([p["true_azimuth"] for p in parts])
    fused = [fuse(p, *picks[k], class_rule, decode) for k, p in enumerate(parts)]
    class_prob = np.concatenate([f[0] for f in fused])
    azimuth = np.concatenate([f[1] for f in fused])
    pred_class = names[class_prob.argmax(1)]
    joint, per_tolerance = joint_macro_f1(true_class, true_azimuth, pred_class, azimuth, names)
    error = np.abs(azimuth - true_azimuth)
    summary = {
        "joint": joint, "f1_5": per_tolerance[0], "f1_10": per_tolerance[1],
        "f1_20": per_tolerance[2],
        "class_accuracy": float((pred_class == true_class).mean() * 100),
        "azimuth_5": float((error <= 5).mean() * 100),
        "azimuth_10": float((error <= 10).mean() * 100),
        "azimuth_20": float((error <= 20).mean() * 100),
    }
    return picks, summary


CLASS_RULES = ("geometric", "arithmetic")
DECODE_RULES = ("expected", "argmax")


DIRECTION_CLASS_GRID = (0.0,)


def crossfit_rules(parts, names, azimuth_grid=AZIMUTH_GRID, class_grid=CLASS_GRID,
                   direction_class_grid=DIRECTION_CLASS_GRID):
    """가중치뿐 아니라 결합 방식·디코딩 규칙까지 바깥 fold에서만 고른다.

    규칙을 전체 OOF를 보고 손으로 고르면 그 OOF로 채점할 때 편향이 남는다.
    fold별 선택이 모두 같게 나오면 그 설정을 고정값으로 써도 된다고 본다.
    """
    combinations = [(a, c, r, d, x) for a in azimuth_grid for c in class_grid
                    for r in CLASS_RULES for d in DECODE_RULES
                    for x in direction_class_grid]
    picks = []
    for k in range(len(parts)):
        outer = [p for j, p in enumerate(parts) if j != k]
        picks.append(max(combinations,
                         key=lambda g: evaluate(outer, names, *g)["joint"]))
    true_class = np.concatenate([p["true_class"] for p in parts])
    true_azimuth = np.concatenate([p["true_azimuth"] for p in parts])
    fused = [fuse(p, *picks[k]) for k, p in enumerate(parts)]
    class_prob = np.concatenate([f[0] for f in fused])
    azimuth = np.concatenate([f[1] for f in fused])
    pred_class = names[class_prob.argmax(1)]
    joint, per_tolerance = joint_macro_f1(true_class, true_azimuth, pred_class, azimuth, names)
    error = np.abs(azimuth - true_azimuth)
    summary = {
        "joint": joint, "f1_5": per_tolerance[0], "f1_10": per_tolerance[1],
        "f1_20": per_tolerance[2],
        "class_accuracy": float((pred_class == true_class).mean() * 100),
        "azimuth_5": float((error <= 5).mean() * 100),
        "azimuth_10": float((error <= 10).mean() * 100),
        "azimuth_20": float((error <= 20).mean() * 100),
    }
    return picks, summary


def fold_table(parts, names, azimuth_weight, class_weight,
               class_rule="geometric", decode="expected", direction_class_weight=0.0,
               base_azimuth_weight=0.5, base_class_weight=0.5):
    """fold별 기준(v9 산술·argmax) 대비 변화를 표로 만든다."""
    rows = []
    for k, part in enumerate(parts):
        base = evaluate([part], names, base_azimuth_weight, base_class_weight,
                        "arithmetic", "argmax")
        new = evaluate([part], names, azimuth_weight, class_weight, class_rule, decode,
                       direction_class_weight)
        rows.append({
            "fold": k,
            "base_joint": base["joint"], "new_joint": new["joint"],
            "joint_delta": new["joint"] - base["joint"],
            "base_class_accuracy": base["class_accuracy"],
            "new_class_accuracy": new["class_accuracy"],
            "base_azimuth_5": base["azimuth_5"], "new_azimuth_5": new["azimuth_5"],
        })
    return pd.DataFrame(rows)


def check_submission(submission: pd.DataFrame, sample: pd.DataFrame, names) -> dict:
    return {
        "columns": submission.columns.tolist() == ["id", "sound_class", "azimuth"],
        "rows": len(submission) == len(sample),
        "id_order": submission["id"].astype(str).tolist() == sample["id"].astype(str).tolist(),
        "id_unique": bool(submission["id"].is_unique),
        "no_nulls": not bool(submission.isna().any().any()),
        "class_values": set(submission["sound_class"]).issubset(set(names.tolist())),
        "azimuth_values": set(submission["azimuth"]).issubset(
            set(int(a) for a in AZIMUTHS)),
    }
