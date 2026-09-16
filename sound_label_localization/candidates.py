#!/usr/bin/env python3
"""c1~c3 후보 구성의 산출물 로딩·추론·제출 생성.

v9 기준선(`output/v9_reproduction/`)과 후속 실험(`output/improve/`, `output/v9_direction_roll/`)
의 fold 예측과 전량 학습 가중치를 조립한다. 학습 자체는 하지 않는다.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
BASE_OOF = PROJECT_ROOT / "output" / "v9_reproduction" / "oof"
BASE_FULL = PROJECT_ROOT / "output" / "v9_reproduction" / "full"
ROLL_RUN = PROJECT_ROOT / "output" / "v9_direction_roll" / "run"
IMPROVE = PROJECT_ROOT / "output" / "improve"

# 구성별 인코더 출처. "v9"는 SON v9 기준선, 그 밖은 output/improve/<이름>.
SOURCES = {
    "v9": {"student": "v9", "direction": "v9"},
    "c1": {"student": "v9", "direction": "roll"},
}

MMAC = {"v4up": 36.9352, "student": 33.209536, "direction": 28.792692}
MMAC_LIMIT = 100.0


def total_mmac() -> float:
    return sum(MMAC.values())


# -----------------------------------------------------------------------------
# runtime
# -----------------------------------------------------------------------------
def runtime():
    """v9 재현 runtime 모듈을 불러온다. 없으면 무엇을 먼저 실행해야 하는지 알린다."""
    runtime_dir = BASE_OOF / "runtime"
    if not (runtime_dir / "engine.py").is_file():
        raise FileNotFoundError(
            f"{runtime_dir}가 없습니다. 먼저 v9_reproduction.ipynb를 oof 모드로 실행하세요.")
    os.environ["KAGGLE_DATA_DIR"] = str(PROJECT_ROOT / "data")
    os.environ["KAGGLE_WORK_DIR"] = str(BASE_OOF)
    os.environ["NOTEBOOK_NUM_WORKERS"] = os.environ.get("V9_WORKERS", "4")
    os.environ.setdefault("FAST_DEV_RUN", "0")
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
    if str(runtime_dir) not in sys.path:
        sys.path.insert(0, str(runtime_dir))
    import engine
    import gunwoo as T
    import try_cascade_b as B
    import try_quick as Q
    B.configure(use_hand=False)
    return engine, T, B, Q


# -----------------------------------------------------------------------------
# OOF 예측 조립
# -----------------------------------------------------------------------------
def _student_oof(source: str, fold: int) -> np.ndarray:
    if source == "v9":
        return np.load(BASE_OOF / f"oof_v89_fold{fold}_pred.npz")["student"]
    path = IMPROVE / source / f"fold{fold}_pred.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path}가 없습니다. improve_experiments.py {source} 를 먼저 실행하세요.")
    return np.load(path)["class_prob"]


def _direction_class_oof(source: str, fold: int):
    """방향 모델이 보조 클래스 머리를 함께 학습했으면 그 예측을 돌려준다."""
    if source in ("v9", "roll"):
        return None
    stored = np.load(IMPROVE / source / f"fold{fold}_pred.npz")
    return stored["class_prob"] if "class_prob" in stored.files else None


def _direction_oof(source: str, fold: int) -> np.ndarray:
    if source == "v9":
        return np.load(BASE_OOF / f"oof_v89_fold{fold}_pred.npz")["dir_a"]
    if source == "roll":
        return np.load(ROLL_RUN / f"direction_roll_fold{fold}_pred.npz")["azimuth"]
    path = IMPROVE / source / f"fold{fold}_pred.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path}가 없습니다. improve_experiments.py {source} 를 먼저 실행하세요.")
    return np.load(path)["az_prob"]


def _up_oof(source: str, fold: int):
    if source == "v9":
        baseline = np.load(BASE_OOF / f"oof_v89_fold{fold}_pred.npz")
        return baseline["up_c"], baseline["up_a"]
    path = IMPROVE / source / f"fold{fold}_pred.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path}가 없습니다. improve_experiments.py {source} 를 먼저 실행하세요.")
    stored = np.load(path)
    return stored["class_prob"], stored["az_prob"]


def load_oof_parts(student: str = "v9", direction: str = "v9", up: str = "v9",
                   n_splits: int = 5):
    """fold별 (up_c, student, up_a, dir_a, 정답) 묶음. v9의 고정 5-fold 분할을 그대로 쓴다."""
    engine, T, _, _ = runtime()
    frame = T.train.reset_index(drop=True)
    fold_of = engine.kfold_split(frame, n_splits, engine.SEED)
    parts = []
    for fold in range(n_splits):
        validation = frame[fold_of == fold].reset_index(drop=True)
        up_class, up_azimuth = _up_oof(up, fold)
        parts.append({
            "fold": fold,
            "up_c": up_class,
            "up_a": up_azimuth,
            "student": _student_oof(student, fold),
            "dir_a": _direction_oof(direction, fold),
            **({"dir_c": _direction_class_oof(direction, fold)}
               if _direction_class_oof(direction, fold) is not None else {}),
            "true_class": validation["sound_class"].astype(str).to_numpy(),
            "true_azimuth": validation["azimuth"].astype(float).to_numpy(),
        })
    return parts


# -----------------------------------------------------------------------------
# test 추론
# -----------------------------------------------------------------------------
def _full_weights(student: str, direction: str, up: str = "v9"):
    student_path = (BASE_FULL / "v8_B_student_full_model.pt" if student == "v9"
                    else IMPROVE / student / "full_model.pt")
    if direction == "v9":
        direction_path = BASE_FULL / "v9_direction_full_model.pt"
    elif direction == "roll":
        direction_path = ROLL_RUN / "direction_roll_full_model.pt"
    else:
        direction_path = IMPROVE / direction / "full_model.pt"
    up_path = (BASE_FULL / "v4up48_full_model.pt" if up == "v9"
               else IMPROVE / up / "full_model.pt")
    for path in (up_path, student_path, direction_path):
        if not path.exists():
            raise FileNotFoundError(f"전량 학습 가중치가 없습니다: {path}")
    return up_path, student_path, direction_path


def test_predictions(student: str = "v9", direction: str = "v9", up: str = "v9"):
    """전량 학습 가중치 3개로 test 5,000개를 추론한다. 학습·튜닝에는 쓰지 않는다."""
    import torch
    from torch.utils.data import DataLoader

    engine, T, B, Q = runtime()
    up_path, student_path, direction_path = _full_weights(student, direction, up)
    slim = tuple(int(round(c * 0.95)) for c in T.DEFAULT_CHANNELS)

    up = Q.V4Up().to(T.DEVICE)
    up.load_state_dict(torch.load(up_path, map_location=T.DEVICE, weights_only=True))
    student_model = B.MonoTCN(0).to(T.DEVICE)
    student_model.load_state_dict(
        torch.load(student_path, map_location=T.DEVICE, weights_only=True))
    direction_model = engine.SpatialCNN(5, slim, 1, None).to(T.DEVICE)
    direction_model.load_state_dict(
        torch.load(direction_path, map_location=T.DEVICE, weights_only=True))

    test = T.test_run.reset_index(drop=True)
    config, _ = engine.resolve_config("v4")
    loader = DataLoader(engine.make_dataset(test, T.test_audio, False, config, "test"),
                        shuffle=False, **engine.LOADER_OPTS)
    ids = test["id"].astype(str).tolist()
    row_of = {value: index for index, value in enumerate(ids)}
    hand = torch.zeros(len(ids), 0, device=T.DEVICE)

    up_class, up_azimuth = engine.predict(up, loader, False)
    student_class = B.predict(student_model, loader, hand, row_of)
    direction_class, direction_azimuth = engine.predict(direction_model, loader, False)
    result = {"ids": ids, "up_c": up_class, "up_a": up_azimuth,
              "student": student_class, "dir_a": direction_azimuth}
    if direction not in ("v9", "roll"):
        # 보조 클래스 머리를 함께 학습한 방향 모델만 세 번째 클래스 구성원이 된다.
        result["dir_c"] = direction_class
    return result


def write_submission(part, path: Path, azimuth_weight: float, class_weight: float,
                     class_rule: str = "geometric", decode: str = "expected",
                     direction_class_weight: float = 0.0):
    import fusion

    engine, T, _, _ = runtime()
    names = np.asarray(T.SOUND_CLASSES)
    class_prob, azimuth = fusion.fuse(part, azimuth_weight, class_weight, class_rule, decode,
                                      direction_class_weight)
    submission = pd.DataFrame({
        "id": part["ids"],
        "sound_class": names[class_prob.argmax(1)],
        "azimuth": azimuth.astype(int),
    })
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(path, index=False)
    checks = fusion.check_submission(submission, T.sample, names)
    if not all(checks.values()):
        raise RuntimeError(f"제출 형식 검사 실패: {checks}")
    return submission, checks, hashlib.sha256(path.read_bytes()).hexdigest()
