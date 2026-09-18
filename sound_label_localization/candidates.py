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
# 해상도·구조를 바꾼 구성원의 실측 연산량
MMAC_VARIANTS = {"stereo_mel64": 36.9328, "student_mel128": 32.4160,
                 "direction_mel128": 29.2157}
# 구성원별 특징 설정
UP_CONFIG = {"stereo_mel64": "v4", "stereo_se": "v4"}
STUDENT_CONFIG = {"student_mel128": "v4+mel128", "student_mel96": "v4+mel96",
                  "student_mel128_se": "v4+mel128"}
# 구조 변형: 기본과 다른 클래스를 써야 하는 구성원
STUDENT_ARCH = {"student_mel128_se": "se"}
DIRECTION_ARCH = {"direction_attn": ("attn", 4), "direction_fk4": ("gap", 4),
                  "direction_attnse": ("attnse", 4), "direction_attn_fk8": ("attn", 8)}
UP_ARCH = {"stereo_se": "se"}
DIRECTION_CONFIG = {"direction_mel128": "v4+mel128", "direction_mel96": "v4+mel96",
                    "direction_mel128_noise": "v4+mel128",
                    "direction_mel128_noise_hard": "v4+mel128",
                    "direction_hrtf": "v4+mel128",
                    "direction_hrtf_strong": "v4+mel128",
                    "direction_attn": "v4+mel128", "direction_fk4": "v4+mel128",
                    "direction_attnse": "v4+mel128", "direction_attn_fk8": "v4+mel128"}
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
    """V4Up 자리의 예측. 클래스 전용 교체 모델이면 방위각은 None이다."""
    if source == "v9":
        baseline = np.load(BASE_OOF / f"oof_v89_fold{fold}_pred.npz")
        return baseline["up_c"], baseline["up_a"]
    path = IMPROVE / source / f"fold{fold}_pred.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path}가 없습니다. improve_experiments.py {source} 를 먼저 실행하세요.")
    stored = np.load(path)
    azimuth = stored["az_prob"] if "az_prob" in stored.files else None
    return stored["class_prob"], azimuth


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
            "up_a": up_azimuth if up_azimuth is not None else np.zeros_like(up_class[:, :1]),
            "class_only_partner": up_azimuth is None,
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
    """전량 학습 가중치 3개로 test 5,000개를 추론한다. 학습·튜닝에는 쓰지 않는다.

    세 모델이 서로 다른 입력 해상도를 쓸 수 있으므로 모델마다 로더를 따로 만든다.
    """
    import torch
    from torch.utils.data import DataLoader

    import improve_experiments as improve

    engine, T, B, Q = runtime()
    up_path, student_path, direction_path = _full_weights(student, direction, up)
    test = T.test_run.reset_index(drop=True)
    ids = test["id"].astype(str).tolist()
    row_of = {value: index for index, value in enumerate(ids)}

    def loader_for(config_name):
        config, _ = engine.resolve_config(config_name)
        return DataLoader(engine.make_dataset(test, T.test_audio, False, config, "test"),
                          shuffle=False, **engine.LOADER_OPTS), config

    def shape_for(config_name, channels):
        _, mels, frames = engine.input_shape_of(engine.resolve_config(config_name)[0])
        return (channels, mels, frames)

    # --- V4Up 자리: 다중작업 V4Up 또는 클래스 전용 교체 모델 ---
    up_config = UP_CONFIG.get(up, "v4")
    up_loader, _ = loader_for(up_config)
    class_only = up.startswith("stereo")
    if class_only:
        up_model = improve.StereoTCN(shape_for(up_config, 5),
                                     se=UP_ARCH.get(up) == "se").to(T.DEVICE)
    else:
        up_model = Q.V4Up().to(T.DEVICE)
    up_model.load_state_dict(torch.load(up_path, map_location=T.DEVICE, weights_only=True))
    if class_only:
        up_model.eval()
        chunks = []
        with torch.inference_mode():
            for batch in up_loader:
                chunks.append(torch.softmax(
                    up_model(batch["features"].to(T.DEVICE)), -1).cpu().numpy())
        up_class = np.concatenate(chunks)
        up_azimuth = np.zeros((len(up_class), 1), dtype=np.float32)
    else:
        up_class, up_azimuth = engine.predict(up_model, up_loader, False)

    # --- 학생 B ---
    student_config = STUDENT_CONFIG.get(student, "v4")
    student_loader, _ = loader_for(student_config)
    if STUDENT_ARCH.get(student) == "se":
        student_model = improve.MonoSETCN(shape_for(student_config, 1)).to(T.DEVICE)
    else:
        with improve.mono_input_shape(shape_for(student_config, 1)):
            student_model = B.MonoTCN(0).to(T.DEVICE)
    student_model.load_state_dict(
        torch.load(student_path, map_location=T.DEVICE, weights_only=True))
    hand = torch.zeros(len(ids), 0, device=T.DEVICE)
    student_class = B.predict(student_model, student_loader, hand, row_of)

    # --- 방향 전용 ---
    direction_config = DIRECTION_CONFIG.get(direction, "v4")
    direction_loader, _ = loader_for(direction_config)
    slim = tuple(int(round(c * 0.95)) for c in T.DEFAULT_CHANNELS)
    arch, freq_keep = DIRECTION_ARCH.get(direction, ("gap", 1))
    direction_model = improve.build_direction_model(slim, arch, freq_keep).to(T.DEVICE)
    direction_model.load_state_dict(
        torch.load(direction_path, map_location=T.DEVICE, weights_only=True))
    direction_class, direction_azimuth = engine.predict(direction_model, direction_loader, False)

    result = {"ids": ids, "up_c": up_class, "up_a": up_azimuth,
              "class_only_partner": class_only,
              "student": student_class, "dir_a": direction_azimuth}
    if direction.startswith("direction_aux"):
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
