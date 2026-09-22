# ==============================================================================
#  c8 재현 — 팀 최고 구성(Public 0.76446)을 우리 파이프라인에서 다시 만든다
#  ▶ 버튼을 누르면 된다. MODE로 단계를 나눠 돌린다 (전체 약 2시간)
# ==============================================================================
"""
[파일 역할]
    팀원 계열의 c8을 우리 코드로 재현한다. 가중치는 GitHub에 없으므로 직접 학습한다.
    재현 자체가 목적이 아니라, 이 위에 우리 실험(방향 Mirror TTA, 방향 눈 2개)을 얹기 위한 기준선이다.

    c8 구성 (세 모델, 각 1회 순전파, 총 98.56 MMAC)
      종류 = [StereoTCN mel64]  +  [학생 B mel128]     확률을 **기하 평균**으로 합침 (가중치는 교차적합)
      방향 = [방향 전용 mel128]                        확률에서 **기대 적중**이 가장 큰 각도를 고름

    각 모델의 학습 (팀원 improve_experiments.py의 설정 그대로)
      StereoTCN mel64  : 학생 B와 같은 구조에 입력만 5채널. 선생 B 3개 증류. 파형 색 잡음 50% SNR 10~30dB. 48에폭
      학생 B mel128    : 모노 입력, 128멜 × 101칸. 같은 선생·증류. 같은 잡음 증강. 48에폭
      방향 전용 mel128 : 5채널 128멜, 폭 0.95배. 시간 밀기 + 같은 잡음 증강. 방향 Soft CE만. 96에폭
      선생 3개는 우리 v8 선생(mel64 MonoTCN)을 그대로 쓰고, 선생 답은 항상 mel64 깨끗한 입력에서 뽑는다.

    결합 규칙 (팀원 c1에서 도입, 로컬 +0.0127)
      기대 적중 디코딩 : 각도 a의 점수 = Σ(δ=5,10,20) P(|a − 정답| ≤ δ). 채점식에서 그대로 유도한 규칙이다
      기하 평균        : 두 종류 확률을 곱해서 섞는다. 한쪽이라도 아니라고 하면 확 낮아진다
      교차적합 가중치  : fold k의 가중치는 나머지 4개 fold에서만 고른다. 채점 데이터를 보고 고르지 않는다

[주요 함수/로직]
    train_part   : 세 모델 중 하나를 학습 (fold 지정 또는 전량)
    predict_part : 학습된 모델로 예측 (깨끗한 입력, 증강 없음)
    fuse         : 기하 평균 + 기대 적중 디코딩
    crossfit     : fold마다 나머지 4개로 가중치를 골라 OOF 점수를 낸다
    main         : MODE에 따라 oof / full / submit 단계를 수행

[데이터 소스 / 의존성]
    wavefast.py(파형 미리읽기·GPU 특징 추출·잡음), engine.py, gunwoo.py, try_cascade_b.py, v8_distill.py(제출 검사)
    선생: out/cascadeB_nohand_fold{k}_model.pt, out/quick_teacher_{1017,2017}.pt(fold 0),
          out/oof_fold{k}_teacher_{1000+17+k,2000+17+k}.pt(fold 1~4), 전량은 v8 선생 3개
    출력: out/c8/{이름}_fold{k}_pred.npz, out/c8/{이름}_fold{k}_model.pt, out/c8/{이름}_full_model.pt,
          out/c8/oof_report.csv, out/c8r_submission.csv, 로그 out/c8_train.log

[알려진 한계]
    - 팀원 c8과 같은 설정이지만 학습 난수가 달라 점수가 조금 다를 수 있다(팀원이 우리 v9를 재현했을 때 OOF +0.005였다).
      우리 실험 비교는 이 재현본끼리 하므로 문제되지 않는다.
    - 방향 모델은 96에폭이라 5-fold 학습이 가장 오래 걸린다(약 50분).
"""

# =============================================================================
# 여기만 바꾸면 됩니다
# =============================================================================
MODE = "submit"          # "oof" 5조각 학습·채점 → "full" 전량 학습 → "submit" 제출본
PARTS = ["stereo", "student", "direction", "direction_early"]
FOLDS = [0, 1, 2, 3, 4]
WORKERS = 4
# =============================================================================

import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ["NOTEBOOK_NUM_WORKERS"] = str(WORKERS)

import contextlib  # noqa: E402
import itertools  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

import engine  # noqa: E402
import gunwoo as T  # noqa: E402
import try_cascade_b as B  # noqa: E402
import v8_distill as V8  # noqa: E402
import wavefast as W  # noqa: E402

PREFIX = "smoke_" if T.FAST_DEV_RUN else ""
OUT = engine.WORK / f"{PREFIX}c8"
LOG_PATH = engine.WORK / f"{PREFIX}c8_train.log"
SEED = engine.SEED
SLIM95 = tuple(int(round(c * 0.95)) for c in T.DEFAULT_CHANNELS)
NOISE = dict(prob=0.5, snr_range=(10.0, 30.0))
SPEC = {
    "stereo": dict(kind="stereo", config="v4", epochs=48, distill=True, roll=False),
    "student": dict(kind="student", config="v4+mel128", epochs=48, distill=True, roll=False),
    # c8 그대로 (폭 0.95, 29.22 MMAC)
    "direction": dict(kind="direction", config="v4+mel128", epochs=96, distill=False, roll=True),
    # 우리 후보: 다운샘플 앞당김 몸통 + Mirror TTA. 13.09 x 2 = 26.18로 c8 방향(29.22)보다 싸다
    "direction_early": dict(kind="direction", config="v4+mel128", epochs=96, distill=False,
                            roll=True, early=True),
}
CORE = ("stereo", "student", "direction")   # c8 재현에 쓰는 세 모델
DISTILL_T, DISTILL_WEIGHT = 2.0, 0.5
AZ = np.asarray(T.AZIMUTHS, dtype=float)
TOLERANCE = sum((np.abs(AZ[:, None] - AZ[None, :]) <= d).astype(float) for d in (5, 10, 20))


def log(message=""):
    print(message, flush=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as handle:
        handle.write(message + "\n")


# -----------------------------------------------------------------------------
# 모델
# -----------------------------------------------------------------------------
@contextlib.contextmanager
def mono_shape(shape):
    """MonoTCN은 모듈 전역 INPUT_SHAPE로 주파수 칸수를 계산한다. 만드는 동안만 바꿔 끼운다."""
    original = B.INPUT_SHAPE
    B.INPUT_SHAPE = shape
    try:
        yield
    finally:
        B.INPUT_SHAPE = original


class StereoTCN(B.MonoTCN):
    """학생 B와 같은 구조, 입력만 5채널. 소리 종류 전용 (팀원 c7에서 V4Up을 대체한 모델)."""

    def __init__(self, shape):
        with mono_shape(shape):
            super().__init__(0)
        self.stem = T.ConvNormActivation(shape[0], T.DEFAULT_CHANNELS[0], 3, (2, 2))


def shape_of(config_name, channels=1):
    _, mels, frames = engine.input_shape_of(engine.resolve_config(config_name)[0])
    return (channels, mels, frames)


def build(part):
    spec = SPEC[part]
    if spec["kind"] == "stereo":
        return StereoTCN(shape_of(spec["config"], 5))
    if spec["kind"] == "student":
        with mono_shape(shape_of(spec["config"], 1)):
            return B.MonoTCN(0)
    if spec.get("early"):
        import try_backbone as BB
        return BB.build("early", "dir")      # 다운샘플을 한 단계 앞당긴 몸통 (폭 1.0)
    return engine.SpatialCNN(5, SLIM95, 1, None)


def mmac_of(part):
    spec = SPEC[part]
    channels = 1 if spec["kind"] == "student" else 5
    return engine.count_mmac(build(part), shape_of(spec["config"], channels))


# -----------------------------------------------------------------------------
# 선생 답 (우리 v8 선생 3개, 항상 mel64 깨끗한 입력)
# -----------------------------------------------------------------------------
def teacher_paths(fold):
    if fold is None:
        return ["v5_nohand_B_full_model.pt", "v5_nohand_s2_B_full_model.pt",
                "v8_teacher_2017_full_model.pt"]
    if fold == 0:
        return ["cascadeB_nohand_fold0_model.pt", "quick_teacher_1017.pt", "quick_teacher_2017.pt"]
    return [f"cascadeB_nohand_fold{fold}_model.pt",
            f"oof_fold{fold}_teacher_{SEED + fold + 1000}.pt",
            f"oof_fold{fold}_teacher_{SEED + fold + 2000}.pt"]


def teacher_answers(frame, fold, store):
    """선생 B 3개가 mel64 깨끗한 입력에 낸 확률의 평균."""
    config, _ = engine.resolve_config("v4")
    loader = DataLoader(W.WaveDataset(frame, store), shuffle=False, **engine.LOADER_OPTS)
    probs = []
    for name in teacher_paths(fold):
        path = engine.WORK / name
        if not path.exists():
            raise SystemExit(f"선생 가중치가 없다: {name}")
        model = B.MonoTCN(0).to(T.DEVICE)
        model.load_state_dict(torch.load(path, map_location=T.DEVICE, weights_only=True))
        model.eval()
        out = []
        with torch.inference_mode():
            for batch in loader:
                waves = batch["wave"].to(T.DEVICE).float() / 32768.0
                features = W.batch_features(waves, config)
                out.append(torch.softmax(model(B.to_mono(features)), -1).cpu().numpy())
        probs.append(np.concatenate(out))
        log(f"    선생 {name}: 답 달기 완료")
    return np.mean(probs, axis=0)


# -----------------------------------------------------------------------------
# 학습과 예측
# -----------------------------------------------------------------------------
def train_part(part, frame, fold, store, epochs=None):
    spec = SPEC[part]
    epochs = epochs or (1 if T.FAST_DEV_RUN else spec["epochs"])
    config, _ = engine.resolve_config(spec["config"])
    teacher = None
    if spec["distill"]:
        log(f"  선생 답 준비 ({len(frame):,}개)")
        teacher = torch.from_numpy(teacher_answers(frame, fold, store)).float().to(T.DEVICE)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    model = build(part).to(T.DEVICE)
    generator = torch.Generator()
    loader = DataLoader(W.WaveDataset(frame, store), shuffle=True, generator=generator,
                        **engine.LOADER_OPTS)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    ce = nn.CrossEntropyLoss()
    az_loss = T.SoftAzimuthCELoss(azimuths=T.AZIMUTHS, sigma=1.2)
    mirror = torch.as_tensor(T.MIRROR_IDX, device=T.DEVICE)
    for epoch in range(1, epochs + 1):
        generator.manual_seed(SEED * 1000 + epoch)
        model.train()
        total, count = 0.0, 0
        for batch in loader:
            waves = batch["wave"].to(T.DEVICE, non_blocking=True).float() / 32768.0
            az = batch["azimuth_idx"].to(T.DEVICE)
            swap = torch.rand(len(waves), device=T.DEVICE) < 0.5
            waves = W.mirror_waveform(waves, swap)
            az = torch.where(swap, mirror[az], az)
            waves = W.colored_noise(waves, NOISE["snr_range"], NOISE["prob"])
            features = W.batch_features(waves, config)
            if spec["roll"]:
                features = W.roll_time(features)
            features = W.time_mask_and_freq_mask(features)
            if spec["kind"] == "direction":
                loss = az_loss(model(features)[1], az)
            else:
                x = B.to_mono(features) if spec["kind"] == "student" else features
                logits = model(x)
                y = batch["class_idx"].to(T.DEVICE)
                soft = F.softmax(torch.log(teacher[batch["row"].to(T.DEVICE)] + 1e-8) / DISTILL_T, -1)
                kd = F.kl_div(F.log_softmax(logits / DISTILL_T, -1), soft,
                              reduction="batchmean") * DISTILL_T ** 2
                loss = (1 - DISTILL_WEIGHT) * ce(logits, y) + DISTILL_WEIGHT * kd
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach()) * len(waves)
            count += len(waves)
        scheduler.step()
        if epoch % 12 == 0 or epoch == epochs:
            log(f"  [{part}] epoch {epoch:03d}/{epochs}  loss={total / count:.4f}")
    return model


def predict_part(part, model, frame, store, tta=False):
    """증강 없는 깨끗한 입력으로 예측한다. tta면 좌우 뒤집은 입력도 보고 평균한다."""
    spec = SPEC[part]
    mirror = torch.as_tensor(T.MIRROR_IDX, device=T.DEVICE)
    config, _ = engine.resolve_config(spec["config"])
    loader = DataLoader(W.WaveDataset(frame, store, has_targets=False), shuffle=False,
                        **engine.LOADER_OPTS)
    model.eval()
    out = []
    with torch.inference_mode():
        for batch in loader:
            waves = batch["wave"].to(T.DEVICE).float() / 32768.0
            features = W.batch_features(waves, config)
            if spec["kind"] == "direction":
                prob = torch.softmax(model(features)[1], -1)
                if tta:
                    flipped = torch.softmax(model(T.mirror_features(features))[1], -1)
                    prob = (prob + flipped[:, mirror]) / 2
                out.append(prob.cpu().numpy())
            else:
                x = B.to_mono(features) if spec["kind"] == "student" else features
                out.append(torch.softmax(model(x), -1).cpu().numpy())
    return np.concatenate(out)


# -----------------------------------------------------------------------------
# 결합 규칙 (팀원 c1)
# -----------------------------------------------------------------------------
def decode(azimuth_prob):
    """기대 적중이 가장 큰 각도. 채점식에서 그대로 유도한 규칙이라 고를 값이 없다."""
    return AZ[(azimuth_prob @ TOLERANCE.T).argmax(1)]


def fuse(stereo_c, student_c, weight):
    """종류는 기하 평균. weight는 StereoTCN 쪽 비중."""
    return np.exp(weight * np.log(stereo_c + 1e-9) + (1.0 - weight) * np.log(student_c + 1e-9))


def score_part(part, weight):
    names = engine.CLASS_NAMES[fuse(part["stereo"], part["student"], weight).argmax(1)]
    return T.joint_macro_f1(part["true_class"], part["true_az"], names, decode(part["direction"]))


def crossfit(parts, grid=(0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55)):
    """fold k의 가중치는 나머지 4개 fold에서만 고른다."""
    picks, scores = [], []
    for k, part in enumerate(parts):
        others = [p for j, p in enumerate(parts) if j != k]
        best = max(grid, key=lambda w: float(np.mean([score_part(p, w) for p in others])))
        picks.append(best)
        scores.append(score_part(part, best))
    return picks, float(np.mean(scores))


# -----------------------------------------------------------------------------
def fold_frames():
    frame = T.train.reset_index(drop=True)
    if T.FAST_DEV_RUN:
        frame = frame.groupby(["sound_class", "azimuth"], sort=True).head(engine.N_SPLITS)
    return frame, engine.kfold_split(frame, engine.N_SPLITS, engine.SEED)


def main():
    started = time.time()
    B.configure(use_hand=False)
    OUT.mkdir(parents=True, exist_ok=True)
    frame, fold_of = fold_frames()
    store = W.preload_waveforms(frame, T.train_audio, "train", log)
    mmac = {p: mmac_of(p) for p in SPEC}
    core = sum(mmac[p] for p in CORE)
    swap = core - mmac["direction"] + 2 * mmac["direction_early"]
    log("")
    log("=" * 92)
    log(f"c8 재현 [{MODE}]   {time.strftime('%Y-%m-%d %H:%M:%S')}   장치 {T.DEVICE}")
    log("  c8 그대로: " + " + ".join(f"{k} {mmac[k]:.2f}" for k in CORE) + f" = {core:.2f} MMAC")
    log(f"  우리 후보(방향을 early + TTA로): {mmac['stereo']:.2f} + {mmac['student']:.2f} + "
        f"{mmac['direction_early']:.2f}x2 = {swap:.2f} MMAC")
    log("=" * 92)
    if core >= engine.MMAC_LIMIT or swap >= engine.MMAC_LIMIT:
        raise SystemExit(f"규정 위반: c8 {core:.2f} / 후보 {swap:.2f}")

    if MODE == "oof":
        for part in PARTS:
            for fold in FOLDS:
                path = OUT / f"{part}_fold{fold}_pred.npz"
                if path.exists():
                    log(f"\n--- {part} fold {fold}: 이미 끝남 ---")
                    continue
                fit = frame[fold_of != fold].reset_index(drop=True)
                val = frame[fold_of == fold].reset_index(drop=True)
                log(f"\n--- {part} fold {fold}: 학습 {len(fit):,} / 채점 {len(val):,} "
                    f"({SPEC[part]['config']}, {SPEC[part]['epochs']}에폭) ---")
                t0 = time.time()
                model = train_part(part, fit, fold, store)
                saved = {"prob": predict_part(part, model, val, store)}
                if SPEC[part]["kind"] == "direction":
                    saved["prob_tta"] = predict_part(part, model, val, store, tta=True)
                np.savez(path, **saved)
                torch.save(model.state_dict(), OUT / f"{part}_fold{fold}_model.pt")
                log(f"  소요 {engine.format_seconds(time.time() - t0)}")
        report(frame, fold_of, store)
    elif MODE == "full":
        for part in PARTS:
            path = OUT / f"{part}_full_model.pt"
            if path.exists():
                log(f"\n--- {part} 전량: 이미 끝남 ---")
                continue
            log(f"\n--- {part} 전량 학습 ({len(frame):,}개) ---")
            t0 = time.time()
            model = train_part(part, frame, None, store)
            torch.save(model.state_dict(), path)
            log(f"  소요 {engine.format_seconds(time.time() - t0)}")
    elif MODE == "submit":
        submit(frame, fold_of)
    log(f"\n완료. 총 소요 {engine.format_seconds(time.time() - started)}")


def direction_options(parts):
    """(이름, 예측 키, TTA 여부, 전체 MMAC) 목록. 종류 두 모델 값은 고정이다."""
    base = mmac_of("stereo") + mmac_of("student")
    full, early = mmac_of("direction"), mmac_of("direction_early")
    options = [("c8 그대로 (방향 1회)", "direction", False, base + full),
               ("c8 방향 + Mirror TTA", "direction", True, base + 2 * full)]
    if "direction_early" in parts[0]:
        options += [("early 방향 1회", "direction_early", False, base + early),
                    ("**early 방향 + Mirror TTA**", "direction_early", True, base + 2 * early)]
    return [o for o in options if o[3] < engine.MMAC_LIMIT or o[1] == "direction"]


def ensure_tta(frame, fold_of, store):
    """예전 실행에서 저장하지 못한 방향 TTA 예측을 저장된 fold 모델로 채운다."""
    for part in SPEC:
        if SPEC[part]["kind"] != "direction":
            continue
        for fold in FOLDS:
            path = OUT / f"{part}_fold{fold}_pred.npz"
            weights = OUT / f"{part}_fold{fold}_model.pt"
            if not path.exists() or not weights.exists():
                continue
            data = dict(np.load(path))
            if "prob_tta" in data:
                continue
            val = frame[fold_of == fold].reset_index(drop=True)
            model = build(part).to(T.DEVICE)
            model.load_state_dict(torch.load(weights, map_location=T.DEVICE, weights_only=True))
            data["prob_tta"] = predict_part(part, model, val, store, tta=True)
            np.savez(path, **data)
            log(f"  {part} fold {fold}: TTA 예측 채움")


def report(frame, fold_of, store=None):
    if store is not None:
        ensure_tta(frame, fold_of, store)
    parts = []
    for fold in FOLDS:
        val = frame[fold_of == fold].reset_index(drop=True)
        stored = {}
        for part in SPEC:
            path = OUT / f"{part}_fold{fold}_pred.npz"
            if not path.exists():
                continue
            data = np.load(path)
            stored[part] = data["prob"]
            if "prob_tta" in data.files:
                stored[part + "_tta"] = data["prob_tta"]
        parts.append({**stored, "true_class": val["sound_class"].astype(str).to_numpy(),
                      "true_az": val["azimuth"].astype(int).to_numpy()})
    picks, oof = crossfit(parts)
    options = direction_options(parts)
    log("")
    log("=" * 92)
    log(f"  c8 재현 로컬 점수 (5-fold, {sum(len(p['true_class']) for p in parts):,}개)")
    log("=" * 92)
    log(f"  교차적합 OOF joint {oof:.6f}   fold별 가중치(StereoTCN 비중) {picks}")
    log(f"  팀원 c8: 교차적합 OOF 0.8726 부근, Public 0.76446 / 우리 v9: OOF 0.8347, Public 0.74748")
    rows = []
    for name, get in (("StereoTCN 단독 종류", lambda p: (engine.CLASS_NAMES[p["stereo"].argmax(1)] == p["true_class"]).mean() * 100),
                      ("학생 B 단독 종류", lambda p: (engine.CLASS_NAMES[p["student"].argmax(1)] == p["true_class"]).mean() * 100),
                      ("방향 ±5°", lambda p: (np.abs(decode(p["direction"]) - p["true_az"]) <= 5).mean() * 100)):
        values = [get(p) for p in parts]
        log(f"  {name:<20} {np.mean(values):6.2f}%   fold별 " + " ".join(f"{v:.1f}" for v in values))
        rows.append({"항목": name, "평균": round(float(np.mean(values)), 3)})
    weight = float(np.median(picks))
    joint = float(np.mean([score_part(p, weight) for p in parts]))
    log(f"  고정 가중치 {weight:.2f}로 계산한 OOF {joint:.6f} (제출에는 이 값을 쓴다)")
    log("")
    log("  방향 선택지 비교 (종류는 그대로, 방향만 바꿔 끼움)")
    log(f"    {'방향 구성':<34}{'joint':>9}{'±5°':>8}{'±10°':>8}{'MMAC 합계':>11}")
    for label, key, use_tta, cost in options:
        column = key + ("_tta" if use_tta else "")
        if column not in parts[0]:
            log(f"    {label:<34} (예측 없음 — 건너뜀)")
            continue
        values, az5, az10 = [], [], []
        for part in parts:
            prob = part[column]
            names = engine.CLASS_NAMES[fuse(part["stereo"], part["student"], weight).argmax(1)]
            pred = decode(prob)
            values.append(T.joint_macro_f1(part["true_class"], part["true_az"], names, pred))
            error = np.abs(pred - part["true_az"])
            az5.append((error <= 5).mean() * 100)
            az10.append((error <= 10).mean() * 100)
        log(f"    {label:<34}{np.mean(values):>9.4f}{np.mean(az5):>7.1f}%{np.mean(az10):>7.1f}%{cost:>11.2f}")
        rows.append({"항목": label, "평균": round(float(np.mean(values)), 6)})
    log("    판정: 로컬 OOF가 c8 기준보다 +0.006 이상이거나, 방향 ±5°가 확실히 오르면 제출 후보다.")
    rows.append({"항목": "교차적합 OOF", "평균": round(oof, 6)})
    rows.append({"항목": "고정 가중치 OOF", "평균": round(joint, 6)})
    rows.append({"항목": "가중치", "평균": weight})
    pd.DataFrame(rows).to_csv(OUT / "oof_report.csv", index=False)


def submit(frame, fold_of):
    report_path = OUT / "oof_report.csv"
    weight = 0.35
    if report_path.exists():
        table = pd.read_csv(report_path)
        weight = float(table.loc[table["항목"] == "가중치", "평균"].iloc[0])
    log(f"\n--- 제출본 만들기 (종류 가중치 {weight:.2f}) ---")
    test = T.test_run.reset_index(drop=True)
    store = W.preload_waveforms(test, T.test_audio, "test", log)
    probs = {}
    for part in SPEC:
        path = OUT / f"{part}_full_model.pt"
        if not path.exists():
            raise SystemExit(f"{path.name}이 없다. MODE='full'을 먼저 돌려라.")
        model = build(part).to(T.DEVICE)
        model.load_state_dict(torch.load(path, map_location=T.DEVICE, weights_only=True))
        probs[part] = predict_part(part, model, test, store)
        if SPEC[part]["kind"] == "direction":
            probs[part + "_tta"] = predict_part(part, model, test, store, tta=True)
        log(f"  {part}: 예측 완료")

    class_prob = fuse(probs["stereo"], probs["student"], weight)
    names = engine.CLASS_NAMES[class_prob.argmax(1)]
    base = mmac_of("stereo") + mmac_of("student")
    plans = [("c8r", "direction", base + mmac_of("direction"), "c8 그대로 (방향 1회)")]
    if "direction_early_tta" in probs:
        plans.append(("c9", "direction_early_tta", base + 2 * mmac_of("direction_early"),
                      "우리 후보 (early 방향 + Mirror TTA)"))
    made = {}
    for tag, key, cost, label in plans:
        if cost >= engine.MMAC_LIMIT:
            log(f"  {tag}: {cost:.2f} MMAC — 한도 초과라 만들지 않는다")
            continue
        submission = pd.DataFrame({"id": test["id"].astype(str).tolist(),
                                   "sound_class": names,
                                   "azimuth": decode(probs[key]).astype(int)})
        out = engine.WORK / f"{PREFIX}{tag}_submission.csv"
        submission.to_csv(out, index=False)
        made[tag] = submission
        log(f"  {out.name}: {label}, {cost:.2f} MMAC, {len(submission)}행")
    if "c8r" in made and "c9" in made:
        log(f"  둘 사이 방향 일치 {(made['c8r']['azimuth'] == made['c9']['azimuth']).mean() * 100:.1f}%")
    teammate = engine.WORK / "submission_c8.csv"
    if teammate.exists() and "c8r" in made:
        other = pd.read_csv(teammate)
        log(f"  팀원 c8과 비교: 종류 일치 {(other['sound_class'] == made['c8r']['sound_class']).mean() * 100:.1f}%, "
            f"방향 일치 {(other['azimuth'] == made['c8r']['azimuth']).mean() * 100:.1f}%")


if __name__ == "__main__":
    main()
