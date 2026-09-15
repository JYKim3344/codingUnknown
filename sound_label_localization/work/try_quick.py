# ==============================================================================
#  빠른 선별 실험  —  5겹 없이 한 조각(학습 9,600 / 채점 2,400)으로 후보 4개를 거른다
#  ▶ 버튼을 누르면 된다. 전부 약 20분 (실험 하나에 약 3분)
# ==============================================================================
"""
[파일 역할]
    후보 기법이 점수를 올리는지 **빠르게** 거른다. 5겹 교차검증(약 13분/실험) 대신
    한 조각(fold 0: 학습 9,600 / 채점 2,400)만 쓴다. 유망한 것만 나중에 5겹으로 확인한다.

    후보 (한 번에 하나만 바꾼다)
      control : 대조군. v4를 이 파일의 학습 방식 그대로 다시 학습 (마지막 에폭 가중치)
      v4up    : ① v4 몸통을 B처럼 업그레이드. 스테레오 5채널 입력은 그대로 두고
                  시간 26칸 + 시간 합성곱 3층 + 어텐션 풀링 + 머리 2개(소리 종류, 방향)
                  근거: B 혼자 소리 종류 84.3% vs v4 81.4%. B의 구조가 소리 종류에 더 좋다.
      v4up13  : ① 연산량 맞춤판. 시간은 v4처럼 13칸, 시간 합성곱 폭 64. TTA 포함 64.8 -> B와 합쳐 97.97
      mixup48 : ④ Mixup을 48에폭으로. Mixup은 정답이 섞여 있어 배우기 어렵고, 24에폭 끝에서 loss가
                  바닥(1.91)보다 1.06 위에 멈췄다(대조군은 0.50 위). 덜 배운 것인지 확인한다
      v4up_notta : ① 연산량 맞춤판. v4up(시간 26칸)을 TTA 없이 1회만. 36.9 -> B와 합쳐 70.15
      azslim / azslim48 : v9 후보용 방향 전용 모델. v4 구조를 폭 0.95배로 줄이고(28.79 MMAC),
                  방향만 배우며(소리 종류 손실 0), TTA 없이 1회. 24 / 48에폭.
                  v9 = 종류 (v4 업그레이드 48 + 학생 B 48) / 방향 (이 모델) = 98.94 MMAC
      v4up_notta48 / distill48 : v8 후보(v4up TTA 없음 + 학생 B)의 두 모델을 48에폭으로.
                  에폭은 학습 loss가 아니라 채점 점수로 정한다. 선생 B는 24에폭 그대로(저장본 재사용)
      focal   : ② v4의 소리 종류 손실을 Focal loss(γ=2)로. 쉽게 맞히는 샘플의 비중을 줄이고
                  잘 틀리는 소리(발소리 70%, 경보 75%)에 집중한다
      mixup   : ④ v4에 Mixup. 배치 안에서 두 샘플을 λ:(1−λ)로 섞고 정답(종류·방향)도 같은 비율로 섞는다
                  λ ~ Beta(0.4, 0.4). 배경음 섞기(v7)와 달리 정답도 섞는다
      azonly  : ⑤ 역할 완전 분담. v4를 **방향만** 배우게 한다(소리 종류 손실 0).
                  제출 구성은 "방향 = 방향 전용 v4, 소리 종류 = B만"이 된다.
                  근거: 방향·종류를 한 몸통으로 같이 배우면 서로 힘을 뺏는다(방향 비중을 올리면
                  종류가, 내리면 방향이 떨어졌다). 대신 지금처럼 v4의 종류 의견을 B와 평균하는 이득은 잃는다.
      distill : ③ B 지식 증류. B 3개(시드 17, 1017, 2017)의 평균을 선생으로, 새 B 하나가
                  정답 + 선생의 답을 같이 배운다 (온도 2, 선생 비중 0.5). 학습 데이터로만 한다
                  (test에 선생 답을 다는 것은 규칙 위반이라 하지 않는다)

    공정한 비교
      - 채점은 전부 같은 2,400개. 학습 방식(옵티마이저, 24에폭, 증강, 시드, 마지막 에폭)도 같다.
      - v4 계열(v4up, focal, mixup)은 control과, distill은 기존 B(같은 조각, 같은 방식)와 비교한다.
      - 앙상블 점수: v4 계열은 기존 B와, distill은 기존 v4와 합쳐 v5_nohand 방식(확률 평균)으로 잰다.

    판정 (한 조각이라 흔들림이 크다)
      +0.010 이상 -> 유망 (5겹으로 확인할 후보)
      그 아래     -> 효과 불확실 또는 없음

[주요 함수/로직]
    V4Up          : 업그레이드 v4 (5채널, 시간 26칸, TCN, 어텐션, 머리 2개)
    focal_loss    : 소리 종류용 Focal loss
    train_v4_like : v4 계열 공통 학습 (Mixup 선택)
    run_distill   : 선생 B 2개 추가 학습 -> 학습 데이터에 선생 답 -> 학생 B 학습
    report        : 결과표. out/quick_results.csv 에도 쌓는다

[데이터 소스 / 의존성]
    engine.py(데이터셋·예측·채점·폴드), try_cascade_b.py(B 모델), gunwoo.py
    out/v4_fold0_pred.npz, out/cascadeB_nohand_fold0_pred.npz, out/cascadeB_nohand_fold0_model.pt
    출력: out/quick_{이름}_pred.npz (끝난 실험은 건너뜀), out/quick_train.log, out/quick_results.csv

[알려진 한계]
    - 채점 2,400개라 흔들림이 크다(5겹 12,000개보다). 선별용이다. 최종 판단은 5겹과 리더보드로 한다.
    - v4up의 연산량은 TTA 포함 약 74 MMAC라, 지금 B(33.21)와 합치면 100을 넘는다.
      유망하면 제출용 구성(TTA 빼기, B 줄이기 등)을 따로 맞춰야 한다.
    - Mixup은 5채널 특징(로그멜·ILD·IPD)을 그대로 섞는 근사다.
"""

# =============================================================================
# 여기만 바꾸면 됩니다
# =============================================================================
EXPERIMENTS = ["control", "v4up", "focal", "mixup", "azonly", "distill",
               "v4up13", "v4up_notta", "mixup48",
               "v4up_notta48", "distill48",
               "azslim", "azslim48"]   # 적힌 순서대로. 끝난 것은 저장된 결과를 쓴다
WORKERS = 4
EPOCHS = 24
FOCAL_GAMMA = 2.0
MIXUP_ALPHA = 0.4
DISTILL_T = 2.0            # 온도: 선생 답을 부드럽게 펴는 정도
DISTILL_WEIGHT = 0.5       # 손실에서 선생 답의 비중 (나머지는 원래 정답)
# =============================================================================

import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("NOTEBOOK_NUM_WORKERS", str(WORKERS))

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

PREFIX = ("smoke_" if T.FAST_DEV_RUN else "") + "quick"
LOG_PATH = engine.WORK / f"{PREFIX}_train.log"
FOLD = 0
SEED = engine.SEED + FOLD           # engine의 fold 0과 같은 시드


def log(message=""):
    print(message, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as handle:
        handle.write(message + "\n")


# -----------------------------------------------------------------------------
# 모델: 업그레이드 v4
# -----------------------------------------------------------------------------
class V4Up(nn.Module):
    """v4 입력(5채널) + B의 몸통·시간 모듈·어텐션. 머리 2개. engine.predict(TTA)와 호환."""

    def __init__(self, width=96, dilations=(1, 2, 4), dropout=0.2, time26=True):
        super().__init__()
        channels = T.DEFAULT_CHANNELS
        # time26=True: 마지막 다운샘플을 주파수만 줄여 시간 26칸. False면 v4처럼 13칸(연산량 절약)
        strides = tuple(T.DEFAULT_STRIDES[:6]) + ((2, 1), (1, 1)) if time26             else tuple(T.DEFAULT_STRIDES)
        self.stem = T.ConvNormActivation(5, channels[0], 3, (2, 2))
        self.blocks = nn.Sequential(*[
            T.DepthwiseSeparableBlock(i, o, s)
            for i, o, s in zip(channels[:-1], channels[1:], strides)])
        with torch.no_grad():
            freq_bins = self.blocks(self.stem(torch.zeros(1, 5, 64, 201))).shape[2]
        self.squeeze = nn.Sequential(
            nn.Conv2d(channels[-1], width, (freq_bins, 1), bias=False),
            nn.BatchNorm2d(width), nn.SiLU())
        self.temporal = nn.ModuleList([
            nn.Sequential(nn.Conv2d(width, width, (1, 3), padding=(0, d), dilation=(1, d),
                                    bias=False),
                          nn.BatchNorm2d(width), nn.SiLU())
            for d in dilations])
        self.attention = nn.Conv2d(width, 1, 1)
        self.dropout = nn.Dropout(dropout)
        self.sound_head = nn.Linear(width, len(T.SOUND_CLASSES))
        self.azimuth_head = nn.Linear(width, len(T.AZIMUTHS))

    def forward(self, x):
        h = self.squeeze(self.blocks(self.stem(x)))
        for layer in self.temporal:
            h = h + layer(h)
        pooled = (h * torch.softmax(self.attention(h), dim=-1)).sum(dim=-1).flatten(1)
        pooled = self.dropout(pooled)
        return self.sound_head(pooled), self.azimuth_head(pooled)


def focal_loss(logits, target, gamma=FOCAL_GAMMA):
    log_p = F.log_softmax(logits, dim=-1).gather(1, target[:, None]).squeeze(1)
    return (-(1 - log_p.exp()) ** gamma * log_p).mean()


# -----------------------------------------------------------------------------
# 데이터와 채점
# -----------------------------------------------------------------------------
def split():
    frame = T.train.reset_index(drop=True)
    if T.FAST_DEV_RUN:
        frame = frame.groupby(["sound_class", "azimuth"], sort=True).head(engine.N_SPLITS)
    fold_of = engine.kfold_split(frame, engine.N_SPLITS, engine.SEED)
    return (frame[fold_of != FOLD].reset_index(drop=True),
            frame[fold_of == FOLD].reset_index(drop=True))


def loaders(config, fit_df, val_df):
    generator = torch.Generator()
    fit = DataLoader(engine.make_dataset(fit_df, T.train_audio, True, config, "train"),
                     shuffle=True, generator=generator, **engine.LOADER_OPTS)
    val = DataLoader(engine.make_dataset(val_df, T.train_audio, False, config, "train"),
                     shuffle=False, **engine.LOADER_OPTS)
    return fit, val, generator


def stored(val_df):
    """같은 조각의 기존 예측 (5겹 실험 때 저장한 것). 동작 확인 때는 없다."""
    if T.FAST_DEV_RUN:
        return None
    v4 = np.load(engine.WORK / f"v4_fold{FOLD}_pred.npz")
    b = np.load(engine.WORK / f"cascadeB_nohand_fold{FOLD}_pred.npz")
    return {"v4c": v4["val_class"], "v4a": v4["val_az"], "b": b["s2c"]}


def evaluate(val_df, class_prob, az_prob):
    truth_c = val_df["sound_class"].astype(str).to_numpy()
    truth_a = val_df["azimuth"].astype(int).to_numpy()
    joint = engine.score(truth_c, truth_a, class_prob, az_prob)
    acc = (engine.CLASS_NAMES[class_prob.argmax(1)] == truth_c).mean() * 100
    az5 = (np.abs(engine.AZ[az_prob.argmax(1)] - truth_a) <= 5).mean() * 100
    return joint, acc, az5


# -----------------------------------------------------------------------------
# v4 계열 학습
# -----------------------------------------------------------------------------
def train_v4_like(model, config, fit_df, val_df, class_loss, mixup=False, label="",
                  use_tta=True, epochs=None):
    epochs = epochs or EPOCHS_RUN
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = model.to(T.DEVICE)
    fit_loader, val_loader, generator = loaders(config, fit_df, val_df)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs,
                                                           eta_min=1e-5)
    az_loss = T.SoftAzimuthCELoss(azimuths=T.AZIMUTHS, sigma=1.2)
    beta = torch.distributions.Beta(torch.tensor(MIXUP_ALPHA), torch.tensor(MIXUP_ALPHA))
    for epoch in range(1, epochs + 1):
        generator.manual_seed(SEED * 1000 + epoch)
        model.train()
        total, count = 0.0, 0
        for batch in fit_loader:
            x = batch["features"].to(T.DEVICE, non_blocking=True)
            yc = batch["class_idx"].to(T.DEVICE, non_blocking=True)
            ya = batch["azimuth_idx"].to(T.DEVICE, non_blocking=True)
            if mixup:
                lam = float(beta.sample())
                perm = torch.randperm(len(x), device=x.device)
                c, a = model(lam * x + (1 - lam) * x[perm])
                loss = lam * (class_loss(c, yc) + az_loss(a, ya)) \
                    + (1 - lam) * (class_loss(c, yc[perm]) + az_loss(a, ya[perm]))
            else:
                c, a = model(x)
                loss = class_loss(c, yc) + az_loss(a, ya)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach()) * len(x)
            count += len(x)
        scheduler.step()
        if epoch % 6 == 0 or epoch == epochs:
            log(f"  [{label}] epoch {epoch:02d}/{epochs}  loss={total / count:.4f}")
    return engine.predict(model, val_loader, use_tta)


def run_v4_like(name, fit_df, val_df):
    config, _ = engine.resolve_config("v4")
    ce = nn.CrossEntropyLoss()
    if name == "control":
        model, loss, mix = engine.build_model(config, 5), ce, False
    elif name in ("v4up", "v4up_notta", "v4up_notta48"):
        model, loss, mix = V4Up(), ce, False
    elif name == "v4up13":
        model, loss, mix = V4Up(width=64, time26=False), ce, False
    elif name == "focal":
        model, loss, mix = engine.build_model(config, 5), focal_loss, False
    elif name in ("mixup", "mixup48"):
        model, loss, mix = engine.build_model(config, 5), ce, True
    elif name in ("azslim", "azslim48"):
        slim = tuple(int(round(c * 0.95)) for c in T.DEFAULT_CHANNELS)
        model = engine.SpatialCNN(5, slim, 1, None)
        loss, mix = (lambda c, y: c.sum() * 0.0), False
    elif name == "azonly":
        # 소리 종류 손실을 0으로 둔다. 종류 머리는 학습되지 않고, 몸통은 방향만 배운다.
        model, loss, mix = engine.build_model(config, 5), (lambda c, y: c.sum() * 0.0), False
    else:
        raise ValueError(name)
    no_tta = name in ("v4up_notta", "v4up_notta48", "azslim", "azslim48")
    slim = tuple(int(round(c * 0.95)) for c in T.DEFAULT_CHANNELS)
    probe = {"v4up": V4Up(), "v4up_notta": V4Up(), "v4up_notta48": V4Up(),
             "v4up13": V4Up(width=64, time26=False),
             "azslim": engine.SpatialCNN(5, slim, 1, None),
             "azslim48": engine.SpatialCNN(5, slim, 1, None)}.get(name) \
        or engine.build_model(config, 5)
    mmac = engine.count_mmac(probe, (5, 64, 201)) * (1 if no_tta else 2)
    tta_note = "TTA 없이 1회" if no_tta else "TTA 포함"
    log(f"\n--- {name}: 학습 {len(fit_df)} / 채점 {len(val_df)}, 연산량 {mmac:.2f} MMAC ({tta_note}) ---")
    c, a = train_v4_like(model, config, fit_df, val_df, loss, mix, name,
                         use_tta=not no_tta,
                         epochs=(2 * EPOCHS_RUN if name.endswith("48") else None))
    return {"c": c, "a": a, "mmac": np.array(mmac)}


# -----------------------------------------------------------------------------
# 지식 증류 (B)
# -----------------------------------------------------------------------------
def run_distill(fit_df, val_df, student_epochs=None):
    student_epochs = student_epochs or EPOCHS_RUN
    config, _ = engine.resolve_config("v4")
    B.configure(use_hand=False)
    B.LOG_PATH = LOG_PATH
    frame_ids = list(fit_df["id"].astype(str)) + list(val_df["id"].astype(str))
    row_of = {i: n for n, i in enumerate(frame_ids)}
    hand = torch.zeros(len(frame_ids), 0, device=T.DEVICE)
    fit_plain = DataLoader(engine.make_dataset(fit_df, T.train_audio, False, config, "train"),
                           shuffle=False, **engine.LOADER_OPTS)
    val_plain = DataLoader(engine.make_dataset(val_df, T.train_audio, False, config, "train"),
                           shuffle=False, **engine.LOADER_OPTS)

    log(f"\n--- distill: 선생 B 3개 준비 (시드 17은 저장본, 1017·2017은 새로 학습) ---")
    teachers = []
    first = engine.WORK / f"cascadeB_nohand_fold{FOLD}_model.pt"
    if first.exists() and not T.FAST_DEV_RUN:
        model = B.MonoTCN(0).to(T.DEVICE)
        model.load_state_dict(torch.load(first, map_location=T.DEVICE, weights_only=True))
        teachers.append(model)
    else:
        teachers.append(B.train_fold("선생 17", SEED, config, fit_df, None, hand, row_of,
                                     EPOCHS_RUN)[0])
    for shift in (1000, 2000):
        # 선생은 저장해 두고 다음 실행에서 재사용한다 (학생만 바꿔 다시 잴 때 6분 절약)
        saved = engine.WORK / f"{PREFIX}_teacher_{SEED + shift}.pt"
        if saved.exists():
            model = B.MonoTCN(0).to(T.DEVICE)
            model.load_state_dict(torch.load(saved, map_location=T.DEVICE, weights_only=True))
            log(f"  선생 {SEED + shift}: 저장본 사용")
        else:
            model = B.train_fold(f"선생 {SEED + shift}", SEED + shift, config, fit_df, None,
                                 hand, row_of, EPOCHS_RUN)[0]
            torch.save(model.state_dict(), saved)
        teachers.append(model)
    teacher_fit = np.mean([B.predict(m, fit_plain, hand, row_of) for m in teachers], axis=0)
    teacher_val = np.mean([B.predict(m, val_plain, hand, row_of) for m in teachers], axis=0)
    single_val = B.predict(teachers[0], val_plain, hand, row_of)
    teacher_t = torch.from_numpy(teacher_fit).float().to(T.DEVICE)
    fit_row = {i: n for n, i in enumerate(fit_df["id"].astype(str))}

    log(f"--- distill: 학생 B 학습 (정답 {1 - DISTILL_WEIGHT:.1f} + 선생 {DISTILL_WEIGHT:.1f}, 온도 {DISTILL_T}) ---")
    torch.manual_seed(SEED)
    student = B.MonoTCN(0).to(T.DEVICE)
    fit_loader, _, generator = loaders(config, fit_df, val_df)
    optimizer = torch.optim.AdamW(student.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=student_epochs,
                                                           eta_min=1e-5)
    for epoch in range(1, student_epochs + 1):
        generator.manual_seed(SEED * 1000 + epoch)
        student.train()
        total, count = 0.0, 0
        for batch in fit_loader:
            x = B.to_mono(batch["features"].to(T.DEVICE, non_blocking=True))
            y = batch["class_idx"].to(T.DEVICE, non_blocking=True)
            rows = torch.as_tensor([fit_row[str(i)] for i in batch["id"]], device=T.DEVICE)
            logits = student(x)
            soft_teacher = F.softmax(torch.log(teacher_t[rows] + 1e-8) / DISTILL_T, dim=-1)
            kd = F.kl_div(F.log_softmax(logits / DISTILL_T, dim=-1), soft_teacher,
                          reduction="batchmean") * DISTILL_T ** 2
            loss = (1 - DISTILL_WEIGHT) * F.cross_entropy(logits, y) + DISTILL_WEIGHT * kd
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach()) * len(x)
            count += len(x)
        scheduler.step()
        if epoch % 6 == 0 or epoch == student_epochs:
            log(f"  [학생] epoch {epoch:02d}/{student_epochs}  loss={total / count:.4f}")
    student_val = B.predict(student, val_plain, hand, row_of)
    return {"student": student_val, "teacher": teacher_val, "single": single_val}


# -----------------------------------------------------------------------------
def report(val_df, results):
    base = stored(val_df)
    rows = []
    log("")
    log("=" * 90)
    log(f"  빠른 선별 결과 — 한 조각 (학습 {9600 if not T.FAST_DEV_RUN else '-'} / 채점 {len(val_df)})")
    log("=" * 90)
    log(f"  {'실험':<28}{'joint':>8}{'클래스':>9}{'방향±5°':>9}{'+B 앙상블':>11}{'대조 대비':>10}  판정")

    def line(label, joint, acc, az5, ens, delta):
        verdict = "" if delta is None else ("유망" if delta >= 0.010 else "불확실/없음")
        ens_s = f"{ens:>11.4f}" if ens is not None else f"{'-':>11}"
        delta_s = f"{delta:>+10.4f}" if delta is not None else f"{'-':>10}"
        log(f"  {label:<28}{joint:>8.4f}{acc:>8.2f}%{az5:>8.1f}%{ens_s}{delta_s}  {verdict}")
        rows.append({"실험": label, "joint": round(joint, 4), "클래스": round(acc, 2),
                     "방향5": round(az5, 1), "앙상블": None if ens is None else round(ens, 4),
                     "대조대비": None if delta is None else round(delta, 4), "판정": verdict,
                     "시각": time.strftime("%Y-%m-%d %H:%M")})

    control = results.get("control")
    if base is not None:
        j, acc, az5 = evaluate(val_df, base["v4c"], base["v4a"])
        ens = evaluate(val_df, (base["v4c"] + base["b"]) / 2, base["v4a"])[0]
        line("(참고) 저장된 v4 (최고 에폭)", j, acc, az5, ens, None)
    ref = None
    for name in ("control", "v4up", "v4up13", "v4up_notta", "v4up_notta48", "focal", "mixup",
                 "mixup48"):
        if name not in results:
            continue
        r = results[name]
        j, acc, az5 = evaluate(val_df, r["c"], r["a"])
        ens = evaluate(val_df, (r["c"] + base["b"]) / 2, r["a"])[0] if base else None
        if name == "control":
            ref = j
        line({"control": "대조군 v4 (같은 방식)", "v4up": "① v4 업그레이드",
              "v4up13": "① 업그레이드 13칸·폭64", "v4up_notta": "① 업그레이드 TTA없음",
              "v4up_notta48": "① 업그레이드 TTA없음 48에폭",
              "focal": "② Focal loss", "mixup": "④ Mixup",
              "mixup48": "④ Mixup 48에폭"}[name] + f" [{float(r['mmac']):.0f}]",
             j, acc, az5, ens, None if name == "control" or ref is None else j - ref)
    if "azonly" in results and "control" in results and base is not None:
        z, c = results["azonly"], results["control"]
        now = evaluate(val_df, (c["c"] + base["b"]) / 2, c["a"])
        b_only_ctrl = evaluate(val_df, base["b"], c["a"])
        b_only_az = evaluate(val_df, base["b"], z["a"])
        log("")
        log("  ⑤ 역할 분담 (소리 종류 모델 / 방향 모델)")
        line("  지금 방식: (v4+B 평균) / v4", *now, None, None)
        line("  종류 B만 / 대조군 v4", *b_only_ctrl, None, None)
        line("  종류 B만 / 방향 전용 v4", *b_only_az, None, b_only_az[0] - now[0])
        log(f"    방향 전용이 방향을 더 잘 맞히나: ±5° {b_only_ctrl[2]:.1f}% -> {b_only_az[2]:.1f}%")
        log("    '대조 대비'는 지금 방식(v4+B 평균) 대비. 종류를 B 혼자 맡으면 v4와 평균하던 이득을 잃는다.")
    if "distill" in results and base is not None:
        student, single = results["distill"]["student"], results["distill"]["single"]
        log("")
        log("  ◎ 합친 구성: v4 계열 + B (소리 종류 평균, 방향은 v4 계열). [ ]는 총 연산량, 100 미만만 제출 가능")
        combos = [("control", "대조 v4", single, "기존 B", 95.95), ("control", "대조 v4", student, "학생 B", 95.95),
                  ("v4up", "v4up(26칸,TTA)", student, "학생 B", 107.08),
                  ("v4up13", "v4up13(13칸,폭64,TTA)", student, "학생 B", 97.97),
                  ("v4up_notta", "v4up(26칸,TTA없음)", student, "학생 B", 70.15)]
        if "distill48" in results:
            student48 = results["distill48"]["student"]
            combos += [("control", "대조 v4", student48, "학생 B 48에폭", 95.95),
                       ("v4up_notta", "v4up(TTA없음)", student48, "학생 B 48에폭", 70.15)]
        if "v4up_notta48" in results:
            combos += [("v4up_notta48", "v4up(TTA없음) 48에폭", student, "학생 B", 70.15)]
            if "distill48" in results:
                combos += [("v4up_notta48", "v4up(TTA없음) 48에폭",
                            results["distill48"]["student"], "학생 B 48에폭", 70.15)]
        ref_combo = None
        for key, v_label, b_prob, b_label, mm in combos:
            if key not in results:
                continue
            r = results[key]
            j, acc, az5 = evaluate(val_df, (r["c"] + b_prob) / 2, r["a"])
            if ref_combo is None:
                ref_combo = j
            flag = "" if mm < 100 else " 초과"
            line(f"  {v_label} + {b_label} [{mm:.0f}{flag}]", j, acc, az5, None,
                 None if j == ref_combo else j - ref_combo)
        log("    '대조 대비'는 지금 방식(대조 v4 + 기존 B) 대비.")
        if "distill48" in results and "v4up_notta48" in results:
            up48, st48 = results["v4up_notta48"], results["distill48"]["student"]
            log("")
            log("  ◎ v9 후보: 종류 (v4 업그레이드 48 + 학생 B 48) / 방향 = 방향 전용 모델 (전부 TTA 없음)")
            v8_like = evaluate(val_df, (base["v4c"] + st48) / 2, base["v4a"])
            line("  v8 방식 (v4 TTA + 학생 B 48) [96]", *v8_like, None, None)
            for key, label in (("azslim", "방향 전용 24에폭"), ("azslim48", "방향 전용 48에폭")):
                if key not in results:
                    continue
                z = results[key]["a"]
                r1 = evaluate(val_df, (up48["c"] + st48) / 2, z)
                line(f"  종류 v4up48+학생 / 방향 {label} [99]", *r1, None, r1[0] - v8_like[0])
                r2 = evaluate(val_df, (up48["c"] + st48) / 2, (up48["a"] + z) / 2)
                line(f"  종류 v4up48+학생 / 방향 v4up48+{label} 평균 [99]", *r2, None,
                     r2[0] - v8_like[0])
            log("    '대조 대비'는 v8 방식 대비. v8은 리더보드 0.73651.")
        d = results["distill"]
        for label, prob in (("기존 B 1개 (시드 17)", d["single"]),
                            ("(천장) 선생 B 3개 평균", d["teacher"]),
                            ("③ 학생 B (지식 증류)", d["student"])):
            j, acc, az5 = evaluate(val_df, prob, base["v4a"])
            ens = evaluate(val_df, (base["v4c"] + prob) / 2, base["v4a"])[0]
            single_ens = evaluate(val_df, (base["v4c"] + d["single"]) / 2, base["v4a"])[0]
            line(label, j, acc, az5, ens,
                 None if label.startswith(("기존", "(천장)")) else ens - single_ens)
        log("  (B 계열의 '대조 대비'는 v4와 합친 앙상블 점수 기준, 방향은 v4 답)")
    log("")
    log("  판정: 한 조각이라 흔들림이 크다. +0.010 이상만 '유망' -> 5겹으로 확인한다.")
    log("  [숫자]는 TTA 포함 연산량(MMAC). 제출 구성은 B(33.21)와 합쳐 100 미만이어야 한다.")
    if not T.FAST_DEV_RUN:
        path = engine.WORK / "quick_results.csv"
        table = pd.DataFrame(rows)
        if path.exists():
            table = pd.concat([pd.read_csv(path), table], ignore_index=True)
        table.to_csv(path, index=False)
        log(f"  기록: {path}")


def main():
    global EPOCHS_RUN
    EPOCHS_RUN = 1 if T.FAST_DEV_RUN else EPOCHS
    started = time.time()
    fit_df, val_df = split()
    log("")
    log("=" * 90)
    log(f"빠른 선별 실험   {time.strftime('%Y-%m-%d %H:%M:%S')}   후보 {EXPERIMENTS}")
    log(f"  한 조각: 학습 {len(fit_df)} / 채점 {len(val_df)}, {EPOCHS_RUN}에폭, 장치 {T.DEVICE}")
    log("=" * 90)
    results = {}
    for name in EXPERIMENTS:
        path = engine.WORK / f"{PREFIX}_{name}_pred.npz"
        if path.exists():
            results[name] = dict(np.load(path, allow_pickle=False))
            log(f"\n--- {name}: 이미 끝남, 저장된 결과 사용 ---")
            continue
        results[name] = run_distill(fit_df, val_df) if name == "distill" \
            else run_distill(fit_df, val_df, 2 * EPOCHS_RUN) if name == "distill48" \
            else run_v4_like(name, fit_df, val_df)
        np.savez(path, **results[name])
    report(val_df, results)
    log(f"\n완료. 총 소요 {engine.format_seconds(time.time() - started)}")


EPOCHS_RUN = EPOCHS

if __name__ == "__main__":
    main()
