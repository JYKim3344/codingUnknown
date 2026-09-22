# ==============================================================================
#  4라운드 확인 — ① 학생 B에 다운샘플 앞당김 적용  ② early 방향 모델 시드 흔들림 확인
#  ▶ 버튼을 누르면 된다. 약 25분 (fold 0 한 조각: 학습 9,600 / 채점 2,400)
# ==============================================================================
"""
[파일 역할]
    4라운드(try_backbone.py)에서 "다운샘플을 한 단계 앞당기면 연산량 ~60%↓, 정확도는 거의 그대로(같은 구조끼리 −0.1~−0.3%p)"를 봤다.
    그런데 실전 모델과는 두 가지가 달랐다. 이 파일이 그 둘을 확인한다.

    ① 종류: 후보 몸통에는 학생 B의 시간 합성곱 + 어텐션이 없었다(그래서 −1.2~−3.7%p).
       → 학생 B 구조(MonoTCN) 그대로 두고 **다운샘플 위치만 앞당긴** 버전을 만든다. 시간 26칸·주파수 4칸 출력은 같게 맞춘다.
         tcn_early    채널 그대로
         tcn_early15  채널 1.5배
         tcn_early2   채널 2배
       대조: 학생 B(b_inkd) 33.21 MMAC, 86.12%. 증류(선생 B 3개)·48에폭·시드는 같다.

    ② 방향: early 방향 모델(12.76 MMAC)이 dir5보다 −1.2%p였는데, dir5 계열도 시드만 바꾸면 90.9~92.0%로 흔들렸다.
       → early 방향 모델을 시드 2개 더 학습해 **시드 3개 평균끼리** 비교한다.
         dir5 계열 (이미 있음): 시드 17 = 92.0%, 1017 = 90.9%, 2017 = 91.4%
         early 계열: 시드 17 = 90.8% (4라운드), 1017·2017 새로 학습

    ③ 쓸모: 두 결과가 괜찮으면 100 MMAC 안에 "종류 눈 3개" 구성을 만들 수 있다.
       팀원 측정: 두 번째 종류 모델 추가 시 OOF +0.005 (그때는 132 MMAC로 초과였다).

[주요 함수/로직]
    EarlyTCN     : 학생 B(MonoTCN) 구조 + 다운샘플 위치·채널 폭 선택
    train_cls    : 종류 모델 학습 (정답 0.5 + 선생 답 0.5, 온도 2)
    train_dir    : try_backbone.train_one으로 early 방향 모델을 시드만 바꿔 학습
    report       : 종류 후보 표, 방향 시드 3개 평균 비교, 100 MMAC 안 "눈 개수별" 구성 비교

[데이터 소스 / 의존성]
    try_backbone.py(Net·학습), try_verify.py(데이터셋·선생 답·캐시), try_goal.py(예측·정확도), engine.py, gunwoo.py, try_cascade_b.py
    out/verify_{dir5,b_inkd,up}_pred.npz, out/goal_dir_seed2_pred.npz, out/goal2_dir_seed3_pred.npz, out/bb_early_dir_pred.npz
    출력: out/bb2_{이름}_pred.npz, out/bb2_{이름}_model.pt, out/bb2_train.log

[알려진 한계]
    - 종류 모델은 시드 1개다. 차이가 1%p 안쪽이면 흔들림일 수 있다.
    - 구성 비교는 로컬(fold 0) 점수다. 로컬 순위는 리더보드와 뒤집힌 전적이 있으니, 연산량 안에 넣을 수 있는지와
      "눈 개수" 효과의 방향만 본다.
"""

# =============================================================================
# 여기만 바꾸면 됩니다
# =============================================================================
CLASS_EXPERIMENTS = ["tcn_early", "tcn_early15", "tcn_early2"]
DIR_SEEDS = [1017, 2017]          # early 방향 모델 추가 시드 (17은 4라운드 결과 재사용)
WORKERS = 4
EPOCHS = 48
# =============================================================================

import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ["NOTEBOOK_NUM_WORKERS"] = str(WORKERS)

import random  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

import engine  # noqa: E402
import gunwoo as T  # noqa: E402
import try_backbone as BB  # noqa: E402
import try_cascade_b as B  # noqa: E402
import try_goal as G  # noqa: E402
import try_quick as Q  # noqa: E402
import try_verify as V  # noqa: E402

PREFIX = "smoke_" if T.FAST_DEV_RUN else ""
LOG_PATH = engine.WORK / f"{PREFIX}bb2_train.log"
SEED = engine.SEED
# 학생 B 원래: ((1,1),(1,1),(2,2),(1,1),(2,2),(1,1),(2,1),(1,1)) -> 출력 160×4×26
# 앞당김:      ((2,2),(1,1),(2,2),(1,1),(2,1),(1,1),(1,1),(1,1)) -> 출력 160×4×26 (같은 크기)
EARLY_TCN = ((2, 2), (1, 1), (2, 2), (1, 1), (2, 1), (1, 1), (1, 1), (1, 1))
CLASS_SETTINGS = {"tcn_early": 1.0, "tcn_early15": 1.5, "tcn_early2": 2.0}


def log(message=""):
    print(message, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as handle:
        handle.write(message + "\n")


class EarlyTCN(nn.Module):
    """학생 B(MonoTCN)와 같은 구조. 다운샘플 위치와 채널 폭만 바꿀 수 있다."""

    def __init__(self, scale=1.0, strides=EARLY_TCN, width=96, dilations=(1, 2, 4), dropout=0.2):
        super().__init__()
        channels = tuple(int(round(c * scale)) for c in T.DEFAULT_CHANNELS)
        self.stem = T.ConvNormActivation(1, channels[0], 3, (2, 2))
        self.blocks = nn.Sequential(*[T.DepthwiseSeparableBlock(i, o, s)
                                      for i, o, s in zip(channels[:-1], channels[1:], strides)])
        with torch.no_grad():
            freq_bins = self.blocks(self.stem(torch.zeros(1, 1, 64, 201))).shape[2]
        self.squeeze = nn.Sequential(nn.Conv2d(channels[-1], width, (freq_bins, 1), bias=False),
                                     nn.BatchNorm2d(width), nn.SiLU())
        self.temporal = nn.ModuleList([
            nn.Sequential(nn.Conv2d(width, width, (1, 3), padding=(0, d), dilation=(1, d), bias=False),
                          nn.BatchNorm2d(width), nn.SiLU())
            for d in dilations])
        self.attention = nn.Conv2d(width, 1, 1)
        self.dropout = nn.Dropout(dropout)
        self.classify = nn.Linear(width, len(T.SOUND_CLASSES))

    def forward(self, x, hand=None):
        h = self.squeeze(self.blocks(self.stem(x)))
        for layer in self.temporal:
            h = h + layer(h)
        w = torch.softmax(self.attention(h), dim=-1)
        return self.classify(self.dropout((h * w).sum(dim=-1).flatten(1)))


def train_cls(name, fit_df, epochs, teacher):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    model = EarlyTCN(CLASS_SETTINGS[name]).to(T.DEVICE)
    generator = torch.Generator()
    loader = DataLoader(G.GoalDataset(fit_df, True, V.CACHE, teacher), shuffle=True,
                        generator=generator, **engine.LOADER_OPTS)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    ce = nn.CrossEntropyLoss()
    for epoch in range(1, epochs + 1):
        generator.manual_seed(SEED * 1000 + epoch)
        model.train()
        total, count = 0.0, 0
        for batch in loader:
            x = B.to_mono(batch["features"].to(T.DEVICE, non_blocking=True))
            c = model(x)
            loss = V.blend(ce(c, batch["class_idx"].to(T.DEVICE)), c, batch["t_class"].to(T.DEVICE), True)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach()) * len(x)
            count += len(x)
        scheduler.step()
        if epoch % 12 == 0 or epoch == epochs:
            log(f"  [{name}] epoch {epoch:02d}/{epochs}  loss={total / count:.4f}")
    return model


def report(val_df, preds, mmac):
    tc = val_df["sound_class"].astype(str).to_numpy()
    ta = val_df["azimuth"].astype(int).to_numpy()
    log("")
    log("=" * 96)
    log(f"  4라운드 확인 — fold 0 (채점 {len(val_df):,}개)")
    log("=" * 96)
    log("  ① 학생 B 구조에 다운샘플 앞당김")
    log(f"    {'모델':<16}{'MMAC':>8}{'파라미터':>11}{'종류':>9}{'학생 B 대비':>12}")
    base_c = G.acc_class(val_df, preds["b_inkd"]["c"])
    log(f"    {'학생 B (대조)':<16}{33.21:>8.2f}{213257:>11,}{base_c:>8.2f}%{0:>+12.2f}")
    for name in CLASS_EXPERIMENTS:
        if name in preds:
            acc = G.acc_class(val_df, preds[name]["c"])
            n = sum(p.numel() for p in EarlyTCN(CLASS_SETTINGS[name]).parameters())
            log(f"    {name:<16}{mmac[name]:>8.2f}{n:>11,}{acc:>8.2f}%{acc - base_c:>+12.2f}")

    log("")
    log("  ② 방향 모델 시드 흔들림 (±5°, 시드 3개 평균끼리 비교)")
    fam = {"dir5 계열 (28.79)": [n for n in ("dir5", "dir5_s1017", "dir5_s2017") if n in preds],
           "early 계열 (12.76)": [n for n in ("early_s17", "early_s1017", "early_s2017") if n in preds]}
    means = {}
    for label, names in fam.items():
        vals = [G.acc_dir(val_df, preds[n]["a"]) for n in names]
        means[label] = float(np.mean(vals)) if vals else float("nan")
        log(f"    {label:<20} " + "  ".join(f"{v:.1f}%" for v in vals)
            + f"   평균 {means[label]:.2f}%  (최대-최소 {max(vals) - min(vals):.1f}%p)")
    labels = list(means)
    if len(labels) == 2:
        log(f"    평균 차이: early − dir5 = {means[labels[1]] - means[labels[0]]:+.2f}%p")

    log("")
    log("  ③ 100 MMAC 안 구성 (종류 눈 개수별). 산술 평균 결합, 로컬은 방향만 본다")
    up, b, d5 = preds["up"], preds["b_inkd"], preds["dir5"]
    early_dir = preds.get("early_s17")
    rows = [("v9: 종류 [업글+B] / 방향 [업글+dir5]", [up["c"], b["c"]], [up["a"], d5["a"]], 36.94 + 33.21 + 28.79)]
    if early_dir is not None:
        rows.append(("종류 [업글+B] / 방향 [업글+early]", [up["c"], b["c"]], [up["a"], early_dir["a"]],
                     36.94 + 33.21 + 12.76))
        for name in CLASS_EXPERIMENTS:
            if name in preds:
                rows.append((f"종류 [업글+B+{name}] / 방향 [업글+early]", [up["c"], b["c"], preds[name]["c"]],
                             [up["a"], early_dir["a"]], 36.94 + 33.21 + mmac[name] + 12.76))
    log(f"    {'구성':<46}{'joint':>8}{'종류':>9}{'±5°':>8}{'MMAC':>9}")
    for label, cs, as_, cost in rows:
        c, a = np.mean(cs, axis=0), np.mean(as_, axis=0)
        flag = "" if cost < engine.MMAC_LIMIT else "  초과"
        log(f"    {label:<46}{engine.score(tc, ta, c, a):>8.4f}{G.acc_class(val_df, c):>8.2f}%"
            f"{G.acc_dir(val_df, a):>7.1f}%{cost:>9.2f}{flag}")
    log("    주의: 로컬 순위로 제출을 고르지 않는다. 연산량 안에 들어가는지와 종류 눈이 늘 때의 방향만 본다.")


def main():
    started = time.time()
    Q.FOLD = 0
    fit_df, val_df = Q.split()
    V.CACHE = engine.load_cache(V.config_v4(), "train")
    V.LOG_PATH = G.LOG_PATH = BB.LOG_PATH = LOG_PATH
    epochs = 1 if T.FAST_DEV_RUN else EPOCHS
    log("")
    log("=" * 96)
    log(f"4라운드 확인   {time.strftime('%Y-%m-%d %H:%M:%S')}   종류 {CLASS_EXPERIMENTS} / 방향 시드 {DIR_SEEDS}")
    for name in CLASS_EXPERIMENTS:
        log(f"    {name:<12} {engine.count_mmac(EarlyTCN(CLASS_SETTINGS[name]), (1, 64, 201)):.2f} MMAC")
    log("=" * 96)

    preds, mmac = {}, {}
    sources = {"dir5": "verify_dir5", "b_inkd": "verify_b_inkd", "up": "verify_up",
               "dir5_s1017": "goal_dir_seed2", "dir5_s2017": "goal2_dir_seed3", "early_s17": "bb_early_dir"}
    for key, stem in sources.items():
        path = engine.WORK / f"{PREFIX}{stem}_pred.npz"
        if path.exists():
            preds[key] = dict(np.load(path, allow_pickle=False))
        elif T.FAST_DEV_RUN and key in ("dir5", "b_inkd", "up"):
            kind = V.KINDS[key]
            teacher = V.insample_teacher(fit_df) if key == "b_inkd" else None
            model = V.train_model(key, kind, fit_df, 1, SEED, None, teacher)
            c, a = V.predict(model, kind, val_df)
            preds[key] = {k: v for k, v in (("c", c), ("a", a)) if v is not None}
        elif key in ("dir5", "b_inkd", "up"):
            raise SystemExit(f"{path.name}이 없다. try_verify.py를 먼저 돌려라.")

    teacher = None
    for name in CLASS_EXPERIMENTS:
        mmac[name] = engine.count_mmac(EarlyTCN(CLASS_SETTINGS[name]), (1, 64, 201))
        path = engine.WORK / f"{PREFIX}bb2_{name}_pred.npz"
        if path.exists():
            preds[name] = dict(np.load(path, allow_pickle=False))
            log(f"\n--- {name}: 이미 끝남, 저장된 결과 사용 ---")
            continue
        if teacher is None:
            teacher = V.insample_teacher(fit_df)
        log(f"\n--- {name}: {mmac[name]:.2f} MMAC ---")
        t0 = time.time()
        model = train_cls(name, fit_df, epochs, teacher)
        preds[name] = {"c": G.predict(model, "b", val_df)}
        np.savez(path, **preds[name])
        torch.save(model.state_dict(), engine.WORK / f"{PREFIX}bb2_{name}_model.pt")
        log(f"  {name} 소요 {engine.format_seconds(time.time() - t0)}")

    for seed in DIR_SEEDS:
        key = f"early_s{seed}"
        path = engine.WORK / f"{PREFIX}bb2_{key}_pred.npz"
        if path.exists():
            preds[key] = dict(np.load(path, allow_pickle=False))
            log(f"\n--- {key}: 이미 끝남, 저장된 결과 사용 ---")
            continue
        log(f"\n--- {key}: early 방향 모델, 시드 {seed} ---")
        t0 = time.time()
        BB.SEED = seed
        model = BB.train_one("early", "dir", fit_df, epochs, None)
        BB.SEED = SEED
        preds[key] = {"a": BB.predict(model, "dir", val_df)}
        np.savez(path, **preds[key])
        torch.save(model.state_dict(), engine.WORK / f"{PREFIX}bb2_{key}_model.pt")
        log(f"  {key} 소요 {engine.format_seconds(time.time() - t0)}")
    report(val_df, preds, mmac)
    log(f"\n완료. 총 소요 {engine.format_seconds(time.time() - started)}")


if __name__ == "__main__":
    main()
