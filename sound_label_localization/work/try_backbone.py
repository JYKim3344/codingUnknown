# ==============================================================================
#  4라운드 — 몸통(백본) 다시 설계하기: 연산량을 어디에 쓸지 바꿔 본다
#  ▶ 버튼을 누르면 된다. 약 1시간 (fold 0 한 조각: 학습 9,600 / 채점 2,400)
# ==============================================================================
"""
[파일 역할]
    지금까지는 주최측 베이스라인의 몸통을 그대로 두고 위에 얹기만 했다. 층별 연산량을 재보니
    앞쪽 5개 층(해상도 32×101)이 61.8%를 쓰고 있었다(blocks.1.pointwise 하나가 23.7%).
    다운샘플을 한 단계 앞당기면 31.37 -> 12.76 MMAC로 60% 줄어든다. 그 예산을 채널·깊이에 돌린다.

    후보 몸통 (5채널 입력 기준)
      base      v4 원본                       31.37 MMAC,  73,697 파라미터
      early     다운샘플 한 단계 앞당김         12.76,       73,697
      early15   early + 채널 1.5배             24.49,      154,881
      early2    early + 채널 2배               39.78,      265,633
      time2     early 계열이되 시간축은 남김     43.13,      265,633  (마지막 특징맵 320×2×26)
      early2_12 early + 채널 2배 + 블록 12개    63.17,      722,785

    역할마다 따로 학습해 지금 모델과 비교한다
      방향 전용 (5채널, 방향 손실만)  : 대조 dir5 28.79 MMAC, ±5° 92.0%
      소리 종류 (모노 1채널, 증류)    : 대조 학생 B 33.21 MMAC, 86.12%

    판정
      로컬은 후보를 거르는 용도다(리더보드와 순위가 뒤집힌 전적이 있다: v9 로컬 136위 → 리더보드 1위).
      대조보다 확실히 나쁜 것만 버리고, 비슷하거나 좋은 것 중 연산량 대비 효율이 좋은 몸통을 골라 제출한다.

[주요 함수/로직]
    Net       : 후보 몸통 (stem + DepthwiseSeparable 블록 + 전체 평균 풀링 + 머리 2개)
    train_one : 역할별 학습 (방향은 Soft CE만, 종류는 정답 0.5 + 선생 답 0.5)
    report    : 후보별 정확도·연산량·효율 + 100 MMAC 안에서 만들 수 있는 조합

[데이터 소스 / 의존성]
    try_verify.py(데이터셋·선생 답·캐시), try_goal.py(예측·정확도), engine.py, gunwoo.py, try_cascade_b.py
    out/verify_dir5_pred.npz, out/verify_b_inkd_pred.npz, out/verify_up_pred.npz
    출력: out/bb_{이름}_{역할}_pred.npz, out/bb_{이름}_{역할}_model.pt, out/bb_train.log, out/bb_results.csv

[알려진 한계]
    - 학습 데이터가 12,000개뿐이라 큰 몸통은 과적합할 수 있다. 증강·증류는 지금과 같게 두고 몸통만 바꾼다.
    - 로컬 점수로 최종 결정을 하지 않는다. 고른 몸통은 리더보드 제출로 확인한다.
"""

# =============================================================================
# 여기만 바꾸면 됩니다
# =============================================================================
EXPERIMENTS = ["base", "early", "early15", "early2", "time2", "early2_12"]
ROLES = ["dir", "cls"]      # 방향 전용 / 소리 종류
WORKERS = 4
EPOCHS = 48
# =============================================================================

import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ["NOTEBOOK_NUM_WORKERS"] = str(WORKERS)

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
from torch.utils.data import DataLoader  # noqa: E402

import engine  # noqa: E402
import gunwoo as T  # noqa: E402
import try_cascade_b as B  # noqa: E402
import try_goal as G  # noqa: E402
import try_quick as Q  # noqa: E402
import try_verify as V  # noqa: E402

PREFIX = "smoke_" if T.FAST_DEV_RUN else ""
LOG_PATH = engine.WORK / f"{PREFIX}bb_train.log"
SEED = engine.SEED
BASE = (32, 48, 48, 64, 64, 96, 96, 128, 160)
D = ((1, 1), (1, 1), (2, 2), (1, 1), (2, 2), (1, 1), (2, 2), (1, 1))
E = ((2, 2), (1, 1), (2, 2), (1, 1), (2, 2), (1, 1), (1, 1), (1, 1))
F = ((2, 2), (1, 1), (2, 2), (1, 1), (2, 1), (1, 1), (2, 1), (1, 1))
DEEP = ((2, 2), (1, 1), (2, 2), (1, 1), (2, 2)) + ((1, 1),) * 7
BACKBONES = {
    "base": (BASE, D),
    "early": (BASE, E),
    "early15": (tuple(int(c * 1.5) for c in BASE), E),
    "early2": (tuple(c * 2 for c in BASE), E),
    "time2": (tuple(c * 2 for c in BASE), F),
    "early2_12": ((64, 96, 96, 128, 128, 192, 192, 256, 256, 320, 320, 384, 384), DEEP),
}


def log(message=""):
    print(message, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as handle:
        handle.write(message + "\n")


class Net(nn.Module):
    """후보 몸통. 머리는 v4와 같이 소리 종류 + 방향 두 개."""

    def __init__(self, channels, strides, in_ch=5, dropout=0.15):
        super().__init__()
        self.stem = T.ConvNormActivation(in_ch, channels[0], 3, (2, 2))
        self.blocks = nn.Sequential(*[T.DepthwiseSeparableBlock(i, o, s)
                                      for i, o, s in zip(channels[:-1], channels[1:], strides)])
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout)
        self.sound_head = nn.Linear(channels[-1], len(T.SOUND_CLASSES))
        self.azimuth_head = nn.Linear(channels[-1], len(T.AZIMUTHS))

    def forward(self, x):
        h = self.dropout(self.pool(self.blocks(self.stem(x))).flatten(1))
        return self.sound_head(h), self.azimuth_head(h)


def build(name, role):
    channels, strides = BACKBONES[name]
    return Net(channels, strides[:len(channels) - 1], 1 if role == "cls" else 5)


def mmac_of(name, role):
    return engine.count_mmac(build(name, role), (1 if role == "cls" else 5, 64, 201))


def train_one(name, role, fit_df, epochs, teacher):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    model = build(name, role).to(T.DEVICE)
    generator = torch.Generator()
    loader = DataLoader(G.GoalDataset(fit_df, True, V.CACHE, teacher if role == "cls" else None),
                        shuffle=True, generator=generator, **engine.LOADER_OPTS)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    ce = nn.CrossEntropyLoss()
    az_loss = T.SoftAzimuthCELoss(azimuths=T.AZIMUTHS, sigma=1.2)
    for epoch in range(1, epochs + 1):
        generator.manual_seed(SEED * 1000 + epoch)
        model.train()
        total, count = 0.0, 0
        for batch in loader:
            x = batch["features"].to(T.DEVICE, non_blocking=True)
            if role == "dir":
                loss = az_loss(model(x)[1], batch["azimuth_idx"].to(T.DEVICE))
            else:
                c, _ = model(B.to_mono(x))
                loss = V.blend(ce(c, batch["class_idx"].to(T.DEVICE)), c,
                               batch["t_class"].to(T.DEVICE), True)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach()) * len(x)
            count += len(x)
        scheduler.step()
        if epoch % 12 == 0 or epoch == epochs:
            log(f"  [{name}/{role}] epoch {epoch:02d}/{epochs}  loss={total / count:.4f}")
    return model


def predict(model, role, frame):
    loader = DataLoader(V.VerifyDataset(frame, False, V.CACHE), shuffle=False, **engine.LOADER_OPTS)
    model.eval()
    out = []
    with torch.inference_mode():
        for batch in loader:
            x = batch["features"].to(T.DEVICE)
            c, a = model(B.to_mono(x)) if role == "cls" else model(x)
            out.append(torch.softmax(c if role == "cls" else a, -1).cpu().numpy())
    return np.concatenate(out)


def report(val_df, preds, mmac):
    tc = val_df["sound_class"].astype(str).to_numpy()
    ta = val_df["azimuth"].astype(int).to_numpy()
    log("")
    log("=" * 96)
    log(f"  4라운드: 몸통 다시 설계 — fold 0 (채점 {len(val_df):,}개)")
    log("=" * 96)
    log(f"  {'방향 전용':<22}{'±5°':>8}{'±10°':>8}{'MMAC':>8}{'대조 대비':>10}{'효율':>10}")
    base5 = G.acc_dir(val_df, preds["dir5"]["a"])
    for name in ["dir5"] + [f"{n}/dir" for n in EXPERIMENTS if f"{n}/dir" in preds]:
        a = preds[name]["a"]
        m = mmac[name]
        log(f"  {name:<22}{G.acc_dir(val_df, a):>7.1f}%{G.acc_dir(val_df, a, 10):>7.1f}%{m:>8.2f}"
            f"{G.acc_dir(val_df, a) - base5:>+10.1f}{G.acc_dir(val_df, a) / m:>10.2f}")
    log("")
    log(f"  {'소리 종류':<22}{'정확도':>9}{'MMAC':>8}{'대조 대비':>10}")
    base_c = G.acc_class(val_df, preds["b_inkd"]["c"])
    for name in ["b_inkd"] + [f"{n}/cls" for n in EXPERIMENTS if f"{n}/cls" in preds]:
        c = preds[name]["c"]
        log(f"  {name:<22}{G.acc_class(val_df, c):>8.2f}%{mmac[name]:>8.2f}"
            f"{G.acc_class(val_df, c) - base_c:>+10.2f}")

    cls_names = [n for n in preds if preds[n].get("c") is not None]
    dir_names = [n for n in preds if preds[n].get("a") is not None]
    rows = []
    for kc in (1, 2):
        for cs in itertools.combinations(cls_names, kc):
            for kd in (1, 2):
                for ds in itertools.combinations(dir_names, kd):
                    cost = sum(mmac[n] for n in set(cs) | set(ds))
                    if cost >= engine.MMAC_LIMIT:
                        continue
                    c = np.mean([preds[n]["c"] for n in cs], axis=0)
                    a = np.mean([preds[n]["a"] for n in ds], axis=0)
                    rows.append((engine.score(tc, ta, c, a), G.acc_class(val_df, c),
                                 G.acc_dir(val_df, a), cost, " + ".join(cs), " + ".join(ds)))
    rows.sort(reverse=True)
    log("")
    log(f"  100 MMAC 안 조합 상위 12개 ({len(rows)}개 중)")
    log(f"    {'종류 / 방향':<52}{'joint':>8}{'종류':>8}{'±5°':>8}{'MMAC':>8}")
    for j, acc, az5, cost, cn, dn in rows[:12]:
        log(f"    {cn + ' / ' + dn:<52}{j:>8.4f}{acc:>7.2f}%{az5:>7.1f}%{cost:>8.2f}")
    log("    주의: 로컬 순위는 리더보드와 뒤집힌 전적이 있다. 거르는 용도로만 쓴다.")
    if not T.FAST_DEV_RUN:
        pd.DataFrame(rows, columns=["joint", "종류", "방향5", "MMAC", "종류모델", "방향모델"]).to_csv(
            engine.WORK / "bb_results.csv", index=False)


def main():
    started = time.time()
    Q.FOLD = 0
    fit_df, val_df = Q.split()
    V.CACHE = engine.load_cache(V.config_v4(), "train")
    V.LOG_PATH = G.LOG_PATH = LOG_PATH
    epochs = 1 if T.FAST_DEV_RUN else EPOCHS
    log("")
    log("=" * 96)
    log(f"4라운드: 몸통 다시 설계   {time.strftime('%Y-%m-%d %H:%M:%S')}   {EXPERIMENTS} × {ROLES}")
    log(f"  fold 0: 학습 {len(fit_df):,} / 채점 {len(val_df):,}, {epochs}에폭, 장치 {T.DEVICE}")
    for name in EXPERIMENTS:
        channels, _ = BACKBONES[name]
        n = sum(p.numel() for p in build(name, "dir").parameters())
        log(f"    {name:<12} 방향 {mmac_of(name, 'dir'):>6.2f} MMAC / 종류 {mmac_of(name, 'cls'):>6.2f} MMAC"
            f"   파라미터 {n:>9,}   채널 {channels[0]}~{channels[-1]}, 블록 {len(channels) - 1}개")
    log("=" * 96)

    preds, mmac = {}, {"dir5": 28.79, "b_inkd": 33.21, "up": 36.94}
    for name in ("dir5", "b_inkd", "up"):
        path = engine.WORK / f"{PREFIX}verify_{name}_pred.npz"
        if path.exists():
            preds[name] = dict(np.load(path, allow_pickle=False))
        elif not T.FAST_DEV_RUN:
            raise SystemExit(f"{path.name}이 없다. try_verify.py를 먼저 돌려라.")
    teacher = None
    for name in EXPERIMENTS:
        for role in ROLES:
            key = f"{name}/{role}"
            mmac[key] = mmac_of(name, role)
            path = engine.WORK / f"{PREFIX}bb_{name}_{role}_pred.npz"
            if path.exists():
                preds[key] = dict(np.load(path, allow_pickle=False))
                log(f"\n--- {key}: 이미 끝남, 저장된 결과 사용 ---")
                continue
            if role == "cls" and teacher is None:
                teacher = V.insample_teacher(fit_df)
            log(f"\n--- {key}: {mmac[key]:.2f} MMAC ---")
            t0 = time.time()
            model = train_one(name, role, fit_df, epochs, teacher)
            out = predict(model, role, val_df)
            preds[key] = {"c": out} if role == "cls" else {"a": out}
            np.savez(path, **preds[key])
            torch.save(model.state_dict(), engine.WORK / f"{PREFIX}bb_{name}_{role}_model.pt")
            log(f"  {key} 소요 {engine.format_seconds(time.time() - t0)}")
    report(val_df, preds, mmac)
    log(f"\n완료. 총 소요 {engine.format_seconds(time.time() - started)}")


if __name__ == "__main__":
    main()
