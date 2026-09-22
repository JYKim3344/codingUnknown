# ==============================================================================
#  목표 3라운드 — 방향 단서 다양화 (머리 크기가 다른 것처럼 좌우 차이를 흔들어 학습)
#  ▶ 버튼을 누르면 된다. 약 25분 (fold 0 한 조각: 학습 9,600 / 채점 2,400)
# ==============================================================================
"""
[파일 역할]
    방향 전용 모델을 "좌우 차이가 조금씩 다른 데이터"로 학습시켜, test에서 더 버티는지 본다.

    왜 하나
      - 대회 데이터는 FSD50K 소리에 CIPIC(사람 머리·귀로 측정한 HRTF)를 입혀 만든다(규칙에 원천 자료로 명시).
        CIPIC에는 여러 사람의 머리가 들어 있고, 머리가 크면 같은 각도라도 좌우 시간차·크기차가 조금 더 크다.
      - train과 test가 다른 사람의 머리로 만들어졌다면, 로컬에서 아무리 정확해도 test에서는 어긋난다.
        로컬(0.83)과 리더보드(0.75) 차이가 0.08로 큰 것과, 방향 개선만 리더보드로 잘 이어진 것이 이 가설과 맞는다.
      - test는 분석할 수 없으므로(규칙), **학습 때 좌우 차이를 일부러 조금씩 흔들어** 어느 머리에서도 통하게 만든다.

    무엇을 흔드나 (특징 5채널 위에서 계산. 연산량 0, 학습 때만)
      ILD(좌우 크기차, 채널 2) × β,  IPD(좌우 위상차, 채널 3·4의 각도) × α,  α·β ~ 1 ± r
      크기차를 흔들 때는 왼쪽·오른쪽 로그멜(채널 0·1)도 반씩 나눠 맞춰 준다(앞뒤가 맞게).

    실험 (대조: try_verify의 방향 전용 dir5, ±5° 92.0%)
      cue05 / cue10 / cue20 : r = 0.05 / 0.10 / 0.20 (크기차·위상차 둘 다)
      cue10_ild             : 크기차만 흔든다 (위상차는 그대로)
      cue10_ipd             : 위상차만 흔든다 (크기차는 그대로)

    판정 — 다른 요소와 기준이 다르다
      이 요소는 **로컬 점수를 올리려는 게 아니다.** 로컬(train과 같은 머리)에서는 오히려 조금 내려갈 수 있다.
      로컬 ±5°가 대조보다 1%p 이상 떨어지지 않으면 제출해서 리더보드로 판정한다.

[주요 함수/로직]
    CueDataset : try_goal.GoalDataset + 좌우 차이 흔들기
    train_dir  : 방향 전용 모델 학습 (방향 Soft CE만, 48에폭)
    report     : 후보별 ±5°/±10°와 v9 구성 점수(방향만 바꿔 끼움)

[데이터 소스 / 의존성]
    try_goal.py(데이터셋), try_goal2.py(모델), try_verify.py(대조 예측·캐시), engine.py, gunwoo.py
    out/verify_dir5_pred.npz, out/verify_up_pred.npz, out/verify_b_inkd_pred.npz
    출력: out/goal3_{이름}_pred.npz, out/goal3_train.log, out/goal3_results.csv

[알려진 한계]
    - 고음에서는 위상차가 이미 한 바퀴 접혀 있어서, 각도에 곱하는 것이 물리적으로 정확하지는 않다.
      그래서 크기차만 흔드는 버전(cue10_ild)도 같이 잰다.
    - 실제로 test가 다른 머리로 만들어졌는지는 확인할 수 없다(test 분석 금지). 가설을 리더보드로 시험하는 것이다.
"""

# =============================================================================
# 여기만 바꾸면 됩니다
# =============================================================================
EXPERIMENTS = ["cue05", "cue10", "cue20", "cue10_ild", "cue10_ipd"]
WORKERS = 4
EPOCHS = 48
ILD_CLIP_DB = 30.0      # 특징을 만들 때 쓴 값 (gunwoo.DEFAULT_FEATURE_CONFIG)
DB_RANGE = 80.0         # 로그멜 정규화 범위. 1.0 = 40dB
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
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

import engine  # noqa: E402
import gunwoo as T  # noqa: E402
import try_goal as G  # noqa: E402
import try_goal2 as G2  # noqa: E402
import try_quick as Q  # noqa: E402
import try_verify as V  # noqa: E402

PREFIX = "smoke_" if T.FAST_DEV_RUN else ""
LOG_PATH = engine.WORK / f"{PREFIX}goal3_train.log"
SEED = engine.SEED
SETTINGS = {"cue05": dict(r=0.05), "cue10": dict(r=0.10), "cue20": dict(r=0.20),
            "cue10_ild": dict(r=0.10, ipd=False), "cue10_ipd": dict(r=0.10, ild=False)}


def log(message=""):
    print(message, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as handle:
        handle.write(message + "\n")


class CueDataset(G.GoalDataset):
    """좌우 차이(크기차 ILD, 위상차 IPD)를 1±r배로 흔든다. 정답 각도는 그대로 둔다."""

    def __init__(self, frame, augment, cache, r=0.1, ild=True, ipd=True, roll=False):
        super().__init__(frame, augment, cache, None, roll, False)
        self.r, self.use_ild, self.use_ipd = r, ild, ipd

    def __getitem__(self, index):
        item = super().__getitem__(index)
        if not self.augment or self.r <= 0:
            return item
        x = item["features"]
        if self.use_ild:
            beta = random.uniform(1 - self.r, 1 + self.r)
            # 크기차를 키우거나 줄인 만큼 왼쪽·오른쪽 로그멜도 반씩 나눠 맞춘다 (1.0 = 40dB)
            delta_db = (beta - 1.0) * x[2] * ILD_CLIP_DB
            half = (delta_db / 2.0) / (DB_RANGE / 2.0)
            x[0] = (x[0] + half).clamp(-1.0, 1.0)
            x[1] = (x[1] - half).clamp(-1.0, 1.0)
            x[2] = (x[2] * beta).clamp(-1.0, 1.0)
        if self.use_ipd:
            alpha = random.uniform(1 - self.r, 1 + self.r)
            angle = torch.atan2(x[4], x[3]) * alpha
            x[3], x[4] = torch.cos(angle), torch.sin(angle)
        item["features"] = x
        return item


def train_dir(name, fit_df, epochs):
    s = dict(r=0.1, ild=True, ipd=True)
    s.update(SETTINGS[name])
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    model = engine.SpatialCNN(5, G.channels(0.95), 1, None).to(T.DEVICE)
    generator = torch.Generator()
    loader = DataLoader(CueDataset(fit_df, True, V.CACHE, **s), shuffle=True,
                        generator=generator, **engine.LOADER_OPTS)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    az_loss = T.SoftAzimuthCELoss(azimuths=T.AZIMUTHS, sigma=1.2)
    for epoch in range(1, epochs + 1):
        generator.manual_seed(SEED * 1000 + epoch)
        model.train()
        total, count = 0.0, 0
        for batch in loader:
            x = batch["features"].to(T.DEVICE, non_blocking=True)
            loss = az_loss(model(x)[1], batch["azimuth_idx"].to(T.DEVICE))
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


def report(val_df, preds):
    tc = val_df["sound_class"].astype(str).to_numpy()
    ta = val_df["azimuth"].astype(int).to_numpy()
    log("")
    log("=" * 96)
    log(f"  3라운드: 방향 단서 다양화 — fold 0 (채점 {len(val_df):,}개)")
    log("=" * 96)
    log("  방향 모델 (혼자)              ±5°     ±10°   dir5 대비")
    base = G.acc_dir(val_df, preds["dir5"]["a"])
    rows = []
    for name in ["dir5"] + EXPERIMENTS:
        if name not in preds:
            continue
        a = preds[name]["a"]
        log(f"    {name:<24}{G.acc_dir(val_df, a):>7.1f}%{G.acc_dir(val_df, a, 10):>8.1f}%"
            f"{G.acc_dir(val_df, a) - base:>+10.1f}")
    log("")
    log("  v9 구성에서 방향 전용 모델만 바꿔 끼움 (종류는 v9 그대로, 98.94 MMAC)")
    log(f"  {'방향 전용 모델':<24}{'joint':>8}{'종류':>9}{'±5°':>9}{'v9 대비':>10}")
    up, b = preds["up"], preds["b_inkd"]
    v9_joint = engine.score(tc, ta, (up["c"] + b["c"]) / 2, (up["a"] + preds["dir5"]["a"]) / 2)
    for name in ["dir5"] + EXPERIMENTS:
        if name not in preds:
            continue
        c = (up["c"] + b["c"]) / 2
        a = (up["a"] + preds[name]["a"]) / 2
        joint = engine.score(tc, ta, c, a)
        log(f"    {name:<24}{joint:>8.4f}{G.acc_class(val_df, c):>8.2f}%{G.acc_dir(val_df, a):>8.1f}%"
            f"{joint - v9_joint:>+10.4f}")
        rows.append({"방향 모델": name, "joint": round(joint, 4),
                     "방향5_혼자": round(G.acc_dir(val_df, preds[name]["a"]), 1),
                     "v9대비": round(joint - v9_joint, 4)})
    log("    판정: 이 요소는 로컬 점수를 올리려는 게 아니다. 대조보다 1%p 이상 떨어지지 않으면 제출해서 리더보드로 본다.")
    if not T.FAST_DEV_RUN:
        pd.DataFrame(rows).to_csv(engine.WORK / "goal3_results.csv", index=False)


def main():
    started = time.time()
    Q.FOLD = 0
    fit_df, val_df = Q.split()
    V.CACHE = engine.load_cache(V.config_v4(), "train")
    V.LOG_PATH = G.LOG_PATH = G2.LOG_PATH = LOG_PATH
    epochs = 1 if T.FAST_DEV_RUN else EPOCHS
    log("")
    log("=" * 96)
    log(f"3라운드: 방향 단서 다양화   {time.strftime('%Y-%m-%d %H:%M:%S')}   {EXPERIMENTS}")
    log(f"  fold 0: 학습 {len(fit_df):,} / 채점 {len(val_df):,}, {epochs}에폭, 장치 {T.DEVICE}")
    log("=" * 96)

    preds = {}
    for name in ("dir5", "up", "b_inkd"):
        path = engine.WORK / f"{PREFIX}verify_{name}_pred.npz"
        if path.exists():
            preds[name] = dict(np.load(path, allow_pickle=False))
        elif T.FAST_DEV_RUN:
            kind = V.KINDS[name]
            teacher = V.insample_teacher(fit_df) if name == "b_inkd" else None
            model = V.train_model(name, kind, fit_df, 1, SEED, None, teacher)
            c, a = V.predict(model, kind, val_df)
            preds[name] = {k: v for k, v in (("c", c), ("a", a)) if v is not None}
        else:
            raise SystemExit(f"{path.name}이 없다. try_verify.py를 먼저 돌려라.")

    for name in EXPERIMENTS:
        path = engine.WORK / f"{PREFIX}goal3_{name}_pred.npz"
        if path.exists():
            preds[name] = dict(np.load(path, allow_pickle=False))
            log(f"\n--- {name}: 이미 끝남, 저장된 결과 사용 ---")
            continue
        log(f"\n--- {name}: {SETTINGS[name]} ---")
        t0 = time.time()
        model = train_dir(name, fit_df, epochs)
        preds[name] = {"a": G.predict(model, "dir", val_df)}
        np.savez(path, **preds[name])
        torch.save(model.state_dict(), engine.WORK / f"{PREFIX}goal3_{name}_model.pt")
        log(f"  {name} 소요 {engine.format_seconds(time.time() - t0)}")
    report(val_df, preds)
    log(f"\n완료. 총 소요 {engine.format_seconds(time.time() - started)}")


if __name__ == "__main__":
    main()
