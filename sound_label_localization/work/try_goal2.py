# ==============================================================================
#  목표 2라운드 — 1라운드 통과 요소(시간 밀기) 위에 쌓기 + 새 요소(평균+표준편차 풀링, SWA)
#  ▶ 버튼을 누르면 된다. 약 50분 (fold 0 한 조각: 학습 9,600 / 채점 2,400)
#  try_goal.py(1라운드)가 끝난 뒤에 돌릴 것
#  결과 (9/15)  종류: 시간 밀기 위에 96에폭 +0.83 (90.96%), 나머지는 하락. 방향: 시간 밀기 +0.7 (92.7%).
#               조합 1위 B(시간 밀기+96) / 방향 전용 + 방향 전용(시간 밀기) 0.8804 -> v10_roll.py
# ==============================================================================
"""
[파일 역할]
    요소 보드 2라운드.
    1라운드 결과: 학생 B에 시간 밀기(roll) +4.00%p(86.12 -> 90.12%), 가리기 한 번 더 +1.21, 96에폭 +1.17,
    Mixup +0.46. 방향 후보는 혼자서 오른 것이 없었다(시드만 바꿔도 −1.2%p라 흔들림 안).
    그래서 종류 기준을 "학생 B + 시간 밀기"로 바꾸고 그 위에 나머지 요소를 하나씩 얹는다.
    방향 쪽은 종류에서 통한 요소(시간 밀기, 가리기 한 번 더)와 새 요소를 방향 전용에 넣어 보고,
    시드만 다른 모델을 하나 더 만들어 방향 쪽 흔들림 크기를 잰다.

    새 요소
      stat : 평균 + 표준편차 풀링. 마지막 요약에서 평균만 내지 않고 "시간·주파수에 따라 얼마나 흔들리는지"(표준편차)도 낸다.
             팀원 공동 모델에서 +0.016 (0.723 -> 0.738). 연산량은 마지막 Linear만 늘어 거의 0.
             방향 전용: 전체 평균 + 표준편차 / 학생 B: 어텐션 가중 평균 + 어텐션 가중 표준편차
      swa  : 체크포인트 평균(SWA). 앞 75%는 코사인으로 학습률을 SWA_LR까지 내리고, 뒤 25%는 SWA_LR로 두고
             에폭마다 가중치를 평균한다. 끝나면 BatchNorm 통계를 다시 잰다. 추론 연산량 0.
             팀원 관찰: 뒤로 갈수록 틀린 답에도 확신이 커진다(검증 손실 최저 8에폭, 정확도 최고 27에폭).

    실험 이름 (기준 + 요소. 이름의 "_" 뒤 꼬리표가 요소다)
      꼬리표: roll 시간 밀기, mask2 가리기 한 번 더, mix Mixup, ep96 96에폭, stat 평균+표준편차 풀링,
              swa 체크포인트 평균, seed3 시드만 다르게
      종류 기준 = b_roll (1라운드 예측 재사용, 다시 학습하지 않음)
      방향 기준 = dir5 (try_verify 대조)

    판정: 모델 혼자 방향 ±5° 또는 종류 +1%p 이상이면 통과. 조합표는 1라운드 예측까지 합쳐 연산량 100 미만만 보여준다.

[주요 함수/로직]
    StatDirection : 방향 전용(SpatialCNN) 몸통 + 평균·표준편차 풀링
    StatMonoTCN   : 학생 B + 어텐션 가중 평균·표준편차 풀링
    train         : try_goal의 데이터셋 사용. SWA 선택
    report        : 요소별 정확도 + 조합 상위 (1라운드 예측 포함)

[데이터 소스 / 의존성]
    try_goal.py(데이터셋·예측·설정), try_verify.py(대조 예측·선생 답), engine.py, gunwoo.py, try_cascade_b.py
    out/verify_*_pred.npz, out/goal_*_pred.npz (1라운드)
    출력: out/goal2_{이름}_pred.npz, out/goal2_train.log, out/goal2_results.csv

[알려진 한계]
    - SWA 구간 학습률(SWA_LR)과 비율은 흔히 쓰는 값으로 정했다. 조정하지 않았다.
    - BatchNorm 통계를 다시 잴 때 증강이 켜진 학습 데이터를 쓴다(torch 기본 update_bn과 같은 방식).
    - 한 조각에서 여러 조합을 보고 고르면 운 좋은 조합이 위로 올라온다. 상위는 로컬 점수(12,000개 전체 채점)로 다시 확인한다.
"""

# =============================================================================
# 여기만 바꾸면 됩니다
# =============================================================================
EXPERIMENTS = ["b_roll_mask2", "b_roll_ep96", "b_roll_mix", "b_roll_stat", "b_roll_swa",
               "dir_roll", "dir_mask2", "dir_stat", "dir_swa", "dir_seed3"]
BASE_DIR = {}          # 방향 기준에 깔 요소 (비어 있으면 dir5 그대로)
BASE_B = {"roll": True}   # 종류 기준에 깔 요소 (1라운드 통과: 시간 밀기)
BASE_B_REUSE = "b_roll"   # BASE_B와 설정이 같은 1라운드 실험. 있으면 기준을 다시 학습하지 않는다
BASE_DIR_REUSE = ""
WORKERS = 4
EPOCHS = 48
SWA_FRACTION = 0.25    # 뒤 25% 에폭을 평균
SWA_LR = 3e-4
TOP_COMBOS = 12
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
LOG_PATH = engine.WORK / f"{PREFIX}goal2_train.log"
SEED = engine.SEED
DEFAULT = dict(width=0.95, freq_keep=1, sigma=1.2, epochs=EPOCHS, seed_shift=0,
               mixup=False, roll=False, mask2=False, stat=False, swa=False)


def log(message=""):
    print(message, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as handle:
        handle.write(message + "\n")


# -----------------------------------------------------------------------------
# 평균 + 표준편차 풀링 모델
# -----------------------------------------------------------------------------
class StatDirection(nn.Module):
    """방향 전용 몸통(SpatialCNN과 같은 stem·blocks) + 평균·표준편차 풀링. 반환은 (종류, 방향) 로짓."""

    def __init__(self, width=0.95, dropout=0.15):
        super().__init__()
        base = engine.SpatialCNN(5, G.channels(width), 1, None)
        self.stem, self.blocks = base.stem, base.blocks
        c = G.channels(width)[-1]
        self.dropout = nn.Dropout(dropout)
        self.sound_head = nn.Linear(2 * c, len(T.SOUND_CLASSES))
        self.azimuth_head = nn.Linear(2 * c, len(T.AZIMUTHS))

    def forward(self, x):
        h = self.blocks(self.stem(x)).flatten(2)                       # (B, C, F*T)
        pooled = torch.cat([h.mean(-1), h.std(-1, unbiased=False)], dim=1)
        pooled = self.dropout(pooled)
        return self.sound_head(pooled), self.azimuth_head(pooled)


class StatMonoTCN(B.MonoTCN):
    """학생 B + 어텐션 가중 평균·표준편차."""

    def __init__(self):
        super().__init__(0)
        width = self.classify.in_features
        self.classify = nn.Linear(2 * width, len(T.SOUND_CLASSES))

    def forward(self, x, hand=None):
        h = self.squeeze(self.blocks(self.stem(x)))
        for layer in self.temporal:
            h = h + layer(h)
        w = torch.softmax(self.attention(h), dim=-1)
        mean = (h * w).sum(dim=-1, keepdim=True)
        std = torch.sqrt(((h - mean) ** 2 * w).sum(dim=-1).clamp_min(1e-6))
        pooled = torch.cat([mean.squeeze(-1), std], dim=1).flatten(1)
        return self.classify(self.dropout(pooled))


def build(kind, s):
    if kind == "b":
        return StatMonoTCN() if s["stat"] else B.MonoTCN(0)
    if s["stat"]:
        return StatDirection(s["width"])
    return engine.SpatialCNN(5, G.channels(s["width"]), s["freq_keep"], None)


# -----------------------------------------------------------------------------
# 학습
# -----------------------------------------------------------------------------
TAGS = {"stat": ("stat", True), "swa": ("swa", True), "roll": ("roll", True),
        "mask2": ("mask2", True), "mix": ("mixup", True), "ep96": ("epochs", 96),
        "seed2": ("seed_shift", 1), "seed3": ("seed_shift", 2), "base": None}


def settings(name):
    kind = "b" if name.startswith("b_") else "dir"
    s = dict(DEFAULT)
    s.update(BASE_B if kind == "b" else BASE_DIR)
    for tag in name.split("_", 1)[1].split("_"):
        if TAGS[tag] is not None:
            key, value = TAGS[tag]
            s[key] = value
    return kind, s


def refresh_bn(model, loader, kind):
    norms = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    momenta = {m: m.momentum for m in norms}
    for m in norms:
        m.reset_running_stats()
        m.momentum = None
    model.train()
    with torch.no_grad():
        for batch in loader:
            x = batch["features"].to(T.DEVICE, non_blocking=True)
            model(B.to_mono(x)) if kind == "b" else model(x)
    for m in norms:
        m.momentum = momenta[m]


def train(name, fit_df, teacher):
    kind, s = settings(name)
    epochs = 1 if T.FAST_DEV_RUN else s["epochs"]
    seed = SEED + 1000 * s["seed_shift"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = build(kind, s).to(T.DEVICE)
    generator = torch.Generator()
    loader = DataLoader(G.GoalDataset(fit_df, True, V.CACHE, teacher if kind == "b" else None,
                                      s["roll"], s["mask2"]),
                        shuffle=True, generator=generator, **engine.LOADER_OPTS)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    swa_start = max(1, int(round(epochs * (1 - SWA_FRACTION)))) if s["swa"] else epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=swa_start, eta_min=SWA_LR if s["swa"] else 1e-5)
    averaged = torch.optim.swa_utils.AveragedModel(model) if s["swa"] else None
    ce = nn.CrossEntropyLoss()
    az_loss = T.SoftAzimuthCELoss(azimuths=T.AZIMUTHS, sigma=s["sigma"])
    beta = torch.distributions.Beta(torch.tensor(G.MIXUP_ALPHA), torch.tensor(G.MIXUP_ALPHA))
    for epoch in range(1, epochs + 1):
        generator.manual_seed(seed * 1000 + epoch)
        model.train()
        total, count = 0.0, 0
        for batch in loader:
            x = batch["features"].to(T.DEVICE, non_blocking=True)
            if kind == "dir":
                loss = az_loss(model(x)[1], batch["azimuth_idx"].to(T.DEVICE))
            else:
                y = batch["class_idx"].to(T.DEVICE)
                t = batch["t_class"].to(T.DEVICE)
                mono = B.to_mono(x)
                if s["mixup"]:
                    lam = float(beta.sample())
                    perm = torch.randperm(len(mono), device=mono.device)
                    c = model(lam * mono + (1 - lam) * mono[perm])
                    loss = V.blend(lam * ce(c, y) + (1 - lam) * ce(c, y[perm]), c,
                                   lam * t + (1 - lam) * t[perm], True)
                else:
                    c = model(mono)
                    loss = V.blend(ce(c, y), c, t, True)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach()) * len(x)
            count += len(x)
        if epoch <= swa_start:
            scheduler.step()
        if averaged is not None and epoch > swa_start:
            averaged.update_parameters(model)
        if epoch % 12 == 0 or epoch == epochs:
            log(f"  [{name}] epoch {epoch:02d}/{epochs}  loss={total / count:.4f}"
                + ("  (SWA 평균 중)" if averaged is not None and epoch > swa_start else ""))
    if averaged is not None:
        if averaged.n_averaged.item() == 0:          # 1에폭 동작 확인 때
            averaged.update_parameters(model)
        model = averaged.module
        refresh_bn(model, loader, kind)
    return model, kind, s


# -----------------------------------------------------------------------------
def report(val_df, preds, mmac, base_dir, base_b):
    tc = val_df["sound_class"].astype(str).to_numpy()
    ta = val_df["azimuth"].astype(int).to_numpy()
    log("")
    log("=" * 96)
    log(f"  목표 2라운드 — fold 0 (채점 {len(val_df):,}개). 기준: 방향 {base_dir} / 종류 {base_b}")
    log("=" * 96)
    log("  방향 (혼자)                     ±5°     ±10°   기준 대비   연산량")
    d0 = G.acc_dir(val_df, preds[base_dir]["a"])
    for name in [base_dir] + [n for n in EXPERIMENTS if n.startswith("dir")]:
        if name in preds:
            a = preds[name]["a"]
            log(f"    {name:<26}{G.acc_dir(val_df, a):>7.1f}%{G.acc_dir(val_df, a, 10):>8.1f}%"
                f"{G.acc_dir(val_df, a) - d0:>+10.1f}{mmac[name]:>10.2f}")
    log("  종류 (혼자)                     종류      기준 대비")
    c0 = G.acc_class(val_df, preds[base_b]["c"])
    for name in [base_b] + [n for n in EXPERIMENTS if n.startswith("b_")]:
        if name in preds:
            c = preds[name]["c"]
            log(f"    {name:<26}{G.acc_class(val_df, c):>7.2f}%{G.acc_class(val_df, c) - c0:>+11.2f}")

    b_names = [n for n in preds if "c" in preds[n] and n != "up"]
    d_names = [n for n in preds if "a" in preds[n] and n not in ("up", "dir_tta")]
    combos = []
    for b in b_names:
        for use_up in (True, False):
            class_models = (["up"] if use_up else []) + [b]
            for k in (1, 2):
                for ds in itertools.combinations(d_names, k):
                    for up_dir in (True, False):
                        dir_models = (["up"] if up_dir else []) + list(ds)
                        cost = sum(mmac[m] for m in set(class_models + dir_models))
                        if cost >= engine.MMAC_LIMIT:
                            continue
                        c = np.mean([preds[m]["c"] for m in class_models], axis=0)
                        a = np.mean([preds[m]["a"] for m in dir_models], axis=0)
                        combos.append((engine.score(tc, ta, c, a), G.acc_class(val_df, c),
                                       G.acc_dir(val_df, a), cost,
                                       " + ".join(class_models), " + ".join(dir_models)))
    v9 = next(x for x in combos if x[4] == "up + b_inkd" and x[5] == "up + dir5")
    log("")
    log(f"  조합 상위 {TOP_COMBOS}개 (1·2라운드 예측 전부, 연산량 100 미만)  joint    종류    ±5°    연산량  v9 대비")
    rows = []
    for joint, ca, da, cost, cn, dn in sorted(combos, reverse=True)[:TOP_COMBOS]:
        goal = "  둘 다 v9 이상" if ca >= v9[1] and da >= v9[2] else ""
        log(f"    {cn + ' / ' + dn:<44}{joint:>8.4f}{ca:>7.2f}%{da:>7.1f}%{cost:>8.2f}{joint - v9[0]:>+9.4f}{goal}")
        rows.append({"종류": cn, "방향": dn, "joint": round(joint, 4), "종류정확도": round(ca, 2),
                     "방향5": round(da, 1), "연산량": round(cost, 2), "v9대비": round(joint - v9[0], 4)})
    log(f"    (v9 = up + b_inkd / up + dir5: {v9[0]:.4f}, 종류 {v9[1]:.2f}%, 방향 {v9[2]:.1f}%)")
    if not T.FAST_DEV_RUN:
        pd.DataFrame(rows).to_csv(engine.WORK / "goal2_results.csv", index=False)


def main():
    started = time.time()
    Q.FOLD = 0
    fit_df, val_df = Q.split()
    V.CACHE = engine.load_cache(V.config_v4(), "train")
    V.LOG_PATH = LOG_PATH
    G.LOG_PATH = LOG_PATH
    log("")
    log("=" * 96)
    log(f"목표 2라운드   {time.strftime('%Y-%m-%d %H:%M:%S')}   기준 방향 {BASE_DIR or '대조 그대로'} / "
        f"종류 {BASE_B or '대조 그대로'}   {EXPERIMENTS}")
    log("=" * 96)

    preds, mmac = {}, {"up": 36.94, "b_inkd": 33.21, "dir5": 28.79, "dir_gcc": 29.67}
    for name in ("dir5", "dir_gcc", "b_inkd", "up"):
        path = engine.WORK / f"{PREFIX}verify_{name}_pred.npz"
        if path.exists():
            preds[name] = dict(np.load(path, allow_pickle=False))
    for path in sorted(engine.WORK.glob(f"{PREFIX}goal_*_pred.npz")):
        name = path.stem[len(f"{PREFIX}goal_"):-len("_pred")]
        data = dict(np.load(path, allow_pickle=False))
        kind = "b" if name.startswith("b_") else "dir"
        s = dict(DEFAULT)
        s.update(G.SETTINGS.get(name, {}))
        mmac[name] = engine.count_mmac(G.build(kind, s["width"], s["freq_keep"]),
                                       (1 if kind == "b" else 5, 64, 201))
        preds[name] = {"c": data["c"]} if "c" in data else {"a": data["a"]}
        if "a_tta" in data:
            preds["dir_tta+T"] = {"a": data["a_tta"]}
            mmac["dir_tta+T"] = 2 * mmac[name]
    if T.FAST_DEV_RUN and "dir5" not in preds:
        for name in ("dir5", "b_inkd", "up"):
            kind = V.KINDS[name]
            teacher = V.insample_teacher(fit_df) if name == "b_inkd" else None
            model = V.train_model(name, kind, fit_df, 1, SEED, None, teacher)
            c, a = V.predict(model, kind, val_df)
            preds[name] = {k: v for k, v in (("c", c), ("a", a)) if v is not None}
    if not all(n in preds for n in ("dir5", "b_inkd", "up")):
        raise SystemExit("try_verify.py의 대조 예측(verify_dir5 / b_inkd / up)이 없다.")

    teacher = None
    names = list(EXPERIMENTS)
    base_dir = "dir5" if not BASE_DIR else (BASE_DIR_REUSE if BASE_DIR_REUSE in preds else "dir_base")
    base_b = "b_inkd" if not BASE_B else (BASE_B_REUSE if BASE_B_REUSE in preds else "b_base")
    names = ([base_dir] if base_dir == "dir_base" else []) + \
        ([base_b] if base_b == "b_base" else []) + names
    for name in names:
        kind, s = settings(name)
        mmac[name] = engine.count_mmac(build(kind, s), (1 if kind == "b" else 5, 64, 201))
        path = engine.WORK / f"{PREFIX}goal2_{name}_pred.npz"
        if path.exists():
            data = dict(np.load(path, allow_pickle=False))
            log(f"\n--- {name}: 이미 끝남, 저장된 결과 사용 ---")
        else:
            log(f"\n--- {name}: {s}  연산량 {mmac[name]:.2f} ---")
            t0 = time.time()
            if kind == "b" and teacher is None:
                teacher = V.insample_teacher(fit_df)
            model, kind, s = train(name, fit_df, teacher)
            data = {"c": G.predict(model, "b", val_df)} if kind == "b" else \
                {"a": G.predict(model, "dir", val_df)}
            np.savez(path, **data)
            log(f"  {name} 소요 {engine.format_seconds(time.time() - t0)}")
        preds[name] = data
    report(val_df, preds, mmac, base_dir, base_b)
    log(f"\n완료. 총 소요 {engine.format_seconds(time.time() - started)}")


if __name__ == "__main__":
    main()
