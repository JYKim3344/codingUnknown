# ==============================================================================
#  목표: 소리 종류·방향 정확도를 둘 다 v9보다 올리기 — 1단계 후보 거르기
#  ▶ 버튼을 누르면 된다. 전부 약 50분 (fold 0 한 조각: 학습 9,600 / 채점 2,400)
#  결과 (9/15)  시간 밀기 +4.00%p (종류 86.12 -> 90.12%) 통과. 가리기 한 번 더 +1.21, 96에폭 +1.17.
#               방향 후보는 혼자 오른 것 없음. 조합 1위 B(시간 밀기) / 방향 전용 + GCC 방향 전용 0.8708
# ==============================================================================
"""
[파일 역할]
    방향 쪽 후보 6개와 소리 종류 쪽 후보 4개를 한 조각(fold 0)으로 거르고,
    연산량 100 안에서 만들 수 있는 조합(v10 후보)을 점수순으로 보여준다.

    비교 기준 (try_verify.py에서 같은 방식·같은 시드로 학습해 둔 예측을 그대로 쓴다)
      방향 대조 dir5   : 방향 전용(폭 0.95, 5채널, σ 1.2, 48에폭, TTA 없음)  ±5° 92.0%
      종류 대조 b_inkd : 학생 B(지금 방식 증류, 48에폭)                       종류 86.1%
      v9 구성          : (v4 업그레이드 + 학생 B) / (v4 업그레이드 + dir5)    0.8335

    후보 (대조와 딱 하나만 다르다. 시드도 같다)
      방향  dir_tta   : dir5와 같은 설정으로 다시 학습 -> 좌우 뒤집어 한 번 더 보기(TTA) 결과도 저장
            dir_seed2 : 시드만 다른 방향 전용 (두 번째 모델로 평균할 재료)
            dir_fk4   : 마지막 풀링에서 주파수축을 4대역으로 남긴다 (저음=위상차, 고음=크기차가 섞이지 않게)
            dir_s08 / dir_s16 : 방향 부분 점수의 폭 σ 1.2 -> 0.8 / 1.6 칸
            dir_w10   : 폭 0.95 -> 1.0 (원래 크기, 31.37 MMAC)
      종류  b_mix     : 학생 B에 Mixup (두 소리를 섞고 정답·선생 답도 같은 비율로 섞음)
            b_ep96    : 학생 B 96에폭
            b_mask2   : 시간·주파수 가리기를 한 번 더
            b_roll    : 시간축으로 무작위로 돌려 시작 위치를 바꾼다 (소리를 망가뜨리지 않는 증강)

    판정 (한 조각이라 흔들림이 있다)
      모델 혼자: 방향은 ±5° +1%p, 종류는 +1%p 이상이면 유망
      조합: v9 구성(0.8335)보다 높고, 종류·방향 정확도가 둘 다 v9 이상인 것이 목표

[주요 함수/로직]
    GoalDataset : try_verify.VerifyDataset + 시간 밀기 / 가리기 한 번 더
    train       : 후보별 학습 (B는 지금 방식 증류, 방향은 Soft CE σ 선택, Mixup 선택)
    predict     : 확률 (방향은 TTA 선택)
    report      : 후보별 정확도 + 연산량 100 미만 조합을 전부 만들어 점수순 상위 표시

[데이터 소스 / 의존성]
    try_verify.py(데이터셋·예측·선생 답), engine.py, gunwoo.py, try_cascade_b.py
    out/verify_dir5_pred.npz, out/verify_b_inkd_pred.npz, out/verify_up_pred.npz, out/verify_dir_gcc_pred.npz
    출력: out/goal_{이름}_pred.npz (끝난 것은 건너뜀), out/goal_train.log, out/goal_results.csv

[알려진 한계]
    - 한 조각(2,400개)에서 여러 조합을 보고 고르면 운 좋은 조합이 위로 올라온다. 상위 조합은 5-fold나 리더보드로 다시 확인한다.
    - 시간 밀기는 특징을 원형으로 돌리는 것이라 끝과 처음이 붙는 이음매가 생긴다.
    - Mixup은 5채널 대신 모노 입력을 섞는다(B는 모노만 본다).
"""

# =============================================================================
# 여기만 바꾸면 됩니다
# =============================================================================
EXPERIMENTS = ["dir_tta", "dir_seed2", "dir_fk4", "dir_s08", "dir_s16", "dir_w10",
               "b_mix", "b_ep96", "b_mask2", "b_roll"]
WORKERS = 4
EPOCHS = 48
MIXUP_ALPHA = 0.4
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
import try_quick as Q  # noqa: E402
import try_verify as V  # noqa: E402

PREFIX = "smoke_" if T.FAST_DEV_RUN else ""
LOG_PATH = engine.WORK / f"{PREFIX}goal_train.log"
SEED = engine.SEED
MIRROR = torch.as_tensor(T.MIRROR_IDX)
SETTINGS = {
    "dir_tta": dict(kind="dir"), "dir_seed2": dict(kind="dir", seed_shift=1),
    "dir_fk4": dict(kind="dir", freq_keep=4), "dir_s08": dict(kind="dir", sigma=0.8),
    "dir_s16": dict(kind="dir", sigma=1.6), "dir_w10": dict(kind="dir", width=1.0),
    "b_mix": dict(kind="b", mixup=True), "b_ep96": dict(kind="b", epochs=96),
    "b_mask2": dict(kind="b", mask2=True), "b_roll": dict(kind="b", roll=True),
}


def log(message=""):
    print(message, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def channels(width):
    return tuple(int(round(c * width)) for c in T.DEFAULT_CHANNELS)


def build(kind, width=0.95, freq_keep=1):
    if kind == "b":
        return B.MonoTCN(0)
    return engine.SpatialCNN(5, channels(width), freq_keep, None)


class GoalDataset(V.VerifyDataset):
    """VerifyDataset(좌우 뒤집기 + 가리기 + 선생 답) 뒤에 시간 밀기 / 가리기 한 번 더."""

    def __init__(self, frame, augment, cache, teacher=None, roll=False, mask2=False):
        super().__init__(frame, augment, cache, None, teacher)
        self.roll, self.mask2 = roll, mask2

    def __getitem__(self, index):
        item = super().__getitem__(index)
        if self.augment and (self.roll or self.mask2):
            x = item["features"]
            if self.roll:
                x = torch.roll(x, random.randint(0, x.shape[-1] - 1), dims=-1)
            if self.mask2:
                x = T.apply_time_frequency_mask(x)
            item["features"] = x
        return item


def train(name, fit_df, teacher):
    s = dict(kind="dir", width=0.95, freq_keep=1, sigma=1.2, epochs=EPOCHS, seed_shift=0,
             mixup=False, roll=False, mask2=False)
    s.update(SETTINGS[name])
    epochs = 1 if T.FAST_DEV_RUN else s["epochs"]
    seed = SEED + 1000 * s["seed_shift"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = build(s["kind"], s["width"], s["freq_keep"]).to(T.DEVICE)
    use_kd = s["kind"] == "b"
    generator = torch.Generator()
    loader = DataLoader(GoalDataset(fit_df, True, V.CACHE, teacher if use_kd else None,
                                    s["roll"], s["mask2"]),
                        shuffle=True, generator=generator, **engine.LOADER_OPTS)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    ce = nn.CrossEntropyLoss()
    az_loss = T.SoftAzimuthCELoss(azimuths=T.AZIMUTHS, sigma=s["sigma"])
    beta = torch.distributions.Beta(torch.tensor(MIXUP_ALPHA), torch.tensor(MIXUP_ALPHA))
    for epoch in range(1, epochs + 1):
        generator.manual_seed(seed * 1000 + epoch)
        model.train()
        total, count = 0.0, 0
        for batch in loader:
            x = batch["features"].to(T.DEVICE, non_blocking=True)
            if s["kind"] == "dir":
                _, a = model(x)
                loss = az_loss(a, batch["azimuth_idx"].to(T.DEVICE))
            else:
                y = batch["class_idx"].to(T.DEVICE)
                t = batch["t_class"].to(T.DEVICE)
                mono = B.to_mono(x)
                if s["mixup"]:
                    lam = float(beta.sample())
                    perm = torch.randperm(len(mono), device=mono.device)
                    c = model(lam * mono + (1 - lam) * mono[perm])
                    hard = lam * ce(c, y) + (1 - lam) * ce(c, y[perm])
                    loss = V.blend(hard, c, lam * t + (1 - lam) * t[perm], True)
                else:
                    c = model(mono)
                    loss = V.blend(ce(c, y), c, t, True)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach()) * len(x)
            count += len(x)
        scheduler.step()
        if epoch % 12 == 0 or epoch == epochs:
            log(f"  [{name}] epoch {epoch:02d}/{epochs}  loss={total / count:.4f}")
    return model, s


def predict(model, kind, frame, tta=False):
    loader = DataLoader(V.VerifyDataset(frame, False, V.CACHE), shuffle=False, **engine.LOADER_OPTS)
    model.eval()
    out = []
    with torch.inference_mode():
        for batch in loader:
            x = batch["features"].to(T.DEVICE)
            if kind == "b":
                out.append(torch.softmax(model(B.to_mono(x)), -1).cpu().numpy())
                continue
            a = torch.softmax(model(x)[1], -1)
            if tta:
                a = (a + torch.softmax(model(T.mirror_features(x))[1], -1)[:, MIRROR.to(a.device)]) / 2
            out.append(a.cpu().numpy())
    return np.concatenate(out)


# -----------------------------------------------------------------------------
def acc_class(val_df, c):
    return (engine.CLASS_NAMES[c.argmax(1)] == val_df["sound_class"].astype(str).to_numpy()).mean() * 100


def acc_dir(val_df, a, tol=5):
    return (np.abs(engine.AZ[a.argmax(1)] - val_df["azimuth"].astype(int).to_numpy()) <= tol).mean() * 100


def report(val_df, preds, mmac):
    tc = val_df["sound_class"].astype(str).to_numpy()
    ta = val_df["azimuth"].astype(int).to_numpy()
    log("")
    log("=" * 96)
    log(f"  목표 1단계 — fold 0 (채점 {len(val_df):,}개). 목표: 종류·방향 둘 다 v9 이상 (최종 95%)")
    log("=" * 96)
    log("  방향 후보 (혼자)                ±5°     ±10°   dir5 대비   연산량")
    base5 = acc_dir(val_df, preds["dir5"]["a"])
    for name in ["dir5", "dir_gcc"] + [n for n in EXPERIMENTS if n.startswith("dir")] + \
            (["dir_tta+T"] if "dir_tta+T" in preds else []):
        if name not in preds:
            continue
        a = preds[name]["a"]
        log(f"    {name:<26}{acc_dir(val_df, a):>7.1f}%{acc_dir(val_df, a, 10):>8.1f}%"
            f"{acc_dir(val_df, a) - base5:>+10.1f}{mmac[name]:>10.2f}")
    log("  종류 후보 (혼자)                종류     b_inkd 대비")
    base_c = acc_class(val_df, preds["b_inkd"]["c"])
    for name in ["b_inkd"] + [n for n in EXPERIMENTS if n.startswith("b_")]:
        if name in preds:
            c = preds[name]["c"]
            log(f"    {name:<26}{acc_class(val_df, c):>7.2f}%{acc_class(val_df, c) - base_c:>+12.2f}")

    # 조합: 종류 = (업그레이드 + B*) 또는 B*, 방향 = 방향 모델 1~2개 (+업그레이드)
    b_names = [n for n in ["b_inkd"] + [e for e in EXPERIMENTS if e.startswith("b_")] if n in preds]
    d_names = [n for n in ["dir5", "dir_gcc", "dir_tta+T"] + [e for e in EXPERIMENTS if e.startswith("dir")]
               if n in preds and n != "dir_tta"]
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
                        combos.append((engine.score(tc, ta, c, a), acc_class(val_df, c), acc_dir(val_df, a),
                                       cost, " + ".join(class_models), " + ".join(dir_models)))
    v9 = next(x for x in combos if x[4] == "up + b_inkd" and x[5] == "up + dir5")
    log("")
    log(f"  조합 상위 {TOP_COMBOS}개 (연산량 100 미만)          joint    종류    방향±5°  연산량   v9 대비  목표")
    rows = []
    for joint, ca, da, cost, cn, dn in sorted(combos, reverse=True)[:TOP_COMBOS]:
        goal = "둘 다 v9 이상" if ca >= v9[1] and da >= v9[2] else ""
        log(f"    {cn + ' / ' + dn:<40}{joint:>8.4f}{ca:>7.2f}%{da:>8.1f}%{cost:>8.2f}{joint - v9[0]:>+9.4f}  {goal}")
        rows.append({"종류": cn, "방향": dn, "joint": round(joint, 4), "종류정확도": round(ca, 2),
                     "방향5": round(da, 1), "연산량": round(cost, 2), "v9대비": round(joint - v9[0], 4)})
    log(f"    (기준 v9 = up + b_inkd / up + dir5: {v9[0]:.4f}, 종류 {v9[1]:.2f}%, 방향 {v9[2]:.1f}%)")
    log("    주의: 한 조각에서 여러 조합 중 고른 것이라 상위권에는 운이 섞인다. 후보는 5-fold로 다시 확인한다.")
    if not T.FAST_DEV_RUN:
        pd.DataFrame(rows).to_csv(engine.WORK / "goal_results.csv", index=False)


def main():
    started = time.time()
    Q.FOLD = 0
    fit_df, val_df = Q.split()
    V.CACHE = engine.load_cache(V.config_v4(), "train")
    V.LOG_PATH = LOG_PATH
    log("")
    log("=" * 96)
    log(f"목표 1단계 후보 거르기   {time.strftime('%Y-%m-%d %H:%M:%S')}   {EXPERIMENTS}")
    log("=" * 96)

    preds = {}
    for name in ("dir5", "dir_gcc", "b_inkd", "up"):
        path = engine.WORK / f"{PREFIX}verify_{name}_pred.npz"
        if path.exists():
            preds[name] = dict(np.load(path, allow_pickle=False))
        elif T.FAST_DEV_RUN:
            kind = V.KINDS[name]
            teacher = V.insample_teacher(fit_df) if name == "b_inkd" else None
            model = V.train_model(name, kind, fit_df, 1, SEED, None, teacher)
            c, a = V.predict(model, kind, val_df)
            preds[name] = {k: v for k, v in (("c", c), ("a", a)) if v is not None}
        elif name != "dir_gcc":
            raise SystemExit(f"{path.name}이 없다. try_verify.py를 먼저 돌려라.")
    mmac = {"up": 36.94, "b_inkd": 33.21, "dir5": 28.79, "dir_gcc": 29.67}

    teacher = None
    for name in EXPERIMENTS:
        s = dict(kind="dir", width=0.95, freq_keep=1)
        s.update(SETTINGS[name])
        cost = engine.count_mmac(build(s["kind"], s["width"], s["freq_keep"]),
                                 (1 if s["kind"] == "b" else 5, 64, 201))
        mmac[name] = cost
        if name == "dir_tta":
            mmac["dir_tta+T"] = 2 * cost
        path = engine.WORK / f"{PREFIX}goal_{name}_pred.npz"
        if path.exists():
            data = dict(np.load(path, allow_pickle=False))
            log(f"\n--- {name}: 이미 끝남, 저장된 결과 사용 ---")
        else:
            log(f"\n--- {name}: {SETTINGS[name]}  연산량 {cost:.2f} ---")
            t0 = time.time()
            if s["kind"] == "b" and teacher is None:
                teacher = V.insample_teacher(fit_df)
            model, s = train(name, fit_df, teacher)
            if s["kind"] == "b":
                data = {"c": predict(model, "b", val_df)}
            else:
                data = {"a": predict(model, "dir", val_df)}
                if name == "dir_tta":
                    data["a_tta"] = predict(model, "dir", val_df, tta=True)
            np.savez(path, **data)
            log(f"  {name} 소요 {engine.format_seconds(time.time() - t0)}")
        preds[name] = {"c": data["c"]} if "c" in data else {"a": data["a"]}
        if "a_tta" in data:
            preds["dir_tta+T"] = {"a": data["a_tta"]}
    report(val_df, preds, mmac)
    log(f"\n완료. 총 소요 {engine.format_seconds(time.time() - started)}")


if __name__ == "__main__":
    main()
