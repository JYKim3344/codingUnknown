# ==============================================================================
#  v8 · v9 로컬 점수 (5-fold)  —  v7까지와 같은 방식으로 12,000개 전부를 채점한다
#  ▶ 버튼을 누르면 된다. 약 1시간 (fold 0은 빠른 선별 결과 재사용, fold 1~4 각 약 15분)
# ==============================================================================
"""
[파일 역할]
    v8과 v9 제출 구성을 5-fold로 다시 학습해 로컬 점수(OOF)를 잰다.
    v8부터 빠른 선별(fold 0 한 조각)로만 판단해서 5-fold 로컬 점수가 없었다. 그 빈칸을 채운다.
    제출 파일은 바꾸지 않는다(제출 모델은 이미 12,000개 전량으로 학습해 두었다).

    fold마다 (학습 9,600 / 채점 2,400) 제출 구성과 똑같이 학습한다.
      학생 B          : 선생 B 3개(시드 17·1017·2017 + fold 번호, 24에폭)의 학습 데이터 답으로 증류, 48에폭
                        시드 17 선생은 v5_nohand 5-fold 때 저장한 모델(cascadeB_nohand_fold{k}_model.pt)
      v4 업그레이드    : 48에폭, TTA 없음
      방향 전용 모델   : 폭 0.95배, 방향만 학습, 48에폭, TTA 없음
    v4는 v4 5-fold 때 저장한 예측(v4_fold{k}_pred.npz)을 쓴다. v5_nohand 로컬 0.8122도 이 예측으로 쟀다.

    채점하는 구성 (전부 같은 12,000개)
      v5_nohand : 종류 (v4 + B)            / 방향 v4
      v8        : 종류 (v4 + 학생 B)       / 방향 v4
      v9        : 종류 (v4 업그레이드 + 학생 B) / 방향 (v4 업그레이드 + 방향 전용 모델)
    덤으로 "방향·종류를 같이 배운 모델 vs 방향만 배운 모델"의 방향 정확도를 5-fold로 비교한다.

[주요 함수/로직]
    fold_preds : fold 하나의 학생 B · v4 업그레이드 · 방향 전용 예측 (저장본 있으면 건너뜀)
    report     : 세 구성의 OOF 점수, fold별 점수, 방향 비교 -> 로그 + out/oof_v8_v9.csv + results.csv

[데이터 소스 / 의존성]
    try_quick.py(학습 함수 재사용: run_distill, run_v4_like, split), try_cascade_b.py, engine.py, gunwoo.py
    out/v4_fold{k}_pred.npz, out/cascadeB_nohand_fold{k}_pred.npz, out/cascadeB_nohand_fold{k}_model.pt
    fold 0 재사용: out/quick_distill48_pred.npz, out/quick_v4up_notta48_pred.npz, out/quick_azslim48_pred.npz
    출력: out/oof_v89_fold{k}_pred.npz (이어하기용), out/oof_v8_v9.csv, out/oof_v8_v9_train.log

[알려진 한계]
    - v4 5-fold 예측은 fold마다 채점 점수가 가장 좋은 에폭을 골라 저장한 것이다(engine.py 방식).
      v4를 쓰는 v5_nohand·v8은 이 덕을 조금 보고, 마지막 에폭을 쓰는 v9 새 모델들은 못 본다.
      그래서 v9의 로컬 우위는 실제보다 약간 작게 나온다(보수적인 비교).
    - fold 하나가 도중에 멈추면 그 fold는 처음부터 다시 학습한다(끝난 fold는 건너뜀).
"""

# =============================================================================
# 여기만 바꾸면 됩니다
# =============================================================================
EPOCHS = 24        # 선생 B 에폭. 학생 B · v4 업그레이드 · 방향 전용은 2배(48)
WORKERS = 4
# =============================================================================

import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ["NOTEBOOK_NUM_WORKERS"] = str(WORKERS)

import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import engine  # noqa: E402
import gunwoo as T  # noqa: E402
import try_quick as Q  # noqa: E402

PREFIX = "smoke_" if T.FAST_DEV_RUN else ""
LOG_PATH = engine.WORK / f"{PREFIX}oof_v8_v9_train.log"
MMAC = {"v5_nohand": 95.95, "v8": 95.95, "v9": 98.94}


def log(message=""):
    print(message, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def use_fold(k):
    """try_quick의 학습 함수들이 fold k를 쓰게 한다 (시드도 5-fold 관례대로 17 + k)."""
    Q.FOLD = k
    Q.SEED = engine.SEED + k
    Q.PREFIX = f"{PREFIX}oof_fold{k}"
    Q.LOG_PATH = LOG_PATH
    Q.EPOCHS_RUN = 1 if T.FAST_DEV_RUN else EPOCHS
    return Q.split()


def fold_preds(k):
    fit_df, val_df = use_fold(k)
    path = engine.WORK / f"{PREFIX}oof_v89_fold{k}_pred.npz"
    if path.exists():
        log(f"\n--- fold {k}: 이미 끝남, 저장된 예측 사용 ---")
        return val_df, dict(np.load(path, allow_pickle=False))

    quick = {n: engine.WORK / f"quick_{n}_pred.npz" for n in ("distill48", "v4up_notta48", "azslim48")}
    if k == 0 and not T.FAST_DEV_RUN and all(p.exists() for p in quick.values()):
        log("\n--- fold 0: 빠른 선별(try_quick.py) 때 같은 조건으로 학습한 예측 재사용 ---")
        student = np.load(quick["distill48"])["student"]
        up = np.load(quick["v4up_notta48"])
        direction = np.load(quick["azslim48"])
        preds = {"student": student, "up_c": up["c"], "up_a": up["a"], "dir_a": direction["a"]}
    else:
        started = time.time()
        log(f"\n=== fold {k}: 학습 {len(fit_df)} / 채점 {len(val_df)} ===")
        student = Q.run_distill(fit_df, val_df, 2 * Q.EPOCHS_RUN)["student"]
        up = Q.run_v4_like("v4up_notta48", fit_df, val_df)
        direction = Q.run_v4_like("azslim48", fit_df, val_df)
        preds = {"student": student, "up_c": up["c"], "up_a": up["a"], "dir_a": direction["a"]}
        log(f"  fold {k} 소요 {engine.format_seconds(time.time() - started)}")
    np.savez(path, **preds)
    return val_df, preds


def stored(k, n):
    """v4 · B의 5-fold 저장 예측. 동작 확인 때는 크기가 안 맞아 균등 확률로 대신한다."""
    if T.FAST_DEV_RUN:
        return (np.full((n, len(T.SOUND_CLASSES)), 1 / len(T.SOUND_CLASSES)),
                np.full((n, len(T.AZIMUTHS)), 1 / len(T.AZIMUTHS)),
                np.full((n, len(T.SOUND_CLASSES)), 1 / len(T.SOUND_CLASSES)))
    v4 = np.load(engine.WORK / f"v4_fold{k}_pred.npz")
    b = np.load(engine.WORK / f"cascadeB_nohand_fold{k}_pred.npz")
    return v4["val_class"], v4["val_az"], b["s2c"]


def measures(tc, ta, class_prob, az_prob):
    err = np.abs(engine.AZ[az_prob.argmax(1)] - ta)
    return {"joint": engine.score(tc, ta, class_prob, az_prob),
            "acc": (engine.CLASS_NAMES[class_prob.argmax(1)] == tc).mean() * 100,
            "az5": (err <= 5).mean() * 100, "az10": (err <= 10).mean() * 100}


def report(parts):
    cat = {key: np.concatenate([p[key] for p in parts]) for key in parts[0] if key != "fold"}
    tc, ta = cat["tc"], cat["ta"]
    combos = {
        "v5_nohand": ((cat["v4c"] + cat["b"]) / 2, cat["v4a"]),
        "v8": ((cat["v4c"] + cat["student"]) / 2, cat["v4a"]),
        "v9": ((cat["up_c"] + cat["student"]) / 2, (cat["up_a"] + cat["dir_a"]) / 2),
    }
    rows = []
    log("")
    log("=" * 92)
    log(f"  v8 · v9 로컬 점수 (5-fold, {len(tc):,}개)   리더보드: v5_nohand 0.73580 / v8 0.73651 / v9 0.74748")
    log("=" * 92)
    log(f"  {'구성':<11}{'OOF':>8}{'종류':>9}{'방향±5°':>9}{'±10°':>8}{'v5_nohand 대비':>16}"
        + "".join(f"{'f' + str(k):>8}" for k in range(len(parts))) + f"{'편차':>8}")
    base = None
    for name, (c, a) in combos.items():
        m = measures(tc, ta, c, a)
        per_fold = [measures(p["tc"], p["ta"], *(
            ((p["v4c"] + p["b"]) / 2, p["v4a"]) if name == "v5_nohand" else
            ((p["v4c"] + p["student"]) / 2, p["v4a"]) if name == "v8" else
            ((p["up_c"] + p["student"]) / 2, (p["up_a"] + p["dir_a"]) / 2)))["joint"] for p in parts]
        spread = max(per_fold) - min(per_fold)
        base = m["joint"] if base is None else base
        delta = m["joint"] - base
        log(f"  {name:<11}{m['joint']:>8.4f}{m['acc']:>8.2f}%{m['az5']:>8.1f}%{m['az10']:>7.1f}%"
            f"{delta:>+16.4f}" + "".join(f"{s:>8.4f}" for s in per_fold) + f"{spread:>8.4f}")
        rows.append({"exp": f"{name} (5-fold 재확인)" if name == "v5_nohand" else name,
                     "oof": round(m["joint"], 4), "기준": "v4+cascadeB_nohand",
                     "기준대비": round(delta, 4),
                     "판정": "기준" if name == "v5_nohand" else
                     ("개선" if delta >= engine.NOISE_FLOOR else "판별 불가 (노이즈 안)"),
                     "클래스정확도": round(m["acc"], 2), "총MMAC": MMAC[name],
                     "에폭": 24 if name == "v5_nohand" else 48, "추가채널": "-",
                     "파라미터": {"v5_nohand": 286954, "v8": 286954, "v9": 497419}[name],
                     "폴드편차": round(spread, 4), "시각": time.strftime("%Y-%m-%d %H:%M"),
                     "설명": {"v5_nohand": "v4 + B (비교 기준)",
                            "v8": "v4(TTA) + 지식 증류 학생 B 48에폭",
                            "v9": "종류 (v4 업그레이드 + 학생 B) / 방향 (v4 업그레이드 + 방향 전용), TTA 없음"}[name]})
    log(f"    판정 기준: 로컬 차이 {engine.NOISE_FLOOR}(측정 노이즈) 이상이면 개선.")

    log("")
    log(f"  방향만 비교: 종류·방향을 같이 배운 모델 vs 방향만 배운 모델 (각자 혼자, {len(ta):,}개)")
    for label, a in (("v4 (같이 배움, TTA, 24에폭)", cat["v4a"]),
                     ("v4 업그레이드 (같이 배움, 1회, 48에폭)", cat["up_a"]),
                     ("방향 전용 (방향만, 1회, 48에폭, 폭 0.95)", cat["dir_a"]),
                     ("v9 방향 (업그레이드 + 방향 전용 평균)", (cat["up_a"] + cat["dir_a"]) / 2)):
        err = np.abs(engine.AZ[a.argmax(1)] - ta)
        log(f"    {label:<40} ±5° {(err <= 5).mean() * 100:5.1f}%   ±10° {(err <= 10).mean() * 100:5.1f}%"
            f"   ±20° {(err <= 20).mean() * 100:5.1f}%")

    if not T.FAST_DEV_RUN:
        table = pd.DataFrame(rows)
        table.to_csv(engine.WORK / "oof_v8_v9.csv", index=False)
        previous = pd.read_csv(engine.RESULTS_PATH)
        merged = pd.concat([previous[~previous["exp"].isin(table["exp"])], table], ignore_index=True)
        merged.to_csv(engine.RESULTS_PATH, index=False)
        log(f"\n  기록: out/oof_v8_v9.csv, results.csv에 v8 · v9 줄 추가")


def main():
    started = time.time()
    log("")
    log("=" * 92)
    log(f"v8 · v9 5-fold 로컬 점수   {time.strftime('%Y-%m-%d %H:%M:%S')}   장치 {T.DEVICE}")
    log("=" * 92)
    parts = []
    for k in range(engine.N_SPLITS):
        val_df, preds = fold_preds(k)
        v4c, v4a, b = stored(k, len(val_df))
        parts.append({"fold": k, "tc": val_df["sound_class"].astype(str).to_numpy(),
                      "ta": val_df["azimuth"].astype(int).to_numpy(),
                      "v4c": v4c, "v4a": v4a, "b": b, **preds})
    report(parts)
    log(f"\n완료. 총 소요 {engine.format_seconds(time.time() - started)}")


if __name__ == "__main__":
    main()
