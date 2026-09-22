# ==============================================================================
#  소타(t06·T0-1) 방향 모델 그리드 서치 — 에폭 × 학습률 (+ 기대 적중 손실의 λ·σ)
#  ▶ 버튼을 누르면 된다. 약 9~10시간. 한 회차 끝날 때마다 결과표가 갱신·저장된다
#  중간에 끊어도 끝난 회차는 남아 있어 다시 누르면 이어서 돈다
# ==============================================================================
"""
[파일 역할]
    T0-1(Public 0.77036)의 방향 모델을 그대로 두고 **학습 설정만** 바꿔 fold 0에서 비교한다.
    종류 예측은 모든 회차에서 고정이라, 점수 차이는 전부 방향 모델 몫이다.
    (T0-1 = c27 종류 쌍 + DirectionAttnCNN 폭 0.95, mel128, 잡음·시간 밀기·뒤집기·가리기, soft CE σ1.2, 288에폭, 학습률 1.5e-3)

    회차 순서 (앞쪽이 중요한 것. 시간이 모자라 끊겨도 앞쪽 결과는 남는다)
      0단계  576에폭에서 기대 적중 손실 유무 (s12_hit vs s12=t06 그대로)          약 120분
      1단계  손실 λ·σ (288에폭)          : s12_hit05, s12_hit2, s09_hit                     약 90분
      2단계  학습률 (288에폭, s12_hit)    : 7.5e-4, 3e-3                                     약 60분
      3단계  576에폭 (학습률 3종 + 소타 손실) : s12_hit × {7.5e-4, 1.5e-3, 3e-3}, s12 × 1.5e-3   약 240분
      4단계  1152에폭 (s12_hit, 1.5e-3)   : 포화 지점 확인                                    약 120분
      5단계  재현 확인                    : 1~4단계 1등 설정을 시드 1017로 한 번 더           30~120분
    이미 끝난 것(3차 검증): s12·s12_hit 288에폭 학습률 1.5e-3, 시드 17 → 다시 돌지 않는다

[주요 함수/로직]
    RUNS    : (손실 변형, 에폭, 학습률, 시드) 목록. 위에서부터 차례로 돈다
    run_one : try_azloss의 학습 루프로 학습 → fold 0 예측 저장 (TTA 예측도 같이)
    report  : 끝난 회차 전부를 joint 순으로 정렬해 표로 남긴다 (out/grid_dir/results.csv)

[데이터 소스 / 의존성]
    try_azloss.py(DirectionAttnCNN, 손실, 학습·예측·채점), c8_repro.py, wavefast.py, gunwoo.py, engine.py
    종류 고정값: out/c8/stereo_fold0_pred.npz, out/c8/student_fold0_pred.npz
    출력: out/azloss/*.npz (회차별 예측), out/grid_dir/results.csv, 로그 out/grid_dir.log

[알려진 한계]
    - fold 0 하나, 시드 하나 기준이다. 같은 설정도 시드만 바꾸면 joint가 약 0.002 흔들린다.
      그래서 **기준(s12_hit 288에폭 1.5e-3)보다 +0.002 이상**이고 5단계 재현에서도 +쪽일 때만 바꾼다.
    - 로컬 채점용 종류 예측은 우리 c8 재현본이다(T0-1 종류 모델의 fold 예측은 없다).
      모든 회차에 똑같이 들어가므로 방향 설정끼리의 순위 비교에는 영향이 없다.
"""

# =============================================================================
# 여기만 바꾸면 됩니다
# =============================================================================
RUNS = [
    # (손실 변형, 에폭, 학습률, 시드)
    # 9/22: 소타가 t06(576에폭)으로 바뀌어, 576에서 기대 적중 손실이 먹히는지를 맨 앞에서 확인한다
    ("s12_hit",   576, 1.5e-3, 17),
    ("s12",       576, 1.5e-3, 17),     # 소타(t06) 설정 그대로
    ("s12_hit05", 288, 1.5e-3, 17),
    ("s12_hit2",  288, 1.5e-3, 17),
    ("s09_hit",   288, 1.5e-3, 17),
    ("s12_hit",   288, 7.5e-4, 17),
    ("s12_hit",   288, 3e-3,   17),
    ("s12_hit",   576, 7.5e-4, 17),
    ("s12_hit",   576, 3e-3,   17),
    ("s12_hit",  1152, 1.5e-3, 17),
]
REPLICATE_BEST = True       # 마지막에 1등 설정을 시드 1017로 한 번 더
WORKERS = 4
# =============================================================================

import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ["NOTEBOOK_NUM_WORKERS"] = str(WORKERS)

import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import engine  # noqa: E402
import gunwoo as T  # noqa: E402
import try_azloss as A  # noqa: E402
import wavefast as W  # noqa: E402

C = A.C
FOLD = 0
BASE = ("s12_hit", 288, 1.5e-3, 17)
SOTA = ("s12", 576, 1.5e-3, 17)       # t06 (Public 0.77353)
REPORT_DIR = engine.WORK / f"{C.PREFIX}grid_dir"
LOG_PATH = engine.WORK / f"{C.PREFIX}grid_dir.log"
MINUTES_PER_EPOCH = 30 / 288      # fold 0(9,600개) 실측: 288에폭 약 30분


def log(message=""):
    print(message, flush=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def path_of(variant, epochs, lr, seed):
    """3차 검증 파일(학습률 1.5e-3)은 그 이름 그대로 다시 쓴다."""
    lr_tag = "" if abs(lr - 1.5e-3) < 1e-12 else f"_lr{lr:g}"
    return A.OUT / f"{variant}_s{seed}_e{epochs}{lr_tag}_f{FOLD}.npz"


def label(run):
    variant, epochs, lr, seed = run
    return f"{variant} {epochs}ep lr{lr:.1e} s{seed}"


def run_one(run, fit, val, store):
    variant, epochs, lr, seed = run
    path = path_of(*run)
    if path.exists():
        log(f"\n--- {label(run)}: 이미 끝남 ---")
        return
    log(f"\n--- {label(run)}: 학습 {len(fit):,} / 채점 {len(val):,}  "
        f"(예상 {epochs * MINUTES_PER_EPOCH:.0f}분, 시작 {time.strftime('%H:%M')}) ---")
    t0 = time.time()
    model = A.train_one(variant, seed, fit, store, epochs=epochs, lr=lr)
    np.savez(path, prob=A.predict(model, val, store, False), prob_tta=A.predict(model, val, store, True))
    log(f"  소요 {engine.format_seconds(time.time() - t0)}")


def report(runs, val, class_names):
    rows = []
    for run in runs:
        path = path_of(*run)
        if not path.exists():
            continue
        score = A.evaluate(np.load(path)["prob"], val, class_names)
        variant, epochs, lr, seed = run
        rows.append({"variant": variant, "epochs": epochs, "lr": lr, "seed": seed, **score})
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    base = table[(table.variant == BASE[0]) & (table.epochs == BASE[1]) &
                 (np.isclose(table.lr, BASE[2])) & (table.seed == BASE[3])]
    base_joint = float(base["joint"].iloc[0]) if not base.empty else float("nan")
    table["vs_base"] = table["joint"] - base_joint
    sota = table[(table.variant == SOTA[0]) & (table.epochs == SOTA[1]) &
                 (np.isclose(table.lr, SOTA[2])) & (table.seed == SOTA[3])]
    table["vs_sota"] = table["joint"] - (float(sota["joint"].iloc[0]) if not sota.empty else float("nan"))
    table = table.sort_values("joint", ascending=False).reset_index(drop=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(REPORT_DIR / "results.csv", index=False)

    log("")
    log("=" * 96)
    log(f"  그리드 결과 {time.strftime('%m-%d %H:%M')}  (fold 0 {len(val):,}개, 1회 추론, 종류 고정)  "
        f"h1 = s12_hit 288ep ({base_joint:.4f}), t06 = s12 576ep")
    log("=" * 96)
    log(f"    {'순위':<4}{'손실':<11}{'에폭':>6}{'학습률':>9}{'시드':>6}{'joint':>9}{'±5°':>8}{'±10°':>8}"
        f"{'오차°':>7}{'외곽6':>8}{'h1 대비':>10}{'t06 대비':>10}")
    for i, row in table.iterrows():
        mark = "  ← 소타(t06) 설정" if (row.variant, row.epochs, row.seed) == (SOTA[0], SOTA[1], SOTA[3]) \
            and np.isclose(row.lr, SOTA[2]) else ""
        log(f"    {i + 1:<4}{row.variant:<11}{int(row.epochs):>6}{row.lr:>9.1e}{int(row.seed):>6}"
            f"{row.joint:>9.4f}{row.az5:>7.1f}%{row.az10:>7.1f}%{row.mae:>7.2f}{row.outer5:>7.1f}%"
            f"{row.vs_base:>+10.4f}{row.vs_sota:>+10.4f}{mark}")
    log("  판정: t06 대비 +0.002 이상이고 시드 1017 재현에서도 +쪽이면 채택. 그 아래는 시드 흔들림(약 0.002) 안이다.")
    return table


def main():
    started = time.time()
    frame, fold_of = C.fold_frames()
    fit = frame[fold_of != FOLD].reset_index(drop=True)
    val = frame[fold_of == FOLD].reset_index(drop=True)
    store = W.preload_waveforms(frame, T.train_audio, "train", log)
    stereo = np.load(C.OUT / f"stereo_fold{FOLD}_pred.npz")["prob"]
    student = np.load(C.OUT / f"student_fold{FOLD}_pred.npz")["prob"]
    class_names = engine.CLASS_NAMES[C.fuse(stereo, student, A.CLASS_WEIGHT).argmax(1)]

    runs = [BASE] + [r for r in RUNS if r != BASE] + [("s12", 288, 1.5e-3, 17)]
    todo = [r for r in runs if not path_of(*r).exists()]
    minutes = sum(r[1] * MINUTES_PER_EPOCH for r in todo)
    log("")
    log("=" * 96)
    log(f"소타 방향 모델 그리드   {time.strftime('%Y-%m-%d %H:%M:%S')}   장치 {T.DEVICE}")
    log(f"  남은 회차 {len(todo)}개, 예상 {minutes / 60:.1f}시간 (+ 재현 확인 1회)")
    log("=" * 96)

    for run in runs:
        run_one(run, fit, val, store)
        report(runs, val, class_names)

    if REPLICATE_BEST:
        table = report(runs, val, class_names)
        best = table[table.seed == 17].iloc[0]
        run = (best.variant, int(best.epochs), float(best.lr), 1017)
        log(f"\n  재현 확인: 1등 {label((run[0], run[1], run[2], 17))}을 시드 1017로 한 번 더")
        # 비교할 기준도 같은 시드로 있어야 한다 (s12_hit 288ep 시드 1017은 96ep 1차 실험에 없던 조건)
        extra = [run] if (run[0], run[1], run[2]) == BASE[:3] else [run, (BASE[0], BASE[1], BASE[2], 1017)]
        for item in extra:
            run_one(item, fit, val, store)
        report(runs + extra, val, class_names)

    log(f"\n완료. 총 소요 {engine.format_seconds(time.time() - started)}")


if __name__ == "__main__":
    main()
