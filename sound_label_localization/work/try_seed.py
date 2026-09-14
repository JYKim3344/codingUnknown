# ==============================================================================
#  재학습 흔들림 재기  —  v5_nohand를 "학습 운"만 바꿔 다시 만든다
#  설정·데이터·구조는 v5_nohand와 똑같고, B의 학습 시드만 다르다
# ==============================================================================
"""
[파일 역할]
    같은 설정으로 다시 학습하기만 해도 리더보드 점수가 얼마나 흔들리는지 잰다.
    **▶ 버튼을 누르면 된다.**

    왜 필요한가
      지금까지 리더보드로 여러 번 결정을 내렸다.
        v5 -> v5_nohand      +0.0149  (손 특징을 빼니 올랐다)
        v5_nohand -> v5_noise  −0.0121  (잡음 학습은 손해였다)
      그런데 리더보드 점수에는 두 가지 운이 섞인다.
        ① 표본 운   Public LB는 test의 20%(1,000개)만으로 매긴다. (우리 추정 ±0.008)
        ② 학습 운   B는 같은 설정으로 다시 학습하면 답의 약 15%가 바뀐다. 이게 1,000개 위에서
                    점수를 얼마나 움직이는지는 아직 모른다.
      ②가 크다면 위의 결정들도 운이었을 수 있다. 그래서 "아무것도 안 바꾸고 다시 학습만 한"
      제출본을 하나 내서, 그 점수 차이로 ②의 크기를 잰다.

    바꾸는 것: B의 학습 시드 하나 (17 -> 1017). v4는 같은 모델(out/v4_full_model.pt)을 그대로 쓴다.
    그래서 원래 v5_nohand와의 점수 차이는 **B를 다시 학습한 것만의 효과**다.

    모드
      submit  : 시드만 바꾼 B를 12,000개 전량으로 학습 -> out/v5_nohand_s2_submission.csv (약 3분)
                원래 v5_nohand 제출본과 답이 몇 % 같은지도 보여준다. 이걸 제출해서 0.73580과 비교한다.
      measure : (선택) 5겹 교차검증도 시드만 바꿔 다시 한다 (약 13분). 로컬에서
                "다시 학습만으로 1,000개 표본 점수가 얼마나 흔들리나"를 추정해 리더보드 결과와 맞춰본다.

    결과 읽는 법 (submit 후 리더보드 점수 = S)
      |S − 0.73580| 이 0.005 이하  -> 학습 운은 작다. 지금까지의 리더보드 차이(0.012~0.015)는 진짜다.
      |S − 0.73580| 이 0.010 이상  -> 학습 운이 크다. 0.01대 차이로 내린 결정은 다시 봐야 한다.
      그 사이                        -> 애매. measure 결과와 함께 판단한다.

[주요 함수/로직]
    try_cascade_b.run_submit(seed=...)          : 시드만 바꾼 B + 같은 v4로 제출본
    try_cascade_b.main(use_hand=False, seed_shift=1) : 시드만 바꾼 5겹 (결과 이름 cascadeB_nohand_s2)
    compare_submissions / compare_oof            : 원래 v5_nohand와 비교

[데이터 소스 / 의존성]
    try_cascade_b.py, engine.py, gunwoo.py, out/v4_full_model.pt, out/v5_nohand_submission.csv,
    out/v4_fold{k}_pred.npz, out/cascadeB_nohand_fold{k}_pred.npz
    출력: out/v5_nohand_s2_submission.csv, out/v5_nohand_s2_B_full_model.pt,
          (measure) out/cascadeB_nohand_s2_fold{k}_pred.npz, results.csv 에 "v4+cascadeB_nohand_s2"

[알려진 한계]
    - 시드 1개만 더 재는 것이라 흔들림의 크기를 대략만 안다. 정확히 알려면 여러 번 해야 하지만
      제출 기회를 너무 많이 쓴다.
    - v4의 학습 운은 재지 않는다(v4는 같은 모델을 쓴다).
    - 이 제출본은 점수를 올리려는 것이 아니다. 최종 제출 후보로 고르지 않는다.
"""

# =============================================================================
# 여기만 바꾸면 됩니다
# =============================================================================
MODE = "submit"    # "submit"  = 시드만 바꾼 제출본 만들기 (약 3분)  <- 먼저 이것
                   # "measure" = 시드만 바꾼 5겹 교차검증 (약 13분, 선택)
SEED_SHIFT = 1     # 1이면 시드 17 -> 1017. 이름에 _s2가 붙는다
WORKERS = 4
# =============================================================================

import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ["NOTEBOOK_NUM_WORKERS"] = str(WORKERS)

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import engine  # noqa: E402
import gunwoo as T  # noqa: E402
import try_cascade_b as B  # noqa: E402

NAME = f"v5_nohand_s{SEED_SHIFT + 1}"
ORIGINAL_LB = 0.73580


def compare_submissions():
    prefix = "smoke_" if T.FAST_DEV_RUN else ""
    new = pd.read_csv(engine.WORK / f"{prefix}{NAME}_submission.csv")
    old_path = engine.WORK / "v5_nohand_submission.csv"
    if not old_path.exists():
        return
    old = pd.read_csv(old_path).set_index("id").loc[new["id"]].reset_index()
    same_class = (old["sound_class"] == new["sound_class"]).mean()
    same_az = (old["azimuth"] == new["azimuth"]).mean()
    B.log("")
    B.log(f"  원래 v5_nohand 제출본과 비교")
    B.log(f"    소리 종류 답 일치율 {same_class * 100:.1f}%   (B만 다시 학습했으므로 방향은 "
          f"{same_az * 100:.1f}% 일치해야 정상)")
    B.log(f"    이 파일을 제출해서 {ORIGINAL_LB}와 비교한다. 차이 = 학습 운의 크기.")


def compare_oof():
    frame = T.train.reset_index(drop=True)
    fold_of = engine.kfold_split(frame, engine.N_SPLITS, engine.SEED)
    tc, ta, v4c, v4a, b1, b2 = [], [], [], [], [], []
    for k in range(engine.N_SPLITS):
        val = frame[fold_of == k]
        v4 = np.load(engine.WORK / f"v4_fold{k}_pred.npz")
        tc += val["sound_class"].tolist()
        ta.append(val["azimuth"].to_numpy())
        v4c.append(v4["val_class"])
        v4a.append(v4["val_az"])
        b1.append(np.load(engine.WORK / f"cascadeB_nohand_fold{k}_pred.npz")["s2c"])
        b2.append(np.load(engine.WORK / f"cascadeB_nohand_s{SEED_SHIFT + 1}_fold{k}_pred.npz")["s2c"])
    tc, ta = np.asarray(tc), np.concatenate(ta)
    v4c, v4a = np.concatenate(v4c), np.concatenate(v4a)
    first, second = (v4c + np.concatenate(b1)) / 2, (v4c + np.concatenate(b2)) / 2

    s1 = engine.score(tc, ta, first, v4a)
    s2 = engine.score(tc, ta, second, v4a)
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(400):
        pick = rng.choice(len(tc), 1000, replace=False)
        diffs.append(engine.score(tc[pick], ta[pick], second[pick], v4a[pick])
                     - engine.score(tc[pick], ta[pick], first[pick], v4a[pick]))
    diffs = np.asarray(diffs)
    B.log("")
    B.log("=" * 86)
    B.log("  재학습 흔들림 — 로컬 12,000개 (결합은 v5와 같이 모든 샘플 평균)")
    B.log("=" * 86)
    B.log(f"  원래 시드   {s1:.4f}")
    B.log(f"  바꾼 시드   {s2:.4f}   차이 {s2 - s1:+.4f}")
    B.log(f"  최종 답 일치율 {(first.argmax(1) == second.argmax(1)).mean() * 100:.1f}%")
    B.log(f"  1,000개만 뽑아 채점하면 두 제출의 차이가 흔들리는 폭: 표준편차 {diffs.std():.4f}")
    B.log(f"    (Public LB와 같은 크기. 리더보드에서 이 폭의 2배를 넘는 차이만 믿는다)")


if __name__ == "__main__":
    if MODE == "submit":
        B.run_submit(NAME, use_hand=False, seed=engine.SEED + 1000 * SEED_SHIFT)
        compare_submissions()
    elif MODE == "measure":
        B.main(use_hand=False, seed_shift=SEED_SHIFT)
        if not T.FAST_DEV_RUN:
            compare_oof()
    else:
        raise SystemExit(f"모르는 모드: {MODE}. submit 또는 measure")
