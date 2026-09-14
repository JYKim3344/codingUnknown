# ==============================================================================
#  v7 후보 — 배경음 섞기로 학습한 v4와 B                              [불채택]
#  리더보드  0.71440   (v5_nohand 0.73580보다 −0.0214. 배경음 섞기는 test에 안 맞았다)
#  연산량    95.95 MMAC  (구조는 v5_nohand와 같다. 학습 데이터만 다르다)
# ==============================================================================
"""
[파일 역할]
    배경음 섞기(try_bgmix.py)로 학습한 모델의 제출본을 **두 개** 만든다. ▶ 버튼을 누르면 된다.

        v5_bgmixB = [v4]              + [B, 배경음 섞어 학습]     -> B의 효과만 본다
        v7        = [v4, 배경음 섞어]  + [B, 배경음 섞어 학습]     -> 둘 다

    두 제출본은 같은 B를 쓴다(두 번째는 첫 번째의 B를 재사용). 그래서
      v5_nohand -> v5_bgmixB 차이 = B에 배경음 학습의 효과
      v5_bgmixB -> v7        차이 = v4에 배경음 학습의 효과
    가 따로 나온다. 리더보드에서 0.01 이상 차이만 믿는다(학습 운 약 0.004, 표본 운 약 0.008).

    만드는 순서
      1) 배경음 복사본이 없으면 만든다 (try_bgmix.py와 같은 파일, 약 5분)
      2) 배경음 v4를 12,000개 전량으로 학습 -> out/v4_bgmix_full_model.pt (약 4분, 있으면 건너뜀)
      3) 배경음 B 전량 학습 + 원래 v4 -> out/v5_bgmixB_submission.csv (약 3분)
      4) 배경음 v4 + 3)의 B 재사용 -> out/v7_submission.csv (몇 초)

[주요 함수/로직]
    try_bgmix.build_bgmix_copies, engine.run("v4+bgmix", "submit"), try_cascade_b.run_submit

[데이터 소스 / 의존성]
    engine.py, try_cascade_b.py, try_bgmix.py, gunwoo.py, out/v4_full_model.pt
    출력: out/v5_bgmixB_submission.csv, out/v7_submission.csv, out/v4_bgmix_full_model.pt,
          out/v5_bgmixB_B_full_model.pt, out/v7_B_full_model.pt

[알려진 한계]
    - 로컬 점수로는 효과를 판단할 수 없다(test 조건을 반영하지 못함). 리더보드로 판정한다.
    - v7이라는 이름은 후보다. 리더보드에서 v5_nohand보다 확실히(0.01 이상) 높지 않으면 승격하지 않는다.
"""

# =============================================================================
# 여기만 바꾸면 됩니다
# =============================================================================
WORKERS = 4
# =============================================================================

import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ["NOTEBOOK_NUM_WORKERS"] = str(WORKERS)

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import engine  # noqa: E402
import gunwoo as T  # noqa: E402
import try_bgmix  # noqa: E402
import try_cascade_b as B  # noqa: E402

EXP = "v4+bgmix"


def submit():
    frame = T.train.reset_index(drop=True)
    if T.FAST_DEV_RUN:
        frame = frame.groupby(["sound_class", "azimuth"], sort=True).head(engine.N_SPLITS)
    B.configure(use_hand=False, b_data=EXP)
    try_bgmix.build_bgmix_copies(frame)                          # 있으면 건너뜀

    prefix = "smoke_" if T.FAST_DEV_RUN else ""
    if not (engine.WORK / f"{prefix}v4_bgmix_full_model.pt").exists():
        engine.run(EXP, mode="submit")                           # 배경음 v4 전량
    B.run_submit("v5_bgmixB", use_hand=False, b_data=EXP)       # 원래 v4 + 배경음 B
    B.run_submit("v7", use_hand=False, b_data=EXP, stage1=EXP,  # 배경음 v4 + 같은 B
                 reuse_b=engine.WORK / f"{prefix}v5_bgmixB_B_full_model.pt")


if __name__ == "__main__":
    submit()
