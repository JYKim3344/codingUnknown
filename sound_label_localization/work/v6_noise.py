# ==============================================================================
#  v6 — v5_nohand의 두 모델(v4, B)을 모두 잡음 섞은 소리로도 학습        [불채택]
#  리더보드  0.72991   (v5_nohand 0.73580보다 −0.0059, v5_noise 0.72368보다 +0.0062)
#  로컬 OOF  0.8204 (조용한 검증)   시끄러운 가짜 테스트 0.7918
#            v5_nohand 0.8123 / 0.7295,  v5_noise 0.8164 / 0.7515
#  연산량    95.95 MMAC  (구조는 v5와 같다. 학습 데이터만 다르다)
# ==============================================================================
"""
[파일 역할]
    v6 제출본을 만든다. **파일을 열고 ▶ 버튼을 누르면 된다.** (처음엔 약 8분)

    v6은 v5_nohand와 구조가 똑같다. 달라진 것은 학습 데이터뿐이다.

        v5_nohand = [v4]                  + [B]
        v5_noise  = [v4]                  + [B, 잡음 섞어 학습]
        v6        = [v4, 잡음 섞어 학습]   + [B, 잡음 섞어 학습]

    잡음 증강: 대회 공지에 "배경음과 실내 잔향이 포함될 수 있다"고 적혀 있다.
      학습 샘플의 절반에 수식으로 만든 색 잡음(SNR 5~25dB)을 섞어 보여준다. 정답은 그대로.
      v4 : 원본 파형에 좌우 서로 다른 잡음을 섞어 5채널 특징을 다시 뽑은 복사본(3벌)에서 읽는다.
           좌우 차이 채널(방향 정보)까지 잡음이 반영돼야 해서 파형 단계에서 섞는다.
      B  : 모노 1장이라 저장된 특징에 잡음 전력을 바로 더한다.

    5겹 검증 결과 (try_noise.py, 결합은 모든 샘플에서 v4·B 확률 평균)
                                   조용     시끄러움   방향±10° 시끄러움
        v4 혼자                   0.7745   0.6690      91.2%
        잡음 학습 v4 혼자          0.7830   0.7530      94.9%
        v5_noise                  0.8164   0.7515      91.2%
        v6                        0.8204   0.7918      94.9%
      v5_noise 대비 조용 +0.0040, 시끄러움 +0.0403 (노이즈 바닥 0.013의 3배)
      잡음을 학습한 v4는 시끄러울 때 방향도 덜 틀린다(91.2% -> 94.9%). 방향은 v4 혼자 맡는다.

    만드는 순서 (submit 모드)
      1) v4 학습용 잡음 복사본이 없으면 만든다 (4.6GB, 약 5분, 처음 한 번만)
      2) 잡음 학습 v4를 12,000개 전량으로 학습 -> out/v4_noise_full_model.pt (약 4분)
         이미 있으면 건너뛴다.
      3) 잡음 학습 B: v5_noise 제출본을 만들 때 저장된 out/v5_noise_B_full_model.pt 가 있으면
         그대로 쓴다(두 제출본이 v4 쪽만 다르게). 없으면 새로 학습한다(약 3분).
      4) 소리 종류 = v4·B 확률 평균, 방향 = 잡음 학습 v4 -> out/v6_submission.csv

[주요 함수/로직]
    engine.run("v4+noise", "submit")  : 잡음 학습 v4 전량 모델
    try_cascade_b.run_submit(...)     : B + 결합 + 제출 파일 검사
    try_noise.main(target="v4")       : measure 모드. 5겹 점수를 다시 보여준다(저장된 결과 사용)

[데이터 소스 / 의존성]
    engine.py, try_cascade_b.py, try_noise.py, gunwoo.py, out/cache/ (특징 캐시, 잡음 복사본)
    출력: out/v4_noise_full_model.pt, out/v4_noise_submission.csv (잡음 학습 v4 단독),
          out/v6_submission.csv, out/v6_B_full_model.pt

[알려진 한계]
    - 가짜 테스트는 "넓게 퍼진 잡음"만 흉내 낸다. v5 때 이 가짜 테스트는 리더보드 현상을
      재현하지 못했다. 그래서 가짜 테스트의 +0.040이 리더보드로 얼마나 올지는 모른다.
      조용한 검증에서도 손해가 없으므로(+0.004) 잃을 위험은 낮다.
    - v6이라는 이름은 후보다. 리더보드에서 v5_nohand(0.73580)보다 낮게 나오면 승격하지 않는다.
    - 연산량 여유 4.05 MMAC는 v5와 같다.
"""

# =============================================================================
# 여기만 바꾸면 됩니다
# =============================================================================
MODE = "submit"    # "submit"  = 제출본 만들기
                   # "measure" = 5겹 점수 다시 보기 (저장된 결과라 몇 초)
WORKERS = 4        # 이전 실험과 같아야 한다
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
import try_cascade_b  # noqa: E402
import try_noise  # noqa: E402

STAGE1 = "v4+noise"


def submit():
    frame = T.train.reset_index(drop=True)
    if T.FAST_DEV_RUN:
        frame = frame.groupby(["sound_class", "azimuth"], sort=True).head(2)
    try_noise.build_train_noise_copies(frame)                  # 있으면 건너뜀

    prefix = "smoke_" if T.FAST_DEV_RUN else ""
    if not (engine.WORK / f"{prefix}v4_noise_full_model.pt").exists():
        engine.run(STAGE1, mode="submit")                      # 잡음 학습 v4 전량
    augment = try_noise.FeatureNoise(try_noise.NOISE_PROB, try_noise.TRAIN_SNR,
                                     try_noise.TRAIN_BETA)
    try_cascade_b.run_submit("v6", use_hand=False, augment=augment, stage1=STAGE1,
                             reuse_b=engine.WORK / f"{prefix}v5_noise_B_full_model.pt")


if __name__ == "__main__":
    if MODE == "submit":
        submit()
    elif MODE == "measure":
        try_noise.main(target="v4")
    else:
        raise SystemExit(f"모르는 모드: {MODE}. submit 또는 measure")
