# ==============================================================================
#  v5 — v4 + 모노 시간모듈 모델(B)로 소리 종류를 한 번 더 판정       [현재 최고]
#  리더보드  v5_nohand 0.73580 (손 특징 없음)  <- 최고,  v5 0.72087 (손 특징 있음)
#            v5_noise 0.72368 (B 잡음 학습, 하락)
#            v4 0.71301 대비 +0.0228 / 베이스라인 0.60937 대비 +0.1264
#  로컬 OOF  v5_nohand 0.8122 / v5 0.8154 (공정 점수)   v4 0.7745
#  연산량    95.95 MMAC  (v4 31.37 x TTA 2회 + B 33.21 x 1회)
# ==============================================================================
"""
[파일 역할]
    v5. **파일을 열고 ▶ 버튼을 누르면 바로 돌아간다.**

    v5는 v4 옆에 "다른 눈"을 가진 모델 B를 하나 더 둔 것이다.

        소리 -> [v4]  -> 방향(그대로 씀) + 소리 종류 확률 --+
             -> [B]   -> 소리 종류 확률 -------------------+-> 평균 -> 소리 종류

    B는 v4와 이렇게 다르다
        ① 입력이 모노 1장 (좌우 스펙트로그램 평균). 소리 종류는 방향과 무관하다.
           좌우를 뒤집어도 입력이 같아서 TTA가 필요 없다 -> 순전파 1회로 예산 절약.
        ② 시간 해상도 2배 (13칸 -> 26칸)
        ③ 시간 합성곱(TCN) 3층으로 박자·음정 변화를 읽는다
        ④ 어텐션 풀링으로 중요한 순간에 가중치를 준다
        ⑤ 손 특징 6개 (음정 선명도, 무게중심 주파수, 평탄도 등)

    왜 효과가 있었나 (5겹 검증 12,000개)
        v4 몸통을 빌려 쓴 A안은 v4 오답의 78%를 똑같이 틀렸다(같은 눈 -> 같은 실수).
        B는 v4 오답 중 33%만 똑같이 틀렸다. 서로 다른 것을 틀리니 합치면 서로 메워준다.
          v4 혼자      클래스 81.38%   joint 0.7745
          B 혼자       클래스 84.27%   joint 0.8020  (방향은 v4 답)
          둘의 평균    클래스 85.66%   joint 0.8155
          공정 점수    0.8154 (확신도 기준을 남은 폴드에서 고른 값)  -> v4 +0.0408
        처음엔 "v4가 애매한 것만 B에게" 보내는 캐스케이드로 설계했지만, 기준을 95%로 하든
        전부 보내든 점수가 같았다(0.8157 vs 0.8155). 더 단순한 쪽을 택해 모든 샘플에서
        평균한다. 결과적으로 "소리 종류만 두 모델로 앙상블"하는 구조다.

    소리 종류별 정답률 (v4 -> B 혼자)
        footsteps +6.9, dog_bark +4.3, running_water +3.8, typing +3.5,
        knock +1.8, alarm +1.5, speech +1.1, engine +0.3

    전체 계보
      v0  공식 베이스라인                      LB 0.60937
      v1  + 12,000개 전량 학습                 LB 0.64304
      v2  + 좌우반전 증강 + 코사인 스케줄       LB 0.67714
      v3  + Mirror TTA                        LB 0.70209
      v4  + 초기화 제거 + 에폭 24 + Soft CE     LB 0.71301
      v5  + 모노 시간모듈 모델 앙상블(클래스)    LB 0.72087

[주요 함수/로직]
    try_cascade_b.py에 전부 있다. 이 파일은 모드만 골라 부른다.
      submit  : v4 전량 모델(out/v4_full_model.pt, 이미 있음)로 방향과 확률을 내고,
                B를 12,000개 전량으로 새로 학습해(약 3분) 둘을 합쳐 제출본을 만든다.
      measure : 5겹 교차검증 점수를 다시 낸다. 이미 끝난 폴드는 건너뛰어 몇 초면 끝난다.

[데이터 소스 / 의존성]
    try_cascade_b.py -> try_cascade.py, engine.py, gunwoo.py
    out/v4_full_model.pt (v4_tuned.py submit 모드로 만든 것), out/cache/
    출력: out/v5_submission.csv, out/v5_B_full_model.pt, out/cascadeB_train.log

[알려진 한계]
    - 연산량 여유가 4.05 MMAC뿐이다. 주최측이 연산량을 우리와 다르게 세면 위험하다.
      (v4의 62.74는 주최측 공지 수치와 정확히 일치했으므로 계산법은 같다고 본다)
    - 로컬 개선(+0.0408) 중 리더보드로 전달된 것은 +0.0079(약 19%)뿐이다. v4 때(42%)보다 낮다.
      Public LB는 test의 20%(1,000개)라 흔들림이 크지만(두 모델 차이의 표준편차 약 0.008),
      그것만으로는 설명이 안 되는 차이다. 공지에 적힌 배경음·잔향 때문에 B가 test에서
      제 실력을 못 내는 것으로 본다. 대응은 잡음 증강(try_noise.py).
    - 한때 test의 손 특징 분포를 train과 비교했다. test는 제출 예측 생성 용도로만 써야
      하므로(../대회규칙.md 5번) 그 분석은 중단했다.
    - 방향은 v4 답 그대로라, 방향을 틀린 샘플은 소리 종류를 맞혀도 점수가 안 오른다.
"""

# =============================================================================
# 여기만 바꾸면 됩니다
# =============================================================================
MODE = "submit"    # "submit"  = 제출본 만들기 (약 4분)
                   # "measure" = 5겹 교차검증 점수 다시 보기
WORKERS = 4        # 이전 실험과 같아야 한다
HAND = False       # False = B에서 손 특징을 뺀다 (out/v5_nohand_submission.csv)
                   #   손 특징은 절대값이라 녹음 환경(배경음·잔향)에 약하다.
                   #   로컬 점수는 거의 같다 (있음 0.8154 / 없음 0.8122).
NOISE = False      # True = B를 잡음 증강으로 학습 (out/v5_noise_submission.csv)
                   #   로컬은 조용 +0.0041, 시끄러운 가짜 테스트 +0.0219로 올랐지만
                   #   리더보드는 0.72368로 v5_nohand(0.73580)보다 떨어졌다. 그래서 기본은 끔.
                   #   지금 설정(HAND=False, NOISE=False)이 현재 최고 v5_nohand다.
# =============================================================================

import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ["NOTEBOOK_NUM_WORKERS"] = str(WORKERS)

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import try_cascade_b  # noqa: E402

if __name__ == "__main__":
    if MODE == "submit" and NOISE:
        if HAND:
            raise SystemExit("잡음 증강은 손 특징 없는 B에서만 쟀다. HAND = False로 두고 돌려라.")
        import try_noise
        augment = try_noise.FeatureNoise(try_noise.NOISE_PROB, try_noise.TRAIN_SNR,
                                         try_noise.TRAIN_BETA)
        try_cascade_b.run_submit("v5_noise", use_hand=False, augment=augment)
    elif MODE == "submit":
        try_cascade_b.run_submit("v5" if HAND else "v5_nohand", use_hand=HAND)
    elif MODE == "measure" and NOISE:
        import try_noise
        try_noise.main()
    elif MODE == "measure":
        try_cascade_b.main(use_hand=HAND)
    else:
        raise SystemExit(f"모르는 모드: {MODE}. submit 또는 measure")
