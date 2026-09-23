# 2026-09-22 저녁 개선 재개

사용자 요청: 유의미하게 오를 때까지 새로운 개선을 계속한다. **자동 제출 취소는 유지한다.**
현재 확인된 Public 최고는 T06 0.77353이다. R0/R1을 통과했던 전력 평균 입력은 Public
0.76346으로 하락했고, 방향 1152 epoch는 확인 기준에 미달했다.

## 검증 기준과 해석

- train만 학습·분석·검증에 사용한다. test는 최종 후보 동결 후 제출용 추론에만 사용한다.
- R0/R1은 기존 seed 17의 클래스×방위각 균형 분할이다. 이미 여러 모델 선택에 쓰였으므로
  완전히 독립적인 검증이라고 부르지 않는다.
- 새 입력 후보는 R0 Joint +0.003 이상일 때만 같은 조건으로 R1을 학습한다.
- 1차 확인 기준: R1 비음수, 합친 Joint +0.005 이상, paired bootstrap 95% 하한 >0.
- 이 조건을 통과하더라도 반복 선택의 편향이 남는다. 추가 fold 또는 seed·손상 평가로 확인한다.
- 실제 Public 상승은 새 제출 채점 전에는 알 수 없다. 로컬 개선을 Public 개선으로 보고하지 않는다.
- 마지막 epoch만 사용한다. 검증 점수를 보고 epoch·결합 비중·디코딩을 조정하지 않는다.

## C3: 원래 로그멜 + 적응적 에너지 정규화

기존 소리 분류는 128 mel 좌우 로그 에너지의 평균을 학생에 넣는다. 이번 후보는 같은
로그멜과 PCEN을 하나의 학생 입력으로 제공해, 원래 음색과 시간적 에너지 변화를 함께 본다.
PCEN의 기전은 [원 논문](https://arxiv.org/abs/1607.05666)을 참고했으며 외부 가중치·데이터는 사용하지 않는다.

- `r81_logpcen`: 로그멜+PCEN 2채널, 기존 MonoTCN의 입력 stem만 2채널로 변경.
- `r81_pcen`: PCEN 1채널, 기존 로그멜을 대체하는 비교 후보.
- PCEN 입력은 **clipping 전 선형 mel power**의 좌우 평균이다.
- 에너지 정규화 상수는 해당 fit 전체의 mel power 평균으로 계산하고 모델 buffer에 저장한다.
- PCEN: alpha=0.8, delta=2, r=0.5, eps=1e-6, 시간상수=0.4초, 시작 상태 M0=E0.
- 기존 teacher 3개·KD 0.5·온도 2·48 epoch·seed·잡음 증강을 유지한다.
- StereoTCN mel64, 방향 576 epoch, 클래스 결합 0.55/0.45는 고정한다.
- 전체 Conv2d/Linear: 2채널 후보 **99.528104 MMAC**, PCEN 단독 **98.588072 MMAC**.
  특징 추출·PCEN 스칼라 연산·pooling 등은 이 profiler 집계 밖이다.

`smoke_class_frontend.py`에서 원래 로그멜 보존, 좌우 교환 불변, 무음 유한성,
PCEN의 직접 재귀식과 벡터식 일치, 모든 모델 파라미터의 유한 gradient를 확인했다.
학습에는 4 epoch마다 상태를 저장하며, test 오디오를 읽지 않는다.

실행:

```bash
V9_WORKERS=8 OPENBLAS_NUM_THREADS=1 \
/home/applemango/miniconda3/envs/kaggle/bin/python -u run_class_frontend_study.py
```

실험 로그: `output/session_20260922/class_frontend_study.log`.
계약·평가: `output/class_frontend_study/`.
체크포인트·OOF: `output/improve/r81_logpcen/`, `output/improve/r81_pcen/`.

## 후속 가설의 근거

실제 filterbank를 확인하면 512 FFT/128 mel에는 빈 대역 1개와 단일 FFT bin만 보는
대역 24개가 있다. 1024 FFT/128 mel에서는 각각 0개와 2개다. 이것만으로 성능 개선을
입증하지 않는다. 주파수 분해능을 높이는 긴 창과 기존 짧은 창의 결합은 별도 후보로
검증할 가치가 있으며, FFT 영패딩과 실제 분석창 연장을 구별한다.

## 완료된 선별 결과

| 후보 | R0 Joint 차이 | R1 차이 | 합친 차이 | 판단 |
|---|---:|---:|---:|---|
| r81_logpcen | -0.001297025 | — | — | R0 중단 |
| r81_pcen | -0.001833805 | — | — | R0 중단 |
| r82_dual_window | +0.005261366 | +0.004170885 | +0.004672872 | 사전 확인 기준 미달 |

PCEN 두 후보의 실행 당시 소스는 `output/class_frontend_study/source/`에 보관했다.
dual-window의 합친 95% 구간은 `[-0.000177153, +0.010061682]`다. 두 fold의 방향이
같다는 점은 유망하지만 +0.005와 CI 하한 >0 기준을 모두 통과했다고 하지 않는다.
이 후보를 새 최고로 선언하거나 전체 학습·test 추론하지 않았다.

## C4: 두 분석창

`r82_dual_window`는 25ms/512FFT와 50ms/1024FFT 로그멜을 두 채널로 입력한다.
두 경로는 hop=320, mel=128, 상대 로그 에너지 정규화가 같고, KD·증강·48 epoch도 고정했다.
`r82_long_window`는 긴 창만 사용하는 비교 후보다. Conv2d/Linear 합계는 각각
99.528104 / 98.588072 MMAC다. 새 FFT 전처리는 별도 비용이며 profiler에 포함되지 않는다.

구현: `multires_frontend.py`, 실행: `run_multires_study.py`.
로그: `output/session_20260922/multires_study.log`.
추가 `evaluate_frontend_confirmation.py`는 기존 train 음색 군집 단위 bootstrap도 계산한다.
이 군집은 실제 원천·환경 ID가 아니라 근사치이므로 독립 환경 검증으로 부르지 않는다.

## C5: 방향 예측을 분류에 전달

`r83_spatial_guided`는 기존 로그멜과 방향에 맞는 위상 성분을 강조한 로그멜을 함께 쓴다.
각 절대 방위각·mel 대역의 위상 패턴과 신뢰도는 **해당 outer fit만**으로 추정한다.
fit과 validation 모두 같은 outer-fit 방향 모델의 **예측 각도**로 패턴을 고른다.
validation 정답 각도는 입력에 사용하지 않는다. 좌우 반전 불변인 ±방향 최대 일치도를 쓰고,
신뢰도가 낮은 대역은 억제를 줄인다. 최소 마스크 0.05로 약 13dB까지만 낮춘다.

마스크의 좌우 불변성, 유한성, 억제 범위, 신뢰도 0에서 항등, 분류 gradient를 검사했다.
학습 전 phase prototype 및 방향 checkpoint 해시·fit ID를 별도 저장한다.
전체 Conv2d/Linear는 99.528104 MMAC이며 위상 마스크 계산은 추가 스칼라 연산이다.
추론에서는 기존 방향 모델을 한 번 먼저 실행하고 그 결과를 재사용하는 구성이다.

구현: `spatial_guided_frontend.py`, 실행: `run_spatial_guided_study.py`.

## C6: 시간 분산 보존

`r84_dual_stats`, `r84_short_stats`는 시간 attention 평균뿐 아니라 가중 표준편차도
분류층에 전달한다. [Attentive Statistics Pooling](https://arxiv.org/abs/1803.10963)의
기전을 현재 모델에 직접 구현했다. 외부 학습 모델은 사용하지 않는다.

추가 std 가중치를 0으로 초기화해 기존 head와 초기 함수가 같게 했으며, 소형 검사에서
초기 logit 차이 0, 새 std 가중치의 유한·비영 gradient를 확인했다. Conv2d/Linear 합계는
dual 99.528872 / short 98.588840 MMAC다. 그 외 학습·선별 규칙은 위 계약과 같다.

구현: `statistics_frontend.py`, 실행: `run_statistics_study.py`.
