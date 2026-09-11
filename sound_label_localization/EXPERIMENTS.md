# 공간 오디오 실험 기록

고정 validation 분할은 train 9,600개 / validation 2,400개다. Local Joint가 모델 선택 지표다.

## 최종 점수

| 모델 | Local Joint | Label 정확도 | Azimuth 정확도* | Leaderboard |
|---|---:|---:|---:|---:|
| v01_lr3e4 | 0.675132 | - | - | - |
| v02_freq4 | 0.660111 | - | - | - |
| v03_mirror | 0.722536 | - | - | - |
| v04_stats | 0.738410 | - | - | - |
| independent_v01 | **0.762875** | **0.812500** | 0.934861 | 0.67009 |
| independent_v02_rebalance | 미기록 | 0.808333 | **0.940139** | - |

* Azimuth 정확도는 ±5°·±10°·±20° 적중률의 평균이다. 독립 모델만 label·azimuth를 별도로 선택·평가했다.

## 모델 설명

### v01_lr3e4

- 공동 backbone 기반 기준 모델이다.
- 학습률 0.0003, patience 12를 사용했다.
- Local Joint 0.675132를 기록했다.

### v02_freq4

- v01에서 주파수 pooling 구간을 4개로 유지했다.
- Local Joint가 0.660111로 낮아 채택하지 않았다.

### v03_mirror

- v01에 좌우 반전 증강을 추가했다.
- Local Joint 0.722536으로 v01보다 개선됐다.

### v04_stats

- v03에 평균·표준편차 pooling을 적용했다.
- 공동 모델 중 최고 Local Joint 0.738410을 기록했다.

### independent_v01

- Label과 azimuth를 각각 독립 backbone으로 학습했다.
- Label은 Macro-F1, azimuth는 세 허용오차 적중률 평균으로 checkpoint를 선택했다.
- 합산 연산량은 90.890848 MMAC이며 100 MMAC 미만이다.
- Local Joint는 최고였지만 제출 Public 점수는 0.67009였다.

### independent_v02_rebalance

- Label 모델을 축소하고 azimuth 모델을 확장한 재배분 실험이다.
- 합산 연산량은 93.172064 MMAC이다.
- 최종 결합 Local Joint와 Leaderboard 점수는 기록하지 않았다.
