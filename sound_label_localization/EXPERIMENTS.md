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
| Micro CNN-PSK label | 미측정 | 0.810417 | - | - |

* Azimuth 정확도는 ±5°·±10°·±20° 적중률의 평균이다. 독립 모델만 label·azimuth를 별도로 선택·평가했다.

## 폐기 실험

### Micro-ACDNet label

- 연산량 절감을 위해 label 모델에 적용했으나 Macro-F1은 최고 0.784306으로 기존 CNN 0.813170보다 낮았다.
- 채널 확장도 0.768093으로 개선되지 않아 실험 notebook과 예측 파일을 폐기했다.

### Micro-ACLNet Label

-가닥 안나옴 0.6정도

### SALSA-Lite + SELDNet + ACCDOA

- 284,588 parameters, 91.118108 MMAC의 joint label·azimuth 모델을 학습했다.
- 손실을 방향·활성·비활성으로 분리해도 azimuth가 0° 고정 기준(±5° 0.12, ±10° 0.20, ±20° 0.36, MAE 34°)에서 벗어나지 못했다.
- 현재 데이터의 제한 방위각과 맞지 않아 폐기했다.

### ADOAN-FC Azimuth

- 답없음 걍 베이스라인 모델로도 azimuth 종결임

## 모델 설명

### Micro CNN-PSK label

- KD·QAT 없이 채널 `[24,48,96]`, head 192로 학습했다.
- Label Macro-F1 0.810327, 정확도 0.810417을 기록했다.
- 파라미터는 128,720개, 연산량은 42.241920 MMAC이다.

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
- Label 정확도는 0.812500, azimuth 적중률은 ±5°/±10°/±20°에서 0.886667/0.945833/0.972083이다.
- 합산 연산량은 90.890848 MMAC이며, 실행 결과 5,000행 `submission.csv`를 생성했다.
- Local Joint는 0.762875, 제출 Public 점수는 0.67009였다.


- lr=0.001 : joint	0.780376 class_macro_f1	0.820355 class_acc	0.820833 angle_mae	3.495833 joint_5	0.749494 angle_acc_5	0.911250 joint_10	0.787929 angle_acc_10	0.957083 joint_20	0.803706 angle_acc_20	0.976250

- weight decay 0.00001:
joint	0.780453
class_macro_f1	0.820457
class_acc	0.820833
angle_mae	3.491667
joint_5	0.749564
angle_acc_5	0.911667
joint_10	0.788005
angle_acc_10	0.957500
joint_20	0.803791
angle_acc_20	0.976250

-weight decay 0.0001:
joint	0.780376
class_macro_f1	0.820355
class_acc	0.820833
angle_mae	3.495833
joint_5	0.749494
angle_acc_5	0.911250
joint_10	0.787929
angle_acc_10	0.957083
joint_20	0.803706
angle_acc_20	0.976250

-weight decay 0.001:    ****best***
joint	0.780676
class_macro_f1	0.819628
class_acc	0.820000
angle_mae	3.489583
joint_5	0.747468
angle_acc_5	0.907083
joint_10	0.790366
angle_acc_10	0.960000
joint_20	0.804195
angle_acc_20	0.977500
