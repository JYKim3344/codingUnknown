# Validation 결과 분석 및 보완 우선순위

## 분석 범위

- 기준 실행: `final_submission.ipynb`의 seed 17, 고정 train/validation 9,600/2,400 분할
- Label 최고 checkpoint: epoch 27
- Azimuth 최고 checkpoint: epoch 25
- 총 연산량: 90.890848 MMAC (`label` 60.455520, `azimuth` 30.435328)
- 아래 결론은 한 개의 무작위 validation 분할 결과다. Private 환경 일반화 성능으로 직접 해석하지 않는다.

## 전체 결과

| 지표 | 결과 |
|---|---:|
| Local Joint | 0.781538 |
| Label Macro-F1 | 0.820776 |
| Label accuracy | 0.820000 |
| Azimuth MAE | 3.489583° |
| Azimuth ±5° accuracy | 0.907083 |
| Azimuth ±10° accuracy | 0.960000 |
| Azimuth ±20° accuracy | 0.977500 |
| Joint ±5° | 0.748786 |
| Joint ±10° | 0.791378 |
| Joint ±20° | 0.804451 |

현재 병목은 azimuth보다 label이다. 각도 오차가 전부 사라져도 현재 label 예측이 유지되면 Joint의 이론적 상한은 Label Macro-F1인 0.820776으로, 현재보다 +0.039238이다. 반대로 label이 완벽하고 현재 azimuth 예측이 유지된다고 가정하면 Joint는 azimuth selection score인 0.948194까지 올라갈 수 있다. 이는 독립 모델 구성에서 어느 작업에 먼저 개선 예산을 배분할지 판단하기 위한 가상 상한이며, 실제 개선 폭을 보장하지 않는다.

±20° 기준 sample-level 실패는 471/2,400건이다.

| 실패 유형 | 건수 | 전체 validation 비율 | ±20° 실패 중 비율 |
|---|---:|---:|---:|
| Label만 실패 | 417 | 17.38% | 88.54% |
| Azimuth만 실패 | 39 | 1.63% | 8.28% |
| Label·azimuth 모두 실패 | 15 | 0.63% | 3.18% |
| 합계 | 471 | 19.63% | 100.00% |

따라서 ±20° 실패 471건 중 432건(91.72%)에 label 오류가 포함된다. 단, 이 표는 sample-level 합집합 분석이며 공식 macro-F1 점수를 항목별로 그대로 가산 분해한 값은 아니다.

## Label 결과

모든 클래스의 validation support는 300개로 균형이다. 따라서 낮은 성능을 단순한 클래스 개수 불균형으로 설명할 수 없다.

| 순위 | 실제 label | Precision | Recall | F1 | 오분류 수 |
|---:|---|---:|---:|---:|---:|
| 1 | footsteps | 0.670520 | 0.773333 | 0.718266 | 68 |
| 2 | engine | 0.769481 | 0.790000 | 0.779605 | 63 |
| 3 | speech | 0.840909 | 0.740000 | 0.787234 | 78 |
| 4 | alarm | 0.820339 | 0.806667 | 0.813445 | 58 |
| 5 | knock | 0.871080 | 0.833333 | 0.851789 | 50 |
| 6 | running_water | 0.863481 | 0.843333 | 0.853288 | 47 |
| 7 | typing | 0.868243 | 0.856667 | 0.862416 | 43 |
| 8 | dog_bark | 0.884244 | 0.916667 | 0.900164 | 25 |

핵심은 두 가지다.

1. `footsteps`는 recall도 낮지만 precision 0.670520이 특히 낮다. 모델이 여러 다른 소리를 `footsteps`로 과다 예측한다.
2. `speech`는 오분류가 78건으로 가장 많고 recall이 0.740000으로 가장 낮다. 실제 speech를 다른 라벨로 놓치는 문제가 크다.

### 빈번한 착각 방향

표의 화살표는 `정답 → 모델 예측`이다.

| 순위 | 정답 → 착각한 label | 건수 | 해당 실제 클래스 내 비율 |
|---:|---|---:|---:|
| 1 | knock → footsteps | 28 | 9.3% |
| 2 | engine → footsteps | 24 | 8.0% |
| 3 | speech → footsteps | 19 | 6.3% |
| 4 | speech → dog_bark | 18 | 6.0% |
| 5 | footsteps → knock | 16 | 5.3% |
| 6 | speech → alarm | 16 | 5.3% |
| 7 | typing → footsteps | 16 | 5.3% |
| 8 | alarm → engine | 14 | 4.7% |
| 9 | footsteps → engine | 14 | 4.7% |
| 10 | alarm → speech | 13 | 4.3% |
| 11 | engine → alarm | 12 | 4.0% |
| 12 | running_water → engine | 12 | 4.0% |
| 13 | speech → engine | 12 | 4.0% |
| 14 | footsteps → typing | 11 | 3.7% |
| 15 | alarm → footsteps | 11 | 3.7% |

`knock → footsteps` 하나만의 문제가 아니라 `footsteps`가 knock·engine·speech·typing을 흡수하는 공통 오답 클래스다. 위 네 방향만 합쳐도 최소 87건이다. 현재 head가 시간·주파수 전체를 평균과 표준편차로 pooling하므로, 짧은 충격음·반복음·지속음의 시간 순서가 약해지는 것이 가능한 원인이다. 이는 결과와 구조를 함께 본 가설이며, 실제 원인은 오디오 청취와 시간-주파수 시각화로 별도 검증해야 한다.

## Azimuth 결과

전체 signed bias는 -0.035417°로 거의 0이므로 전역적인 좌·우 편향은 없다. 그러나 일부 클래스와 각도에서 대형 반전 오류가 평균에 가려져 있다.

### 음원 클래스별 azimuth

| 순위 | 실제 label | MAE | ±5° accuracy | ±20° accuracy | Joint 실패율(±20°) |
|---:|---|---:|---:|---:|---:|
| 1 | alarm | 9.200000° | 0.793333 | 0.906667 | 0.280000 |
| 2 | knock | 3.816667° | 0.876667 | 0.980000 | 0.180000 |
| 3 | dog_bark | 3.116667° | 0.910000 | 0.986667 | 0.090000 |
| 4 | typing | 2.883333° | 0.933333 | 0.983333 | 0.150000 |
| 5 | engine | 2.566667° | 0.943333 | 0.986667 | 0.216667 |
| 6 | footsteps | 2.333333° | 0.913333 | 0.990000 | 0.233333 |
| 7 | speech | 2.066667° | 0.940000 | 0.993333 | 0.263333 |
| 8 | running_water | 1.933333° | 0.946667 | 0.993333 | 0.156667 |

`alarm`의 MAE 9.20°는 다음으로 나쁜 `knock` 3.82°보다 2.4배 높다. ±20° 밖으로 벗어난 alarm은 28/300건이며, 160°·145°·135°·120°·110° 같은 대형 좌우 반전 사례가 최상위 오류를 차지한다. alarm의 MAE를 knock 수준까지만 낮춰도 전체 MAE는 산술적으로 약 3.49°에서 2.82°로 낮아질 여지가 있다. 이 계산은 다른 클래스 성능이 유지된다는 가정이다.

### 실제 각도별 주요 취약점

MAE 기준 상위 각도는 다음과 같다.

| 순위 | 실제 azimuth | MAE | Signed bias | ±5° accuracy | ±20° accuracy |
|---:|---:|---:|---:|---:|---:|
| 1 | +80° | 6.510417° | -6.510417° | 0.864583 | 0.937500 |
| 2 | +35° | 5.885417° | -2.343750° | 0.906250 | 0.958333 |
| 3 | -10° | 5.104167° | +1.562500° | 0.885417 | 0.958333 |
| 4 | +45° | 5.000000° | -3.750000° | 0.843750 | 0.968750 |
| 5 | +55° | 4.635417° | -0.885417° | 0.760417 | 0.937500 |
| 6 | -45° | 4.635417° | +3.385417° | 0.885417 | 0.979167 |

엄격한 ±5° 기준만 보면 `-55°`도 0.739583으로 가장 낮고 `+55°`가 0.760417으로 뒤를 잇는다. 반면 0°는 MAE 1.354167°, ±5° 정확도 0.968750, ±10°·±20° 정확도 1.000000이므로 보완 우선 대상이 아니다.

## 보완 항목 중요도 순위

### 1. 검증의 환경 일반화 신뢰도 확보

**중요도: 최상 / 모든 후속 실험의 전제**

- 현재 결론은 seed 17의 단일 무작위 분할에 의존한다.
- 이전 `independent_v01`은 Local Joint 0.762875, Public 0.67009로 0.092785의 차이가 있었다. 현재 0.781538 모델과 완전히 같은 설정의 Public 결과는 아니므로 직접 비교할 수 없지만, 무작위 local 성능만 믿기 어렵다는 경고 신호다.
- CSV에는 원천·환경 group 열이 없다. 우선 여러 seed의 고정 stratified split에서 모델 순위가 유지되는지 확인하고, train-only 음향 통계로 유사 환경 group을 만들 수 있는지 조사한다.
- **채택 기준:** 평균 Joint뿐 아니라 seed 간 표준편차, 최악 split, 클래스·각도별 순위 안정성을 함께 기록한다. 단일 split에서만 좋아진 변경은 보류한다.

### 2. `footsteps` 과다 예측 허브 해소

**중요도: 매우 높음 / 가장 낮은 F1과 최다 유입 혼동**

- `footsteps` F1 0.718266, precision 0.670520으로 전체 최저다.
- `knock → footsteps` 28건이 단일 최다 혼동이고, engine·speech·typing에서도 footsteps로 오답이 집중된다.
- Label backbone의 전역 평균·표준편차 pooling 전에 시간축 정보를 보존하는 경량 head를 비교한다. 시간 구간 pooling, temporal attention, 짧은/긴 시간 해상도 병렬 특징을 한 번에 하나씩 실험한다.
- top confusion pair를 대상으로 hard-negative sampling 또는 pair-aware auxiliary loss를 비교하되, 원래 균형 분포를 과도하게 왜곡하지 않는다.
- **채택 기준:** 전체 Macro-F1이 유지 또는 상승하면서 footsteps precision과 `knock → footsteps` 건수가 동시에 개선되어야 한다.

### 3. `speech` recall 회복

**중요도: 매우 높음 / 실제 label 누락 78건으로 최대**

- speech recall 0.740000, 오분류 78건이다.
- 상위 혼동만으로 `speech → footsteps` 19, `speech → dog_bark` 18, `speech → alarm` 16, `speech → engine` 12건이다.
- speech의 연속 발성·무성 구간과 충격/반복 소리를 구분할 수 있도록 시간 변화량(delta log-mel), 다중 시간 해상도, 시간축 attention을 우선 비교한다.
- 단순 class weight는 support가 모두 300으로 동일하므로 첫 선택으로 삼지 않는다. 적용한다면 recall 상승과 타 클래스 precision 하락을 같이 확인한다.
- **채택 기준:** speech recall 상승뿐 아니라 Macro-F1과 Joint가 함께 상승해야 한다.

### 4. `alarm` azimuth 대형 좌우 반전 제거

**중요도: 높음 / 평균 방위각 오류의 지배적 이상치**

- alarm MAE 9.20°, ±20° 정확도 90.67%로 다른 클래스보다 현저히 나쁘다.
- 최대 오류 목록의 상단이 alarm의 `-80° → +80°`, `+80° → -65°`, `-55° → +80°` 등으로 채워진다.
- 먼저 해당 28개 ±20° 실패 샘플의 ILD·IPD·에너지·무음 비율·클리핑 여부를 정상 alarm과 비교한다. 특징 결함인지 저신뢰 예측인지 확인한 뒤 GCC-PHAT/대역별 시간차 또는 distance-aware loss 중 하나만 추가한다.
- 방위각 cross-entropy는 실제 각도 거리와 불균등한 클래스 간격을 반영하지 않는다. 실제 degree 거리 기반 soft target 또는 CE+거리 손실을 후보로 둔다. `-80°↔+80°`는 인접 각도로 취급하지 않는다.
- **채택 기준:** alarm MAE와 ±20° 실패가 감소하고, 전체 ±5°·±10°·±20° accuracy 및 Joint가 악화되지 않아야 한다.

### 5. `engine` 및 지속음-충격음 label 경계 개선

**중요도: 높음 / F1 하위 2위**

- engine F1 0.779605, 오분류 63건이다.
- `engine → footsteps` 24건, `engine → alarm` 12건이며 반대 방향 `footsteps → engine` 14건, `alarm → engine` 14건도 크다.
- 저주파 지속 에너지, 시간 변화량, onset 밀도처럼 지속음과 충격/반복음을 구분하는 train-only 특징을 검토한다.
- 우선순위 2의 시간 보존 head가 engine에도 효과가 있는지 먼저 확인한 후 별도 특징을 추가한다.
- **채택 기준:** engine F1과 관련 양방향 혼동이 개선되고 footsteps 성능을 희생하지 않아야 한다.

### 6. ±5° azimuth 정밀도 개선

**중요도: 중간 / ±20°는 이미 높지만 공식 Joint의 1/3을 차지**

- ±5° accuracy 0.907083은 ±20° 0.977500보다 7.04%p 낮다.
- `-55°`, `+55°`, `+45°`, `-20°`, `+80°`에서 ±5° 정확도가 상대적으로 낮다.
- 실제 degree 간격 기반 neighborhood soft target, 대역별 IPD/시간차, 인접 각도 오답의 calibration을 비교한다.
- MAE만 낮추는 변경보다 `joint_5` 상승을 직접 확인한다. 25-way argmax 대신 validation에서 기대 threshold score가 높은 허용 각도를 선택하는 decision rule도 train-only로 검증할 수 있다.
- **채택 기준:** `joint_5`가 상승하고 `joint_10`, `joint_20` 및 alarm 대형 오류가 악화되지 않아야 한다.

### 7. Label 후반 과적합·checkpoint 안정성 완화

**중요도: 중간 / 일반화 위험**

- Label validation loss 최저는 epoch 8의 0.662638 부근이지만 Macro-F1 최고는 epoch 27의 0.820776이며 이때 loss는 0.858453이다.
- 이는 후반에 분류 경계는 소폭 좋아져도 오답 confidence가 커지는 현상과 일치할 수 있다. 단, calibration 지표 없이 과신으로 단정할 수는 없다.
- epoch 23~34의 F1 차이가 작으므로 EMA/SWA 또는 상위 checkpoint 평균, label smoothing, dropout 변경을 하나씩 비교한다. 추가 추론 경로가 없는 weight averaging은 MMAC를 늘리지 않는다.
- **채택 기준:** 여러 validation split에서 Joint 평균과 최악값이 개선되고, calibration 지표도 함께 좋아져야 한다.

## 우선순위에서 제외할 항목

- **0° azimuth:** 현재 MAE 1.35°, ±5° 96.88%, ±10°·±20° 100%로 이미 안정적이다. 별도 최적화는 자원을 낭비하거나 다른 각도를 악화시킬 가능성이 있어 우선하지 않는다.
- **단순 class imbalance 보정:** validation과 원본 설계가 클래스×각도 균형이므로 현재 오류의 직접 원인으로 보기 어렵다.
- **Azimuth 모델 전면 교체:** 전체 ±20° accuracy가 97.75%이고 기존 ADOAN-FC 실험도 개선되지 않았다. 먼저 alarm 이상치와 ±5° 정밀도에 국소 대응하는 편이 근거가 강하다.
- **모델 단순 확대:** 현재 총 90.890848 MMAC로 제한까지 약 9.109152 MMAC만 남는다. 구조 변경은 실제 전체 추론 경로를 다시 측정해야 한다.

## 권장 실험 순서

1. 현재 모델을 여러 seed/split에서 재평가해 기준 평균·분산·최악값을 확보한다.
2. Label 시간 정보 보존 head를 적용하고 footsteps·speech·engine 혼동 변화를 확인한다.
3. 상위 label checkpoint 평균 또는 calibration 규제를 비교한다.
4. Alarm azimuth 실패 샘플의 특징 통계를 정상 샘플과 비교한다.
5. 원인이 확인되면 GCC-PHAT 계열 특징과 실제 각도 거리 기반 loss를 각각 독립 실험한다.
6. 최종 후보 조합의 Joint와 총 MMAC를 다시 측정하고 여러 split에서 재확인한다.

## 해석상 제한

- 현재 분석은 validation 예측과 저장된 결과에 기반한다. test는 분석·튜닝에 사용하지 않았다.
- 혼동의 음향적 원인은 아직 가설이다. 상위 오류 오디오와 spectrogram을 train/validation 내부에서 직접 점검해야 확정할 수 있다.
- 개선 실험은 한 요소씩 비교해야 한다. 여러 특징·loss·architecture를 동시에 바꾸면 어떤 변경이 효과를 냈는지 판단할 수 없다.
