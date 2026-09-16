# Azimuth 10 MMAC 미만 외부 모델 후보

## 선정 기준

현재 데이터는 약 2초·16 kHz·L/R stereo이고, 전경 음원은 하나이며 배경음과 잔향이 있을 수 있다. 현재 v9 파이프라인은 이 파형에서 `L log-mel`, `R log-mel`, `ILD`, `cos(IPD)`, `sin(IPD)`의 5채널 `64×201` 특징을 만든다.

후보는 다음을 우선했다.

1. 마이크 2개 또는 binaural 입력을 직접 다룬다.
2. 하나의 주요 음원에 대한 azimuth 분류·회귀에 쓸 수 있다.
3. ILD·IPD·TDOA 같은 좌우 차이를 명시적으로 보존한다.
4. 외부 데이터·사전학습 가중치 없이 우리 train만으로 학습할 수 있다.
5. 구조의 핵심을 유지하면서 실측 신경망 연산량을 10 MMAC 미만으로 조정할 수 있다.

## 최종 5개

| 우선순위 | 후보 | 외부 근거 | 우리 데이터 적용 | 선정 이유 | 주요 위험 |
|---:|---|---|---|---|---|
| 1 | LightDOA | [Li et al., 2025](https://arxiv.org/abs/2511.08012) | `cos(IPD), sin(IPD)` → depthwise-separable CNN 3단 → GRU → 25 azimuth classes | 2채널·단일 주요 음원·다양한 비음성 소리·잔향 데이터에서 설계됐다. 원 모델은 약 39k parameters이다. | 원 논문은 IPD angle 하나를 쓰므로, 우리의 연속적인 cos/sin 표현으로 바꾸는 것은 이식 판단이다. |
| 2 | Low-complexity binaural CNN | [Shariat Panah et al., 2026](https://arxiv.org/abs/2511.13487) | 현재 5채널 → 3개 `3×3 CNN + pooling` → GAP → azimuth head | 논문과 우리가 모두 16 kHz, 25 ms window, 10 ms hop을 쓴다. 논문은 다양한 자연·충격·잔향 소리에서 채널 spectrum+ILD+IPD가 일반화에 중요하다고 보고했다. | 원본 32/64/128 채널은 10 MMAC을 넘으므로 같은 3단 구조에서 폭만 줄여야 한다. |
| 3 | CP-Mobile-DOA | [공식 CP-Mobile 코드](https://github.com/fschmid56/cpjku_dcase23), [DOA 적용 비교](https://arxiv.org/abs/2511.08012) | 5채널 → residual inverted bottleneck blocks → GAP → azimuth head | CP-Mobile은 저연산 오디오 분류기이고, LightDOA 논문에서 2채널 DOA 분류로 적용된 실제 비교군이다. 잔차 inverted bottleneck이 2초 스펙트럼을 효율적으로 압축한다. | 원래는 음향 장면 분류 구조이며, 방향 성능은 명시적 양이 단서에 크게 의존한다. |
| 4 | PGCC-PHAT CNN | [Salvati et al., Interspeech 2021](https://www.isca-archive.org/interspeech_2021/salvati21_interspeech.pdf), [NGCC 공식 구현의 PGCC 참고](https://github.com/axeber01/ngcc) | L/R waveform → 여러 PHAT 지수의 GCC lag map → 소형 CNN → azimuth head | 마이크 쌍의 TDOA를 직접 모델링하며, 단일 GCC-PHAT보다 잡음·잔향에 강하도록 정규화 강도를 여러 개 사용한다. | 음성 TDOA용 원 연구와 달리 우리에는 협대역·충격·지속 소리가 섞인다. 기존 GCC 단독 실험도 실패했으므로 위험이 크다. |
| 5 | FN-SSL-Tiny | [Wang et al., Interspeech 2023](https://www.isca-archive.org/interspeech_2023/wang23j_interspeech.pdf), [공식 구현](https://github.com/Audio-WestlakeU/FN-SSL) | `cos(IPD), sin(IPD)` → 소형 narrow-band GRU(시간) ↔ full-band GRU(주파수) → azimuth head | 2채널의 직접경로 IPD는 주파수에 따라 구조적으로 변하므로, 시간과 주파수 축을 교대로 보는 핵심 아이디어가 우리 입력에 맞는다. 논문은 DOA class head로 바꾸는 방법도 명시했다. | 원 모델은 연산량이 크고 음성 중심이다. 10 MMAC을 맞추기 위해 hidden size와 시간·주파수 해상도를 크게 줄이면 핵심 효과가 약해질 수 있다. |

## 제외한 외부 모델

- SELDnet·SALSA-Lite·ACCDOA: 이 프로젝트에서 이미 실패했고, 다중 음원·프레임 단위 SELD를 위한 설계가 2초 단일 음원 25-class 문제에 과도하다.
- MTL-DOA: binaural·IPD+log-magnitude·잡음/잔향 조건은 잘 맞지만, LightDOA 논문의 재구현이 약 285M parameters로 보고되어 10 MMAC 목표와 너무 멀다.
- FAViT·BAST-Mamba·IPDnet2: 방향 성능은 유망하지만 attention/Mamba 연산과 추가 의존성 때문에 10 MMAC 실험의 1차 후보에서 제외했다.
- DOANet(raw waveform): 원 설정이 8채널 드론 마이크와 강한 ego-noise에 맞춰져 2채널 고정 stereo와 차이가 크다.
- Neural-SRP·SRP-DNN: 마이크 배열 기하구조와 조향 지도를 전제로 하므로 녹음 기하 메타데이터가 없는 현재 데이터에 바로 적용하기 어렵다.

## 공정한 로컬 비교 방법

1. 외부 코드·가중치·데이터는 가져오지 않고 논문의 핵심 구조만 PyTorch로 재구현한다.
2. 각 모델은 라벨을 보지 않고 채널/hidden width를 조정해 실측 신경망 연산량을 10 MMAC 미만으로 맞춘다.
3. 모두 같은 fold 0, seed, 48 epoch, time-roll, soft azimuth loss를 사용한다. 입력 특징은 모델 설계의 일부이므로 후보별 원 논문에 맞게 다르게 한다.
4. test는 열지 않고 validation의 방향 단독 `MAE`, `±5°`, `±10°`, `±20°`만 비교한다.
5. 현재 `SpatialCNN-50%` fold 0 방향 단독 예측을 동일 조건의 내부 기준선으로 두되, 외부 5개 순위와는 별도로 표시한다.
6. 1-fold 선별에서 기준 대비 ±5° `+0.5%p` 이상인 후보만 사용자 승인 후 5-fold로 올린다.

## 현재 판단

우리 데이터와 가장 잘 맞는 순서는 **LightDOA → low-complexity binaural CNN → CP-Mobile-DOA → PGCC-PHAT CNN → FN-SSL-Tiny**다. 특히 앞의 두 모델은 2채널, 16 kHz, 명시적 IPD/ILD, 비음성 소리, 단일 음원이라는 조건이 현재 데이터와 가장 가깝다.

## 실행 후 판정

- 입력 shape·채널 순서·좌우 교환·25개 실제 각도 매핑을 검증했으며 점수를 무효화할 오류는 없었다.
- 최소 폭 12-epoch 선별 결과 LightDOA ±5° 50.167%, BinauralCNN 54.667%, PGCC-PHAT CNN 14.625%, FN-SSL 35.083%로 모두 폐기했다.
- 가장 나았던 CP-Mobile은 width 12·9.504900 MMAC·48 epoch로 확장했지만 ±5° 85.333%로, 동일 fold의 SpatialCNN-50% 89.958%보다 4.625%p 낮았다.
- 최종적으로 외부 5개 구조를 모두 폐기하고 10 MMAC 방향 기준선은 SpatialCNN-50%로 유지한다.
