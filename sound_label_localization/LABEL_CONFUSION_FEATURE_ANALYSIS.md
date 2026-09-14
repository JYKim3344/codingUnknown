# Label 혼동 음향 요소 비교

## 목적과 분석 범위

- 기준 예측은 `noise_mask_s17`의 고정 validation 2,400개 결과다.
- 특징의 클래스 분리력은 validation을 보지 않고 fit 9,600개에서 계산했다.
- Validation은 실제 오답과 같은 클래스의 정답 샘플이 어떤 요소에서 갈리는지 확인하는 데 사용했다.
- Test 데이터는 열거나 분석하지 않았다.
- 이 문서의 수치는 특징 선택 근거이며, 실제 채택은 CNN ablation의 Macro-F1과 confusion 변화로 결정한다.

## 비교한 음향 요소

| 요소군 | Descriptor | 의미 |
|---|---|---|
| 발생 구간 | `active_ratio` | peak 에너지의 10%를 넘는 frame 비율 |
| 시간 집중도 | `temporal_crest`, `temporal_cv` | 짧고 강한 소리와 지속음 구분 |
| 반복성 | `envelope_autocorr_50/100/200/400ms` | 해당 시간 간격에서 에너지 envelope가 반복되는 정도 |
| 변화량 | `delta_abs_mean/p90` | mel 에너지의 frame 간 절대 변화량 |
| 상승 변화 | `positive_flux_mean/p90` | 새 주파수 에너지가 나타나는 정도 |
| onset | `onset_peak_rate` | 상대적으로 강한 positive-flux peak 비율 |
| 대역 분포 | `low/low_mid/high_mid/high_band_ratio` | 저역·중역·고역 상대 에너지 |
| 스펙트럼 | `spectral_centroid_mean/std` | 주파수 에너지 중심과 시간 변동 |
| 잡음성 | `spectral_flatness_mean`, `spectral_entropy_mean` | 협대역/광대역 및 스펙트럼 분산 정도 |
| 파형 | `wave_crest`, `zero_crossing_rate` | 순간 peak와 고주파 부호 변화 비율 |

Log-mel은 각 샘플 peak 기준 상대 dB이므로 대역 비율도 절대 음압이 아니라 샘플 내부 상대값이다. 두 stereo 채널은 평균하되 독립 정규화하지 않았다.

## 잔여 혼동 순위

| 순위 | 정답 → 예측 | 건수 | Fit에서 가장 잘 분리한 요소 | AUC 분리력 | 실제 오답-vs정답 최대 차이 |
|---:|---|---:|---|---:|---|
| 1 | footsteps → knock | 17 | 200 ms autocorrelation | 0.714 | high-mid band ratio, d=-0.73 |
| 2 | knock → footsteps | 17 | 200 ms autocorrelation | 0.714 | 200 ms autocorrelation, d=-0.46 |
| 3 | speech → footsteps | 17 | positive flux mean | 0.855 | 50 ms autocorrelation, d=-1.72 |
| 4 | engine → running_water | 16 | spectral centroid mean | 0.872 | spectral centroid mean, d=+1.48 |
| 5 | alarm → engine | 15 | low-band ratio | 0.817 | delta p90, d=+1.25 |
| 6 | alarm → speech | 15 | positive flux p90 | 0.730 | positive flux mean, d=+0.79 |
| 7 | engine → footsteps | 14 | temporal crest | 0.883 | onset peak rate, d=-1.50 |
| 8 | footsteps → alarm | 14 | positive flux mean | 0.879 | 200 ms autocorrelation, d=+1.18 |
| 9 | speech → engine | 14 | temporal CV | 0.845 | positive flux mean, d=+1.21 |
| 10 | speech → alarm | 14 | positive flux p90 | 0.730 | 400 ms autocorrelation, d=+0.98 |
| 11 | speech → dog_bark | 13 | positive flux mean | 0.743 | low-mid band ratio, d=+1.30 |
| 12 | running_water → engine | 11 | spectral centroid mean | 0.872 | spectral centroid mean, d=-1.29 |

`AUC 분리력`은 방향을 제거한 `max(AUC, 1-AUC)`다. 0.5는 분리력이 없고 1.0은 단일 요소로 완전 분리됨을 뜻한다. `d`는 오답 샘플 평균에서 같은 실제 클래스의 정답 샘플 평균을 뺀 표준화 효과 크기다.

## 주요 요소의 클래스 중앙값 — fit 9,600개

| 클래스 | Positive flux | 50 ms 반복성 | 200 ms 반복성 | 저역 비율 | 고역 비율 | Spectral centroid | Temporal crest | Onset rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| alarm | 0.1786 | 0.6528 | 0.1990 | 0.0295 | 0.0109 | 0.2965 | 3.9711 | 0.0707 |
| dog_bark | 0.2859 | 0.6378 | -0.0265 | 0.0148 | 0.0018 | 0.2365 | 8.0590 | 0.0556 |
| engine | 0.2713 | 0.5669 | 0.2111 | 0.4023 | 0.0108 | 0.1755 | 2.9033 | 0.1111 |
| footsteps | 0.3314 | 0.3690 | -0.0558 | 0.2988 | 0.0099 | 0.2013 | 10.4820 | 0.0455 |
| knock | 0.3447 | 0.3668 | 0.0814 | 0.3212 | 0.0016 | 0.1872 | 11.4508 | 0.0404 |
| running_water | 0.2903 | 0.3123 | 0.0329 | 0.0606 | 0.1949 | 0.4658 | 3.8188 | 0.0808 |
| speech | 0.2361 | 0.6841 | 0.1010 | 0.1615 | 0.0085 | 0.2363 | 6.4500 | 0.0606 |
| typing | 0.3754 | 0.1165 | -0.0148 | 0.2097 | 0.0753 | 0.2739 | 11.7396 | 0.0404 |

## 혼동군별 해석

### Footsteps·knock·typing: 순간성만으로는 부족

- Footsteps와 knock의 positive flux 중앙값은 0.3314와 0.3447로 비슷하다. 단순 delta/flux만 추가하면 이 둘을 충분히 분리하기 어렵다.
- 200 ms autocorrelation은 footsteps -0.0558, knock 0.0814로 가장 일관된 차이를 보인다.
- 고역 비율과 spectral flatness도 footsteps↔knock 분리에 도움이 된다.
- Engine→footsteps 오답은 정상 engine보다 onset rate가 낮고 temporal crest가 높다. 즉 일부 engine이 지속음보다 드문 충격음처럼 보이는 것이 문제다.

### Speech: 짧고 불연속적인 발화가 다른 이벤트로 이동

- Speech는 footsteps보다 positive flux가 낮고 50/100 ms autocorrelation이 높아 전체 클래스 분리력이 크다.
- Speech→footsteps 오답은 정상 speech보다 50 ms autocorrelation이 크게 낮다(d=-1.72).
- Speech→engine 오답은 정상 speech보다 positive flux와 active ratio가 높고 50 ms 반복성이 낮다.
- Speech→dog_bark 오답은 저역 비율이 낮고 low-mid 에너지가 집중된 경향이 있다. 해당 오답 confidence 중앙값은 0.89라 단순 confidence cutoff로 해결하기 어렵다.

### Engine·running_water: 주파수 중심이 핵심

- Spectral centroid의 클래스 분리 AUC는 0.872로 높다.
- Running water는 centroid 0.4658·고역 비율 0.1949, engine은 0.1755·0.0108이다.
- Engine→running_water 오답은 정상 engine보다 centroid가 높고, 반대 오답은 정상 running water보다 centroid가 낮다. 분류 경계와 오류 방향이 일치한다.

### Alarm: 반복성과 저역 에너지를 함께 봐야 함

- Alarm과 engine은 저역 비율에서 잘 분리되며 AUC가 0.817이다.
- Alarm→engine 오답은 정상 alarm보다 delta가 크다. 일부 alarm의 변동성이 engine 쪽으로 이동한다.
- Speech↔alarm은 positive flux와 200/400 ms 반복성이 함께 필요하다.

## 모델에 넣을 특징과 우선순위

### F1 — Temporal-change maps

- Stereo 평균 relative mel power의 signed delta와 positive flux를 입력 채널로 추가한다.
- Speech↔footsteps, speech↔alarm, alarm↔engine을 직접 겨냥한다.
- Footsteps↔knock에는 단독 효과가 약할 가능성이 있으므로 첫 독립 ablation으로만 평가한다.

### F2 — Shift-invariant descriptor vector

- 50/100/200/400 ms autocorrelation, positive flux mean/p90, onset rate, temporal crest/CV를 기존 global pooled CNN 특징에 결합한다.
- 절대 발생 시각을 쓰지 않고 반복성·순간성만 보존하므로 TPP의 위치 민감성 문제를 피한다.

### F3 — Spectral descriptor vector

- 4개 대역 비율, spectral centroid mean/std, flatness, entropy를 결합한다.
- Engine↔running_water와 footsteps↔knock을 주로 겨냥한다.

### 조합 원칙

1. F1, F2, F3을 각각 `noise_mask_s17`과 비교한다.
2. Macro-F1 상승과 목표 confusion 감소가 동시에 나타난 특징만 남긴다.
3. 서로 다른 혼동군에서 개선된 두 특징만 조합한다.
4. Seed 29와 10 dB noise stress에서 재확인한다.
5. 총 label+azimuth 연산량 100 MMAC 미만을 확인한 뒤 전체 train을 재학습한다.

## 구현 결과

| 방식 | Macro-F1 | 기준 대비 | 판단 |
|---|---:|---:|---|
| Noise+mask 기준 | 0.844693 | - | 유지 |
| F1 temporal maps | 0.838968 | -0.005724 | 폐기 |
| F2 temporal descriptor | 0.831174 | -0.013519 | 폐기 |
| F3 spectral descriptor | 0.844686 | -0.000007 | 폐기 |

F3는 전체 점수상 기준과 사실상 동률이지만 혼동을 일관되게 줄이지 못했다. `engine→running_water`는 16→6으로 줄었으나 반대 방향은 11→15로 늘었고, `footsteps→alarm`은 14→2로 줄었으나 `footsteps→knock`은 17→23으로 늘었다. 즉 스펙트럼 요소가 일부 쌍을 구분하는 신호인 것은 맞지만, 현재 결합 방식에서는 결정 경계를 안정적으로 개선하지 못했다.

추가로 22개 descriptor 기반 이진 logistic regression을 각 클래스 쌍에 대해 train split으로만 학습하고, 기준 CNN이 그 두 클래스 중 하나를 예측할 때만 적용했다. Threshold 0.5를 고정한 28개 쌍 모두 Macro-F1이 하락했다. 주요 쌍의 변화는 engine↔running_water -0.012069, footsteps↔knock -0.028829였다. 따라서 분석 특징을 제출 후처리에 사용하지 않는다.

## 제한

- Descriptor는 사람이 정의한 요약치라 클래스 내부의 모든 음향 변이를 설명하지 못한다.
- Fit AUC가 높아도 CNN이 이미 같은 정보를 학습했다면 추가 입력의 이득은 없을 수 있다.
- Validation 오답 집단은 쌍별 11~17개로 작으므로 효과 크기의 순위를 확정적 사실로 해석하지 않는다.
- 현재 비교는 같은 환경 계열이 섞일 수 있는 한 개 validation split에 기반한다.

## 재현 파일

- 분석 코드: `analyze_label_features.py`
- 전체 descriptor: `output/label_feature_analysis/descriptors.csv`
- Confusion matrix: `output/label_feature_analysis/confusion_matrix.csv`
- 클래스 쌍 비교: `output/label_feature_analysis/pair_feature_comparison.csv`
- 실제 오답 비교: `output/label_feature_analysis/error_feature_comparison.csv`
- 요약: `output/label_feature_analysis/summary.json`
