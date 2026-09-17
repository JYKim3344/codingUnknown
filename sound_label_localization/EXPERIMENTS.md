# 공간 오디오 실험 기록

고정 validation 분할은 train 9,600개 / validation 2,400개다. Local Joint가 모델 선택 지표다.

## 후보 c1·c2·c3 — 2026-09-16

v9 기준선(Public `0.74748`)과 direction-roll(Public `0.74753`) 위에서 세 단계로 나눠 올렸다.
각 단계는 한 가지만 바꾼다. c1은 결합 규칙, c2는 클래스 분기, c3은 방향 분기다.
학습·검증 분할, 모델 구조, 추론 경로(세 모델 1회 순전파)는 모두 v9 그대로이고
추론 연산량도 `98.937428 MMAC`에서 변하지 않는다.

| 후보 | 바꾼 것 | OOF Joint | 클래스 | 방향 ±5° | fold 개선 | MMAC | Public |
|---|---|---:|---:|---:|---:|---:|---:|
| v9 | 기준 | 0.839782 | 87.058% | 92.742% | - | 98.937428 | 0.74748 |
| v9+roll | 방향 모델 time-roll | 0.843257 | 87.058% | 93.725% | 5/5 | 98.937428 | 0.74753 |
| **c1** | 결합·디코딩 규칙 | **0.852452** | 87.642% | 94.392% | 5/5 | 98.937428 | **0.75241** |
| **c2** | c1 + 학생 B 잡음 증강 | **0.857276** | 88.100% | 94.392% | 4/5 | 98.937428 | **0.75356** |
| **c3** | c2 + 방향 모델 96 epoch | **0.859016** | 88.100% | 94.967% | 4/5 | 98.937428 | **0.75579** |

### 단계별 Public 전달률 (2026-09-17 세 후보 모두 제출 완료)

| 단계 | Δ로컬 | ΔPublic | 전달률 | 바뀐 분기 |
|---|---:|---:|---:|---|
| v9 → v9+roll | +0.003475 | +0.00005 | 1% | 방향 |
| v9+roll → c1 | +0.009195 | **+0.00488** | **53%** | 결합·디코딩 규칙 |
| c1 → c2 | +0.004824 | +0.00115 | **24%** | 클래스 |
| c2 → c3 | +0.001740 | **+0.00223** | **128%** | 방향 |
| **v9 → c3 합계** | **+0.019234** | **+0.00831** | **43%** | — |

네 단계가 모두 같은 방향으로 움직였고 총 `+0.00831`이다. 다만 Public은 1,000개뿐이고
c2는 label 622행, c3은 azimuth 836행(전체 5,000 기준)만 바꿨으므로 Public 표본에서
실제로 달라진 행은 각각 `120~170`개 수준이다. **개별 단계의 `+0.001~+0.002`는 표본
잡음과 구분하기 어렵다.** 합계 `+0.00831`과 c1의 `+0.00488`만 잡음 위로 본다.

그럼에도 방향은 일관된다. 두 가지를 기록해 둔다.

1. **자유 파라미터가 없는 규칙 변경이 가장 잘 전달됐다**(c1, 53%). expected 디코딩은
   채점식에서 직접 유도한 것이고 결합 가중치도 교차적합으로 골랐다.
2. **방향 분기 변경이 클래스 분기 변경보다 잘 전달됐다**(128% 대 24%). 로컬 ±5°는
   이미 `94~95%`로 천장에 가까워 방향 개선이 로컬에서 압축돼 보인다. 미학습 HRTF·실내
   조건인 Public/Private에는 방향 여유가 더 남아 있을 가능성이 높다.
   `v9 → v9+roll`이 1%였던 것과는 어긋나므로, 방향 변경이면 무조건 전달된다는 뜻은 아니다.

주의: 이 관찰은 "어떤 **종류**의 변경이 전달되는지"에 대한 사전 확률을 갱신하는 데만 쓴다.
특정 하이퍼파라미터를 Public 점수에 맞춰 고르는 것은 규정 위반이다.

세 제출 파일은 서로 겹치지 않는 열만 바꾸도록 설계했다. 단계별 전달 여부를 분리해서 볼 수 있다.

| 비교 | label 변경 | azimuth 변경 | 분리되는 요소 |
|---|---:|---:|---|
| direction-roll → c1 | 225 | 936 | 결합·디코딩 규칙 |
| c1 → c2 | 622 | **0** | 클래스 모델 잡음 증강 |
| c2 → c3 | **0** | 836 | 방향 모델 학습 길이 |

산출물: `c1.ipynb`, `c2.ipynb`, `c3.ipynb`, `fusion.py`, `candidates.py`,
`improve_experiments.py`, `compare_candidates.py`, `build_candidate_notebooks.py`,
`run_candidate_notebook.py`, `submission_c1.csv`, `submission_c2.csv`, `submission_c3.csv`.

### c1 — 결합·디코딩 규칙 (재학습 없음)

학습된 가중치를 하나도 바꾸지 않고 세 규칙만 교체했다.

| 단계 | OOF Joint | 증가 | 클래스 | ±5° |
|---|---:|---:|---:|---:|
| v9 (argmax·산술 0.5) | 0.839782 | - | 87.058% | 92.742% |
| + 방향 모델 time-roll 교체 | 0.843257 | +0.003474 | 87.058% | 93.725% |
| + expected 디코딩 | 0.844942 | +0.001686 | 87.058% | 93.933% |
| + 클래스 기하평균 결합 | 0.847873 | +0.002931 | 87.342% | 93.933% |
| + 교차적합 가중치 0.30/0.40 | **0.852452** | +0.004578 | 87.642% | 94.392% |

- **expected 디코딩**은 확률 최대 각도 대신 채점식의 기대 적중 `Σ_δ P(|a − 참값| ≤ δ)`를
  최대화하는 각도를 고른다. 방위각 격자가 5~15°로 불균등해 두 값이 달라지는 구간이 있다.
  채점식에서 직접 유도한 규칙이라 validation에 맞춰 고른 자유 파라미터가 없다.
- **가중치·결합 방식·디코딩 규칙을 전부 교차적합으로 골랐다.** fold k의 설정은 나머지 4개
  fold에서만 고르고, 5개 fold가 모두 `(azimuth 0.30, class 0.40, geometric, expected)`을
  뽑았다. 교차적합 OOF와 고정 설정 OOF가 `0.852452`로 같아 선택 편향이 없다.
- fold별 joint 변화는 `+0.00987 / +0.00539 / +0.01442 / +0.00755 / +0.00872`로 5/5 개선이다.
- direction-roll 교체분 `+0.003474`는 이미 Public에서 `+0.00005`로 전달되지 않은 것이
  확인된 부분이다. c1에서 **새로 추가된 부분은 결합·디코딩 규칙의 `+0.009195`**다.
- `submission_c1.csv` SHA-256 `54949bd02d0495f5e0b3621801c024a5006be51bcd56b70474bf60fad5dbbfe1`.
  direction-roll 제출 대비 label 225개, azimuth 936개가 다르다.
- `submission_c2.csv` SHA-256 `cbaeb0e009bf5716e54269406c1e3094666a76fb768d6c0e14268b59d0a9c75a`.
  c1 대비 label 622개가 다르고 azimuth는 완전히 같다.
- **Kaggle Public `0.75356`.** v9 `0.74748` 대비 `+0.00608`, direction-roll `0.74753` 대비
  `+0.00603`이다. c1을 따로 제출하지 않았으므로 이 상승분에는 결합·디코딩 규칙과
  잡음 증강이 함께 들어 있다. 두 요소의 분리는 c1을 제출해야 확인된다.


### c2 — 학생 B 잡음 증강

클래스 분기 하나만 다시 학습했다. 선생 3개·증류 온도·비중·48 epoch·seed·V4Up·방향 모델은 그대로다.

- 학습 입력의 50%에 파형 단계 색 잡음(SNR 10~30 dB, 공통 성분과 좌우 독립 성분 혼합)을 더한다.
  선생 예측은 깨끗한 입력에서 뽑고 학생만 잡음 입력을 본다.
- 학생 B 단독 정확도는 fold 0에서 `86.042% → 87.458%`(+1.416%p)다.
- 결합 후 OOF는 `0.852452 → 0.857276`(+0.004824), 클래스 `87.642% → 88.100%`(+0.458%p)다.
- fold별 joint 변화는 `+0.00451 / +0.00579 / +0.01182 / +0.00350 / -0.00147`로 4/5 개선이다.
- fold 편차는 `0.017555 → 0.011582`로 줄었다.
- 교차적합 설정은 5/5 fold에서 `(azimuth 0.30, class 0.35, geometric, expected)`로 일치했다.
  학생이 세지면서 V4Up 클래스 비중이 0.40에서 0.35로 내려갔다.
- 근거는 이 저장소의 별도 계열 기록이다. 같은 잡음·mask 증강을 label 모델에 넣었을 때
  로컬 Macro-F1 `+0.024`, Public `0.67009 → 0.70182`였다. SON 계열의 v5_noise·v6·v7이
  Public에서 내려간 것과 달리 c2는 **방향 단서를 쓰지 않는 모노 클래스 모델에만** 잡음을 넣는다.

### c3 — 방향 전용 모델 96 epoch

방향 분기 하나만 바꿨다. 채널 폭 0.95, time-roll, soft azimuth 손실, seed, V4Up,
학생 B, 결합 규칙은 그대로다. 학습 길이는 추론 비용을 늘리지 않는다.

- 교차적합 OOF는 `0.857276 → 0.859016`(+0.001740), 방향 ±5°는 `94.392% → 94.967%`(+0.575%p)다.
- fold별 joint 변화는 `-0.00087 / +0.00364 / +0.00279 / +0.00288 / +0.00140`로 4/5 개선이다.
- 교차적합 설정은 결합 방식·디코딩은 5/5 fold에서 `geometric`·`expected`로 같았지만
  방위 가중치가 `0.25 / 0.30 / 0.35`로 갈렸다. 중앙값 `0.30`을 고정값으로 쓰고,
  정직한 추정값은 교차적합 `0.859016` 쪽으로 본다(고정 가중치 OOF는 `0.859434`).
- v9 대비 `+0.019234`로 측정 노이즈 `0.0130`을 넘는다. 클래스 정확도는 c2와 같다.
- `submission_c3.csv` SHA-256 `fda152638052ba5f1ffd4aad8c0e99f2265fb38d5e1326209b68125c03fbc1ad`.
  c2 대비 azimuth 836개가 다르고 label은 완전히 같다.
- 이 프로젝트에서 "학습을 늘려 얻은 로컬 이득"이 Public으로 전달된 사례는 아직 없다(v10b).
  c2와 겹치지 않는 열만 바뀌므로 제출하면 방향 분기 단독 효과를 바로 확인할 수 있다.

### 블록별 한계 기여 (c2 기준 OOF)

예산 재배치가 가능한지 확인하려고 각 모델을 빼 보고 예산을 초과하는 구성도 참고로 쟀다.

| 구성 | MMAC | Joint | 클래스 | ±5° |
|---|---:|---:|---:|---:|
| c2 전체 | 98.94 | 0.857276 | 88.100% | 94.392% |
| V4Up 제거 | 62.00 | 0.841699 | 86.817% | 93.992% |
| 학생 B 제거 | 65.73 | 0.801044 | 82.342% | 94.392% |
| 방향 전용 제거 | 70.14 | 0.835370 | 88.100% | 89.167% |
| + 두 번째 학생(예산 초과) | 132.15 | 0.862495 | 88.700% | 94.392% |

- 두 번째 클래스 모델은 `+0.005219`지만 `33.21 MMAC`가 더 든다. 방향 전용을 빼면 `-0.021906`,
  V4Up을 빼면 `-0.015577`이므로 예산 안에서 자리를 만들 방법이 없다.
- 방향 전용을 절반 폭으로 줄여도 `18.9 MMAC`밖에 못 만들고 이미 `-0.0057`(기록된 10 MMAC 실험)
  비용이 든다. 현재 세 모델 배분은 100 MMAC 제한 아래에서 거의 최적으로 본다.

### 오차 구조 (c1 기준, OOF 12,000개)

- 각도를 전부 맞춰도 joint 상한은 `0.876`이고, 클래스를 전부 맞추면 `0.972`다.
  **클래스가 방위각보다 약 5배 큰 병목**이라서 c2에서 클래스 분기를 먼저 손봤다.
- 약한 클래스: alarm `80.4%`, footsteps `81.2%`, speech `82.1%`, engine `83.7%`.
- 주요 혼동: `alarm→engine` 99, `footsteps→engine` 87, `speech→alarm` 73.
- 약한 각도: `-55°` ±5° `77.3%`, `55°` `81.5%`, `-65°` `84.8%`. 격자 간격이 10~15°인 바깥 구간이다.

### 폐기 — 좌우 공통 EQ 증강

멜 축 위의 매끄러운 임의 이득 곡선을 L과 R에 똑같이 더하는 증강을 시험했다. ILD와
cos/sin IPD 채널은 수치가 완전히 일치해 방향 단서가 보존되는 것을 확인했다.

| 실험 | 적용 대상 | 판정 근거 | 상태 |
|---|---|---|---|
| `direction_roll_eq` | 방향 전용 모델 | fold 0 joint `0.847228 → 0.846391` | fold 0 선별에서 폐기 |
| `v4up_eq` | V4Up | 5-fold OOF `0.852452 → 0.850589`, fold 편차 `0.0176 → 0.0246` | 폐기 |
| `student_noise_eq` | 학생 B (잡음 위에 추가) | fold 0 joint `0.850729 → 0.850181`, 단독 `87.458% → 86.542%` | fold 0 선별에서 폐기 |

### 폐기 — 그 밖의 c3 후보

| 실험 | 내용 | 결과 | 상태 |
|---|---|---|---|
| `student_noise_hetero` | 증류 선생에 스테레오 V4Up 추가 | fold 0~3 joint 평균 `-0.00030` | 폐기 |
| `student_noise_born` | c2 학생을 네 번째 선생으로 재사용 | fold 0 `-0.002738`, 단독 `87.458% → 86.500%` | 폐기 |
| `student_noise_mixup` | 학생 B에 mixup(alpha 0.4) | fold 0 `-0.005551`, fold 1 `-0.003684` | 폐기 |
| `student_noise_teachers` | 선생 3개도 잡음 증강으로 재학습 | fold 0 `-0.006768` | 폐기 |
| `direction_aux02` | 방향 모델에 클래스 손실 0.2 | 방향 ±5° `93.67% → 92.50%`, 최선 joint `-0.004291` | 폐기 |
| `direction_aux05` | 방향 모델에 클래스 손실 0.5 | 방향 ±5° `93.67% → 91.13%`, 최선 joint `-0.007669` | 폐기 |

- `direction_aux`의 보조 클래스 머리는 `160×8 = 0.00128 MMAC`뿐이라 사실상 공짜로 세 번째
  클래스 구성원을 얻을 수 있는 구조였다. 단독 클래스 정확도는 `78.4%`(0.2)·`82.4%`(0.5)까지
  올랐지만 결합 클래스 이득은 `+0.1%p`에 그쳤고 방향 손실이 훨씬 컸다.
  **v9의 "방향 전용" 분리 설계가 옳다는 재확인**으로 기록한다.
- 선생을 늘리거나 바꾼 세 실험(`hetero`·`born`·`teachers`)이 모두 내려갔다. v8이 정한
  선생 3개(시드 17·1017·2017, 24 epoch, 증강 없음) 구성이 이미 이 학생에 맞춰진 것으로 본다.

- `v4up_eq`는 단독 지표(클래스 `82.750% → 82.500%`, ±5° `88.583% → 88.667%`)가 사실상
  같은데도 결합 후에는 내려갔다. 교차적합 설정도 fold마다 갈려 고정값을 쓸 근거가 없었다.
- 스펙트럼 색을 흔드는 증강은 방향에는 무해했지만 클래스 단서를 깎는 쪽으로 작용했다.
  클래스 구분이 대역별 에너지 비율에 의존한다는 `LABEL_CONFUSION_FEATURE_ANALYSIS.md`의
  관찰과 방향이 맞는다.

## SON v9 기준선 이식 — 2026-09-16

- `origin/SON` commit `b3dcedf`의 v9 실행 모듈을 소스 해시와 함께 `v9_reproduction.ipynb`에 내장했다.
- 격리된 출력 디렉터리에서 smoke, 12,000개 5-fold OOF, 전량학습·5,000개 추론 경로를 모두 실행했다.
- 깨끗한 재학습 결과는 OOF `0.8398`, 클래스 정확도 `87.06%`, 방향 ±5° `92.74%`, fold 편차 `0.0171`이다.
- SON 기록 `0.8347 / 86.48% / 92.8%` 대비 joint `+0.0051`, 클래스 `+0.58%p`, 방향 `-0.06%p`다. 성능 저하는 없지만 사전 정확 재현 허용오차를 근소하게 벗어나 완전 동일 재현으로 기록하지 않는다.
- 차이는 SON 측정의 기존 `quick_*`·이전 OOF 산출물 재사용과 깨끗한 전면 재학습의 차이, CUDA 학습 비결정성으로 해석한다.
- 세 모델의 추론량은 `98.937428 MMAC`, 파라미터 합은 `497,419`이며 제한을 통과한다.
- 최종 `submission_v9_reproduced.csv`는 5,000행, 열·ID 순서·중복·결측·허용 label/azimuth 검사를 모두 통과했다. SHA-256은 `7c8c44ecfa7a77b3f7eb80db55f7094e56048eb377170fe9a38fe6c269bc153a`다.
- 후속 실험의 우선순위와 기대 효과는 `V9_FOLLOWUP_PLAN.md`에 기록했다.

## v9 방향 시간 이동 — 2026-09-16

- 변경은 방향 전용 모델 학습의 시간축 원형 이동 하나뿐이다. V4Up·학생 B·모델 구조·48 epoch·손실·seed·결합 방식은 v9과 동일하게 유지했다.
- 기존 v9의 5-fold V4Up·학생 B 예측을 재사용하고, `direction_roll`만 fold마다 다시 학습했다.

| 지표 | v9 기준 | direction-roll 교체 | 변화 |
|---|---:|---:|---:|
| OOF Joint | 0.839782 | **0.843257** | +0.003474 |
| 클래스 정확도 | 87.058% | 87.058% | 동일 |
| 방향 ±5° | 92.742% | **93.725%** | **+0.983%p** |
| 방향 ±10° | 97.500% | **97.692%** | +0.192%p |
| 방향 ±20° | 98.833% | 98.850% | +0.017%p |

- fold별 방향 ±5° 변화는 `+1.25 / +1.42 / +0.42 / +0.50 / +1.33%p`로 5/5 fold에서 개선됐다.
- fold별 joint 변화도 `+0.00344 / +0.00531 / +0.00120 / +0.00139 / +0.00604`로 5/5 fold에서 양수였다.
- Joint 증가는 측정 노이즈 `0.013`보다 작으므로 joint 자체의 확정 개선으로 보지 않는다. 다만 사전에 정한 방향 승격 기준인 4/5 fold 개선, 전체 ±5° `+0.5%p`, joint 비열등을 모두 통과했다.
- 추론 구성과 연산량은 모델 교체 전후 동일한 `98.937428 MMAC`다.
- 전량 12,000개로 direction-roll을 다시 학습해 `output/v9_direction_roll/run/submission_v9_direction_roll.csv`를 만들었다. 5,000행 제출 양식 검사를 모두 통과했다.
- CSV SHA-256: `668ed1c58b9a6b9ca66d6532cd6be3ebf71868729c57da8d026e1c6cff9fe665`.
- Kaggle Public 점수는 `0.74753`이다. 기존 v9 `0.74748` 대비 `+0.00005`로 리더보드 흔들림보다 훨씬 작아 사실상 동률이다.
- 최종 판정은 **성능 유지, Public 개선 근거 없음**이다. 로컬 방향 ±5° 개선은 일관됐지만 Public 점수 상승으로 전달됐다고 볼 수 없다.
- v9을 기준선으로 계속 유지하며, 다음 실험은 사용자 확인 전까지 진행하지 않는다.

## v9 방향 분기 10 MMAC 경량화 — 2026-09-16

- 변경은 direction-roll 방향 분기의 채널 폭 축소 하나뿐이다. V4Up·학생 B·time-roll·48 epoch·seed·결합 방식은 유지했다.
- 라벨을 보지 않고 MMAC만으로 상한 미만 최대 폭을 골랐다. 선택 채널은 `(16, 24, 24, 32, 32, 48, 48, 64, 80)`이다.

| 지표 | direction-roll 기준 | 10 MMAC 교체 | 변화 |
|---|---:|---:|---:|
| OOF Joint | 0.843257 | 0.837579 | -0.005677 |
| 클래스 정확도 | 87.058% | 87.058% | 동일 |
| 방향 ±5° | 93.725% | 92.283% | -1.442%p |
| 방향 ±10° | 97.692% | 97.333% | -0.358%p |
| 방향 ±20° | 98.850% | 98.708% | -0.142%p |

- fold별 방향 ±5° 변화는 `-2.125 / -1.750 / -1.167 / -1.042 / -1.125%p`로 5/5 fold에서 하락했다.
- 방향 분기 연산량은 `28.792692 → 9.896336 MMAC`(-65.63%), 전체 연산량은 `98.937428 → 80.041072 MMAC`(-19.10%)다.
- 사전 승격 기준인 방향 ±5° -1.0%p 이내와 joint -0.005 이내를 모두 소폭 넘었다. 따라서 **폐기**하고 전체 학습·제출 생성은 실행하지 않았다.
- 재현 스크립트: `v9_direction_roll_experiment.py --mode run --direction-budget-mmac 10`.
- 상세 결과: `output/v9_direction_roll_10mmac/run/report.json`, `oof_fold_results.csv`.

## 외부 초경량 azimuth 구조 선별 — 2026-09-16

- `azimuth_ultralight_5models.ipynb`에 외부 연구 기반 5개 구조를 각각 핵심 블록을 유지하는 최소 폭으로 구현했다.
- 간이 선별은 fold 0(train 9,600 / validation 2,400), seed 17, time-roll, soft azimuth loss, 12 epoch 조건이다.
- MMAC은 신경망 Conv·Linear·GRU 순전파만 포함하며 STFT·PGCC 전처리 비용은 포함하지 않았다.

| 모델 | MMAC | Parameters | MAE | ±5° | ±10° | ±20° | 판정 |
|---|---:|---:|---:|---:|---:|---:|---|
| LightDOA-Min | 0.320324 | 633 | 16.550° | 50.167% | 64.167% | 79.375% | 폐기 |
| BinauralCNN-Min | 3.698448 | 1,653 | 12.990° | 54.667% | 69.875% | 83.417% | 폐기 |
| CP-Mobile-DOA-Min | 1.736748 | 1,937 | 10.404° | 64.958% | 78.708% | 88.667% | 확장 후보로만 유지 |
| PGCC-PHAT-CNN-Min | 0.029420 | 529 | 46.606° | 14.625% | 22.208% | 37.708% | 폐기 |
| FN-SSL-Tiny | 0.134500 | 341 | 21.442° | 35.083% | 48.667% | 66.875% | 폐기 |

### 입력·출력 무결성 확인

- Spatial 계열 입력은 유한값 `5×64×201`이며 채널 순서는 `L log-mel / R log-mel / ILD / cos(IPD) / sin(IPD)`로 확인했다.
- 좌우 교환 시 `L↔R`, `ILD→-ILD`, `cos(IPD)` 유지, `sin(IPD)→-sin(IPD)`가 오차 0으로 일치했다. 학습 azimuth도 함께 부호 반전된다.
- PGCC 입력은 실제 train L/R waveform에서 생성된 유한값 `1×10×33`이다.
- 실제 방향 격자는 `[-80, -65, -55, -45, -40, ..., 55, 65, 80]`의 25개다. 모든 모델 출력은 25 logits이고, `azimuth_idx → 실제 각도`가 정확히 일치했다.
- 따라서 네 모델의 낮은 점수를 입력 shape·좌우 보정·각도 매핑 오류로 설명할 근거는 없다. 초소형 용량의 성능 부족으로 판정하고 LightDOA, BinauralCNN, PGCC-PHAT CNN, FN-SSL을 폐기한다.

### CP-Mobile 10 MMAC 확장

- 라벨을 보지 않고 width 4~64의 MMAC만 측정해 상한 미만 최대인 width 12를 선택했다.
- 구조는 `5ch stem → residual inverted bottleneck 4개 → GAP → 25-class head`이고, `9.504900 MMAC`, 10,177 parameters이다.
- 동일 fold 0·seed·time-roll·soft loss에서 48 epoch를 학습했다.

| 모델 | MMAC | MAE | ±5° | ±10° | ±20° |
|---|---:|---:|---:|---:|---:|
| SpatialCNN-50% | 9.896336 | **3.542°** | **89.958%** | **96.250%** | **98.083%** |
| CP-Mobile width 12 | 9.504900 | 4.540° | 85.333% | 94.458% | 97.333% |
| CP-Mobile 차이 | -0.391436 | +0.998° | -4.625%p | -1.792%p | -0.750%p |

- 같은 10 MMAC 급에서 SpatialCNN보다 모든 방향 지표가 낮고 ±5° 격차가 4.625%p로 크다. **CP-Mobile도 폐기**하며 5-fold·전체 학습·제출은 진행하지 않는다.
- Notebook은 결과·checkpoint를 저장하지 않도록 요청된 구성이므로 실행 출력과 본 문서에만 결과를 남겼다.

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

## Label 집중 개선 — 2026-09-14

`label_experiments.py`는 test 파일을 열지 않고 `final_submission.ipynb`의 고정 9,600/2,400 split만 사용한다. Azimuth는 변경하지 않으며, 아래 1차 선별 지표는 Label Macro-F1이다.

| 실험 | Head | 증강 | 최고 epoch | Label Macro-F1 | 정확도 | Label MMAC | 상태 |
|---|---|---|---:|---:|---:|---:|---|
| baseline_global_s17 | Global mean/std | 좌우 반전 | 43 | 0.820677 | 0.821250 | 60.455520 | 기준선 재현 |
| noise_light_s17 | Global mean/std | 좌우 반전 + colored noise(p=0.5, SNR 10~30 dB) | 17 | **0.837441** | **0.837500** | 60.455520 | 유망 |
| tpp_clean_s17 | Temporal pyramid mean/std(1/2/4) | 좌우 반전 | 9 | 0.805254 | 0.803333 | 60.472800 | 폐기 |
| attention_clean_s17 | Attentive mean/std | 좌우 반전 | 9 | 0.796942 | 0.797083 | 60.667290 | 폐기 |
| noise_mild_s17 | Global mean/std | 좌우 반전 + colored noise(p=0.35, SNR 15~35 dB) | 36 | 0.828583 | 0.829167 | 60.455520 | 보류 |
| mask_s17 | Global mean/std | 좌우 반전 + 동일 채널 time/frequency mask(p=0.5) | 32 | 0.837221 | 0.837500 | 60.455520 | 유망 |
| noise_mask_s17 | Global mean/std | 좌우 반전 + noise(p=0.5, 10~30 dB) + mask(p=0.25) | 48 | **0.844693** | **0.845417** | 60.455520 | 현재 최고 |
| baseline_global_s29 | Global mean/std | 좌우 반전 | 22 | 0.821971 | 0.821667 | 60.455520 | 반복 기준선 |
| noise_mask_s29 | Global mean/std | 좌우 반전 + noise(p=0.5, 10~30 dB) + mask(p=0.25) | 41 | 0.832496 | 0.832500 | 60.455520 | seed 재현 성공 |
| noise_mask_ls05_s17 | Global mean/std | noise+mask + label smoothing 0.05 | 23 | 0.843183 | 0.842917 | 60.455520 | 보류 |

### baseline_global_s17

- 기존 seed 17, lr 0.001, weight decay 0.001, dropout 0.1, 최대 50 epoch 설정을 재현했다.
- 기존 기록 0.820776과의 Macro-F1 차이는 -0.000099로 작다.
- 실행 산출물: `output/label_experiments/baseline_global_s17/`.

### noise_light_s17

- 외부 음원 없이 white/저역 통과 Gaussian noise를 만들고, 공통·채널 독립 성분을 섞어 train waveform의 50%에 10~30 dB SNR로 적용했다. Validation과 test에는 증강하지 않았다.
- 기준선 대비 Macro-F1 +0.016763, 정확도 +0.016250이며 validation loss도 0.932069에서 0.609547로 낮아졌다.
- Speech F1은 0.778182→0.809107, engine F1은 0.765432→0.795527, footsteps F1은 0.734622→0.751613으로 개선됐다.
- Footsteps recall은 0.696667→0.776667로 상승했지만 precision은 0.776952→0.728125로 하락했다. Macro-F1 개선과 별개로 과다 예측 문제는 남아 있다.
- 실행 산출물: `output/label_experiments/noise_light_s17/`.

### tpp_clean_s17

- Backbone은 유지하고 시간축을 1/2/4개 구간으로 나눈 mean/std head만 비교했다.
- 기준선 대비 Macro-F1 -0.015424로 하락했다. 음원 위치 이동에 대한 불변성을 약화하고 head 차원을 늘린 영향일 수 있으나, 단일 split 결과만으로 원인을 확정하지 않는다.
- 실행 산출물: `output/label_experiments/tpp_clean_s17/`.

### attention_clean_s17

- 주파수 평균 후 학습된 시간 가중치로 mean/std를 계산했으나 기준선 대비 Macro-F1 -0.023735로 하락했다.
- TPP와 attention이 모두 하락했으므로 이번 라운드에서는 기존 global pooling을 유지한다.
- 실행 산출물: `output/label_experiments/attention_clean_s17/`.

### noise_mild_s17

- 기준선 대비 Macro-F1 +0.007906이지만 `noise_light_s17`보다 -0.008857 낮다.
- 약한 noise도 효과는 있으나 이번 split에서는 p=0.5, SNR 10~30 dB 설정이 더 좋다.
- 실행 산출물: `output/label_experiments/noise_mild_s17/`.

### mask_s17

- 모든 특징 채널에 같은 시간·주파수 mask를 적용해 채널 관계를 보존했다.
- 기준선 대비 Macro-F1 +0.016544이며 `noise_light_s17`보다 -0.000219로 사실상 같은 단일 split 성능이다.
- Footsteps precision/recall/F1은 0.735016/0.776667/0.755267로 noise 단독보다 precision과 F1이 조금 높다.
- 실행 산출물: `output/label_experiments/mask_s17/`.

### noise_mask_s17

- Noise 단독에 절반 강도의 mask를 조합해 Macro-F1 0.844693을 기록했다. 기준선 대비 +0.024015, noise 단독 대비 +0.007252다.
- Footsteps precision/recall/F1은 0.773649/0.763333/0.768456으로 noise 단독의 precision 하락을 회복했다.
- Speech/engine/typing F1은 0.804270/0.809135/0.900990이다. 기준선 대비 speech +0.026088, engine +0.043703, typing +0.040990이다.
- 모델 구조와 추론 연산량은 기준선과 동일하다. 실행 산출물: `output/label_experiments/noise_mask_s17/`.

### Seed 반복 검증

- Seed 17에서 baseline→noise+mask는 0.820677→0.844693(+0.024015)이다.
- Seed 29에서 baseline→noise+mask는 0.821971→0.832496(+0.010525)이다.
- 두 seed 평균은 baseline 0.821324, noise+mask 0.838594로 평균 +0.017270이며 두 seed에서 모두 개선됐다.
- 동일 validation split의 초기화 반복이므로 미학습 환경 일반화를 직접 보장하지는 않는다.

### noise_mask_ls05_s17

- Label smoothing 0.05를 추가했으나 무규제 `noise_mask_s17`보다 Macro-F1이 0.001510 낮았다.
- Calibration에는 이점이 있을 수 있으나 현재 선택 지표에서 근거가 없으므로 채택하지 않는다.
- 실행 산출물: `output/label_experiments/noise_mask_ls05_s17/`.

### 합성 잡음 stress test

동일한 validation waveform과 stress seed를 사용해 baseline과 `noise_mask_s17`을 비교했다. 모델 선택에는 test 데이터나 Public 점수를 사용하지 않았다.

| 평가 조건 | Baseline Macro-F1 | Noise+mask Macro-F1 | 차이 |
|---|---:|---:|---:|
| Clean | 0.820677 | 0.844693 | +0.024015 |
| Colored noise 20 dB | 0.808851 | 0.841337 | +0.032486 |
| Colored noise 10 dB | 0.732631 | 0.820973 | +0.088342 |
| Colored noise 5 dB | 0.629514 | 0.772991 | +0.143476 |

- 잡음이 강할수록 개선 폭이 커져 noise+mask 학습의 강건성 효과가 확인됐다.
- Stress noise는 실제 test noise 분포의 추정치가 아니라 train-only 가설 검증용 합성 corruption이다.
- 결과 파일: `output/label_experiments/stress_results.json`.

### 전체 train 재학습 및 로컬 제출 후보

- Seed 17/29의 validation 최고 epoch 48/41을 근거로 epoch 45를 사전에 고정하고 전체 train 12,000개를 `noise_mask_full_s17`로 재학습했다.
- 최종 train 증강 조건은 좌우 반전 p=0.5, colored noise p=0.5·SNR 10~30 dB, 동일 채널 time/frequency mask p=0.25다.
- 모델은 127,718 parameters, label 60.455520 MMAC이며 기존 azimuth와 합산하면 90.890848 MMAC로 구조·추론 비용이 바뀌지 않는다.
- 최종 파일 `submission_final.csv`는 기존 `submission.csv`의 azimuth를 그대로 유지하고 전체 train label 모델의 예측만 적용했다. 5,000행 형식 검사를 통과했고 기존 label 중 1,153개가 변경됐다. 이전 후보 `submission_label_aug_full.csv`와 내용 및 SHA-256이 같다.
- Kaggle에는 업로드하지 않았다. 모델: `output/label_experiments/noise_mask_full_s17/final_model.pt`.
- SHA-256: 모델 `4599bbc280954e20b94d64dcfdb35c378c25baa37750542c0a115c09350eb4ff`, CSV `e21734bee1cd5bf54482bf48f1f7b0b1608fc8ebfeeca48f222c85ab1a336ebb`.
- Kaggle Public 점수는 0.70182로, 동일 azimuth를 사용한 이전 `submission.csv`의 0.67009보다 +0.03173 상승했다. 변경된 항목은 label 예측뿐이므로 이번 제출 간 차이는 label 모델 변경에서 발생했다.

## 혼동 특징 개선 — 2026-09-14

혼동 요소의 사전 비교는 `LABEL_CONFUSION_FEATURE_ANALYSIS.md`에 기록했다. 모든 실험은 `noise_mask_s17`의 증강·split·seed를 유지하고 특징만 변경한다.

| 실험 | 추가 특징 | 최고 epoch | Label Macro-F1 | 정확도 | Label MMAC | 기준 대비 | 상태 |
|---|---|---:|---:|---:|---:|---:|---|
| noise_mask_s17 | 없음 | 48 | **0.844693** | **0.845417** | 60.455520 | - | 기준 |
| feature_temporal_maps_s17 | Signed delta + positive flux map | 50 | 0.838968 | 0.838750 | 62.200800 | -0.005724 | 폐기 |
| feature_temporal_desc_s17 | 반복성·순간성 11개 descriptor | 32 | 0.831174 | 0.830833 | 60.456128 | -0.013519 | 폐기 |
| feature_spectral_desc_s17 | 대역 비율·centroid·flatness·entropy 8개 descriptor | 31 | 0.844686 | 0.844583 | 60.456032 | -0.000007 | 폐기 |

### feature_temporal_maps_s17

- Stereo 평균 log-mel의 signed delta와 positive flux를 2개 입력 채널로 추가했다.
- 분석에서 flux는 speech↔footsteps 등에 분리력이 있었지만 footsteps↔knock에는 약했다. 전체 CNN 입력으로 추가했을 때 기준보다 하락해 중복 정보 또는 불필요한 용량 증가로 판단하고 폐기한다.
- 실행 산출물: `output/label_experiments/feature_temporal_maps_s17/`.

### feature_temporal_desc_s17

- 50/100/200/400 ms autocorrelation, temporal crest/CV, delta·positive flux 통계, onset rate를 32차원 projection으로 기존 pooled feature에 결합했다.
- 개별 descriptor의 클래스 쌍 AUC와 달리 8-class CNN 결합에서는 성능이 하락했다. 작은 오답 집단에 대한 과적합 또는 backbone 표현과의 중복 가능성이 있어 폐기한다.
- 실행 산출물: `output/label_experiments/feature_temporal_desc_s17/`.

### feature_spectral_desc_s17

- 저·중·고역 에너지 비율, spectral centroid의 평균·표준편차, flatness, entropy를 32차원 projection으로 결합했다.
- Macro-F1은 0.844686으로 기준보다 0.000007 낮아 사실상 동률이지만, 개선으로 볼 근거는 없다.
- `engine→running_water`는 16→6, `footsteps→alarm`은 14→2로 감소했다. 반면 `running_water→engine`은 11→15, `footsteps→knock`은 17→23, `alarm→speech`는 15→23으로 증가했다. 특정 방향의 개선이 반대 방향 또는 다른 쌍의 악화로 상쇄됐다.
- 클래스 F1은 alarm 0.813559→0.831261, running_water 0.867430→0.882453으로 상승했으나 footsteps 0.768456→0.750842, knock 0.872131→0.855769 등은 하락했다.
- 실행 산출물: `output/label_experiments/feature_spectral_desc_s17/`.

### Pair specialist 검토

- 22개 descriptor를 표준화한 이진 logistic regression을 train split의 각 클래스 쌍 데이터로만 학습했다. 기준 CNN의 1순위 예측이 해당 두 클래스 중 하나일 때만 specialist 결과로 교체했다.
- 판정 threshold는 0.5로 고정했고 validation에 맞춘 threshold 탐색은 하지 않았다.
- 28개 모든 클래스 쌍이 기준 Macro-F1 0.844693보다 낮았다. 가장 작은 하락은 dog_bark↔typing의 -0.004503이었고, 주요 혼동인 engine↔running_water는 -0.012069, footsteps↔knock은 -0.028829였다.
- 전체 클래스 중앙값을 가르는 descriptor가 CNN의 어려운 경계 사례까지 가르지는 못했다. 따라서 별도 후처리는 적용하지 않는다.

### Spectral descriptor 전체학습 제출 후보

- Validation에서는 기준보다 Macro-F1이 0.000007 낮아 채택하지 않았지만, 별도 leaderboard 비교 요청에 따라 F3 구조를 전체 train 12,000개로 재학습했다.
- Seed 17, noise+mask 증강을 유지하고 validation 최고 시점에 맞춰 31 epoch를 사전에 고정했다.
- 모델은 128,278 parameters, label 60.456032 MMAC이며 기존 azimuth와 합산하면 90.891360 MMAC다.
- `submission_spectral_desc.csv`는 5,000행 형식 검사를 통과했고 azimuth는 기존 제출과 같다. 기존 `submission.csv` 대비 label 1,220개, 현재 최고 `submission_final.csv` 대비 993개가 다르다.
- 이 차이 건수는 파일 무결성 확인에만 사용했으며 test 예측 분포를 이용한 모델 조정은 하지 않았다. 이후 별도 Kaggle 제출로 Public 점수를 확인했다.
- Kaggle Public 점수는 0.68385로 현재 최고 `submission_final.csv`의 0.70182보다 -0.01797 낮았다. 최초 `submission.csv`의 0.67009보다는 +0.01376 높지만, noise+mask 단독보다 명확히 낮으므로 폐기한다.
- 로컬에서는 기준과 -0.000007로 사실상 동률이었지만 Public에서는 하락 폭이 컸다. 현재 고정 validation만으로 작은 특징 차이의 test 일반화를 판별하기 어렵다는 사례로 남긴다.
- 모델: `output/label_experiments/spectral_desc_full_s17/final_model.pt`.
- SHA-256: 모델 `95fdf97cfafdc569551215580366d259c6068ae5859be72c27291fb12f40cc25`, CSV `913f4954bd74c3afce78754090a02fba7ebf6ce0b0d761b4325e7e4e7b7a5d10`.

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
