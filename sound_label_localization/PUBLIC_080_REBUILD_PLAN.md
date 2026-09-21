# Public 0.80000을 위한 검증·모델 재설계 실행 계획

작성일: 2026-09-21, 기준 브랜치: `applemango`, 기준 커밋: `9dd6032`.

이 문서는 **계획서**다. 여기서 제안하는 새 모델·스크립트·실험 결과는 아직 구현하거나 측정하지 않았다. 이번 조사에서는 Git 이력, 현재 Markdown 문서 7개, 관련 학습·추론 코드, 기존 로그와 저장된 OOF 예측을 확인했다. 새 학습이나 Kaggle 제출은 실행하지 않았다.

목표는 현재 기록상 최고 Public `0.76890`에서 `0.80000` 이상으로 올라가는 것이다. 필요한 절대 개선은 `+0.03110`이다. 이를 보장하는 기법은 발견되지 않았다. 이 계획은 개선 가능성이 있는 가설을 순서대로 검증하고, 실패한 축에 반복 투자하지 않도록 만든 실행 명세다.

## 0. 후속 에이전트가 먼저 읽을 실행 요약

1. 현재 `AGENTS.md`를 수정하지 않는다. 이 문서를 읽었다는 이유만으로 학습·제출·commit·push가 승인된 것으로 간주하지 않는다. 사용자가 승인한 실행 범위를 확인한다.
2. c27의 기존 CSV·가중치·OOF·runtime을 보존한다. 새 실험은 `r80_` 이름과 별도 출력 경로를 사용한다.
3. 첫 작업은 모델을 키우는 것이 아니라 **입력·분할·예측 ID·연산량·제출 경로의 일치 여부**를 확인하는 것이다. 제5절의 점검을 통과해야 성능 실험을 시작한다.
4. 현재 OOF는 이미 많은 실험에 사용됐다. 기존 5-fold를 개발용으로 유지하되, 다른 분할에서 동일하게 재학습하는 확인 절차를 추가한다. 예전 가중치로 새 검증 분할을 평가하지 않는다.
5. 1차 모델 실험은 세 가지다. **위상 신뢰도를 보존하는 방향 입력**, **방향 모델의 시간축 압축 완화**, **클래스 입력의 로그 평균을 선형 에너지 평균으로 교체**한다.
6. 방향 예산을 크게 늘리는 c34는 자동 채택하지 않는다. 기존 재료로 예산 재배분의 손익을 먼저 확인한다.
7. 1차 선별에서 살아남은 후보 최대 2개만 새로운 확인 분할과 두 번째 초기화 seed로 검증한다. 모든 후보를 처음부터 5-fold로 돌리지 않는다.
8. 좋은 요소만 결합하고 최종 5-fold를 완성한다. 클래스 결합 가중치·방향 디코딩은 train 내부에서 정한다.
9. 전체 train 재학습·추론 경로 측정·CSV 검사를 통과한 후보만 제출 대상으로 제시한다. Kaggle 제출은 별도 승인 범위에 따라 진행한다.
10. Public이 낮으면 제19절의 실패 분기로 이동한다. Public에 맞춰 SNR·클래스 개수·각도 분포·앙상블 가중치를 조정하지 않는다.

**추천 순서:** `A0 → A1 → V0 → D1 → D2 → C1 → D3/C2 → 확인 평가 → 결합 → 최종 학습`. c34와 공유 backbone은 조건부 분기다. 이 문서의 모든 선택 실험을 반드시 수행할 필요는 없다.

## 1. 문제와 제약을 한곳에 고정

### 1.1 과제

- 입력: 약 2초, 16 kHz, 좌우 stereo WAV.
- 학습 데이터: 12,000개. 제출 예측 대상: 5,000개.
- 출력: 전경 음원 하나의 `sound_class`와 `azimuth`.
- 클래스 8개: `speech`, `dog_bark`, `alarm`, `knock`, `footsteps`, `running_water`, `engine`, `typing`.
- **클래스 출력 순서는 위 나열 순서를 사용하지 말고** `data/class_map.csv`의 `class_id` 오름차순으로 정한다.
- 방위각 25개: `[-80,-65,-55,-45,-40,-35,-30,-25,-20,-15,-10,-5,0,5,10,15,20,25,30,35,40,45,55,65,80]`.
- 각도는 선형 거리다. `-80°`와 `+80°`는 160° 차이이며 순환 인접으로 취급하지 않는다.

### 1.2 규정의 출처와 확인 상태

프로젝트 `AGENTS.md`는 2026-09-10 공식 페이지 확인을 근거로 한 작업용 요약이다. 이번 조사에서 [공식 Overview](https://www.kaggle.com/competitions/2026-csu-sw-ai-challenge/overview)와 [Rules](https://www.kaggle.com/competitions/2026-csu-sw-ai-challenge/rules)를 조회했으나 웹 도구로 본문을 가져오지 못했다. 따라서 아래 내용은 **저장소에 보존된 규정 요약**이며, 9월 21일 현재 공식 원문을 재확인했다는 뜻이 아니다.

| 항목 | 계획에서 적용할 조건 |
|---|---|
| 학습 데이터 | 제공 train만 사용 |
| test | 최종 제출 예측과 필수 형식 검사에만 사용 |
| 금지 사항 | test 학습·의사 라벨·수동 라벨·원천 음원 매칭·test 분포에 맞춘 조정 |
| 외부 자원 | 외부 음원·HRTF·RIR·학습된 가중치·embedding 금지 |
| 생성형 AI | 코드·문서·디버깅 보조만 사용. 대회 음원·특징·라벨을 외부 AI에 보내지 않음 |
| 추론 예산 | 프로젝트 구현과 SON 기록에 맞춰 **전체 경로 합계 100 MMAC 미만**으로 운영 |
| 제출 | 기록상 하루 5회 이하, 최종 3개 선택. 실행 전에 현재 공식 안내 재확인 |
| 데이터 보호 | 원본 `data/` 수정 금지, 외부 공개·업로드 금지 |
| 최종 평가 | 기록상 Public 20%, Private 80%. Public 목표와 Private 일반화는 구분 |

`AGENTS.md`에는 `≤100` 표기가 있지만 SON README의 주최측 계산 코드 인용과 현재 builder는 `<100`을 사용한다. 경계값 논쟁을 피하기 위해 신규 구성은 **97 MMAC 이하를 설계 목표**로 삼고, 기존 c27의 98.5881은 보존 기준으로 둔다.

현재 프로파일러는 Conv2d·Linear만 센다. FFT·pooling·attention 가중합·Conv1d·GRU 등이 자동 집계된다고 가정하면 안 된다. 공식 산식으로 셀 부분과 별도로 보고할 실제 계산 비용을 구분한다. 새 연산을 추가할 때 계산 누락을 이용해 예산을 우회하지 않는다.

마감일은 이번 조사에서 확인하지 못했다. 승인 후 첫 실행에서 공식 Timeline을 확인해 제18절의 1일·3일·7일 경로 중 하나를 선택한다.

## 2. 현재 상태: 믿을 수 있는 수치와 보존 대상

### 2.1 Git 이력이 보여 주는 흐름

| 시점/커밋 | 변화 | 해석 |
|---|---|---|
| `c04be1a`, `a188709` | 초기 label 잡음·마스크 및 혼동 분석 | 초기 계열에서는 label 개선이 Public으로 전달된 사례가 있음 |
| `09584c3` | SON v9 이식, direction roll | 재현 가능한 3모델 기준선 확보 |
| `490ef77` | c1~c3 결합·증강·방향 학습 길이 | Public 0.75579까지 상승 |
| `735a587` | c7 해상도 변경, StereoTCN 도입 | 로컬은 상승했으나 Public은 0.75324 |
| `96466df` | c8 방향 잡음 증강 | Public 0.76446 |
| `7af1c4f` | c27 방향 시간 attention | Public 0.76890, 현재 기록상 최고 |
| `9dd6032` | c29~c33 및 진단 도구 | 로컬 상승과 Public 하락의 불일치가 누적 |

`origin/SON`의 현재 로컬 참조는 `52fd790`이며 v10b 결과까지 있다. 원격 fetch로 최신 상태를 확인한 것은 아니다. 현재 작업의 기준은 다른 브랜치가 아니라 `9dd6032`다.

### 2.2 최근 제출 기록

| 후보 | 주된 변경 | 기록된 Public | c27 대비 |
|---|---|---:|---:|
| c7 | 해상도·클래스 구조 | 0.75324 | -0.01566 |
| c8 | 방향 잡음 증강 | 0.76446 | -0.00444 |
| c27 | 방향 시간 attention·4개 주파수 구간 | **0.76890** | 0 |
| c28 | 클래스 축소·방향 GCC 앙상블 | 0.76493 | -0.00397 |
| c29 | 클래스 증강·구성 변경 | 0.75714 | -0.01176 |
| c30 | c27 클래스 구성 유지, 증강 변경 | 0.76436 | -0.00454 |
| c31 | 모노 클래스 모델 2개 | 0.75642 | -0.01248 |
| c32 | 방향 대칭 일관성 학습 | 0.76546 | -0.00344 |
| c33 | 클래스 192ep·방향 288ep | 0.75621 | -0.01269 |

이 표는 저장소 기록이다. Kaggle 계정에서 제출 목록을 재조회하지 않았다. 과거 순위·다른 팀 점수는 현재 순위로 인용하지 않는다.

### 2.3 c27 구성

| 분기 | 실험 이름 | 입력 | 학습 길이 | 기록상 MMAC |
|---|---|---|---:|---:|
| 클래스 1 | `student_mel128` | 좌우 로그멜 평균, 1×128×101 | 48ep | 32.4160 |
| 클래스 2 | `stereo_mel64` | spatial 5×64×201 | 48ep | 36.9328 |
| 방향 | `direction_attn` | spatial 5×128×101 | 96ep | 29.2393 |
| 합계 | 3모델 각 1회 | TTA 없음 | — | **98.5881** |

클래스는 `stereo_mel64`의 비중 0.55, `student_mel128`의 비중 0.45인 기하평균을 고정 구성의 기준으로 둔다. 방향은 `expected` 디코딩이다. 방향 모델의 클래스 head는 학습 목표로 사용하지 않은 출력을 낼 수 있으므로 이를 클래스 앙상블에 넣지 않는다.

재현에서 빠뜨리기 쉬운 증강이 있다. `WaveAugmentDataset.__getitem__`은 학습 시 별도 mask 폭을 지정하지 않아도 `apply_time_frequency_mask`를 호출한다. 기본값은 시간 최대 20프레임·주파수 최대 8밴드이며 두 mask에 각각 적용 확률 0.5를 사용한다. “잡음만”이라는 과거 표의 요약을 실제 설정으로 복사하면 안 된다. 방향 roll은 특징 추출·mask 이후 시간축을 0~T−1만큼 원형 이동한다. 신규 preset은 이 순서까지 보존한다.

이번 조사에서 저장된 5-fold NPZ와 `fusion.py`만 사용해 다시 계산한 값:

| 평가 방식 | Joint | 클래스 정확도 | 방향 ±5° | ±10° | ±20° |
|---|---:|---:|---:|---:|---:|
| c27 고정 클래스 가중치 0.55 | **0.877891495** | 89.6500% | 95.9333% | 98.2500% | 99.2250% |
| 기존 코드의 가중치·규칙 교차적합 | **0.876980002** | 89.5583% | 95.9333% | 98.2500% | 99.2250% |

교차적합의 클래스 가중치는 fold별 `0.55, 0.55, 0.60, 0.55, 0.60`이었다. 문서 일부의 `교차적합 0.87698 / 클래스 89.650%`는 서로 다른 평가 방식을 섞은 표기다. 앞으로 같은 행에 섞지 않는다.

재계산은 예측 파일의 행 순서가 기존 `engine.kfold_split(..., seed=17)`과 같다는 전제다. NPZ에 ID가 없으므로 원천 가중치로 예측 ID를 재확인하는 작업이 여전히 필요하다. 이 값은 새로 학습한 재현 실험 결과가 아니다.

### 2.4 반드시 보존할 파일

- `submission_c27.csv`, `submission_c8.csv`.
- `output/improve/student_mel128/{fold0..4}_model.pt`, `full_model.pt`, 예측 NPZ.
- `output/improve/stereo_mel64/`의 동일 파일.
- `output/improve/direction_attn/`의 동일 파일.
- `output/v9_reproduction/oof/runtime/` 및 원본 내장 소스가 있는 `v9_reproduction.ipynb`.
- `data/class_map.csv`, train CSV의 해시와 기존 fold 배정 규칙.

`output/`과 `AGENTS.md`는 Git ignore 대상이다. Git 커밋만으로 가중치·runtime·지침이 보관된다고 생각하면 안 된다. 승인된 로컬 보관 위치에 해시 목록과 함께 보존한다.

### 2.5 c34의 정확한 상태

`direction_w110_288ep`와 `stereo_mel128_slim_192ep`는 실험 사전에 등록돼 있다. 이번 확인 시 두 이름의 `output/improve/` 디렉터리는 없었다. 따라서 **실행 정의만 있고 학습 산출물은 확인되지 않았다**.

기록된 구성은 방향 37.6279×2회 + 클래스 17.1973 = 92.4531 MMAC이다. 주석에 적힌 방향 78.40 MMAC와 일치하지 않으므로 실제 실행 시 다시 측정해야 한다. 이 구성에 105분이 걸린다는 기록도 이번 환경에서 확인한 시간이 아니다.

## 3. 먼저 바로잡아야 할 해석

### 3.1 “클래스는 test의 병목이 아니다”는 아직 모른다

관측된 사실은 **시험한 클래스 변경이 Public을 안정적으로 올리지 못했다**는 것이다. test 클래스 정답과 각도 정답을 따로 아는 것은 아니다. 모델이 클래스에서 크게 틀리면서도 시험한 개선이 그 오류를 못 고칠 수 있다.

따라서 방향 실험에 우선권을 주되 클래스 연구를 영구 폐쇄하지 않는다. 초기 계열의 label-only 변경은 Public 0.67009→0.70182로 상승한 기록도 있다.

### 3.2 “13개 후보는 모두 같은 참성능이며 c27은 운이다”도 확정할 수 없다

Public 표본은 제출마다 새로 뽑히지 않는다. 같은 CSV는 동일한 평가 집합에서 결정적인 점수를 받는다. 후보들은 학습 데이터·구조·예측을 많이 공유하므로 후보 간 점수는 강하게 상관될 수 있다.

기존 `σ≈0.006`은 특정 두 후보의 **로컬 예측**을 1,000개씩 부분표집해 얻은 차이의 변동성이다. 모든 후보·Public·Private에 동일한 표준오차로 적용할 수 없다. 13회의 독립 정규분포 추첨으로 최대값을 계산해 c27의 개선 전체를 운으로 결론내리는 것도 근거가 부족하다.

올바른 결론은 “반복 선택 편향과 분포 차이가 있어 작은 Public 차이의 일반화를 확신하기 어렵다”다. 반대로 Public 상승이 기록돼 있다는 사실 자체를 지우지도 않는다.

### 3.3 “누수가 1.75%p뿐”은 누수의 상한이 아니다

`leak_test.py`는 특정 지문·유사도 0.60·fold 0·단일 초기화·특정 클래스 모델로, 유사 표본 제거와 무작위 제거를 비교한다. 두 학습 집합은 클래스·각도·음색 난이도 구성이 달라질 수 있다. 유사도 지문이 실제 원천 그룹을 완벽하게 식별한다는 보장도 없다.

따라서 관측된 1.75%p는 그 개입의 차이이지 전체 누수량의 확정 추정치나 상한이 아니다. 그룹 검증을 한 번의 이 수치로 폐기하지 않는다. 다만 실제 원천 ID가 없으므로 음향 군집은 **원천 그룹의 정답이 아닌 스트레스 분할**로 취급한다.

### 3.4 “교차적합을 했으니 선택 편향이 없다”는 범위를 좁혀야 한다

현재 `fusion.crossfit_rules`는 결합 규칙을 고를 때 해당 fold 점수를 직접 쓰지 않도록 한다. 그러나 그 전에 같은 OOF로 구조·증강·epoch·구성원을 수십 번 선택했다. `pick_final.py`도 여러 구성의 교차적합 점수를 다시 정렬한다. 이 전체 탐색의 편향은 남는다.

엄밀한 중첩 평가에서는 바깥 확인 데이터가 내부 모델 학습·teacher 학습·보정·선택 어디에도 들어가면 안 된다. 다른 outer fold를 학습에 포함한 예측들을 그대로 섞어 “완전 독립 중첩 평가”라고 부르지 않는다. [scikit-learn의 중첩 검증 설명](https://scikit-learn.org/1.5/auto_examples/model_selection/plot_nested_cross_validation_iris.html)도 선택과 평가를 분리하는 이유를 설명한다.

### 3.5 학습 정확도 100%는 큰 모델·증류가 무의미하다는 증거가 아니다

학습 집합 암기와 미학습 표본의 표현력은 별개다. teacher의 fit 확률이 뾰족하다는 사실만으로 KD가 정확히 label smoothing과 같다고 말할 수 없다. 실제 KD는 클래스별 비대칭 soft target·온도·학생의 다른 입력을 포함한다.

다만 이번 저장소의 teacher 변경 여러 건이 실패했고 온라인 KD의 이득도 확인되지 않았으므로, **새로운 검증 근거가 나오기 전까지 증류는 낮은 우선순위**가 맞다.

### 3.6 손상 11조건 승리는 11개의 독립 증거가 아니다

같은 600개 음원을 변형한 점수들은 상관된다. 학습에 쓴 합성 잡음과 비슷한 stress를 잘 맞힌다고 실제 배경·잔향으로 일반화한다고 단정할 수 없다. 합성 stress는 취약점 탐지와 회귀 방지에 사용하고, Public 점수를 예측하는 단일 공식으로 사용하지 않는다.

## 4. 0.8 목표를 실제 채점식으로 분해

### 4.1 공식 Joint에 맞는 표기

클래스 `c`의 실제 개수를 `N_c`, 예측 개수를 `P_c`, 클래스와 허용오차 `δ`를 모두 맞힌 개수를 `T_c,δ`라 하면:

```text
F1_c,δ = 2 T_c,δ / (N_c + P_c)
Joint = (1 / 24) × Σ_c Σ_{δ∈{5,10,20}} F1_c,δ
```

클래스가 맞지만 각도가 허용오차 밖이면 해당 클래스에서 FP와 FN을 모두 만든다. 정확도와 Joint는 다르다. 클래스 정확도×방향 정확도를 공식 점수로 사용하지 않는다.

### 4.2 모든 후보에 필요한 오류 보고

각 split에서 다음을 한 묶음으로 저장한다.

1. Joint 및 `F1@5`, `F1@10`, `F1@20`.
2. 클래스 macro-F1·정확도·8×8 혼동 행렬.
3. 방향 `±5/±10/±20`, MAE, 40° 초과 대형 오류 수.
4. 실제 클래스별 방향 성능, `±55/65/80` 외곽 6각도와 중앙 19각도 성능.
5. 각 δ별 `클래스만 실패 / 방향만 실패 / 둘 다 실패 / 둘 다 성공` 개수.
6. 방향만 정답으로 바꾼 가상 Joint, 클래스만 정답으로 바꾼 가상 Joint.
7. 기준 후보 대비 새로 맞힌 ID·새로 틀린 ID와 각도 reward 변화. train 검증 ID만 기록한다.

가상 Joint는 병목을 보는 진단값이다. 두 가상 개선분은 겹치므로 더해서 실현 가능한 상승량이라고 주장하지 않는다.

### 4.3 기대 효과를 다루는 방식

`+0.03110`은 현재 오차 `1−0.76890`의 약 13.46%를 줄이는 크기다. 1,000개·정확한 클래스 균형·예측 개수 유지라는 단순화 아래에서는 세 허용오차를 모두 잃던 약 31개 표본의 완전 복구에 해당한다. 한 허용오차만 개선하면 약 93개의 성공 조건을 더 맞혀야 한다. 실제 macro-F1은 클래스 예측 개수도 변하므로 **규모 감각용 근사**다.

개별 실험에 “Public +0.01 보장” 같은 숫자를 배정하지 않는다. 방향·클래스·결합에서 독립적인 개선을 찾고, 합쳤을 때 실제 train 검증 Joint가 유지되는지 확인한다.

## 5. 단계 A: 재현성과 추론 경로를 먼저 고정

### A0. 파일·환경·기준선 목록 만들기

산출물: `output/r80/audit/manifest.json`, `baseline_metrics.json`, `audit.md`.

실행 승인 뒤 수행할 일:

1. `git status --short`, HEAD, Python 경로·버전, torch·numpy·pandas 버전, GPU 사용 가능 여부를 기록한다.
2. train·class_map·기존 CSV·사용할 checkpoint·runtime 소스의 SHA-256을 기록한다. 음원 원본은 수정하지 않는다.
3. train 메타데이터의 ID 유일성, 8×25 조합, 파일 존재, PCM 채널 수·샘플레이트·길이·sample width를 train만 검사한다.
4. c27 OOF의 shape·확률 합·유한값을 검사한다. `class_prob:[2400,8]`, `az_prob:[2400,25]`가 기본이다.
5. 기존 5-fold 배정 CSV를 ID와 함께 저장한다. fold별 2,400개, train과 val의 교집합 0을 확인한다.
6. 제2.3절의 고정/교차적합 수치를 분리해 재계산한다. 순수 재채점 차이 허용치는 `1e-7`이다.
7. c27 전체학습 가중치가 train에서 잘 맞힌다는 과거 결과를 “test 경로 전체가 완벽하다”의 증거로 확대하지 않는다. loader·ID·특징·출력 매핑을 별도로 확인한다.

이번 환경에서는 `nvidia-smi`가 운영체제 GPU 접근 차단으로 실패했다. 따라서 이 문서의 학습 시간은 현재 GPU에서 새로 측정한 값이 아니다. 실제 학습 승인 후 GPU가 보이지 않으면 GPU 학습은 대기하고 CPU로 가능한 감사·채점·문서 작업을 끝낸다.

### A1. 이번 코드 검토에서 확인한 구체적인 점검 대상

| 대상 | 확인된 코드 상태 | 후속 구현에서 할 일 |
|---|---|---|
| `improve_experiments.run_experiment` | `fold*_pred.npz`가 존재하면 설정 비교 없이 재사용 | 코드·분할·특징·학습 설정 해시가 일치할 때만 재사용 |
| 기존 예측 NPZ | `class_prob` 또는 `az_prob`만 있고 ID 없음 | 신규 예측은 ID·fold·클래스/각도 순서·모델 해시를 함께 저장 |
| `build_candidate.member_model` | 추가 입력 채널 수로 모델은 만들지만 기본 5채널 shape로 측정 | feature spec에서 실제 채널·shape를 단일하게 결정 |
| `build_candidate.loader_for` | 일반 feature dataset만 생성 | GCC·linear ILD 등 특수 입력도 학습과 같은 extractor 사용 |
| `pick_final.direction_probs` | TTA 모델 입력 채널을 5로 고정 | 특수 채널 모델은 지원 구현·검증 전 실행 거부 |
| 기존 mirror 함수 | 기본 5채널만 변환 | 추가 ILD는 부호 반전, GCC는 lag축 반전 등 채널별 변환 명시 |
| 모노 모델 재생성 | 일부 builder가 SE 여부와 무관하게 `MonoTCN` 생성 | 모델 종류·폭·SE·head 설정을 manifest에서 복원 |
| `count_mmac` | Conv2d·Linear만 계산 | 새로운 연산의 공식 집계 기준과 보조 측정을 추가 |
| CSV builder | 추론 후 예산을 검사하고, CSV 저장 후 형식 검사 | 예산은 추론 전, CSV는 메모리 검사 후 새 경로에 원자적으로 저장 |
| `prepare_waveform` | 전달된 sample rate로 실제 resampling을 하지 않음 | train이 전부 16 kHz인지 확인. 다르면 명시적 resampler를 넣는 별도 수정 |
| PCM decoder | sample width를 읽지만 int16으로 해석 | 16-bit PCM 전제를 검사하고 다르면 명시적으로 실패 |

이 문제들은 c27에 실제 오류가 있었다는 확정 진단이 아니다. 특히 c27은 기본 5채널을 사용한다. 그러나 일반 builder를 새 6·7채널 모델에도 안전하다고 가정하면 실패할 수 있다.

### A2. 반드시 통과할 소형 검사

- 채점식: 8개 클래스가 모두 있는 인공 정답에서 완전 정답은 1.0, 클래스 전부 오답은 0.0.
- 각도: `-80→+80`은 실패, ±5·10·20 경계는 포함. degree와 class index 혼용 금지.
- mirror: 두 번 적용하면 원복. 파형 좌우교환 후 추출한 특징과 특징 mirror의 최대 차이가 허용오차 안이어야 한다.
- ID: 순서를 섞은 NPZ를 넣어도 ID로 정렬되거나 명시적으로 거부해야 한다.
- 입력 일치: 같은 train 16개에서 학습용 `augment=False` 경로와 평가·제출용 경로의 특징이 일치해야 한다.
- 캐시: feature 설정 하나를 바꾸면 기존 캐시를 재사용하지 않아야 한다.
- mel 행렬: 각 대역의 합·0이 아닌 FFT bin 수·완전히 빈 필터 수를 저장한다. 특히 mel128의 낮은 대역이 FFT 격자에서 빈 필터 또는 사실상 같은 필터가 되는지 확인한다. 발견해도 기준선은 보존하고 변경은 별도 입력 ablation으로 분리한다.
- profiler: 실제 입력 shape를 사용하고 TTA 2회면 해당 모델 비용도 2배여야 한다.
- 상태 복원: config→model→state_dict 복원 뒤 원래 모델과 같은 logits를 내야 한다.

기본 float32 특징의 동일 경로 비교는 `atol=1e-5, rtol=1e-5`로 시작한다. 불일치가 더 크면 허용치를 먼저 키우지 말고 원인을 조사한다.

## 6. 단계 V: 개발·확인·스트레스 평가를 분리

### V0. 새 검증은 “새 test”가 아니다

이미 train 전체가 과거 실험에 관여했다. 새 seed로 나누더라도 완전히 손대지 않은 데이터가 생기지는 않는다. 새 검증의 목적은 **앞으로의 반복 선택을 제한하고 다른 분할에서 재현성을 확인**하는 것이다. 독립된 대회 test를 대체하지 않는다.

### 6.1 세 종류의 평가

| 이름 | 정의 | 사용 목적 |
|---|---|---|
| `R` | 기존 seed 17 클래스×각도 5-fold | 기존 기록과 비교, 빠른 개발 |
| `H` | seed 271로 새로 만든 80/20 층화 분할 | 동결된 후보의 후속 확인 |
| `G` | train 음향 군집을 통째로 제외하는 1개 고정 분할 | 비슷한 음원이 덜 섞인 조건에서 강건성 확인 |

`R0`, `R1`은 R의 fold 0·1이다. `H`는 각 클래스×각도 셀의 60개를 seed 271로 섞어 12개를 검증, 48개를 학습에 둔다. 정확한 ID 목록을 저장한다.

H 평가 시 **c27도 H의 학습 9,600개로 새로 학습한다**. 모든 teacher·정규화 통계·checkpoint 선택·결합 보정은 그 학습 집합 내부에서만 만든다. 기존 c27 전체학습 가중치나 기존 5-fold teacher를 가져오면 H를 이미 봤을 수 있으므로 확인 평가가 무효다.

H에서는 초기 두 후보와 기준선만 평가한다. 실패 후 H 결과를 계속 보며 후보를 고치면 이후 H는 개발셋으로 전환됐다고 기록한다. 새 seed 분할을 추가해도 과거 노출이 사라졌다고 주장하지 않는다.

### 6.2 G는 원천 ID가 없는 상태의 보조 분할

기존 `source_groups.py`를 출발점으로 사용하되 다음을 고친다.

1. fingerprint 캐시에 train ID·파라미터·코드 해시를 붙인다.
2. 같은 클래스 내부 군집 75개라는 기존 설정을 1차 값으로 고정한다. 모델 점수나 Public과의 일치도를 보고 군집 수를 고르지 않는다.
3. 파형 모노 평균의 위상 상쇄 위험을 고려해 `(P_L+P_R)/2`에서 만든 로그멜 지문을 비교 가능한 후보로 둔다. 이를 실제 원천 ID라고 부르지 않는다.
4. 군집→fold 배정 후 최대 군집 크기, fold 크기, 모든 클래스·각도 support를 보고한다.
5. 한 군집이 전체의 10%를 넘거나 특정 클래스가 검증에서 거의 사라지면 G를 판정 지표로 쓰지 않는다. 파라미터를 성능에 맞춰 반복 수정하지 않는다.
6. 유효하면 G의 fold 0만 기준선과 최종 후보에 사용한다. 처음부터 G 5-fold 전체를 학습하지 않는다.

H와 G는 각각 별도의 학습·검증 실험이다. H 학습 모델로 G를 평가하거나 그 반대로 평가하지 않는다. 실제 공식 source/environment ID가 발견되면 그 ID를 우선 사용한다.

### 6.3 스트레스 평가

빠른 선별: R0에서 클래스×각도 균형 600개를 seed 1701로 고정한다. 확인 단계: 해당 검증 split 전체를 사용한다. 손상 파라미터와 RNG seed는 모든 후보에 동일하다.

고정 조건:

- clean.
- colored noise SNR 20 dB, 10 dB.
- train fit 집합의 다른 클립을 낮게 섞은 간섭 SNR 15 dB.
- 수식 생성 잔향 rt60 0.3초, 0.6초, DRR 10 dB.
- 저역통과 4 kHz, clipping 6 dB, 좌우 공통 spectral tilt ±6 dB.
- 기존 수식 기반 HRTF 중간 교란은 **물리적 라벨 보존이 근사인 진단 항목**으로 별도 표시.

기존 평가 코드가 다른 세부값을 사용한다면 기존 preset을 복제하고 실제 값을 manifest에 적는다. 같은 표에서 preset이 다른 점수를 섞지 않는다. 새로운 평가 조건을 학습 증강으로 사용한 순간부터 “미학습 조건”이라고 부르지 않는다.

간섭·확산 잔향은 주 음원의 지각적 우세나 공간 단서를 바꿀 수 있다. 특히 방향 성능의 성공/실패를 라벨 보존이 완벽한 검증처럼 해석하지 않는다. clean·H·G를 대신하는 단일 승격 지표로 사용하지 않는다.

### 6.4 불확실성 계산

같은 ID에 대한 후보−기준 점수를 paired bootstrap 2,000회로 비교한다. R/H는 클래스×각도 층화 표집을 기본으로 하고, 유효한 그룹이 있으면 group 단위 bootstrap을 함께 보고한다. G는 그룹 단위로 재표집한다. 클래스가 빠지는 재표집은 다시 뽑고 그 빈도를 기록한다.

보고: 점수 차이·95% 구간·새로 맞힌 수·새로 틀린 수. 신뢰구간이 0을 포함하면 “동률 입증”이 아니라 “방향을 확정하기 어려움”으로 기록한다. 이 구간은 해당 검증 분포의 표본 불확실성일 뿐 Public·Private 구간이 아니다. 초기화 seed 변동은 별도로 잰다.

## 7. 신규 실험의 공통 실행 계약

### 7.1 디렉터리와 구현 순서

아래 파일은 **신규 구현 예정**이며 현재 존재하는 명령으로 오해하지 않는다.

```text
r80/
  config.py          설정 검증과 해시
  data.py            train 전용 loader와 split ID 처리
  features.py        신규 특징, 채널별 mirror 정의
  models.py          DirectionV2, ClassV2, 선택적 SharedV2
  metrics.py         fusion.py 채점식 재사용, 오류 분해
  audit.py           기준선·입력·캐시 점검
  make_splits.py     R/H/G manifest 생성
  train.py           smoke, split 학습, resume
  evaluate.py        clean·stress·paired 비교
  profile.py         전체 추론 경로 비용
  export.py          동결 구성의 최종 예측·CSV 검사
configs/r80/         실험별 JSON 설정
output/r80/
  audit/
  splits/
  runs/<experiment>/<split>/<seed>/<config_hash>/
  reports/
  releases/
```

대규모 프레임워크 재작성은 하지 않는다. 1차 구현은 audit·ID·설정 고정과 D1 실행에 필요한 최소 기능만 만든다. 기존 c27을 재학습하기 위한 adapter는 기존 함수를 재사용하되 fit/val 입력을 명시적으로 주입한다. `output/.../runtime` 파일 자체를 직접 고치지 않는다.

### 7.2 각 run에 저장할 것

```text
config.json              실제 적용된 전체 설정, 생략된 기본값 없음
manifest.json            code/data/split/teacher/feature hash
train_ids.csv
val_ids.csv
metrics.json             split·seed·고정/교차적합 방식 포함
predictions.npz          ids, class_order, azimuth_grid, 확률, 타깃, fold
last.pt                  model, optimizer, scheduler, RNG, epoch
selected.pt              사전 규칙으로 선택한 배포 후보
training.csv             epoch, loss, lr, wall_seconds
profile.json             분기·TTA별 MMAC, 실제 shape, 집계 범위
decision.md              진행/보류/폐기와 근거
```

동일 이름·다른 설정은 새 config hash 디렉터리로 저장한다. 완료 파일을 지워 재실험하지 않는다. 중단 복구는 config·split·teacher hash가 전부 일치할 때만 허용한다.

### 7.3 seed·학습·checkpoint 규칙

- 기존 c27 재현은 원래 seed·48/96ep·AdamW·KD·mask를 그대로 사용한다.
- 신규 구조의 1차 비교 seed는 17, 확인 반복 seed는 1017이다. split seed와 초기화 seed를 구분한다.
- 정확한 기본 의미는 `base_seed=17/1017`, `actual_seed=base_seed+R_fold_index`다. H/G/FULL의 offset은 0이다. Python·NumPy·torch·DataLoader worker RNG를 함께 설정하고 실제 seed를 저장한다.
- 방향 D1/D2는 먼저 96ep, 클래스 C1/C2는 먼저 48ep로 비교해 기존과 학습 예산을 맞춘다.
- 긴 학습은 별도 ablation이다. 192/288ep가 항상 더 좋다고 가정하지 않는다.
- 기본 AdamW는 lr `1.5e-3`, weight decay `1e-4`, cosine 최저 lr `1e-5`, gradient clip `5.0`을 기존과 맞춘다.
- batch size는 기존 실제 loader 값을 읽어 고정한다. 신규 runner의 명시적 기본값은 32로 두되 baseline과 다르면 함께 기록하고 비교 전 맞춘다.
- 신규 입력의 teacher target이 달라져야 하는 경우 C1 정의에 따라 별도 처리한다. test는 teacher 입력에 포함하지 않는다.
- H/G 확인용 학습 길이는 R에서 정한 값으로 고정하고 마지막 epoch를 평가한다. H/G 최고 epoch를 고르지 않는다.
- EMA/SWA는 초기에 기본 적용하지 않는다. 선택적 ablation에서만 사용하고 BN 통계는 fit 집합으로만 재계산한다.
- checkpoint 선택을 위해 내부 validation이 필요하면 outer fit 안에서만 나눈다.

### 7.4 모든 신규 실험의 순서

`shape·MMAC → 8~32개 smoke → 소량 overfit → R0 전체 학습 → R1 확인 → 후보 동결 → H/G → 최종 5-fold`.

소량 overfit은 32개 train 표본, 증강 없이 200 optimizer step 이내에서 loss가 크게 감소하고 클래스 또는 방향 정확도가 95%에 접근하는지 보는 연결 검사다. 목표에 못 미치면 즉시 모델을 폐기하지 말고 데이터·loss·lr·gradient 연결부터 조사한다. 이 검사로 일반화 성능을 판단하지 않는다.

## 8. 단계 D1: 방향 입력의 신뢰도 보존

### 8.1 왜 가장 먼저 하는가

현재 특징은 mel 대역의 cross-spectrum을 계산한 뒤 크기로 나누어 `cos(IPD), sin(IPD)`를 만든다. 충분히 큰 비영 cross-spectrum은 위상 벡터 길이가 거의 1이 된다. 따라서 **위상이 얼마나 일관되게 관측됐는지에 관한 크기 정보는 그 두 채널에서 소실된다**. 기존 모델이 L/R 에너지를 통해 일부를 보완할 수 있으므로 이것이 병목인지는 실험해야 한다.

이 실험은 기존 GCC 채널 추가와 다르다. 지연 피크를 더하는 대신 각 시간·주파수 위치의 위상 단서를 믿을 정도를 제공한다. 기대 효과는 낮은 에너지·잡음 프레임에서 잘못된 위상을 약화하는 것이다.

### 8.2 특징 정의

기존과 같은 STFT와 mel 행렬 `M`을 사용한다.

```text
L, R          : 복소 STFT
P_L = M |L|²
P_R = M |R|²
C   = M (L conj(R))
den = sqrt(P_L P_R)
q   = C / max(den, eps)
rho = clip(|q|, 0, 1)
```

여기서 rho는 mel 대역 내부의 복소 일관성을 나타내는 지표다. 단일 FFT bin·단일 frame에서는 항상 1에 가까워질 수 있다. **배경 없는 정도, 실제 SNR, 직접음 확률의 정답으로 해석하지 않는다.** 충분히 좁은 mel 밴드에서는 주파수 평균만으로 정보가 부족할 수 있다.

실험은 두 개만 만든다.

| ID | 입력 정의 | 구조·학습 |
|---|---|---|
| `r80_d1a_coherence` | 기존 5채널 + `rho` 1채널 | c27 방향 구조·96ep 유지 |
| `r80_d1b_weighted_phase` | `Llog,Rlog,ILD,Re(q),Im(q)` 5채널 | c27과 같은 shape·구조·96ep |

D1a는 비용이 늘 수 있으므로 **먼저 실제 합산 MMAC**을 잰다. c27 합계가 98.5881이라 여유가 작다. 초과하면 D1a를 연구용 방향 단독 비교로만 남기고 D1b를 배포 가능 후보로 우선한다. 폭 조정이 필요하면 폭만 맞춘 기존 5채널 대조군도 하나 둔다.

두 후보가 모두 유망하지 않으면 시간 3프레임 평활화된 `C, P_L, P_R`로 q를 만드는 `r80_d1c_smooth` 하나만 조건부로 추가한다. 평활화는 중심 정렬 `[1,1,1]/3`, 가장자리는 replicate다. 시간 해상도를 희생할 수 있으므로 D2와 한 번에 섞지 않는다.

### 8.3 구현 순서와 안전장치

1. `features.py`에 `FeatureSpec`으로 기존 5채널과 D1 정의를 분리한다.
2. denominator의 eps는 기존 `1e-6`부터 시작하되 상대 에너지 하한과 일치하도록 명시한다. 저에너지에서 q가 NaN/Inf가 되면 실패 처리한다.
3. 파형 좌우교환 시 `C→conj(C)`, `Re(q)` 유지, `Im(q)` 부호 반전, rho 유지임을 검사한다.
4. 무음 입력은 finite 출력이어야 한다. `(P_L+P_R)`가 설정 하한 미만이면 q와 rho를 0으로 둔다.
5. 표준 train 32개에 대해 기존 채널은 기존 extractor와 일치하는지 확인한다.
6. direction-only loss, 원래 mirror·roll·noise·mask를 유지한다. 클래스 loss를 새로 더하지 않는다.
7. class 예측은 c27의 같은 split 예측으로 고정하고 Joint를 비교한다.

### 8.4 가설 채택/실패 해석

R0/R1 clean Joint·방향 ±5°와 noise 손실을 함께 본다. rho를 넣었다고 noise 조건만 좋아지고 clean이 크게 내려가면 D1은 배포 후보가 아니다. 알람·외곽각도·큰 좌우반전 오류가 어떻게 변했는지 기록한다.

두 후보와 조건부 평활화가 모두 탈락하면 신뢰도 입력 축은 이번 라운드에서 종료한다. “공간 신호 전체가 무의미하다”로 일반화하지 않는다.

## 9. 단계 D2: 방향 모델의 시간 해상도 보존

### 9.1 코드에서 확인한 출발점

`DirectionAttnCNN`은 stem `(2,2)`와 세 번의 `(2,2)` block stride를 사용한다. 시간축 총 stride는 16이다. c27의 hop 320샘플=20ms 입력 101프레임은 마지막에 약 7프레임이 된다. 출력 프레임 간격은 약 320ms다. 이는 receptive field 크기와는 다른 값이다.

희소한 knock·짧은 alarm의 유효 구간을 attention 전에 지나치게 압축할 가능성이 있다. 기존 `direction_frame` 실험은 head와 폭까지 달라졌으므로 “시간 해상도 개선 자체가 실패했다”로 보지 않는다.

### 9.2 최소 변경 D2a

- 마지막 시간축 stride 2만 1로 바꾼다. 주파수 stride는 그대로 유지한다.
- 전체 시간 stride 8, 마지막 시간 해상도 약 13프레임, 프레임 간격 약 160ms.
- c27과 같은 4개 주파수 구간, 시간 attention, 방향 head를 사용한다.
- 입력은 우선 **기존 5채널**이다. D1과 동시에 바꾸지 않는다.
- profiling으로 폭을 줄여 방향 비용을 29.2 MMAC 근처, 전체 100 미만으로 맞춘다.
- width 후보는 `(0.70,0.75,0.80,0.85,0.90,0.95)` 중 예산을 만족하는 가장 큰 값으로 결정한다. **라벨 점수로 폭을 고르지 않는다.**
- 공정한 대조군은 같은 폭을 가진 원래 stride 16 모델이다. c27도 함께 보고한다.

ID: `r80_d2_t8`, 폭 대조군: `r80_d2_t16_control`.

### 9.3 D2a가 유망할 때만 추가

`r80_d2_t4`: 시간 stride 4, 마지막 약 26프레임. 같은 방법으로 예산을 맞춘다. 너무 작아진 폭 때문에 손해가 크면 중단한다. GRU/Transformer로 즉시 넘어가지 않는다.

최종 우승 D1과 D2는 나중에 `r80_d12`로 결합한다. 결합 결과가 각 단독보다 낮으면 덜 복잡한 우승 단독을 선택한다.

## 10. 단계 C1: 클래스 입력을 에너지 기준으로 다시 설계

### 10.1 현재 모노 입력의 의미

`try_cascade_b.to_mono`는 `features[:, :2].mean(...)`이다. 즉 모노 파형을 만든 뒤 mel을 추출하는 것이 아니라 **좌우 상대 로그멜의 산술평균**이다. clipping이 없고 reference가 같을 때 이는 좌우 power의 기하평균에 해당한다.

한쪽 귀에서 신호가 약한 경우 양쪽 에너지를 더해 보는 입력과 다르다. 이 차이는 클래스 분기에 새로운 표현을 제공할 수 있다. c31의 “모노 모델 2개”와 같은 실험이 아니다.

### 10.2 C1a: power-sum mono

```text
P = (P_L + P_R) / 2
X = 10 log10(max(P, eps))
X = 공통 peak 기준 80 dB clipping 및 [-1,1] 변환
```

- 기존 student와 같은 128mel·hop320·MonoTCN·48ep·KD 비중을 유지한다.
- 반드시 **clipping 전 선형 mel power**에서 계산한다. 정규화된 로그멜에 다시 exp를 취해 근사하지 않는다.
- 좌우 교환에 불변인지 확인한다.
- 초기 teacher는 같은 fit 집합으로 학습한 기존 mel64 teacher이며, clean 입력 soft target을 사용한다. 학생 입력 변경과 KD 변경을 동시에 하지 않는다.
- 결합 시 StereoTCN은 고정한다. 학생 단독과 결합 Joint를 모두 평가한다.
- ID: `r80_c1_power_mono`.

### 10.3 C1b: PCEN을 쓰는 별도 클래스 시야

C1a가 무효여도 연속 배경에서 클래스 실패가 뚜렷하면 선택적으로 실행한다. PCEN은 시간 방향의 에너지 추정으로 입력을 정규화하는 전처리다. 음량 변화 강건성을 위한 원 연구는 [Trainable Frontend for Robust and Far-Field Keyword Spotting](https://arxiv.org/abs/1607.05666)이며, 이 대회에서 효과가 있다는 근거는 아직 없다.

```text
E = (P_L + P_R) / 2
M_t = (1-s) M_{t-1} + s E_t,  M_0 = E_0
PCEN = (E / (eps + M)^alpha + delta)^r - delta^r
```

초기 고정값: `alpha=0.8`, `delta=2`, `r=0.5`, `eps=1e-6`, 시간상수 `0.4s`, `s=1-exp(-hop_seconds/0.4)`.

STFT scale에 따라 delta·eps의 의미가 달라진다. E는 fit 집합에서만 계산한 양의 전체 에너지 기준값으로 나누어 규모를 고정하고, 그 기준값을 checkpoint에 저장한다. val/test 통계로 재계산하지 않는다. 이 파라미터들은 제안 초기값이며 광범위한 grid search를 하지 않는다.

- 기존 학생 구조에 PCEN 1채널을 넣는 `r80_c1_pcen`부터 비교한다.
- PCEN을 ILD/IPD에 적용하지 않는다. 방향 입력은 그대로다.
- engine·water 같은 지속음이 지워지는지 클래스별 F1을 확인한다.
- 단독 PCEN이 약하지만 오류 상보성이 있으면, 별도 모델 추가 전에 log-power와 PCEN 2채널을 받는 같은 예산의 학생 하나를 검토한다.
- c27의 모노+stereo를 전부 버리고 PCEN 모델 2개로 바꾸지 않는다.

## 11. 단계 D3/C2: 1차 실험 이후의 조건부 재설계

### D3. 방향에 더 긴 분석창과 별도 대역 표현

실행 조건: D1/D2가 clean은 안정적이지만 외곽 `±55/65/80` 방향 성능의 병목이 남아 있다.

1. 기존 mel128·hop320을 유지하고 `win_length=800, n_fft=1024`인 입력 하나를 비교한다.
2. 입력 shape는 128×101을 유지한다. 모델·학습 길이는 D1/D2 우승 설정과 맞춘다.
3. 긴 창은 주파수 해상도를 높이지만 짧은 이벤트를 혼합할 수 있으므로 knock·alarm과 외곽각도를 함께 평가한다.
4. 유망하면 짧은 창·긴 창을 각각 처리하는 두 소형 branch를 **한 모델 안에** 두는 후보를 최대 1개 만든다. 총 방향 예산 30~40 MMAC 안에서 profiling한다.
5. 두 모델 순전파 앙상블과 공유 stem의 실제 비용을 구분한다.

이는 “mel 개수를 더 늘리면 자동으로 좋아진다”는 계획이 아니다. 현재 25ms 창의 정보량 자체를 바꾸는 실험이다. GCC 6번째 채널에 대한 과거 결과로 이 축이 이미 검증됐다고 보지 않는다.

### C2. 클래스별로 다른 시간 구간을 선택하는 head

실행 조건: C1이 유효하거나, 현재 오류 분석에서 speech·footsteps·engine 혼동에 잘못된 시간 구간 선택이 계속 관측된다.

현재 attention은 하나의 시간 가중치를 공유한다. 새 head는 backbone을 유지하고 클래스마다 별도의 프레임 가중치를 계산한다.

```text
h: [B,C,T]
frame_logits = Conv1x1(C,8)(h)       # [B,8,T]
attn_logits  = Conv1x1(C,8)(h)       # [B,8,T]
w = softmax(attn_logits, dim=time)
clip_logits[c] = Σ_t w[c,t] * frame_logits[c,t]
```

- 1차는 frame loss 없이 clip CE/KD만 사용한다. 전경의 시간 라벨은 없으므로 모든 frame에 clip 정답을 강제하지 않는다.
- 프레임 수가 너무 적으면 기존 StereoTCN의 `time_stride=4` 지원을 별도 ablation으로 사용한다.
- 특정 한 프레임에만 집중해 clean만 오르면 head를 유지하지 않는다. 시간 mask·저역통과 조건에서 성능을 확인한다.
- 새 클래스 head는 방향 loss와 backbone을 공유하지 않는다.
- ID: `r80_c2_class_attention`.

## 12. 예산 재배분과 c34: 극단적 구성을 바로 학습하지 않기

### 12.1 먼저 기존 예측으로 비교할 세 구성

| 구성 | 클래스 | 방향 | 목적 |
|---|---|---|---|
| B0 | c27 2개 | c27 1개 | 보존 기준 |
| B1 | stereo_mel64 + stereo_mel128_slim | direction_attn_w80 + mirror TTA | 중간 정도 재배분 |
| B2 | stereo_mel128_slim 1개 | direction_attn + mirror TTA | 클래스 한 개 제거의 비용 진단 |

B1은 기록상 약 97.44 MMAC다. B2는 약 75.68 MMAC다. 값은 실제 경로로 다시 잰다. fold 예측이 없는 경우 해당 구성만 최소 R0로 보충한다. **기존 NPZ로 평가한 B2는 새 분할 H/G의 성능이 아니다.**

보고는 전체 Joint뿐 아니라 클래스 oracle·방향 oracle 차이, 클래스 정확도·방향 성공의 동시 발생률을 포함한다. 방향 ±5°가 올라가도 클래스 손실이 더 크면 재배분은 실패다.

### 12.2 c34 학습으로 넘어가는 조건

- B1 또는 B2가 R0/R1에서 c27 대비 Joint `-0.003` 이내.
- 방향 손상에 대한 개선이 있고, 클래스 최악 클래스 F1이 2%p 이상 일방적으로 무너지지 않음.
- H의 동일 재학습 비교에서도 재배분이 유망하거나, 별도 구조 변경으로 얻을 가설이 명확함.

이 경우에만 `direction_w110_288ep`와 `stereo_mel128_slim_192ep`의 R0부터 진행한다. 긴 epoch·폭·TTA·클래스 구성 교체가 동시에 바뀐다는 것을 기록하고, c34 자체의 점수로 어느 요소가 성공했는지 단정하지 않는다.

### 12.3 목표 예산 후보

| 경로 | 클래스 예산 | 방향 예산 | 여유 | 용도 |
|---|---:|---:|---:|---|
| 보존 개선 | 약 65~69 | 약 28~30 | 1~7 | D1b·D2·C1부터 |
| 균형 재배분 | 약 50~55 | 약 40~45 | 2~10 | 중간 방향 TTA/다중창 |
| 방향 집중 | 약 17~25 | 약 65~75 | 0~18 | c34 조건부 실험 |
| 신규 공유 구조 | 약 40~50 공유 + 각 head | 합계 약 90~97 | 3~10 | 제15절 조건부 |

표의 예산은 설계 목표다. 합산 검증 없이 숫자만 맞춰 채택하지 않는다. c27을 대체하는 최종 모델은 MMAC당 개선뿐 아니라 **총 Joint가 실제로 상승해야** 한다.

## 13. 최종 결합과 방향 디코딩

### 13.1 처음부터 결합 가중치를 탐색하지 않는다

초기 ablation은 c27의 고정 클래스 가중치 0.55와 expected 방향 디코딩을 사용한다. 새 입력·구조의 효과를 먼저 확인한 뒤 우승 구성 최대 2개만 결합 규칙을 평가한다.

클래스 기하평균은 한 모델이 정답 클래스에 거의 0 확률을 주면 그 클래스를 강하게 억제할 수 있다. `fusion.geometric_blend`의 “과신 오답 영향이 작다”는 주석을 일반적인 보장으로 받아들이지 않는다.

최종 후보의 내부 검증에서만 아래 작은 grid를 허용한다.

- 결합 방식: 산술 / 기하.
- 첫 구성원 비중: `0.4, 0.5, 0.6`.
- temperature: 기본 1.0, 보정 필요성이 NLL·Brier에서 확인될 때만 `0.75,1.0,1.5`.

이 선택은 outer 확인 데이터를 보지 않고 inner train 검증에서 한다. H/G에서 고른 가중치는 H/G 성능 검증에 사용할 수 없다. 최종 full-train 구성에는 정해진 규칙으로 OOF에서 선택한 설정을 기록한다.

### 13.2 expected 디코딩의 해석

현재 `argmax_a Σ_j p(θ_j|x) Σ_δ 1[|a−θ_j|≤δ]`는 각도 허용오차 reward에 맞는 결정 규칙이다. 클래스가 고정되고 적절한 각도 posterior를 안다는 조건에서 합리적이다. 그러나 무조건적인 방향 posterior만 사용하면 클래스 정오와 방향 오차의 의존성까지 해결하지는 않는다. 이것을 모든 상황에서 joint macro-F1의 완전한 최적해라고 부르지 않는다.

기본값은 이미 성공 기록이 있는 expected를 유지한다. 각도를 연속 회귀한 뒤 임의로 반올림하거나 test 각도 개수를 균등하게 맞추지 않는다.

### 13.3 후순위: 클래스 조건부 방향 head

실행 조건: oracle 분석에서 alarm·knock 등의 방향 오류가 남고, 방향 표현 D1/D2는 유효하지만 독립 head의 한계가 관측됨.

- direction backbone의 feature를 고정한 첫 버전에서만 `8×25` 조건부 logits head를 추가한다.
- 학습 시 정답 클래스의 head에 방향 CE를 적용한다. 추론 시 정답 클래스는 절대 사용하지 않는다.
- 추론 각도 posterior는 클래스 예측 확률로 `Σ_c p(c|x)p(θ|x,c)`를 계산한다.
- 클래스 확률을 만드는 모든 모델의 비용과 새 head 비용을 합산한다.
- 조건부 head와 기존 독립 head를 각각 평가해 분류 오류 전파를 확인한다.
- 새 조건부 head 때문에 방향 backbone을 처음부터 클래스 loss로 함께 학습하지 않는다. 과거 `direction_aux02/05`의 실패를 반복할 수 있다.

첫 판정이 실패하면 이 축은 종료한다. 200-class joint softmax 전면 교체는 이 단계의 기본 과제가 아니다.

## 14. 증강·학습법은 새 표현의 효과를 확인한 뒤 변경

현재 결과를 보면 증강·epoch만 반복 변경하는 전략은 낮은 우선순위다. 그렇다고 관련 기법 전체를 영구 폐기하지 않는다. 새 표현이 유효한 상태에서만 아래 최대 2개를 비교한다.

### 14.1 저에너지 구간을 덜 망가뜨리는 학습

기존 방향 noise 설정을 대조군으로 유지한다. 다음 중 진단과 맞는 것 하나만 선택한다.

- **SNR curriculum:** 전체 epoch의 처음 25%는 기존 범위의 상단 20~30 dB, 이후 기존 10~30 dB. noise 적용 확률 0.5 유지.
- **mask 축소:** 시간 mask의 최대 길이만 절반으로 줄인다. 짧은 이벤트가 통째로 가려져 방향 supervision이 모호해진다는 진단이 있을 때 실행한다.

스펙트럼 위상과 크기에 서로 다른 시간 mask를 걸지 않는다. 새로운 프레임 단위 목표가 없다면 무음 프레임에 원래 방향 정답을 강제하지 않는다. 무음·매우 낮은 에너지 표본은 임의 삭제하지 않고 fit에서 정의한 기준에 따른 진단과 loss weighting 후보로만 다룬다.

### 14.2 길이보다 optimizer step을 명시

c33의 실패는 장기 학습 자체가 언제나 해롭다는 증거가 아니다. 그러나 긴 학습만으로 목표 +0.0311을 채울 근거도 없다.

- 기존 48/96ep 대조군과 같은 총 업데이트 수부터 비교한다.
- 긴 일정 후보는 클래스 96ep 또는 방향 144ep 중 한 가지를 먼저 사용한다.
- LR schedule도 epoch 증가와 함께 달라지므로 “순수 학습 횟수만 바뀌었다”라는 표현을 피한다.
- full train은 fit 9,600→12,000으로 epoch당 step이 늘어난다. 먼저 기존처럼 epoch 고정 재현을 하고, step 고정 일정은 별도 후보로 취급한다.
- full 모델의 epoch를 Public 점수로 선택하지 않는다.

### 14.3 증류를 다시 여는 정확한 조건

다음 조건을 모두 만족할 때만 새 teacher 실험을 허용한다.

1. teacher가 동일 split의 학생보다 macro-F1 또는 Joint에서 반복적으로 우세하다.
2. teacher/student가 서로 다른 오류를 낸다. fit 정확도나 soft target entropy만 보지 않는다.
3. teacher는 outer fit만으로 학습했다. 확인 검증 데이터를 봤다면 teacher부터 다시 학습한다.
4. soft target은 가능한 한 logit으로 저장하고 온도 보정의 순서를 고정한다.
5. KD 없는 CE, label smoothing, KD를 같은 학생·같은 epoch로 비교한다.

이 조건이 없으면 기존 KD를 재현하거나 CE 대조군을 쓰고 넘어간다. teacher 수를 3→5→10으로 늘리는 것은 기본 계획에 없다.

## 15. 뿌리부터 교체하는 선택지: 부분 공유 backbone

### 15.1 언제 실행하는가

D1/D2/C1의 독립 모델 개선이 검증되었으나, 두 분기에 필요한 계산을 합하면 예산 때문에 개선을 살리지 못할 때 실행한다. 반대로 검증 신뢰성도 입력 표현도 확인하지 않은 채 전체 구조를 교체하지 않는다.

과거 공동 모델이 독립 모델보다 약했고 `direction_aux`도 실패했다. 따라서 새 공유 구조의 주된 가설은 “multi-task는 무조건 좋다”가 아니라 **초기 저수준 연산을 공유해 고해상도 처리 비용을 절약할 수 있다**는 것이다.

### 15.2 구현 명세

```text
stereo waveform
  → 공동 STFT·mel 계산
  → 의미 입력: log power-sum (+ 선택적 PCEN)
  → 공간 입력: ILD + complex coherence (+ L/R energy)

  의미 stem ─┐
             ├─ 얕은 공통 처리 후보 ─┬─ 클래스 TCN + class attention
  공간 stem ─┘                      └─ 주파수 보존 방향 head
```

첫 버전은 입력 branch 2개를 분리하고, 중간 block 1~2개만 공유한다. 클래스에는 좌우 불변 표현, 방향에는 좌우 부호가 보존되는 표현을 전달한다. 전체를 모노화해 방향 정보를 지우지 않는다.

- Conv2d 기반으로 작성해 기존 MMAC 산식과 비교하기 쉽게 한다.
- 전체 목표 90~97 MMAC, TTA 없이 시작한다.
- 클래스 CE/KD와 방향 soft CE를 같은 크기로 무작정 더하지 않는다. 초기 loss weight는 각각 1.0으로 두되 gradient norm과 두 작업의 개선/악화를 보고한다.
- 한 작업이 다른 작업을 명확히 훼손하면 공유 block을 줄이거나 두 branch를 다시 분리한다. 복잡한 gradient surgery 추가는 첫 대응이 아니다.
- 독립 모델의 유효한 초기 가중치를 이식할 수 있으면 train만으로 학습된 가중치에 한해 사용한다. 구조가 맞지 않는 tensor를 조용히 무시하지 않는다.
- 기준은 같은 계산 예산의 독립 구성이다. 성능이 같은데 코드만 복잡해지면 채택하지 않는다.

### 15.3 모델 전면 교체의 중단 조건

R0/R1에서 독립 기준보다 Joint가 0.01 이상 낮고 클래스·방향 중 하나가 계속 붕괴하면 이번 라운드에서 종료한다. 정확히 한 번의 shape/loss/gradient 디버깅을 수행한 뒤, 구조 폭·loss weight·epoch를 모두 재탐색하지 않는다.

별도 거대 모델·raw waveform Transformer·외부 pretrained 모델로 옮기는 것은 이 계획의 자동 다음 단계가 아니다. 특히 외부 pretrained는 현재 규정 요약상 금지다.

## 16. 실험 목록과 진행 기준

### 16.1 최소 필수 실험표

| 순서 | ID | 변경 | 고정 대조군 | 1차 범위 | 그다음 조건 |
|---:|---|---|---|---|---|
| 0 | A0/A1 | 감사·경로 검증 | 저장 c27 | CPU·소형 추론 | 모든 필수 검사 통과 |
| 1 | V0 | R/H/G manifest | 기존 fold 규칙 | train만 | ID·그룹 겹침 없음 |
| 2 | D1b | 정규화 복소 cross 입력 | c27 direction | R0, 96ep | 제16.2절 S1 |
| 3 | D1a | rho 채널 추가 | c27 및 필요시 동일폭 대조군 | R0, 96ep | 예산·S1 |
| 4 | D2a | 시간 stride 16→8 | c27 및 동일폭 stride16 | R0, 96ep | S1 |
| 5 | C1a | power-sum mono | c27 student | R0, 48ep | S1 |
| 6 | D12 | D1·D2 우승 변경 결합 | 각 우승 단독 | R0/R1 | 결합 손해 없음 |
| 7 | C1b 또는 C2 | PCEN 또는 클래스별 attention | C1a 또는 c27 | R0/R1 | 오류 원인과 맞을 때만 |
| 8 | B1/B2 | 예산 재배분 | c27 | 기존 OOF + 누락 R0 | 제12.2절 |
| 9 | D3 | 긴 창 | 방향 우승 모델 | R0/R1 | 외곽각도 병목일 때 |
| 10 | 확인 | 우승 후보 최대 2개 | 동일 split 재학습 c27 | H, 유효하면 G | S2 |
| 11 | 최종 | 우승 조합·full 학습 | c27 | 5-fold 및 배포 | S3 |

우승 후보가 충분하면 7~9의 선택 실험은 생략한다. 선별한 모든 실험의 결과를 남기고 실패 후보를 표에서 지우지 않는다.

### 16.2 S1: R0에서 R1로 올리는 선별 기준

다음 수치는 **실험 비용을 제한하는 운영 기준**이다. 통계적 진리나 Public 예측 공식이 아니다. 최초 실행 전에 고정하고 결과에 따라 소급 변경하지 않는다.

공통 필수: 무결성 PASS, 예산 PASS 또는 명확히 연구용 표기, 큰 회귀 원인 없음.

아래 두 경로 중 하나를 만족하면 R1로 올린다.

- **clean 개선 경로:** 고정 조합 Joint `+0.003` 이상. 클래스 또는 방향 목표 지표도 함께 개선.
- **강건성 경로:** clean Joint `-0.002` 이상, 관련된 학습 밖 stress 두 종류 이상에서 평균 Joint `+0.008` 이상. 한 종류의 손상만 과도하게 이기면 보류.

방향 단독 실험은 ±5° `+0.5%p` 또는 대형 오류 감소를 보조 근거로 본다. 클래스 단독 실험은 macro-F1·혼동 개선을 함께 본다. 정확도만 올랐다고 자동 승격하지 않는다.

R0에서 Joint `-0.01` 이하이고 모든 목표 지표도 하락하면 R1을 돌리지 않는다. 먼저 구현 오류 여부를 점검하고, 오류가 없으면 해당 설정을 폐기한다.

### 16.3 S2: 확인 후보 선정

- R0/R1 평균이 clean 개선 경로이면 Joint `+0.003` 이상, 두 fold에서 변화 부호가 대체로 일관적이어야 한다.
- 강건성 경로는 두 fold의 clean 평균이 `-0.002` 이상이고 관련 stress 우세가 유지돼야 한다.
- 클래스별 F1 `-0.03` 이상 하락 또는 외곽 ±5° `-0.02` 이상 하락이 있으면 평균 상승만으로 통과시키지 말고 원인·표본 수·paired 구간을 보고 보류한다.
- 같은 원리의 후보가 여러 개면 변화가 가장 작고 예산 여유가 큰 하나를 선택한다.
- 최대 2개를 동결하고 seed 1017을 반복한다. R0의 두 seed 평균이 seed 17 단독 개선을 지지해야 한다.
- 후보 코드·설정·결합 규칙을 동결한 뒤 H/G를 수행한다.

H에서 기준 대비 개선 방향이 유지되는지, G에서 큰 손실이 없는지를 확인한다. 확인 split의 paired 95% 구간 하한이 0보다 높으면 강한 근거다. 구간이 0을 포함하지만 점추정과 다른 검증이 일치하면 “유망하나 불확실”로 유지할 수 있다. 이 경우 Public 상승을 예측한다고 쓰지 않는다.

H와 G 중 하나가 실패했다고 그 split을 버리고 후보가 잘 나오는 split만 선택하지 않는다. G 자체가 제6.2절의 구조적 유효성 검사를 통과하지 못한 경우에만 지표에서 제외하고 이유를 기록한다.

### 16.4 S3: 전체 학습·제출 후보 조건

1. 후보의 5-fold R 평가를 완성하고 같은 ID에서 c27과 비교한다.
2. H/G 및 seed 반복에서 심각한 회귀가 없다.
3. 결합 규칙·최종 epoch·feature spec·class map·angle grid가 고정됐다.
4. 전체 추론 합계 `<100 MMAC`이며 추가 연산의 집계 범위를 설명할 수 있다.
5. 학습과 추론의 입력 경로 검사 및 fresh-process 복원이 통과했다.
6. 모델·환경·실행 명령·CSV hash가 준비됐다.

S3는 “Public 0.8을 달성했다”는 조건이 아니다. 제출을 검토할 수 있는 재현 가능한 후보라는 뜻이다.

## 17. 실제 명령과 신규 구현 명세

### 17.1 지금 존재하는 명령: 읽기·기존 재채점

다음 명령은 현재 저장소 기준으로 존재한다. 사용자의 승인 범위 안에서 실행한다.

```bash
cd /home/applemango/workspace/kaggle/sound_label_localization
git status --short
git log -15 --oneline
python compare_candidates.py \
  --members student_mel128 direction_attn stereo_mel64 \
  --labels c27
```

마지막 명령은 저장된 5-fold 예측을 조합한다. 모델 재학습 명령이 아니다. 기존 runtime import는 test CSV 메타데이터도 읽을 수 있다. 신규 train-only runner는 이러한 전역 import에 의존하지 않도록 작성한다.

기존 c34 재료를 학습하는 명령은 다음과 같다. **제12절의 조건을 통과하고 해당 학습이 승인된 경우에만 실행한다.**

```bash
python improve_experiments.py direction_w110_288ep --folds 0
python improve_experiments.py stereo_mel128_slim_192ep --folds 0
```

이 두 명령은 평가 보고서를 완성하지 않는다. 학습 후 fold0 예측을 ID가 검증된 c27 R0 예측과 조합해 비교해야 한다. 기존 runner의 캐시 재사용 문제를 해결하지 않은 상태에서 실험 사전 값을 수정해 같은 이름으로 재실행하지 않는다.

### 17.2 신규 명령: 아래 CLI를 구현한 뒤에만 사용

아래는 명령줄 **인터페이스 명세**다. 현재 `r80/` 폴더가 없으므로 지금 복사해 실행하면 실패한다. 후속 구현자는 `--help`와 해당 동작을 구현·검증한 뒤 실행한다.

```bash
# A0/A1: 기존 파일 감사와 train-only 무결성 검사
python -m r80.audit --baseline c27 --train-only

# V0: 새로운 고정 분할을 만든다. 이미 있으면 해시가 같은 경우만 재사용한다.
python -m r80.make_splits --preset r80_v1 --confirm-seed 271

# 새 입력·구조의 비용을 학습 전에 확인한다.
python -m r80.profile --config configs/r80/d1b.json --device cpu

# smoke는 출력도 별도 smoke 디렉터리에 저장한다.
python -m r80.train --config configs/r80/d1b.json --split R0 --seed 17 --smoke

# 기존과 동일한 학습 길이로 1차 선별한다.
python -m r80.train --config configs/r80/d1b.json --split R0 --seed 17
python -m r80.evaluate --experiment r80_d1b_weighted_phase --split R0 --seed 17 --baseline c27 --stress

# S1을 통과한 경우에만 R1 평가를 한다.
python -m r80.train --config configs/r80/d1b.json --split R1 --seed 17
python -m r80.evaluate --experiment r80_d1b_weighted_phase --split R1 --seed 17 --baseline c27 --stress
```

신규 runner의 seed 17은 초기화 seed다. 기존 c27은 R1에서 seed 18로 학습돼 있다. 새 후보의 빠른 비교에서는 이를 기록하고, 최종 공정 비교에서는 기준선도 같은 초기화 seed로 재학습하거나 기존 `17+fold` 규칙을 후보에 동일하게 적용한다. **선택한 방식은 config에 한 가지로 고정**한다. 기본 신규 preset은 `seed_mode=base_plus_fold`, CLI의 `--seed 17`은 base seed로 정의한다. H/G에는 fold offset 0을 쓴다.

다음은 동결된 최종 후보만 실행한다. `final_candidate.json`은 우승 구성을 구체적으로 채운 파일이며 빈 placeholder로 실행할 수 없어야 한다.

```bash
python -m r80.train --config configs/r80/c27_reference.json --split H --seed 17
python -m r80.train --config configs/r80/final_candidate.json --split H --seed 17
python -m r80.evaluate --experiment r80_final_candidate --split H --seed 17 --baseline c27 --stress

python -m r80.profile --config configs/r80/final_candidate.json --device cpu
python -m r80.train --config configs/r80/final_candidate.json --split FULL --seed 17
```

`c27_reference.json`은 필요한 teacher도 그 split의 fit 안에서 학습한다. `FULL`은 모든 train을 학습에 쓰고 validation 점수를 생성하지 않는다. 방향·클래스 각 구성원의 epoch와 seed는 JSON에 별도로 들어 있어야 한다.

### 17.3 최종 export 인터페이스

```bash
# 설정·weight·연산량·검증 보고서를 모아 release manifest를 동결한다.
python -m r80.export freeze \
  --config configs/r80/final_candidate.json \
  --release-name r80_final_v1

# 사용자 승인 범위가 최종 예측 생성을 포함할 때만 실행한다.
python -m r80.export predict \
  --manifest output/r80/releases/r80_final_v1/manifest.json \
  --output output/r80/releases/r80_final_v1/submission.csv
```

`freeze`는 test 오디오를 읽지 않는다. `predict`만 test WAV에 접근한다. 두 명령 모두 Kaggle 업로드를 수행하지 않는다. 기존 출력이 있으면 hash가 같을 때만 재사용하고 다른 내용이면 새 release 이름을 요구한다.

### 17.4 신규 config의 최소 예시

아래는 D1b의 필수 값 예시다. 기존 증강의 mask·mirror 확률 등 생략된 값은 실제 코드에서 읽어 완전한 JSON으로 확장해야 한다. 예시 자체를 “모든 baseline 설정이 담긴 완성본”이라고 취급하지 않는다.

```json
{
  "experiment": "r80_d1b_weighted_phase",
  "task": "direction",
  "feature": {
    "kind": "weighted_complex_mel",
    "sample_rate": 16000,
    "samples": 32000,
    "n_fft": 512,
    "win_length": 400,
    "hop_length": 320,
    "n_mels": 128,
    "f_min": 50.0,
    "f_max": 7800.0,
    "channels": ["left_logmel", "right_logmel", "ild", "q_real", "q_imag"],
    "dynamic_range_db": 80.0,
    "ild_clip_db": 30.0,
    "eps": 0.000001
  },
  "model": {
    "kind": "direction_attention",
    "width_multiplier": 0.95,
    "frequency_keep": 4,
    "time_stride": 16,
    "dropout": 0.15
  },
  "training": {
    "epochs": 96,
    "batch_size": 32,
    "optimizer": "adamw",
    "lr": 0.0015,
    "weight_decay": 0.0001,
    "scheduler": "cosine",
    "min_lr": 0.00001,
    "gradient_clip": 5.0,
    "loss": "soft_azimuth_ce",
    "sigma_degrees": 6.0,
    "seed_mode": "base_plus_fold",
    "checkpoint_rule": "last"
  },
  "augmentation": {
    "preset": "c27_direction_exact",
    "noise_probability": 0.5,
    "snr_db": [10.0, 30.0],
    "time_roll": true
  },
  "inference": {
    "mirror_tta": false,
    "azimuth_decode": "expected",
    "max_total_mmac_exclusive": 100.0
  }
}
```

`sigma=1.2`는 기존 loss 코드에서 5°를 곱하므로 실제 6°다. 신규 코드에서 1.2°로 잘못 이식하지 않는다. `max_total_mmac_exclusive`는 이 모델 단독만이 아니라 클래스 구성원을 포함한 release 전체에 적용한다.

## 18. 시간·계산 예산과 일정

### 18.1 과거 로그에서 확인한 시간

| 모델 | 기존 R fold 1개 | 기존 full 학습 |
|---|---:|---:|
| student_mel128 48ep | 약 5분 52초 | 약 9분 16초 |
| stereo_mel64 48ep | 약 6분 25초 | 약 10분 8초 |
| direction_attn 96ep | 약 11~12분 | 약 12분 15초 |

이 시간은 과거 CUDA 환경·기존 teacher 재사용·당시 I/O 조건의 기록이다. 새 split teacher 재학습, CPU 특징 생성, 새로운 입력·환경에서는 늘어날 수 있다. 현재 GPU 접근은 확인되지 않았으므로 약속한 소요시간으로 사용하지 않는다.

### 18.2 기본 계산 예산

- 초기 run 1개로 현재 장비의 epoch 시간·peak memory·data loading 시간을 측정한다.
- 1차 선별은 신규 설정 최대 8개×R0. 각 설정은 표준 48/96ep를 넘기지 않는다.
- R1 승격은 최대 4개. seed 1017·H/G 확인은 최대 2개.
- 신규 5-fold 완주는 최대 2개 구성으로 제한한다. 결합에 필요한 분기만 추가 학습한다.
- 예상 GPU 시간 8시간을 첫 검토 지점으로 두고, 24시간을 넘는 추가 탐색은 사용자의 자원·시간 범위를 확인한다. 실제 이용 가능 시간에 맞춰 더 작게 줄일 수 있다.
- 막연한 100개 grid search나 매번 teacher 전체 재학습을 수행하지 않는다. 같은 fit·teacher recipe·hash이면 teacher를 안전하게 재사용한다.

### 18.3 마감에 따른 경로

| 남은 작업 기간 | 실행 범위 |
|---|---|
| 1일 이하 | A0/A1, c27 보존, 기존 재료 재채점, D1b와 C1a 중 진단에 맞는 1개, 실행 가능한 확인 평가, release |
| 약 3일 | A/V + D1a/b + D2a + C1a, 최대 2개 확인, 우승 결합·full 학습 |
| 7일 이상 | 3일 경로 후 D3/C2·예산 재배분·조건부 공유 구조 중 필요한 것만 추가 |

1일 경로라도 MMAC·ID·입력 일치 검사는 생략하지 않는다. 검증 시간이 없으면 불확실한 후보로 c27을 덮어쓰지 않는다.

## 19. 실패했을 때 다음 행동을 정하는 표

| 관측 | 먼저 확인 | 다음 행동 | 하지 말 것 |
|---|---|---|---|
| smoke에서 loss 감소 없음 | 라벨 인덱스·soft target·gradient·head | 구현 수정 후 같은 smoke 재실행 | 전체 데이터로 장시간 학습 |
| R0만 상승, R1 하락 | seed·클래스별 오차·ID 정렬 | 같은 설정 두 번째 seed 후 보류/폐기 | R0만 보고 승격 |
| R 상승, H/G 하락 | 입력 shortcut·split teacher 노출 | 후보 보류, 표현·검증 가설 재검토 | H/G를 잘 나오는 seed로 교체 |
| clean 하락, 학습한 잡음만 상승 | 증강의 라벨·정보 손실 | 증강 축 종료 또는 clean 대조로 복귀 | 실제 test도 그 잡음일 것이라 가정 |
| 방향 상승, Joint 하락 | 클래스 성능 손실·예산 교환 | 클래스 복구 또는 작은 방향 후보 | 방향 지표만으로 채택 |
| 클래스 상승, Joint 하락 | 방향 교체 여부·오류 상관·분모 | 동일 방향으로 클래스만 비교 | 정확도 상승을 Joint 상승으로 간주 |
| 후보끼리 오류가 거의 같음 | ID별 신규 성공·실패 | 단일 우승 유지 | 큰 앙상블 추가 |
| MMAC 초과 | 입력 shape·TTA·누락 연산 | 폭·branch 수 축소 후 대조군 비교 | profiler가 못 세는 연산으로 치환 |
| OOF 개선, Public 하락 1건 | 전체학습·추론 경로·고정 설정 여부 | 이미 정한 확인 결과와 함께 기록, 무조건 인과 단정 금지 | Public에 맞춘 threshold·분포 보정 |
| 정해진 후보 2개 모두 실패 | 표현·검증·학습/추론 불일치 | D3/C2 또는 공유 구조 조건을 검토 | 유사 seed·epoch 변형 무한 반복 |
| 자원 부족 | 기존 기록의 시간과 실제 차이 | 실험 개수 줄이고 최종 재현 확보 | 허가 없이 외부 유료 GPU 사용 |

Public이 낮다고 test 오디오를 열어 원인을 분석하는 경로는 없다. 예측 개수·상대 클래스 빈도·각도 히스토그램을 새로운 설정을 고르는 근거로 사용하지 않는다.

### 19.1 무엇을 재시도하지 않는가

다음 항목은 새로운 차이가 명확하지 않으면 이번 라운드에서 반복하지 않는다.

- c29와 같은 시간 이동·속도·주파수 warp 묶음.
- 긴 epoch만 늘리는 c33 재실행.
- 이미 탈락한 descriptor를 그대로 붙이는 것.
- test 클래스·각도 균형 강제 배정.
- 10 MMAC 아래 극소 폭 LightDOA/PGCC/FN-SSL을 같은 조건으로 재시도.
- fit 정확도·entropy만 보고 teacher를 더 크게 만드는 것.
- 같은 OOF의 하위 유사도 부분집합을 반복 선택하며 Public 상관이 좋아지도록 만드는 것.

재시도에는 `이전과 다른 요소`, `그 차이가 필요한 코드/데이터 근거`, `동일 조건의 대조군`, `실패 시 종료 조건` 네 가지를 먼저 적는다.

## 20. Public 제출 운영과 최종 성공 판정

### 20.1 제출 전 후보 카드

제출 검토 시 다음을 한 장으로 제공한다.

```text
Candidate: r80_final_v1
Parent: c27
Changed factors:
Model/checkpoint/config hashes:
R fixed Joint / crossfit Joint:
H Joint delta / paired interval:
G Joint delta / paired interval or unavailable reason:
Class F1 / angle 5,10,20:
Stress changes:
Total MMAC / accounting scope:
CSV path / SHA-256 / row count:
Known limitations:
```

최초 제출 후보는 로컬 기준을 통과한 하나를 고른다. 다른 후보도 미리 동결돼 있고 제출 가능 조건을 만족할 때만 별도로 제출한다. 하루 5회를 채우기 위해 후보를 만들지 않는다. 같은 CSV 재제출로 통계적 반복 측정을 하려 하지 않는다.

### 20.2 성공·미달·보류

- **목표 달성:** Kaggle에서 확인된 해당 CSV의 Public `>=0.80000`, 전체 추론 예산·규정·재현성 조건도 충족.
- **미달이나 개선:** `0.76890 < Public < 0.80000`. 개선으로 기록하되 목표 달성이라고 쓰지 않는다.
- **미달:** 개선이 없거나 후보가 실행 조건에 실패. c27 보존, 다음 가설 또는 종료 이유를 보고한다.
- **검증 보류:** 공식 규정·환경·제출 권한 등의 필수 정보가 없어 확인하지 못함. 추정 점수를 결과처럼 적지 않는다.

Public 목표 달성이 Private 우승을 뜻하지 않는다. 기록상 Private는 미학습 환경 비중이 크므로 최종 3개 선택은 최고 Public, 독립적인 검증이 좋은 후보, 다른 오류 특성을 가진 강건성 후보를 검토하되 공식 선택 규칙과 사용자의 결정을 따른다. 파일이 다르다는 이유만으로 다양성이 있다고 간주하지 않는다.

## 21. 후속 에이전트에게 그대로 전달할 작업 카드

작업 카드는 실행의 최소 단위다. 선행 카드의 산출물과 PASS 확인 없이 다음 카드를 시작하지 않는다. 승인 범위가 한 카드라면 그 범위를 넘겨 학습·제출하지 않는다.

### 카드 A — 감사와 기준선 동결

- **입력:** 본 문서 제1~5절, `9dd6032`, c27 3분기 checkpoint/NPZ.
- **작업:** 해시 수집, split ID 복원, 저장 예측 재채점, 16개 train의 학습/추론 입력 일치 확인.
- **변경 가능:** 새 `r80/` 최소 감사 코드와 `output/r80/audit/`.
- **금지:** c27 파일 덮어쓰기, `AGENTS.md` 수정, 새 성능 학습, test 오디오 분석.
- **완료:** `audit.md`에 PASS/FAIL과 미확인 항목. 고정 Joint 0.877891495, 교차적합 0.876980002 재계산 근거.
- **실패:** 틀린 ID·feature·mapping 위치를 보고하고 baseline 비교를 중단.

### 카드 V — 고정 분할과 평가 도구

- **선행:** 카드 A PASS.
- **작업:** R/H/G ID manifest, train-only loader, Joint/오류 분해, paired bootstrap.
- **검사:** fit/val 겹침 0, teacher fit 경계, class_id 정렬, 인공 채점 사례.
- **완료:** 실제 예측으로 후보−기준 비교 보고서를 만들 수 있음. 새 검증을 독립 test라고 부르지 않음.

### 카드 D1 — 신뢰도 입력 실험

- **선행:** A/V PASS, 해당 학습 승인.
- **입력:** 제8절의 수식·config.
- **작업:** D1b→D1a 순으로 구현. 각 96ep R0, S1 통과 시 R1.
- **검사:** 복소 수식·mirror·무음·shape·MMAC·ID.
- **완료:** `decision.md`에 S1/S2 판단, 목표 지표, 클래스 고정 Joint 차이.
- **실패:** D1c는 정해진 조건에서 최대 1개. 그 외 임의 파라미터 탐색 금지.

### 카드 D2 — 시간 해상도 실험

- **선행:** A/V PASS.
- **작업:** stride 8과 동일폭 stride16 대조군 구현, 라벨을 보지 않고 폭 결정.
- **고정:** 기존 5채널 입력·loss·학습 길이.
- **완료:** profile, R0/R1, knock/alarm/외곽각도 보고.
- **금지:** 같은 run에서 입력·head·loss를 모두 변경.

### 카드 C — 클래스 표현 실험

- **선행:** A/V PASS.
- **작업:** C1a의 선형 power 평균 입력, 기존 teacher/KD/학생 구조 유지.
- **고정:** StereoTCN·direction 모델 예측은 같은 split 기준선.
- **완료:** 단독 F1, 결합 Joint, 주요 혼동 변화.
- **후속:** C1b/C2는 진단과 제16절 조건에 따라 최대 2개.

### 카드 H — 확인 평가

- **선행:** 후보 최대 2개 코드·설정 동결, S2 충족.
- **작업:** c27과 후보를 H fit으로 각각 재학습. teacher도 H fit만 사용. 유효한 G에서도 동일.
- **검사:** baseline full checkpoint나 다른 split teacher를 잘못 재사용하지 않았는지 hash/ID 확인.
- **완료:** split별 paired 비교·seed 반복·한계가 포함된 승격 판단.
- **금지:** H 점수를 보고 epoch·가중치 재선택 후 같은 H를 확인 점수로 보고.

### 카드 F — 최종 학습·추론 패키지

- **선행:** S3, 최종 학습/예측 생성 승인 범위 확인.
- **작업:** 최종 5-fold 완주, 규칙 동결, full train, MMAC, release manifest, CSV.
- **검사:** sample ID 순서·5,000행·3열·누락·중복·허용 클래스/각도·유한값.
- **완료:** 재현 명령, 파일 hash, 연산량, 검증 보고, 제출 후보 카드.
- **금지:** 자동 Kaggle 제출, 임의 commit/push, 외부 파일 업로드.

## 22. 결과 기록 양식

각 실험에서 아래를 채워 `output/r80/runs/.../decision.md`에 저장한다. “좋아 보인다”, “답 없다”만 적으면 미완료다.

```markdown
# 실험 판정

- Experiment ID:
- Parent baseline:
- Git/code hash:
- Config hash / split hash:
- Train IDs hash / validation IDs hash:
- Feature shape / channel order:
- Seed / epochs / optimizer steps:
- Teacher source and fit boundary:
- Changed factor:
- Expected mechanism:

| 평가 | 기준 | 후보 | 차이 | paired 95% 구간 |
|---|---:|---:|---:|---|
| Joint | | | | |
| F1@5 | | | | |
| F1@10 | | | | |
| F1@20 | | | | |
| Class macro-F1 | | | | |
| Angle ±5 | | | | |

- 최악 클래스와 변화:
- 외곽 6각도 변화:
- 새로 맞힘 / 새로 틀림:
- Stress 조건별 변화:
- MMAC / TTA passes / 포함·제외한 연산:
- 학습 시간 / 최대 메모리:
- Checkpoint / predictions 경로:
- 필수 검사 PASS/FAIL:
- 판정: 승격 / 보류 / 폐기
- 판정에 적용한 사전 기준:
- 사실과 아직 검증되지 않은 가설:
- 다음 작업 1개:
```

최상위 `output/r80/reports/experiment_ledger.csv`에는 실험 한 행씩 누적한다. 필수 열은 `experiment_id,parent,config_hash,split,seed,joint,class_f1,angle5,mmac,wall_seconds,status,reason`이다. 성능 단위는 점수는 0~1, 각도는 degree, 시간은 seconds로 고정한다. 사람용 표에서만 %로 변환한다.

## 23. 이 계획에서 이미 확인한 것과 아직 확인하지 않은 것

### 확인 완료

- 현재 브랜치·HEAD 및 주요 Git 이력.
- 현재 Markdown의 실험 흐름과 과거 결론의 변경.
- c27의 3분기 fold/full 가중치와 NPZ 존재.
- c27 고정 결합·기존 교차적합 점수의 재계산.
- class_map 파일의 현재 행 순서와 class_id 정렬 순서가 같은 사실.
- 기존 NPZ에 ID가 없는 사실, 존재 여부만으로 재사용하는 코드.
- 방향 CNN의 시간 stride 16, 기존 모노 입력의 로그 평균 방식.
- c34 두 실험 이름은 정의돼 있지만 해당 출력 디렉터리가 없는 상태.
- 현재 도구 환경의 GPU 접근 실패.

### 미확인 또는 향후 작업

- 현재 공식 마감·규정 변경·실시간 리더보드.
- 모든 과거 가중치의 학습 provenance와 전체 ID 순서의 완전 검증.
- 원천 음원·환경 그룹의 정답.
- Public/Private에서 클래스와 방향 중 어느 쪽이 실제로 얼마나 병목인지.
- D1/D2/C1 및 이후 신규 모델의 성능과 실제 비용.
- Public 0.8의 달성 가능성·필요 제출 수·최종 Private 성능.

## 24. 참고 자료와 계획의 근거 위치

| 자료 | 사용한 내용 |
|---|---|
| [AGENTS.md](AGENTS.md) | 데이터·모델·제출·연산량 작업 범위. 보호 문서이며 수정하지 않음 |
| [EXPERIMENTS.md](EXPERIMENTS.md) | 최신 c27~c34, 반복 실패, 기존 실험 조건과 수치 |
| [V9_FOLLOWUP_PLAN.md](V9_FOLLOWUP_PLAN.md) | 과거 계획의 변화와 v9 재현 근거. 최신 전략으로 그대로 적용하지 않음 |
| [RESULT_ANALYSIS.md](RESULT_ANALYSIS.md) | 초기 label 혼동·방향 오류 분해. 최신 c27 수치와 구분 |
| [LABEL_CONFUSION_FEATURE_ANALYSIS.md](LABEL_CONFUSION_FEATURE_ANALYSIS.md) | descriptor·pair specialist의 실패 기록 |
| [AZIMUTH_UNDER_10MMAC_CANDIDATES.md](AZIMUTH_UNDER_10MMAC_CANDIDATES.md) | 지나친 경량화·외부 구조 최소 구현의 기존 결과 |
| [PLAN.md](PLAN.md) | 최초 실험 순서. 현 단계에 맞춰 우선순위를 갱신한 배경 |
| [improve_experiments.py](improve_experiments.py) | 실제 학습·증강·모델·캐시·c34 정의 |
| [fusion.py](fusion.py) | Joint 채점식·expected decode·기하평균·교차적합 |
| [build_candidate.py](build_candidate.py), [pick_final.py](pick_final.py) | 추론 재생성·프로파일링·TTA 점검 대상 |
| [source_groups.py](source_groups.py), [leak_test.py](leak_test.py) | 그룹 가설과 단일 제거 실험의 한계 |
| `output/v9_reproduction/oof/runtime/gunwoo.py` | STFT·mel·cross-spectrum·mask·stride·soft CE의 실제 정의 |
| `output/v9_reproduction/oof/runtime/engine.py` | fold 규칙·feature cache·Conv2d/Linear MMAC |
| `output/v9_reproduction/oof/runtime/try_cascade_b.py` | MonoTCN 입력과 시간 처리 |
| `git show origin/SON:sound_label_localization/README.md` | 과거 TTA·연산량 산식 확인 기록 |

외부 자료는 알고리즘 설명에만 사용했다. 데이터·가중치 다운로드나 대회 음원의 외부 전송은 하지 않았다. PCEN과 중첩 검증의 근거는 각 절에 연결했으며, D1/D2/C1의 대회 적용 효과는 이 문서의 **검증할 가설**이다.

## 25. 완료 체크리스트

### 계획 실행을 시작할 준비

- [ ] 승인된 작업 범위와 마감·자원 확인.
- [ ] c27 및 관련 runtime·가중치·CSV 보존.
- [ ] A0/A1 필수 검사 통과.
- [ ] R/H/G split과 selection 기준 동결.
- [ ] 신규 CLI가 실제로 구현됐고 `--help`와 smoke 검증 완료.

### 성능 후보를 얻은 상태

- [ ] D1/D2/C1 중 어떤 요소가 개선했는지 대조군으로 설명 가능.
- [ ] 같은 split의 기준선과 비교했고 ID·teacher 누수 없음.
- [ ] 필요한 seed·확인 split·5-fold 평가 완료.
- [ ] 단독 지표와 최종 Joint를 모두 보고.
- [ ] 실패·보류 실험도 ledger에 남김.

### 최종 전달

- [ ] 모델·feature·결합·epoch를 동결하고 full train 학습 완료.
- [ ] 전체 MMAC·실제 추론 경로·TTA 수 검증.
- [ ] CSV 형식과 checksum 검증.
- [ ] 모델 가중치·환경·재현 명령·검증 보고서 보존.
- [ ] Kaggle 제출은 허용된 범위에서만 수행.
- [ ] 확인된 Public이 0.80000 이상인지 결과를 정확히 보고.
- [ ] 미달이면 미달이라고 기록하고 다음 가설 또는 중단 근거를 전달.
