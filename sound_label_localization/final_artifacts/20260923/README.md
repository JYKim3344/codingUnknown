# 2026-09-23 최종 제출 보존

대회 마감 후 Kaggle 제출 목록을 읽기 전용으로 확인했다. 최종 선택한 세 제출의
Public 점수는 다음과 같다. Private 점수는 이 기록 시점에 공개되지 않았다.

| 순위 | 파일 | Public 점수 | 구성 |
| ---: | --- | ---: | --- |
| 1 | `h1_submission.csv` | 0.77660 | 기존 분류 쌍 + 팀원 h1 방향 |
| 2 | `submission_r82_h1_20260923.csv` | 0.77636 | 이중 분석창 분류 + h1 방향 |
| 3 | `submission_r84_h1_20260923.csv` | 0.77506 | 시간 평균·표준편차 분류 + h1 방향 |

`h1_submission.csv`는 Git 커밋
`2d5bb283aa53a206961d43654de0f0d394884d0d`의
`sound_label_localization/work/out/h1_submission.csv`를 바이트 그대로 복사했다.
각 CSV와 가중치의 SHA-256은 [manifest.json](manifest.json)에 있다.
`weights/`에는 공통 분류 모델 2개, r82·r84 분류 모델, h1 방향 모델을 보존했다.
`provenance/`에는 학습·선별·연산량·입력 검증 기록을 보존했다.

마감 직전 제출한 `submission_dhp_lr2200_partial_e512_20260923.csv`는 Public
**0.77193**이었다. 같은 학습률로 전량 데이터 576 epoch를 완주한 모델은 마감 후
완성되어 `submission_dhp_lr2200_full_20260923.csv`만 로컬 생성했다. 이 파일은
Kaggle에 제출하지 않았고 Public 점수가 없다. 완주 가중치도 `weights/`에 보존했다.

원본 음원과 전체 `output/` 실험 산출물은 이 저장소의 Git 추적 대상에서 제외했다.
이 보존본은 팀 접근으로 제한되는 비공개 저장소에만 둔다. 코드 실행 환경은
`output/releases/`의 원본 manifest와 이 디렉터리의 provenance를 함께 확인한다.
