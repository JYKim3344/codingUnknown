"""
[파일 역할]
    v1 실험. **파일을 열고 ▶ 버튼을 누르면 바로 돌아간다.**

    v1은 공식 베이스라인(v0)에서 딱 하나만 바꾼 것이다.

        학습 데이터   9,600개 (80%)  ->  12,000개 (100%)

    모델·손실·학습률·증강·연산량은 v0과 완전히 같다(31.37 MMAC).
    나머지 차이는 성능이 아니라 방법의 차이다.

        평가   2,400개 단일 분할  ->  5겹 교차검증 OOF 12,000개
        에폭   16까지 돌려 검증 최고점 선택  ->  16 고정 (검증셋이 없으므로)

    검증셋을 따로 떼지 않고도 성능을 잴 수 있게 만든 것이 k-fold의 기여다.
    k-fold 자체가 점수를 올리는 것은 아니다.

    결과 (이미 측정 완료)
        로컬 OOF   0.6825   클래스 정확도 73.17%
        리더보드   0.64304  (v0의 0.60937에서 +0.0337)

[주요 함수/로직]
    engine.run()에 이름과 모드만 넘긴다. 실제 학습·평가·제출은 전부 engine.py에 있다.
    MODE만 바꿔 두 가지로 쓴다.
      measure : 5겹 교차검증으로 점수를 잰다. 모델 5개를 만들지만 제출하지 않는다.
      submit  : 12,000개 전량으로 모델 1개를 학습해 제출본을 만든다.

[데이터 소스 / 의존성]
    engine.py -> gunwoo.py -> ../train.csv, ../train_audio, ../test_audio
    출력: out/v1_train.log, out/v1_progress.txt, out/results.csv,
          out/v1_submission.csv (submit 모드)

[알려진 한계]
    - submit 모드에는 검증셋이 없다. 12,000개를 전부 학습에 쓰기 때문이다.
      그래서 성능을 직접 재지 못하고 measure 모드의 OOF로 추정한다.
    - 이미 끝난 폴드는 out/v1_fold{k}_pred.npz 를 보고 건너뛴다.
      처음부터 다시 돌리려면 그 파일들을 지워야 한다.
"""

# =============================================================================
# 여기만 바꾸면 됩니다
# =============================================================================
MODE = "measure"   # "measure" = 점수 재기 (약 20분)
                   # "submit"  = 제출본 만들기 (약 4분)
WORKERS = 4        # DataLoader 워커 수. 0으로 하면 2.5배 느려진다.
                   # 남과 점수를 비교할 때는 이 값을 맞춰야 한다.
# =============================================================================

import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ["NOTEBOOK_NUM_WORKERS"] = str(WORKERS)

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import engine  # noqa: E402

if __name__ == "__main__":
    engine.run("v1", mode=MODE)
