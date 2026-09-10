"""
[파일 역할]
    전처리 후보를 **하나씩** 얹어보며 어느 것이 진짜로 점수를 올리는지 솎아낸다.
    파일을 열고 ▶ 버튼을 누르면 된다.

    현재 채택된 버전은 v2다 (로컬 OOF 0.7298, 리더보드 0.67714).
    아래 EXPERIMENT를 하나씩 바꿔가며 돌리고, 노이즈(0.0130)를 넘은 것만 채택한다.

        v2+delta    로그멜의 시간 변화량 2채널 추가
        v2+hpss     지속음/타격음 분리 2채널 추가
        v2+mel96    mel 96칸 + 간격 15ms (연산량은 그대로)

    한 번에 하나만 얹는 이유:
      두 개를 같이 넣으면 오르더라도 어느 쪽 공인지 모른다. 구 실험에서 모델 확대와
      헤드 변경을 동시에 했다가 원인을 분리하지 못한 적이 있다.
      또 조합을 전부 돌리면(2^N번) 노이즈 때문에 "운 좋았던 것"이 1등으로 뽑힌다.

    솎아내는 순서:
      1단계  v2+delta, v2+hpss, v2+mel96 을 각각 돌린다 (각 1회)
      2단계  노이즈를 넘은 것 중 제일 좋은 것을 채택해 v3로 승격한다
      3단계  그 위에 남은 후보를 다시 하나씩 얹는다
      개선이 멈추면 끝낸다. 후보 3개면 3 + 2 + 1 = 최대 6회다.

    승격하는 법:
      engine.py의 CONFIGS에 v3를 추가하고 REFERENCE_EXP를 "v3"으로 바꾼다.
      그래야 다음 실험이 v3 대비로 비교된다. 이걸 안 하면 이미 채택된 개선분까지
      더해져 새 실험이 실제보다 좋아 보인다.

    병목은 소리 종류 분류다. v2 기준 클래스 정확도 77.10%이고, 소리 종류만 완벽하면
    0.9462까지 가는 반면 방위각만 완벽해봐야 0.7708이다. 그래서 전처리 후보도
    전부 로그멜(소리 정보가 들어 있는 채널)을 보강하는 쪽으로 골랐다.

[주요 함수/로직]
    engine.run()에 이름과 모드만 넘긴다. 학습·평가·제출은 전부 engine.py에 있다.
    결과는 out/results.csv 에 쌓이고, 판정(개선/판별 불가/악화)이 같이 찍힌다.

[데이터 소스 / 의존성]
    engine.py -> gunwoo.py -> ../train.csv, ../train_audio, ../test_audio
    out/cache/ 에 특징 캐시가 있으면 자동으로 쓴다(8.9배 빠름).
    캐시는 build_cache.py 로 만든다. mel96은 특징이 달라 캐시를 새로 만들어야 한다.

[알려진 한계]
    - mel96 / mel128 은 캐시 키가 달라 캐시가 없다. 처음 돌릴 때 느리다.
      build_cache.py 의 EXPERIMENT를 "mel96"으로 바꿔 미리 만들면 빨라진다.
    - submit 모드에는 검증셋이 없다. 성능은 measure 모드의 OOF로 추정한다.
    - 이미 끝난 폴드는 out/{이름}_fold{k}_pred.npz 를 보고 건너뛴다.
      처음부터 다시 하려면 그 파일들을 지운다.
"""

# =============================================================================
# 여기만 바꾸면 됩니다 — 한 번에 하나씩
# =============================================================================
EXPERIMENTS = [            # 적어둔 순서대로 하나씩 돌린다. 각각 v2와 따로 비교된다.
    "v2+tta",              # Mirror TTA (62.74 MMAC). 건우 버전에서 실측 +0.0230
    # --- 이미 돌린 것들 (셋 다 판별 불가로 탈락) ---
    # "v2+delta",          # +0.0034  클래스 77.42%
    # "v2+hpss",           # +0.0083  클래스 77.83%  (느리고 폴드편차 4배)
    # "v2+mel96",          # +0.0026  클래스 77.55%
]
                           # 하나만 돌리고 싶으면 목록을 하나로 줄이면 된다.
                           # 셋 다 끝나면 이긴 것을 v3로 승격하고,
                           # 그 위에 남은 것을 다시 하나씩 얹는다.

MODE = "measure"           # "measure" = 점수 재기
                           # "submit"  = 제출본 만들기 (판정이 "개선"일 때만)

WORKERS = 4                # 이전 실험과 같아야 한다. 바꾸면 증강 난수 흐름이
                           # 달라져 비교가 깨진다(실측 0.0130 차이).
# =============================================================================

import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ["NOTEBOOK_NUM_WORKERS"] = str(WORKERS)

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import engine  # noqa: E402

def preview():
    """돌리기 전에 연산량과 캐시 상태를 보여준다. 캐시가 없으면 느리다."""
    print()
    print("=" * 66)
    print(f"  이번에 돌릴 실험 {len(EXPERIMENTS)}개  (기준: {engine.REFERENCE_EXP} = "
          f"{engine.reference_score()})")
    print("=" * 66)
    print(f"  {'실험':<14}{'입력':<16}{'MMAC':>8}{'캐시':>7}   예상")
    for name in EXPERIMENTS:
        config, _ = engine.resolve_config(name)
        shape = engine.input_shape_of(config)
        passes = 2 if config["tta"] else 1
        mmac = engine.count_mmac(engine.build_model(config, shape[0]), shape) * passes
        cached = engine.load_cache(config, "train") is not None
        print(f"  {name:<14}{str(shape):<16}{mmac:8.2f}{'있음' if cached else '없음':>7}"
              f"   약 {'6분' if cached else '20분'}")
    print()
    print("  캐시가 없는 실험은 매 에폭 특징을 다시 계산해서 느리다.")
    print("  build_cache.py 의 EXPERIMENT를 그 이름으로 바꿔 미리 만들면 빨라진다.")


def summary():
    """지금까지 쌓인 결과를 한 표로 보여준다."""
    import pandas as pd

    if not engine.RESULTS_PATH.exists():
        return
    rows = pd.read_csv(engine.RESULTS_PATH)
    columns = [c for c in ("exp", "oof", f"{engine.REFERENCE_EXP}대비", "판정",
                           "클래스정확도", "총MMAC", "폴드편차") if c in rows.columns]
    print()
    print("=" * 66)
    print("  누적 결과")
    print("=" * 66)
    print(rows[columns].to_string(index=False))
    print()
    print("  판정이 '개선'인 것 중 제일 좋은 것을 v3로 승격한다.")
    print("  승격하려면 engine.py의 CONFIGS에 v3를 넣고 REFERENCE_EXP를 바꿔야 한다.")


if __name__ == "__main__":
    preview()
    for index, name in enumerate(EXPERIMENTS, 1):
        print()
        print(f"########## {index}/{len(EXPERIMENTS)} : {name} ##########")
        engine.run(name, mode=MODE)
    summary()
