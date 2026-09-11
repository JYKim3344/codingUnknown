"""
[파일 역할]
    현재 채택된 버전 위에 후보를 **하나씩** 얹어보며 무엇이 진짜로 점수를 올리는지
    솎아낸다. 파일을 열고 ▶ 버튼을 누르면 목록에 적힌 것을 순서대로 돌린다.

    현재 기준은 v4다 (로컬 OOF 0.7745, 클래스 정확도 81.38%, 62.74 MMAC).
    노이즈(0.0130)를 넘은 것만 채택하고, 채택되면 v5로 승격한다.

    한 번에 하나만 얹는 이유:
      두 개를 같이 넣으면 오르더라도 어느 쪽 공인지 모른다.
      또 조합을 전부 돌리면(2^N번) 노이즈 때문에 "운 좋았던 것"이 1등으로 뽑힌다.
      256번 측정의 최댓값은 순전히 운만으로도 평균보다 +0.016쯤 높게 나오는데,
      이는 노이즈 바닥보다 크다. 그래서 하나씩 재고 넘은 것만 남긴다.

    지금까지의 결과 (자세한 것은 out/results.csv 와 ../실험기록.md):
      v1  12,000개 전량 학습        로컬 0.6825   리더보드 0.64304
      v2  + 좌우반전 + 코사인        로컬 0.7298   리더보드 0.67714
      v3  + Mirror TTA             로컬 0.7483   리더보드 미제출
      탈락: delta(+0.0034) hpss(+0.0083) mel96(+0.0026) — 전부 노이즈 안

    남은 후보는 건우 버전이 바꿨던 것들 중 아직 개별로 안 재본 6개다.
    전부 **연산량을 추가로 쓰지 않는다.** 예산(순전파 3회)이 빠듯한 상황에서
    공짜로 점수를 올릴 수 있는 유일하게 남은 영역이다.

    승격하는 법:
      engine.py의 CONFIGS에 v4를 추가하고 REFERENCE_EXP를 "v4"로 바꾼다.
      이걸 안 하면 이미 채택된 개선분까지 더해져 새 실험이 실제보다 좋아 보인다.

[주요 함수/로직]
    preview   : 돌리기 전에 연산량과 캐시 상태를 보여준다.
    engine.run: 학습·평가·제출은 전부 engine.py에 있다.
    summary   : 끝나면 지금까지 쌓인 결과를 한 표로 보여준다.

[데이터 소스 / 의존성]
    engine.py -> gunwoo.py -> ../train.csv, ../train_audio, ../test_audio
    out/cache/ 에 특징 캐시가 있으면 자동으로 쓴다(8.9배 빠름).

[알려진 한계]
    - 특징 설정을 바꾸는 후보(mel96 등)는 캐시 키가 달라 캐시가 없다. 처음엔 느리다.
    - 이미 끝난 폴드는 out/{이름}_fold{k}_pred.npz 를 보고 건너뛴다.
      처음부터 다시 하려면 그 파일들을 지운다.
    - ep24는 에폭이 16 -> 24라 다른 후보보다 1.5배 오래 걸린다.
"""

# =============================================================================
# 여기만 바꾸면 됩니다 — 한 번에 하나씩
# =============================================================================
EXPERIMENTS = [            # 적어둔 순서대로 하나씩 돌린다. 각각 v4와 따로 비교된다.
    "v4+azw08",            # 각도 손실 가중치 1.0 -> 0.8          (약 12분)
                           #   azw12(각도를 더 혼냄)가 손해였으니 반대로 가본다
    "v4+ema",              # 가중치 이동평균으로 추론               (약 12분)
                           #   v4에서 폴드 편차가 0.0097 -> 0.0254로 커졌다
    "v4+freqkeep4",        # 마지막에 주파수 4대역 보존 (+0.03 MMAC) (약 12분)
                           #   좋은 레시피 위에서는 한 번도 안 재봤다
    "v4+ep32",             # 에폭 24 -> 32                         (약 16분)
                           #   덜 배운 상태이고 ep24가 이득이었다
]
                           # 전부 연산량이 (거의) 늘지 않는다. 합계 약 52분.
                           #
                           # 지금까지 확인된 것:
                           #   모델은 "덜 배운" 상태다. 억누르는 것(wd, smooth)은 손해,
                           #   더 배우게 하는 것(noinit, ep24)은 이득이었다.
                           #   병목은 소리 종류 분류다(클래스 81.38%).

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


def factorial():
    """세 후보의 조합 8칸을 표로 보여주고, 서로 겹치는지 계산한다.

    겹침(상호작용)을 보는 법:
      둘을 같이 넣은 효과가 따로 넣은 효과의 합보다 작으면 겹친다(같은 문제를 푼다).
      합과 비슷하면 독립적이다. 합보다 크면 서로 돕는다.
    """
    import itertools

    import pandas as pd

    if not engine.RESULTS_PATH.exists():
        return
    rows = pd.read_csv(engine.RESULTS_PATH).drop_duplicates("exp", keep="last")
    score = dict(zip(rows["exp"], rows["oof"]))
    klass = dict(zip(rows["exp"], rows["클래스정확도"]))

    factors = ("noinit", "ep24", "softce")

    def name_of(chosen):
        return "+".join(["v3", *[f for f in factors if f in chosen]])

    base = score.get("v3")
    if base is None:
        print("  v3 점수가 없어 분해할 수 없다.")
        return

    print()
    print("=" * 70)
    print("  세 후보 조합 8칸 (v3 기준)")
    print("=" * 70)
    print(f"  {'noinit':>7}{'ep24':>6}{'softce':>8}   {'OOF':>7}  {'v3대비':>8}  {'클래스':>7}")
    missing = []
    for mask in itertools.product((0, 1), repeat=3):
        chosen = [f for f, m in zip(factors, mask) if m]
        key = name_of(chosen)
        mark = "".join(f"{'O' if m else '.':>{w}}" for m, w in zip(mask, (7, 6, 8)))
        if key in score:
            print(f"  {mark}   {score[key]:7.4f}  {score[key] - base:+8.4f}  "
                  f"{klass[key]:6.2f}%")
        else:
            print(f"  {mark}   {'(아직)':>7}")
            missing.append(key)
    if missing:
        print()
        print(f"  아직 없는 칸: {missing}")
        return

    single = {f: score[name_of([f])] - base for f in factors}
    print()
    print("  두 개씩 넣었을 때 — 따로 잰 합과 비교")
    for a, b in itertools.combinations(factors, 2):
        together = score[name_of([a, b])] - base
        expected = single[a] + single[b]
        gap = together - expected
        if abs(gap) < engine.NOISE_FLOOR:
            verdict = "독립적 (합과 비슷)"
        elif gap < 0:
            verdict = "겹친다 (같은 문제를 푸는 듯)"
        else:
            verdict = "서로 돕는다"
        print(f"    {a}+{b:<8} 실제 {together:+.4f}  합이면 {expected:+.4f}  "
              f"차이 {gap:+.4f}  -> {verdict}")

    every = score[name_of(factors)] - base
    expected = sum(single.values())
    print()
    print(f"  셋 다 넣었을 때   실제 {every:+.4f}  셋의 합이면 {expected:+.4f}  "
          f"차이 {every - expected:+.4f}")

    best = max((name_of(c) for n in range(4)
                for c in itertools.combinations(factors, n)), key=lambda k: score[k])
    print()
    print(f"  최고 칸: {best}  OOF {score[best]:.4f}  (v3 대비 {score[best] - base:+.4f})")
    print("  단, 최고 칸과 차이가 노이즈(0.0130) 안인 칸이 있으면 더 단순한 쪽을 고른다.")
    print("  (ep24는 학습이 1.5배 오래 걸리므로, 효과가 같다면 빼는 편이 낫다.)")


if __name__ == "__main__":
    preview()
    for index, name in enumerate(EXPERIMENTS, 1):
        print()
        print(f"########## {index}/{len(EXPERIMENTS)} : {name} ##########")
        engine.run(name, mode=MODE)
    summary()
