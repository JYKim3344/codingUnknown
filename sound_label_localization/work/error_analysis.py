"""
[파일 역할]
    v4가 소리 종류를 어디서 틀리는지 분석한다. 파일을 열고 ▶ 버튼을 누르면 된다.
    학습은 하지 않고, 5겹 교차검증 때 저장해 둔 예측(out/v4_fold*_pred.npz)만 읽는다.

    이 예측은 각 폴드가 "학습에 쓰지 않은" 데이터에 대해 낸 것이라, 12,000개 전부가
    한 번씩 공정하게 채점된 상태다. 그래서 틀린 패턴이 우연이 아니라 실력을 반영한다.

[주요 함수/로직]
    load_oof       : 폴드 5개의 예측을 모아 12,000개 전체의 확률표를 만든다.
    혼동 행렬      : 실제 소리가 무엇일 때 무엇으로 답했는지 8x8 표로 센다.
    클래스별 성적  : 각 소리를 얼마나 잘 맞히는지(재현율)와, 그 소리라고 답했을 때
                     얼마나 맞는지(정밀도).
    헷갈리는 짝    : 가장 많이 틀리는 (실제 -> 예측) 조합 순위.
    방위각별 성적  : 소리 종류를 맞히는 능력이 방향에 따라 달라지는지.
    확신도 분석    : 틀린 것들이 "확신하며 틀렸는지" "헷갈려하며 틀렸는지".
                     확신하며 틀린 것은 정답표가 잘못됐거나 정말 비슷한 소리일 수 있다.
    어려운 표본    : 정답 클래스에 준 확률이 낮은 표본을 모아 out/v4_hard_samples.csv 로 저장.

[데이터 소스 / 의존성]
    out/v4_fold{0..4}_pred.npz (v4 measure 실행 결과), ../train.csv
    engine.py (폴드 분할 재현), numpy, pandas
    출력: out/v4_hard_samples.csv

[알려진 한계]
    - 폴드 분할을 engine.kfold_split으로 다시 만들어 예측과 정답을 짝짓는다.
      v4를 돌릴 때와 폴드 수·시드가 같아야 한다(둘 다 5, 17로 고정돼 있음).
    - "어려운 표본"의 기준(정답 확률 0.5 미만)은 임의로 정한 것이다.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("NOTEBOOK_NUM_WORKERS", "0")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import engine  # noqa: E402
import gunwoo as T  # noqa: E402

TAG = "v4"
HARD_THRESHOLD = 0.5      # 정답 클래스 확률이 이보다 낮으면 "어려운 표본"


def load_oof():
    frame = T.train.reset_index(drop=True)
    fold_of = engine.kfold_split(frame, 5, 17)
    parts = []
    for k in range(5):
        data = np.load(engine.WORK / f"{TAG}_fold{k}_pred.npz", allow_pickle=False)
        val = frame[fold_of == k].reset_index(drop=True).copy()
        val["fold"] = k
        for i, name in enumerate(T.SOUND_CLASSES):
            val[f"p_{name}"] = data["val_class"][:, i]
        val["az_pred"] = engine.AZ[data["val_az"].argmax(1)]
        parts.append(val)
    return pd.concat(parts, ignore_index=True)


def main():
    df = load_oof()
    names = list(T.SOUND_CLASSES)
    probs = df[[f"p_{n}" for n in names]].to_numpy()
    df["pred"] = np.asarray(names)[probs.argmax(1)]
    df["p_true"] = probs[np.arange(len(df)), [names.index(c) for c in df["sound_class"]]]
    df["p_pred"] = probs.max(1)
    df["correct"] = df["pred"] == df["sound_class"]

    print()
    print("=" * 72)
    print(f"  {TAG} 소리 종류 오답 분석 — 12,000개 (5겹 교차검증 OOF)")
    print("=" * 72)
    print(f"  전체 정확도 {df['correct'].mean() * 100:.2f}%   "
          f"틀린 개수 {(~df['correct']).sum()}개")

    # ---------------- 클래스별 ----------------
    print()
    print("  [1] 소리 종류별 성적 (재현율 = 그 소리를 얼마나 잘 찾아내나)")
    print(f"      {'소리':<15}{'재현율':>8}{'정밀도':>8}{'틀린수':>8}   가장 많이 헷갈린 상대")
    rows = []
    for name in names:
        actual = df[df["sound_class"] == name]
        predicted = df[df["pred"] == name]
        recall = actual["correct"].mean()
        precision = (predicted["sound_class"] == name).mean() if len(predicted) else 0
        wrong = actual[~actual["correct"]]
        top = wrong["pred"].value_counts()
        partner = f"{top.index[0]} ({top.iloc[0]}개)" if len(top) else "-"
        rows.append((name, recall, precision, len(wrong), partner))
    for name, recall, precision, n_wrong, partner in sorted(rows, key=lambda r: r[1]):
        print(f"      {name:<15}{recall * 100:7.1f}%{precision * 100:7.1f}%{n_wrong:8d}   {partner}")

    # ---------------- 혼동 행렬 ----------------
    print()
    print("  [2] 혼동 행렬 (행 = 실제 소리, 열 = 모델의 답)")
    short = {n: n[:6] for n in names}
    print("      " + " " * 14 + "".join(f"{short[n]:>8}" for n in names))
    matrix = pd.crosstab(df["sound_class"], df["pred"]).reindex(index=names, columns=names,
                                                                 fill_value=0)
    for name in names:
        cells = "".join(
            (f"{matrix.loc[name, c]:>8}" if name != c else f"{'[' + str(matrix.loc[name, c]) + ']':>8}")
            for c in names)
        print(f"      {name:<14}{cells}")

    # ---------------- 헷갈리는 짝 ----------------
    print()
    print("  [3] 가장 많이 틀리는 조합 (실제 -> 모델의 답)")
    pairs = df[~df["correct"]].groupby(["sound_class", "pred"]).size().sort_values(
        ascending=False)
    total_wrong = (~df["correct"]).sum()
    cumulative = 0
    for (actual, predicted), count in pairs.head(10).items():
        cumulative += count
        print(f"      {actual:<14} -> {predicted:<14} {count:4d}개   "
              f"(누적 오답의 {cumulative / total_wrong * 100:4.1f}%)")

    # 양방향으로 합쳐서 "서로 헷갈리는 짝"
    print()
    print("      서로 헷갈리는 짝 (양방향 합)")
    mutual = {}
    for (a, b), count in pairs.items():
        key = tuple(sorted((a, b)))
        mutual[key] = mutual.get(key, 0) + count
    for (a, b), count in sorted(mutual.items(), key=lambda x: -x[1])[:5]:
        print(f"      {a} <-> {b:<16} {count:4d}개")

    # ---------------- 방위각별 ----------------
    print()
    print("  [4] 방향에 따라 소리 종류 정확도가 달라지나")
    df["구간"] = pd.cut(df["azimuth"].abs(), bins=[-1, 15, 45, 80],
                      labels=["정면 (0~15도)", "측면 (20~45도)", "가장자리 (55~80도)"])
    for zone, group in df.groupby("구간", observed=True):
        print(f"      {zone:<20} {group['correct'].mean() * 100:6.2f}%   ({len(group)}개)")

    # ---------------- 확신도 ----------------
    print()
    print("  [5] 틀린 것들은 얼마나 확신하며 틀렸나")
    wrong = df[~df["correct"]]
    bins = [0, 0.4, 0.6, 0.8, 1.01]
    labels = ["헷갈려함 (<40%)", "애매함 (40~60%)", "꽤 확신 (60~80%)", "강하게 확신 (80%+)"]
    wrong_conf = pd.cut(wrong["p_pred"], bins=bins, labels=labels)
    for label, count in wrong_conf.value_counts().reindex(labels).items():
        print(f"      {label:<22} {count:5d}개  ({count / len(wrong) * 100:4.1f}%)")
    print()
    print("      헷갈려하며 틀린 것  -> 학습을 더 하면 고쳐질 여지가 있다")
    print("      강하게 확신하며 틀린 것 -> 정답표 오류이거나, 정말 구분이 안 되는 소리일 수 있다")

    # ---------------- 어려운 표본 ----------------
    hard = df[df["p_true"] < HARD_THRESHOLD].sort_values("p_true")
    out = engine.WORK / f"{TAG}_hard_samples.csv"
    hard[["id", "filename", "sound_class", "pred", "p_true", "p_pred", "azimuth",
          "fold"]].to_csv(out, index=False)
    print()
    print(f"  [6] 어려운 표본 (정답에 준 확률 {HARD_THRESHOLD:.0%} 미만)")
    print(f"      {len(hard)}개 = 전체의 {len(hard) / len(df) * 100:.1f}%")
    print("      소리 종류별 분포:")
    for name, count in hard["sound_class"].value_counts().items():
        print(f"        {name:<15} {count:4d}개  ({count / 1500 * 100:4.1f}% of 1500)")
    print(f"      저장: {out}")
    print()


if __name__ == "__main__":
    main()
