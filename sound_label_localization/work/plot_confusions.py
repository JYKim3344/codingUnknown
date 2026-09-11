"""
[파일 역할]
    v4가 헷갈려하는 소리 짝을 그림으로 보여준다. 파일을 열고 ▶ 버튼을 누르면 된다.

    짝마다 네 칸을 나란히 놓는다.
        A 정답 (가장 확신하며 맞힌 것)     B 정답 (가장 확신하며 맞힌 것)
        A를 B로 착각 (가장 확신하며 틀린 것) B를 A로 착각 (가장 확신하며 틀린 것)
    각 칸은 위가 스펙트로그램(좌우 로그멜 평균), 아래가 시간에 따른 음량 곡선이다.
    음량 곡선은 "탁 . . 탁" 같은 리듬과 간격을 보여주기 위한 것이다.

    두 번째 그림은 발소리와 노크의 음량 곡선을 여러 개 겹쳐 그리고, 그걸 시간축으로
    평균냈을 때 둘이 얼마나 비슷해지는지를 보여준다. v4의 마지막 평균 풀링이 시간
    순서를 지워서 이 둘을 못 가른다는 설명을 눈으로 확인하기 위한 것이다.

[주요 함수/로직]
    load_oof      : error_analysis.py 의 것을 재사용. v4 5겹 교차검증 예측 12,000개.
    pick_examples : 짝마다 대표 표본 4개를 고른다(확신도 기준 최상위).
    mono_logmel   : 캐시에서 5채널 특징을 읽어 L/R 로그멜(채널 0, 1)을 평균낸다.
    envelope_db   : 프레임마다 주파수 방향으로 평균낸 음량(상대 dB).
    그림 1        : 헷갈리는 짝 5개 x 4칸.
    그림 2        : 헷갈리는 짝 5개를 숫자 하나로 얼마나 가르는지 AUC로 비교한다.
                    순서 무관(평균 음량) vs 순서 관련(타격 수, 간격 규칙성).

[데이터 소스 / 의존성]
    out/v4_fold{0..4}_pred.npz, out/cache/ (특징 캐시), error_analysis.py, engine.py
    matplotlib, numpy, pandas
    출력: figs/4_confusion_cases.png, figs/5_rhythm_vs_pooling.png

[알려진 한계]
    - 음량 곡선은 원본 특징(로그멜)에서 계산한 것이다. v4 내부의 13칸 특징맵과
      같지는 않고, 시간 순서가 사라지는 원리를 보여주는 대리 지표다.
    - 짝마다 한 개씩만 골라 보여주므로 그 짝의 전형이라고 단정할 수는 없다.
      확신도가 가장 높은 것을 골라 "모델이 가장 확신하며 헷갈린 경우"를 보여준다.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("NOTEBOOK_NUM_WORKERS", "0")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import engine  # noqa: E402
import error_analysis as E  # noqa: E402
import gunwoo as T  # noqa: E402

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

PAIRS = [
    ("footsteps", "knock", "둘 다 '탁' 하고 짧게 튐 — 간격이 다름 (걸음은 일정, 노크는 몰림)"),
    ("alarm", "engine", "둘 다 끊김 없이 이어지는 음정 — 경보는 오르내림, 엔진은 일정"),
    ("engine", "footsteps", "엔진의 규칙적 박동이 걸음 리듬처럼 보임"),
    ("engine", "running_water", "둘 다 넓게 퍼진 '쏴아' 잡음 — 엔진은 저음 쏠림"),
    ("alarm", "speech", "둘 다 배음(가로줄 여러 개) — 말은 불규칙, 경보는 기계적"),
]
FIG_DIR = HERE / "figs"
COLORS = {"ok": "#2e7d32", "bad": "#c62828"}


def mel_tick_labels(n_mels=64, f_min=50.0, f_max=7800.0):
    def to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def to_hz(m):
        return 700.0 * (10 ** (m / 2595.0) - 1.0)

    centers = to_hz(np.linspace(to_mel(f_min), to_mel(f_max), n_mels + 2)[1:-1])
    ticks = [0, 16, 32, 48, 63]
    return ticks, [f"{centers[t] / 1000:.1f}k" if centers[t] >= 1000 else f"{centers[t]:.0f}"
                   for t in ticks]


def mono_logmel(array, row_of, clip_id):
    features = np.asarray(array[row_of[clip_id]])
    return (features[0] + features[1]) / 2.0          # L/R 로그멜 평균 (-1 ~ 1)


def envelope_db(logmel):
    # 정규화된 로그멜(-1~1)을 상대 dB(-80~0)로 되돌린 뒤 주파수 방향으로 평균낸다.
    relative_db = (logmel + 1.0) * 40.0 - 80.0
    return relative_db.mean(axis=0)


def pick_examples(df, a, b):
    ok_a = df[(df.sound_class == a) & (df.pred == a)].sort_values("p_pred").iloc[-1]
    ok_b = df[(df.sound_class == b) & (df.pred == b)].sort_values("p_pred").iloc[-1]
    a_as_b = df[(df.sound_class == a) & (df.pred == b)]
    b_as_a = df[(df.sound_class == b) & (df.pred == a)]
    picks = [(ok_a, f"{a} 정답", "ok"), (ok_b, f"{b} 정답", "ok")]
    if len(a_as_b):
        picks.append((a_as_b.sort_values("p_pred").iloc[-1], f"{a} → {b}로 착각", "bad"))
    if len(b_as_a):
        picks.append((b_as_a.sort_values("p_pred").iloc[-1], f"{b} → {a}로 착각", "bad"))
    return picks


def draw_confusions(df, array, row_of):
    ticks, labels = mel_tick_labels()
    time = np.linspace(0, 2, 201)
    fig = plt.figure(figsize=(22, 5.0 * len(PAIRS)))
    outer = fig.add_gridspec(len(PAIRS), 1, hspace=0.95)

    for r, (a, b, note) in enumerate(PAIRS):
        count = int(((df.sound_class == a) & (df.pred == b)).sum()
                    + ((df.sound_class == b) & (df.pred == a)).sum())
        row = outer[r].subgridspec(2, 4, height_ratios=[3, 1], hspace=0.08, wspace=0.12)
        picks = pick_examples(df, a, b)
        for c, (sample, title, kind) in enumerate(picks):
            logmel = mono_logmel(array, row_of, str(sample["id"]))
            ax = fig.add_subplot(row[0, c])
            ax.imshow(logmel, origin="lower", aspect="auto", cmap="magma",
                      extent=[0, 2, -0.5, 63.5], vmin=-1, vmax=1)
            ax.set_yticks(ticks)
            ax.set_yticklabels(labels if c == 0 else [], fontsize=8)
            ax.set_xticks([])
            if c == 0:
                ax.set_ylabel("주파수 (Hz)", fontsize=9)
            confidence = f"확신 {sample['p_pred'] * 100:.0f}%"
            ax.set_title(f"{title}\n{confidence}  |  {sample['azimuth']:+d}도",
                         fontsize=10, color=COLORS[kind], fontweight="bold")
            for spine in ax.spines.values():
                spine.set_edgecolor(COLORS[kind])
                spine.set_linewidth(2.5)

            env = fig.add_subplot(row[1, c], sharex=ax)
            env.plot(time, envelope_db(logmel), color=COLORS[kind], linewidth=1.2)
            env.set_ylim(-80, 0)
            env.set_yticks([-80, -40, 0] if c == 0 else [])
            env.tick_params(labelsize=7)
            env.set_xlabel("시간 (초)", fontsize=8)
            if c == 0:
                env.set_ylabel("음량\n(dB)", fontsize=8)

        fig.text(0.5, outer[r].get_position(fig).y1 + 0.034,
                 f"{a}  ↔  {b}    (서로 헷갈린 수 {count}개)    —    {note}",
                 ha="center", fontsize=13, fontweight="bold")

    fig.suptitle("v4가 헷갈려하는 소리 짝 — 정답 사례(초록) vs 착각 사례(빨강)\n"
                 "위: 스펙트로그램 (좌우 로그멜 평균)   아래: 시간에 따른 음량",
                 fontsize=16, fontweight="bold", y=0.995)
    out = FIG_DIR / "4_confusion_cases.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return out


def onset_features(logmel):
    """순서 무관한 값(평균 음량)과 순서 관련 값(타격 횟수, 간격 규칙성)을 뽑는다."""
    from scipy.signal import find_peaks

    env = envelope_db(logmel)
    peaks, _ = find_peaks(env, prominence=6)
    rate = len(peaks) / 2.0
    if len(peaks) >= 3:
        gaps = np.diff(peaks)
        regularity = gaps.std() / gaps.mean()          # 간격 변동계수: 작을수록 일정
    else:
        regularity = np.nan
    return env.mean(), rate, regularity


def auc(a, b):
    a, b = np.asarray(a), np.asarray(b)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    value = (a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean()
    return max(value, 1 - value)


def draw_rhythm(df, array, row_of):
    """시간 패턴이 헷갈리는 짝을 실제로 가르는지 전체 표본으로 잰다."""
    train = T.train
    stats = {}
    for name in ("footsteps", "knock", "engine", "alarm", "running_water", "speech"):
        ids = train[train.sound_class == name].id.astype(str)
        stats[name] = np.array([onset_features(mono_logmel(array, row_of, i)) for i in ids])

    pairs = [("footsteps", "knock"), ("engine", "footsteps"), ("alarm", "engine"),
             ("engine", "running_water"), ("alarm", "speech")]
    labels = ["평균 음량\n(순서 무관)", "초당 타격 수\n(순서 관련)", "간격 규칙성\n(순서 관련)"]
    scores = np.array([[auc(stats[a][:, k], stats[b][:, k]) for k in range(3)]
                       for a, b in pairs])

    fig, axes = plt.subplots(1, 2, figsize=(20, 6), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    width = 0.26
    x = np.arange(len(pairs))
    colors = ["#9e9e9e", "#1565c0", "#6a1b9a"]
    for k in range(3):
        bars = ax.bar(x + (k - 1) * width, scores[:, k], width, label=labels[k].replace("\n", " "),
                      color=colors[k])
        for bar, value in zip(bars, scores[:, k]):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.008, f"{value:.2f}",
                    ha="center", fontsize=9)
    ax.axhline(0.5, color="black", linestyle="--", linewidth=1)
    ax.text(len(pairs) - 0.55, 0.51, "0.5 = 전혀 못 가름", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{a}\nvs {b}" for a, b in pairs], fontsize=10)
    ax.set_ylim(0.45, 1.0)
    ax.set_ylabel("AUC (1.0 = 완벽히 가름)")
    ax.set_title("숫자 하나로 두 소리를 얼마나 가를 수 있나", fontsize=13, fontweight="bold")
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(alpha=0.25, axis="y")

    ax = axes[1]
    for name, color in (("footsteps", "#1565c0"), ("knock", "#ef6c00")):
        values = stats[name][:, 2]
        values = values[~np.isnan(values)]
        ax.hist(values, bins=30, range=(0, 1.5), alpha=0.55, color=color,
                label=f"{name} (중앙값 {np.median(values):.2f})", density=True)
    ax.set_xlabel("간격 변동계수 (작을수록 간격이 일정)")
    ax.set_ylabel("비율")
    ax.set_title("발소리 vs 노크 — '간격이 일정한가'", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.25)

    fig.suptitle("시간 순서 정보가 헷갈리는 짝을 가르는가 — 전체 표본으로 측정",
                 fontsize=15, fontweight="bold", y=1.02)
    out = FIG_DIR / "5_rhythm_vs_pooling.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)

    print()
    print("  AUC (0.5 = 못 가름, 1.0 = 완벽히 가름)")
    print(f"  {'짝':<28}{'평균 음량':>10}{'타격 수':>10}{'간격 규칙성':>12}")
    for (a, b), row in zip(pairs, scores):
        print(f"  {a + ' vs ' + b:<28}{row[0]:10.3f}{row[1]:10.3f}{row[2]:12.3f}")
    return out


def main():
    FIG_DIR.mkdir(exist_ok=True)
    df = E.load_oof()
    names = list(T.SOUND_CLASSES)
    probs = df[[f"p_{n}" for n in names]].to_numpy()
    df["pred"] = np.asarray(names)[probs.argmax(1)]
    df["p_pred"] = probs.max(1)

    config, _ = engine.resolve_config("v4")
    cache = engine.load_cache(config, "train")
    if cache is None:
        raise SystemExit("특징 캐시가 없습니다. build_cache.py 를 먼저 돌리세요.")
    array = np.load(cache["path"], mmap_mode="r")

    first = draw_confusions(df, array, cache["row_of"])
    second = draw_rhythm(df, array, cache["row_of"])
    print(f"저장: {first}")
    print(f"저장: {second}")


if __name__ == "__main__":
    main()
