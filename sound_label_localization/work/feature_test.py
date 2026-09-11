"""
[파일 역할]
    헷갈리는 소리 짝을 가를 "새 특징" 후보를 만들기 전에, 각 후보가 실제로 짝을
    가르는지부터 원본 소리에서 직접 잰다. 파일을 열고 ▶ 버튼을 누르면 된다.

    후보는 사람이 소리를 구분할 때 쓰는 기준을 숫자로 옮긴 것이다.
      ① 간격 규칙성   타격 사이 간격이 일정한가, 한곳에 몰렸나       (발소리 vs 노크)
      ② 박자 빠르기   초당 타격 수, 반복 주기                        (엔진 vs 발소리)
      ③ 음정 선명도   파형이 주기적으로 반복되나 (음정이 있나)        (경보 vs 엔진, 말소리)
         스펙트럼 평탄도  잡음처럼 모든 주파수에 고르게 퍼졌나
      ④ 무게중심 주파수  에너지가 저음에 쏠렸나                      (엔진 vs 물소리)
         박동 세기      10~80Hz로 규칙적으로 떨리나 (엔진 피스톤)

    가르는 힘은 AUC로 잰다. 한 특징 값만 보고 두 소리를 구분할 때 맞힐 확률이다.
      0.5 = 동전 던지기(못 가름), 1.0 = 완벽히 가름.
    비교 기준으로 "평균 음량"도 같이 잰다. v4는 이미 이런 정보는 쓰고 있다.

[주요 함수/로직]
    load_mono     : wav를 읽어 좌우 평균(모노)으로 만든다. 소리 종류는 방향과 무관하다.
    rms_envelope  : 짧은 구간마다 음량(dB). 타격 검출과 박동 분석의 재료다.
    onset_stats   : 음량 곡선에서 튀어오르는 지점(타격)을 찾아 개수와 간격 규칙성을 낸다.
    rhythm_period : 음량 곡선의 자기상관으로 가장 강한 반복 주기(초)를 찾는다.
    harmonicity   : 짧은 구간마다 파형의 자기상관 최댓값(60~500Hz 음높이 범위).
                    1에 가까우면 파형이 주기적(음정 있음), 0에 가까우면 불규칙(잡음).
    flatness      : 스펙트럼 평탄도. 기하평균/산술평균. 1에 가까우면 백색잡음.
    centroid      : 스펙트럼 무게중심 주파수(Hz).
    am_strength   : 2ms 해상도 음량 곡선의 스펙트럼에서 10~80Hz 대역이 차지하는 비율.

[데이터 소스 / 의존성]
    ../train_audio/*.wav, ../train.csv, numpy, scipy
    engine.py (데이터 경로 설정용)
    출력: out/feature_test.csv (표본별 특징값)

[알려진 한계]
    - 타격 검출 임계값(6dB 돌출)은 임의로 정했다. 값에 따라 ①② 결과가 달라질 수 있다.
    - 한 특징이 짝을 잘 가른다고 해서 모델에 넣었을 때 반드시 오르는 것은 아니다.
      CNN이 이미 비슷한 정보를 뽑고 있을 수 있다. 여기서는 "넣어볼 가치가 있는가"만 본다.
    - AUC는 한 특징만 볼 때의 값이다. 여러 특징을 합치면 더 잘 가를 수 있다.
"""

import os
import sys
import time
import wave
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("NOTEBOOK_NUM_WORKERS", "0")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.signal import find_peaks  # noqa: E402

import engine  # noqa: E402,F401  (데이터 경로 환경변수를 잡아준다)
import gunwoo as T  # noqa: E402

RATE = 16000
CLASSES = ("footsteps", "knock", "engine", "alarm", "running_water", "speech")
PAIRS = [("footsteps", "knock"), ("engine", "footsteps"), ("alarm", "engine"),
         ("engine", "running_water"), ("alarm", "speech")]


def load_mono(path):
    with wave.open(str(path)) as handle:
        raw = handle.readframes(handle.getnframes())
    stereo = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return stereo.reshape(-1, 2).mean(axis=1)


def rms_envelope(x, frame):
    usable = len(x) // frame * frame
    frames = x[:usable].reshape(-1, frame)
    return 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9)


def onset_stats(env_db, frame_seconds):
    peaks, _ = find_peaks(env_db, prominence=6)
    rate = len(peaks) / (len(env_db) * frame_seconds)
    if len(peaks) >= 3:
        gaps = np.diff(peaks)
        regularity = gaps.std() / gaps.mean()        # 작을수록 간격이 일정
    else:
        regularity = np.nan
    return rate, regularity


def rhythm_period(env_db, frame_seconds):
    e = env_db - env_db.mean()
    ac = np.correlate(e, e, mode="full")[len(e) - 1:]
    if ac[0] <= 0:
        return np.nan
    ac = ac / ac[0]
    lo, hi = int(0.1 / frame_seconds), int(1.0 / frame_seconds)
    return (np.argmax(ac[lo:hi]) + lo) * frame_seconds


def harmonicity(x, frame=640, hop=320):
    lo, hi = RATE // 500, RATE // 60              # 60~500Hz 음높이
    values = []
    window = np.hanning(frame)
    for start in range(0, len(x) - frame, hop):
        seg = x[start:start + frame] * window
        if np.sqrt((seg ** 2).mean()) < 1e-4:     # 거의 무음인 구간은 뺀다
            continue
        spec = np.fft.rfft(seg, n=2 * frame)
        ac = np.fft.irfft(np.abs(spec) ** 2)[:frame]
        if ac[0] <= 0:
            continue
        values.append((ac[lo:hi] / ac[0]).max())
    return float(np.median(values)) if values else np.nan


def spectral_stats(x, n_fft=512, hop=256):
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop] * np.hanning(n_fft)
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2 + 1e-12
    freqs = np.fft.rfftfreq(n_fft, 1 / RATE)
    flat = np.exp(np.log(power).mean(axis=1)) / power.mean(axis=1)
    cent = (power * freqs).sum(axis=1) / power.sum(axis=1)
    return float(np.median(flat)), float(np.median(cent))


def am_strength(x):
    frames = x[: len(x) // 32 * 32].reshape(-1, 32)
    env = np.sqrt((frames ** 2).mean(axis=1))                 # 2ms 해상도 (500Hz)
    env = env - env.mean()
    spectrum = np.abs(np.fft.rfft(env)) ** 2
    freqs = np.fft.rfftfreq(len(env), 32 / RATE)
    band = (freqs >= 10) & (freqs <= 80)
    total = spectrum[1:].sum()
    return float(spectrum[band].sum() / total) if total > 0 else np.nan


def features(path):
    x = load_mono(path)
    env10 = rms_envelope(x, 160)                  # 10ms
    rate, regularity = onset_stats(env10, 0.01)
    flat, cent = spectral_stats(x)
    return {
        "평균 음량": env10.mean(),
        "① 간격 규칙성": regularity,
        "② 초당 타격 수": rate,
        "② 반복 주기": rhythm_period(env10, 0.01),
        "③ 음정 선명도": harmonicity(x),
        "③ 스펙트럼 평탄도": flat,
        "④ 무게중심 주파수": cent,
        "④ 박동 세기": am_strength(x),
    }


def auc(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    value = (a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean()
    return max(value, 1 - value)


def main():
    train = T.train
    rows = []
    started = time.time()
    subset = train[train.sound_class.isin(CLASSES)]
    for i, row in enumerate(subset.itertuples(index=False)):
        item = features(T.train_audio / row.filename)
        item.update({"id": row.id, "sound_class": row.sound_class})
        rows.append(item)
        if (i + 1) % 1500 == 0:
            print(f"  {i + 1}/{len(subset)}  ({time.time() - started:.0f}초)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(engine.WORK / "feature_test.csv", index=False)

    names = [c for c in df.columns if c not in ("id", "sound_class")]
    print()
    print("=" * 96)
    print("  헷갈리는 짝을 특징 하나로 얼마나 가를 수 있나 — AUC (0.5 = 못 가름, 1.0 = 완벽)")
    print("=" * 96)
    header = f"  {'특징':<16}" + "".join(f"{a[:5] + '/' + b[:5]:>14}" for a, b in PAIRS)
    print(header)
    table = {}
    for name in names:
        values = [auc(df.loc[df.sound_class == a, name], df.loc[df.sound_class == b, name])
                  for a, b in PAIRS]
        table[name] = values
        print(f"  {name:<16}" + "".join(f"{v:14.3f}" for v in values))

    print()
    print("  짝마다 가장 잘 가르는 특징 (평균 음량보다 0.03 이상 나을 때만 표시)")
    base = table["평균 음량"]
    for j, (a, b) in enumerate(PAIRS):
        best = max((n for n in names if n != "평균 음량"), key=lambda n: table[n][j])
        gain = table[best][j] - base[j]
        mark = f"{best} {table[best][j]:.3f}  (평균 음량 {base[j]:.3f} 대비 {gain:+.3f})" \
            if gain >= 0.03 else f"새 특징이 평균 음량({base[j]:.3f})보다 확실히 낫지 않음"
        print(f"    {a + ' vs ' + b:<28} {mark}")

    print()
    print("  클래스별 중앙값")
    print(df.groupby("sound_class")[names].median().round(3).to_string())
    print(f"\n  저장: {engine.WORK / 'feature_test.csv'}")


if __name__ == "__main__":
    main()
