"""
[파일 역할]
    검증셋 점수는 크게 올랐는데 리더보드는 오히려 떨어진 원인을 규명한다.
    가설: 이 데이터는 합성이므로, 하나의 원본 음원을 25개 방위각으로 렌더링했을 가능성이
    높다. 그렇다면 (클래스, 방위각) 기준 층화 분할은 "같은 원본 소리"를 train과 val에
    동시에 넣게 되어, 클래스 분류에서 심각한 정보 누수가 생긴다.

[주요 함수/로직]
    fingerprint : L/R을 더해 모노로 만들어 공간 정보를 제거한 뒤 로그멜을 뽑는다.
                  같은 원본이라면 방위각이 달라도 모노 스펙트럼이 거의 같아야 한다.
                  각 지문은 평균 0 / 노름 1로 정규화해 코사인 유사도를 쓴다.
    비교 3종    : (1) val 표본 -> train 전체에서의 최대 유사도
                  (2) 대조군: 같은 클래스 무작위 쌍의 유사도 분포
                  (3) train 내부에서 방위각만 다른 동일 원본이 있는지
    누수가 있다면 (1)이 (2)보다 압도적으로 높고 1.0에 가까운 값이 대량 나온다.

[데이터 소스 / 의존성]
    ../train.csv, ../train_audio/*.wav, baseline_lib(동일 split 재현)
    numpy, torch(STFT)

[알려진 한계]
    - 속도를 위해 표본을 추출해 비교한다(SAMPLE_VAL, SAMPLE_TRAIN). 전수 조사가 아니다.
    - HRTF 필터링이 모노 합에도 영향을 주므로 같은 원본이라도 유사도가 정확히 1.0은
      아니다. 따라서 절대 임계값이 아니라 대조군과의 분포 차이로 판단한다.
    - 원본 음원 ID가 데이터에 없으므로 "같은 원본"은 지문 유사도로 추정한 것이다.
"""

import os
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
HERE = Path(__file__).resolve().parent
os.environ.setdefault("KAGGLE_DATA_DIR", str(HERE.parent))
os.environ.setdefault("KAGGLE_WORK_DIR", str(HERE / "out"))
os.environ.setdefault("NOTEBOOK_NUM_WORKERS", "0")

import sys  # noqa: E402

sys.path.insert(0, str(HERE))

import wave  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import baseline_lib as B  # noqa: E402

SAMPLE_VAL = 400
SAMPLE_TRAIN = 4000
RNG = np.random.default_rng(0)
DATA = Path(os.environ["KAGGLE_DATA_DIR"])


def load_mono(path):
    with wave.open(str(path), "rb") as w:
        raw = w.readframes(w.getnframes())
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return x.reshape(-1, 2).mean(axis=1)          # L+R -> 공간 정보 제거


_WIN = torch.hann_window(400)


def fingerprint(paths):
    out = []
    for p in paths:
        t = torch.from_numpy(load_mono(p))
        S = torch.stft(t, n_fft=512, hop_length=320, win_length=400, window=_WIN,
                       center=True, return_complex=True).abs()
        m = torch.log(S.clamp_min(1e-8))[:64, :]   # 저~중역 64빈
        v = m.numpy().ravel()
        v = v - v.mean()
        n = np.linalg.norm(v)
        out.append(v / n if n > 0 else v)
    return np.stack(out)


def main():
    train_df = B.train
    fit_ids = set(B.fit["id"])
    val_ids = set(B.validation["id"])
    print(f"train(fit) {len(fit_ids)}개, validation {len(val_ids)}개")

    fit_df = train_df[train_df["id"].isin(fit_ids)].reset_index(drop=True)
    val_df = train_df[train_df["id"].isin(val_ids)].reset_index(drop=True)

    vs = val_df.iloc[RNG.choice(len(val_df), min(SAMPLE_VAL, len(val_df)), replace=False)]
    ts = fit_df.iloc[RNG.choice(len(fit_df), min(SAMPLE_TRAIN, len(fit_df)), replace=False)]
    print(f"표본: val {len(vs)}개 vs train {len(ts)}개 비교\n")

    print("지문 계산 중...", flush=True)
    FV = fingerprint([DATA / "train_audio" / f for f in vs["filename"]])
    FT = fingerprint([DATA / "train_audio" / f for f in ts["filename"]])

    sim = FV @ FT.T                                # 코사인 유사도
    best = sim.max(1)
    bj = sim.argmax(1)

    print("=== (1) val 표본이 train에서 찾은 최고 유사도 ===")
    for q in (50, 75, 90, 95, 99):
        print(f"  {q}분위 : {np.percentile(best, q):.4f}")
    print(f"  최댓값 : {best.max():.4f}")
    for th in (0.90, 0.95, 0.99):
        print(f"  유사도 {th} 이상인 val 표본 : {(best >= th).mean()*100:5.1f}%")

    # 대조군: 같은 클래스인데 서로 다른 무작위 쌍
    ctrl = []
    for k in vs["sound_class"].unique():
        idx = np.where(ts["sound_class"].values == k)[0]
        if len(idx) > 1:
            a = RNG.choice(idx, min(60, len(idx)), replace=False)
            s = FT[a] @ FT[a].T
            ctrl.append(s[~np.eye(len(a), dtype=bool)])
    ctrl = np.concatenate(ctrl)
    print("\n=== (2) 대조군: train 내부 같은 클래스 무작위 쌍 ===")
    for q in (50, 90, 99):
        print(f"  {q}분위 : {np.percentile(ctrl, q):.4f}")
    print(f"  최댓값 : {ctrl.max():.4f}")

    print("\n=== 판정 ===")
    med_best, p99_ctrl = np.median(best), np.percentile(ctrl, 99)
    print(f"  val->train 최고유사도 중앙값 {med_best:.4f}  vs  대조군 99분위 {p99_ctrl:.4f}")
    if med_best > p99_ctrl:
        print("  -> 누수 있음. val의 절반 이상이 train의 어떤 표본과 '무작위 쌍 상위 1%보다도'")
        print("     비슷하다. 같은 원본 음원이 방위각만 바꿔 양쪽에 들어간 것으로 보인다.")
    else:
        print("  -> 뚜렷한 누수 근거 없음.")

    # 매칭된 쌍의 클래스/방위각 관계
    same_cls = (vs["sound_class"].values == ts["sound_class"].values[bj])
    same_az = (vs["azimuth"].values == ts["azimuth"].values[bj])
    hi = best >= 0.90
    print(f"\n=== (3) 유사도 0.90 이상 매칭({hi.sum()}쌍)의 성격 ===")
    if hi.sum():
        print(f"  클래스가 같은 비율   : {same_cls[hi].mean()*100:5.1f}%")
        print(f"  방위각도 같은 비율   : {same_az[hi].mean()*100:5.1f}%")
        print("  (클래스는 같은데 방위각은 다르다면 = 같은 원본을 다른 각도로 렌더링한 것)")
        for i in np.where(hi)[0][:5]:
            j = bj[i]
            print(f"    val {vs['id'].values[i]} [{vs['sound_class'].values[i]}, "
                  f"{vs['azimuth'].values[i]:+d}도]  <->  train {ts['id'].values[j]} "
                  f"[{ts['sound_class'].values[j]}, {ts['azimuth'].values[j]:+d}도]  "
                  f"유사도 {best[i]:.4f}")


if __name__ == "__main__":
    main()
