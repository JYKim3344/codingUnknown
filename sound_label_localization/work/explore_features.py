"""
[파일 역할]
    베이스라인이 쓰는 공간 특징(ILD / IPD)이 실제로 azimuth 정보를 담고 있는지
    데이터에서 직접 측정한다. 모델을 손대기 전에 "신호에 정보가 있는가"와
    "그 정보가 얼마나 강한가"를 수치와 그림으로 확인하는 것이 목적이다.

[주요 함수/로직]
    load_stereo      : 표준 wave 모듈로 [2, N] float 파형 로드
    broadband_ild_db : 좌우 에너지비 -> 세기차(dB). 고주파 머리그림자 단서
    gcc_phat_tau     : GCC-PHAT + 포물선 보간으로 서브샘플 시간차(ITD) 추정.
                       16kHz에서 사람 머리 크기의 ITD 범위는 +-8 샘플뿐이라
                       정수 lag만 쓰면 해상도가 모자란다. 보간이 필수.
    band_ild_ipd     : 주파수 대역별 평균 ILD / IPD -> duplex theory 확인
    itd_only_score   : ITD 스칼라 하나만으로 최근접중심 분류. 정보량 하한 감각
    spatial_features : 베이스라인과 동일한 5채널 특징(시각화용 재구현)

[데이터 소스 / 의존성]
    ../train.csv, ../train_audio/*.wav (16kHz stereo int16 2.0s)
    numpy, pandas, torch(STFT), matplotlib

[알려진 한계]
    - ITD는 광대역 GCC-PHAT 1회 추정이라 저SNR/잔향 구간에서 흔들린다.
    - azimuth당 표본을 부분추출하므로 통계에 표본오차가 있다.
    - spatial_features는 baseline.py를 import하지 않고 재구현한 것이다.
      baseline.py에 main 가드가 없어 import 시 학습이 실행되기 때문이다.
"""

import math
import os
import wave
from pathlib import Path

# Anaconda numpy의 MKL과 torch가 각각 OpenMP 런타임(libiomp5md.dll)을 들고 온다.
# MKL은 첫 BLAS 호출 때 지연 초기화되므로 np.corrcoef 같은 데서 중복 초기화로
# 프로세스가 죽는다. MKL을 단일 스레드로 두면 자기 OpenMP를 올리지 않아 해결된다.
# (KMP_DUPLICATE_LIB_OK 우회는 공식적으로 "결과가 틀릴 수 있음"이라 쓰지 않는다.)
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import torch  # noqa: E402,I001
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DATA = Path(__file__).resolve().parent.parent
FIGS = Path(__file__).resolve().parent / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

SR = 16000
SAMPLES_PER_AZIMUTH = 40
RNG = np.random.default_rng(17)


def load_stereo(path):
    with wave.open(str(path), "rb") as w:
        assert w.getnchannels() == 2 and w.getsampwidth() == 2
        raw = w.readframes(w.getnframes())
    x = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    return x.reshape(-1, 2).T


def broadband_ild_db(wav, eps=1e-12):
    energy = (wav ** 2).sum(axis=1) + eps
    return 10.0 * np.log10(energy[0] / energy[1])


def gcc_phat_tau(wav, sr=SR, max_tau_s=0.0012, eps=1e-12):
    """좌우 채널 시간차(초). 부호 규약은 ILD로 교차검증했다: azimuth가 커질수록
    ILD가 음수(L이 조용해짐)이므로 +azimuth = 음원이 오른쪽. 그때 이 함수도
    양수를 내므로, 양수 = R 채널이 먼저 도착 = 음원이 오른쪽이다."""
    n = wav.shape[1]
    nfft = 1 << (2 * n - 1).bit_length()
    L = np.fft.rfft(wav[0], nfft)
    R = np.fft.rfft(wav[1], nfft)
    cross = L * np.conj(R)
    cross /= np.abs(cross) + eps  # PHAT: 크기를 버리고 위상만 사용
    corr = np.fft.irfft(cross, nfft)
    max_lag = int(math.ceil(max_tau_s * sr))
    corr = np.concatenate((corr[-max_lag:], corr[: max_lag + 1]))
    k = int(np.argmax(corr))
    if 0 < k < len(corr) - 1:  # 포물선 보간 -> 서브샘플 해상도
        a, b, c = corr[k - 1], corr[k], corr[k + 1]
        denom = a - 2 * b + c
        k = k + (0.5 * (a - c) / denom if abs(denom) > eps else 0.0)
    return (k - max_lag) / sr


def band_ild_ipd(paths_by_az, azimuths, n_fft=512, hop=160, eps=1e-10):
    """[azimuth, freq_bin] 평균 ILD(dB), 평균 IPD(rad)."""
    win = torch.hann_window(400)
    ild = np.zeros((len(azimuths), n_fft // 2 + 1))
    ipd = np.zeros_like(ild)
    for i, az in enumerate(azimuths):
        acc_i = np.zeros(n_fft // 2 + 1)
        acc_p = np.zeros(n_fft // 2 + 1)
        for p in paths_by_az[az]:
            t = torch.from_numpy(load_stereo(p)).float()
            S = torch.stft(t, n_fft=n_fft, hop_length=hop, win_length=400,
                           window=win, center=True, return_complex=True)
            power = S.abs().square()
            acc_i += (10 * torch.log10(power[0] + eps)
                      - 10 * torch.log10(power[1] + eps)).mean(dim=1).numpy()
            acc_p += torch.angle(S[0] * S[1].conj()).mean(dim=1).numpy()
        ild[i] = acc_i / len(paths_by_az[az])
        ipd[i] = acc_p / len(paths_by_az[az])
    return ild, ipd


def itd_only_score(itd_us, az_true, azimuths):
    """ITD 스칼라 하나만으로 azimuth를 맞히면 tolerance별 정확도가 얼마인가."""
    centroid = np.array([np.median(itd_us[az_true == a]) for a in azimuths])
    pred = np.array(azimuths)[
        np.argmin(np.abs(itd_us[:, None] - centroid[None, :]), axis=1)
    ]
    err = np.abs(pred - az_true)
    return {t: float((err <= t).mean()) for t in (0, 5, 10, 20)}


def _mel_filterbank(sr, n_fft, n_mels, f_min, f_max):
    hz_to_mel = lambda hz: 2595.0 * np.log10(1.0 + hz / 700.0)
    mel_to_hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    fft_f = np.linspace(0.0, sr / 2, n_fft // 2 + 1)
    edges = mel_to_hz(np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2))
    lower, center, upper = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    up = (fft_f[None, :] - lower) / np.maximum(center - lower, 1e-12)
    down = (upper - fft_f[None, :]) / np.maximum(upper - center, 1e-12)
    fb = np.maximum(np.minimum(up, down), 0.0)
    return fb / np.maximum(fb.sum(axis=1, keepdims=True), 1e-12)


def spatial_features(wav, sr=SR, n_fft=512, hop=160, n_mels=64, eps=1e-6):
    """베이스라인과 같은 5채널 [L logmel, R logmel, ILD, cos IPD, sin IPD]."""
    t = torch.from_numpy(wav).float()
    win = torch.hann_window(400)
    S = torch.stft(t, n_fft=n_fft, hop_length=hop, win_length=400, window=win,
                   center=True, return_complex=True)
    fb = torch.from_numpy(_mel_filterbank(sr, n_fft, n_mels, 50.0, 7800.0)).float()
    mel_power = torch.einsum("mf,cft->cmt", fb, S.abs().square())
    mel_db = (10.0 / math.log(10.0)) * torch.log(mel_power.clamp_min(eps))

    cross = S[0] * S[1].conj()
    cr = torch.einsum("mf,ft->mt", fb, cross.real)
    ci = torch.einsum("mf,ft->mt", fb, cross.imag)
    norm = torch.sqrt(cr ** 2 + ci ** 2).clamp_min(eps)

    # L/R에 공통 기준 하나만 쓴다. 채널별로 정규화하면 ILD가 통째로 지워진다.
    ref = mel_db.max()
    rel = (mel_db - ref).clamp(-80.0, 0.0)
    log_mel = 2.0 * (rel + 80.0) / 80.0 - 1.0
    ild = (mel_db[0] - mel_db[1]).clamp(-30.0, 30.0) / 30.0
    return torch.stack((log_mel[0], log_mel[1], ild, cr / norm, ci / norm)).numpy()


def main():
    train = pd.read_csv(DATA / "train.csv")
    azimuths = sorted(train["azimuth"].unique().tolist())

    paths_by_az = {}
    for az in azimuths:
        sub = train[train["azimuth"] == az]
        pick = sub.iloc[RNG.choice(len(sub), SAMPLES_PER_AZIMUTH, replace=False)]
        paths_by_az[az] = [DATA / "train_audio" / f for f in pick["filename"]]

    ild_list, itd_list, az_list, cls_list = [], [], [], []
    for az in azimuths:
        sub = train[train["azimuth"] == az].set_index("filename")
        for p in paths_by_az[az]:
            wav = load_stereo(p)
            ild_list.append(broadband_ild_db(wav))
            itd_list.append(gcc_phat_tau(wav) * 1e6)  # microseconds
            az_list.append(az)
            cls_list.append(sub.loc[p.name, "sound_class"])
    ild_arr = np.array(ild_list)
    itd_arr = np.array(itd_list)
    az_arr = np.array(az_list)
    cls_arr = np.array(cls_list)

    print("=== azimuth vs 공간 단서 상관 (Pearson r) ===")
    print(f"  ILD(dB)  r = {np.corrcoef(az_arr, ild_arr)[0, 1]:+.4f}")
    print(f"  ITD(us)  r = {np.corrcoef(az_arr, itd_arr)[0, 1]:+.4f}")
    print()
    print("=== azimuth별 통계 (n=%d each) ===" % SAMPLES_PER_AZIMUTH)
    print(f"{'az':>5} {'ILD mean':>9} {'ILD std':>8} {'ITD mean':>9} {'ITD std':>8}")
    for az in azimuths:
        m = az_arr == az
        print(f"{az:>5} {ild_arr[m].mean():>9.2f} {ild_arr[m].std():>8.2f} "
              f"{itd_arr[m].mean():>9.1f} {itd_arr[m].std():>8.1f}")
    print()
    print("=== ITD 스칼라 하나만으로 azimuth 분류 (최근접 중심) ===")
    for tol, acc in itd_only_score(itd_arr, az_arr, azimuths).items():
        print(f"  |오차| <= {tol:>2}deg : {acc * 100:5.1f}%")
    print()
    print("=== 클래스별 ITD 표준편차 (신호 특성에 따라 단서 신뢰도가 다른가) ===")
    for c in sorted(set(cls_arr)):
        m = cls_arr == c
        resid = itd_arr[m] - np.array([np.median(itd_arr[az_arr == a])
                                       for a in az_arr[m]])
        print(f"  {c:<14} ITD 잔차 std = {resid.std():6.1f} us")

    # --- Fig 1: azimuth vs ILD / ITD ---
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for a, y, name, unit in (
            (ax[0], ild_arr, "ILD (Interaural Level Difference)", "dB"),
            (ax[1], itd_arr, "ITD (Interaural Time Difference)", "microseconds")):
        a.scatter(az_arr + RNG.uniform(-1.2, 1.2, len(az_arr)), y, s=6, alpha=0.25)
        a.plot(azimuths, [np.median(y[az_arr == z]) for z in azimuths],
               "o-", color="crimson", lw=2, label="median")
        a.set_xlabel("azimuth (deg)")
        a.set_ylabel(unit)
        a.set_title(name)
        a.grid(alpha=0.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "1_ild_itd_vs_azimuth.png", dpi=130)

    # --- Fig 2: 주파수 대역별 ILD / IPD ---
    ild_m, ipd_m = band_ild_ipd({az: paths_by_az[az][:12] for az in azimuths},
                                azimuths)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for a, M, title, cmap, unit in (
            (ax[0], ild_m, "band-wise ILD (dB)", "RdBu_r", "dB"),
            (ax[1], ipd_m, "band-wise IPD (rad)", "twilight", "rad")):
        im = a.imshow(M, aspect="auto", origin="lower", cmap=cmap,
                      extent=[0, SR / 2, 0, len(azimuths)],
                      vmin=-np.abs(M).max(), vmax=np.abs(M).max())
        a.set_yticks(np.arange(len(azimuths)) + 0.5)
        a.set_yticklabels(azimuths, fontsize=6)
        a.set_xlabel("frequency (Hz)")
        a.set_ylabel("azimuth (deg)")
        a.set_title(title)
        fig.colorbar(im, ax=a, label=unit)
    fig.tight_layout()
    fig.savefig(FIGS / "2_band_ild_ipd.png", dpi=130)

    # --- Fig 3: 같은 클래스, 극단 azimuth 3개의 5채널 특징맵 ---
    picks = [-80, 0, 80]
    names = ["L logmel", "R logmel", "ILD", "cos IPD", "sin IPD"]
    fig, axes = plt.subplots(len(picks), 5, figsize=(16, 7))
    for r, az in enumerate(picks):
        sub = train[(train["azimuth"] == az) & (train["sound_class"] == "speech")]
        feat = spatial_features(load_stereo(DATA / "train_audio" / sub.iloc[0]["filename"]))
        for c in range(5):
            axes[r, c].imshow(feat[c], aspect="auto", origin="lower", cmap="magma")
            axes[r, c].set_title(f"az={az} : {names[c]}", fontsize=8)
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
    fig.suptitle("speech, 5-channel baseline features", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGS / "3_feature_maps.png", dpi=130)
    print(f"\nfigures -> {FIGS}")


if __name__ == "__main__":
    main()
