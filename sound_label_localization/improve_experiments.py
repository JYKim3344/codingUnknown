#!/usr/bin/env python3
"""c1 이후의 개선 실험. v9 기준선 runtime과 저장된 fold 산출물을 그대로 재사용한다.

각 실험은 한 요소만 바꾸고, 5-fold OOF 예측을 output/improve/<name>/ 에 남긴다.
채점·결합은 fuse.py가 담당한다(연산량이 늘지 않는 결합만 쓴다).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
BASE_OOF = PROJECT_ROOT / "output" / "v9_reproduction" / "oof"
BASE_FULL = PROJECT_ROOT / "output" / "v9_reproduction" / "full"
ROLL_RUN = PROJECT_ROOT / "output" / "v9_direction_roll" / "run"
IMPROVE_ROOT = PROJECT_ROOT / "output" / "improve"

os.environ["KAGGLE_DATA_DIR"] = str(PROJECT_ROOT / "data")
os.environ["KAGGLE_WORK_DIR"] = str(BASE_OOF)
os.environ["NOTEBOOK_NUM_WORKERS"] = os.environ.get("V9_WORKERS", "4")
os.environ.setdefault("FAST_DEV_RUN", "0")
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
sys.path.insert(0, str(BASE_OOF / "runtime"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

import engine  # noqa: E402
import gunwoo as T  # noqa: E402
import try_cascade_b as B  # noqa: E402
import try_quick as Q  # noqa: E402

SEED = engine.SEED
N_SPLITS = engine.N_SPLITS
AZ = engine.AZ
CLASS_NAMES = engine.CLASS_NAMES


# -----------------------------------------------------------------------------
# 파형 단계 증강 — 특징 추출 전에 섞어야 좌우 채널 관계까지 반영된다
# -----------------------------------------------------------------------------
def colored_stereo_noise(wave: torch.Tensor, snr_min: float, snr_max: float) -> torch.Tensor:
    """공통 성분과 채널 독립 성분을 섞은 색 잡음을 지정 SNR로 더한다."""
    samples = wave.shape[-1]
    common = torch.randn(1, samples)
    independent = torch.randn_like(wave)
    kernel = random.choice((1, 5, 17))
    if kernel > 1:
        common = F.avg_pool1d(common[None], kernel, 1, kernel // 2)[0]
        independent = F.avg_pool1d(independent[None], kernel, 1, kernel // 2)[0]
    mix = random.random() * 0.8
    noise = math.sqrt(mix) * common + math.sqrt(1.0 - mix) * independent
    noise_rms = noise.square().mean().sqrt().clamp_min(1e-8)
    signal_rms = wave.square().mean().sqrt().clamp_min(1e-5)
    snr = random.uniform(snr_min, snr_max)
    scale = signal_rms * (10.0 ** (-snr / 20.0)) / noise_rms
    return (wave + scale * noise).clamp(-1.0, 1.0)


def synthetic_rir(sample_rate: int, rt60: float, drr_db: float) -> torch.Tensor:
    """지수 감쇠 잡음으로 만든 합성 room impulse response.

    외부 RIR 파일은 규정상 쓸 수 없으므로 수식으로만 만든다. 색 잡음 증강과 같은 성격이다.
    index 0의 직접음은 1.0으로 고정하고, 잔향 꼬리는 에너지를 1로 맞춘 뒤
    `drr_db`만큼 낮춘다. 그래서 direct-to-reverberant ratio가 정확히 `drr_db`가 된다.
    """
    length = max(2, min(int(rt60 * sample_rate), sample_rate))
    times = torch.arange(length, dtype=torch.float32) / sample_rate
    tail = torch.randn(length) * torch.exp(-6.907755 * times / rt60)   # rt60에서 -60 dB
    tail[0] = 0.0
    tail = tail / tail.square().sum().sqrt().clamp_min(1e-8)
    rir = torch.zeros(length)
    rir[0] = 1.0
    return rir + tail * (10.0 ** (-drr_db / 20.0))


def apply_reverb(wave: torch.Tensor, rt60_range, drr_range) -> torch.Tensor:
    """좌우에 같은 합성 RIR을 겹친다. FFT 합성곱을 쓰고 원래 길이로 자른다.

    출력 RMS를 입력 RMS에 맞춰 음량 변화가 학습 신호가 되지 않게 한다.

    주의: 좌우에 같은 필터를 걸어도 **IPD 채널은 보존되지 않는다.** 이론상 R = g*L(LTI)이면
    R' = g*L'이라 전달함수가 유지되지만, 실제 특징은 400 샘플 분석창의 단시간 STFT라서
    그보다 훨씬 긴 잔향 꼬리(rt60 0.4 s = 6,400 샘플)가 프레임 경계를 넘나든다.
    실측 잔차(고에너지 구간 rms, 값 범위 [-1, 1]):
      ILD `0.06~0.11`, cos(IPD) `0.26~0.43`, sin(IPD) `0.26~0.44`.
    따라서 이 증강은 **모노 로그멜만 쓰는 클래스 모델 전용**이다. 방향 전용 모델이나
    V4Up에 그대로 쓰면 위상 단서를 망가뜨린다. 쓰려면 따로 검증해야 한다.
    """
    rir = synthetic_rir(16000, random.uniform(*rt60_range), random.uniform(*drr_range))
    samples = wave.shape[-1]
    size = 1 << (samples + rir.shape[-1] - 1).bit_length()
    wet = torch.fft.irfft(torch.fft.rfft(wave, size) * torch.fft.rfft(rir, size),
                          size)[..., :samples]
    dry_rms = wave.square().mean().sqrt().clamp_min(1e-8)
    wet_rms = wet.square().mean().sqrt().clamp_min(1e-8)
    return (wet * (dry_rms / wet_rms)).clamp(-1.0, 1.0)


HEAD_RADIUS_M = 0.0875      # 성인 머리 반지름 근사
SPEED_OF_SOUND = 343.0


def nominal_itd(azimuth_deg: float) -> float:
    """Woodworth 근사로 해당 방위각의 공칭 양이간 시간차(초)를 구한다.

    0°에서 0이고 측면으로 갈수록 커진다. 교란 크기를 여기에 비례시켜야
    **0° 표본의 라벨이 깨지지 않는다.**
    """
    theta = math.radians(float(azimuth_deg))
    return (HEAD_RADIUS_M / SPEED_OF_SOUND) * (theta + math.sin(theta))


def hrtf_perturb(wave: torch.Tensor, azimuth_deg: float,
                 itd_scale=(0.85, 1.15), ild_depth_db=3.0) -> torch.Tensor:
    """머리·귀 모양이 다른 청취자를 흉내 낸다. 공간 단서 자체를 흔드는 증강이다.

    외부 HRTF 파일은 규정상 쓸 수 없으므로 수식으로만 만든다.
    색 잡음·합성 잔향과 같은 성격이다.

    두 가지를 건드린다.
      ITD : 머리 크기 차이. 공칭 ITD를 `itd_scale`배로 바꾼다(분수 지연).
            머리 반지름의 개인차가 대략 ±15%다.
      ILD : 귀 모양 차이. 매끄러운 임의 곡선을 좌우에 **반대 부호로** 더한다.
            좌우 공통 EQ(c4에서 폐기)와 정반대로, 여기서는 공간 단서를 흔드는 것이 목적이다.

    두 교란 모두 크기를 `|sin θ|`와 공칭 ITD에 비례시킨다. 정면(0°)에서는
    교란이 0이므로 라벨과 모순되지 않는다.
    """
    samples = wave.shape[-1]
    lateral = abs(math.sin(math.radians(float(azimuth_deg))))
    if lateral < 1e-6:
        return wave
    size = 1 << (samples - 1).bit_length()
    spectrum = torch.fft.rfft(wave, size)
    freqs = torch.fft.rfftfreq(size, d=1.0 / 16000)

    # --- ITD: 공칭 ITD의 (k-1)배를 추가 지연으로 준다. 왼쪽에 +, 오른쪽에 - 절반씩 ---
    extra = (random.uniform(*itd_scale) - 1.0) * nominal_itd(azimuth_deg)
    phase = torch.exp(-2j * math.pi * freqs * (extra / 2.0))
    spectrum = torch.stack([spectrum[0] * phase, spectrum[1] * torch.conj(phase)])

    # --- ILD: 매끄러운 곡선을 좌우 반대 부호로. 고역일수록 개인차가 크다 ---
    knots = torch.randn(4) * ild_depth_db * lateral
    curve = F.interpolate(knots[None, None], size=len(freqs), mode="linear",
                          align_corners=True)[0, 0]
    curve = curve * torch.linspace(0.3, 1.0, len(freqs))   # 저역은 덜 흔든다
    gain = torch.pow(10.0, curve / 40.0)                   # 좌우 합쳐 curve dB 차이
    spectrum = torch.stack([spectrum[0] * gain, spectrum[1] / gain])

    out = torch.fft.irfft(spectrum, size)[..., :samples]
    rms_in = wave.square().mean().sqrt().clamp_min(1e-8)
    rms_out = out.square().mean().sqrt().clamp_min(1e-8)
    return (out * (rms_in / rms_out)).clamp(-1.0, 1.0)




def same_cell_mix(wave: torch.Tensor, other: torch.Tensor, low: float, high: float):
    """같은 (클래스, 방위각) 칸의 다른 클립과 섞는다. 라벨이 정확히 보존된다.

    지금까지의 증강은 전부 "채널 손상"(잡음·잔향·간섭·EQ)이었고 **음원 정체는
    건드리지 않았다.** 그런데 선생이 fit set을 100% 암기하는 데서 보이듯 이 모델들은
    학습 음원 자체를 외운다. test는 미학습 원천 음원이므로 그쪽이 진짜 격차다.

    같은 칸 안에서 섞으면 클래스도 방위각도 그대로인 채 **새로운 음원**이 만들어진다.
    train이 (클래스 8 x 각도 25) 칸마다 정확히 60개라 섞을 짝이 항상 있다.
    좌우 반전보다 먼저 적용해야 두 클립의 방위각이 같은 상태에서 합쳐진다.
    """
    lam = random.uniform(low, high)
    mixed = lam * wave + (1.0 - lam) * other
    # 레벨을 원본 쪽에 맞춰 둔다. 섞는 것 자체가 목적이고 음량 변화는 부수효과다.
    scale = wave.square().mean().sqrt().clamp_min(1e-6) / \
        mixed.square().mean().sqrt().clamp_min(1e-6)
    return (mixed * scale).clamp(-1.0, 1.0)


def diffuse_field(other: torch.Tensor, sample_rate: int = 16000) -> torch.Tensor:
    """간섭원을 방향 없는 확산 배경으로 바꾼다.

    좌우에 서로 다른 짧은 잔향을 걸면 채널 간 상관이 깨져 뚜렷한 방위각 단서가
    사라진다. 실제 실내 배경음이 확산장에 가깝다는 것과 맞고, 무엇보다 전경의
    방위각 라벨을 오염시키지 않는다. 비정상·구조적 스펙트럼은 그대로 남는다.
    """
    mono = other.mean(0, keepdim=True)
    channels = []
    for _ in range(2):
        # 직접음이 없는 순수 잔향 꼬리. 직접음을 남기면 두 채널이 같은 사본을 공유해
        # 0도 방향 단서가 생긴다(실측 채널 상관 0.65). 꼬리만 쓰면 상관이 사라진다.
        rt60 = random.uniform(0.2, 0.5)
        length = max(2, int(rt60 * sample_rate))
        times = torch.arange(length, dtype=torch.float32) / sample_rate
        rir = torch.randn(length) * torch.exp(-6.907755 * times / rt60)
        rir = rir / rir.square().sum().sqrt().clamp_min(1e-8)
        n = mono.shape[-1] + rir.shape[-1] - 1
        size = 1 << (n - 1).bit_length()
        wet = torch.fft.irfft(torch.fft.rfft(mono, n=size)
                              * torch.fft.rfft(rir[None], n=size), n=size)
        channels.append(wet[..., :mono.shape[-1]])
    field = torch.cat(channels, dim=0)
    return field / field.square().mean().sqrt().clamp_min(1e-8) * \
        other.square().mean().sqrt()


def mix_interference(wave: torch.Tensor, other: torch.Tensor,
                     snr_min: float, snr_max: float,
                     diffuse: bool = False) -> torch.Tensor:
    """다른 train 클립을 배경 간섭음으로 섞는다.

    합성 색 잡음은 정상(stationary) 신호라 실제 배경 "녹음"과 성격이 다르다.
    대회 공지의 배경음은 다른 음향 사건이므로, train 클립 자체를 낮은 레벨로
    더해 비정상·구조적 간섭을 만든다. 외부 데이터를 쓰지 않는다.

    간섭원은 자기 방위각의 스테레오 단서를 그대로 갖고 들어온다. 전경보다
    10~30 dB 낮으므로 라벨(전경 클래스·방위각)은 바뀌지 않는다.
    """
    other = torch.roll(other, random.randrange(other.shape[-1]), dims=-1)
    if diffuse:
        other = diffuse_field(other)
    other_rms = other.square().mean().sqrt().clamp_min(1e-8)
    signal_rms = wave.square().mean().sqrt().clamp_min(1e-5)
    snr = random.uniform(snr_min, snr_max)
    scale = signal_rms * (10.0 ** (-snr / 20.0)) / other_rms
    return (wave + scale * other).clamp(-1.0, 1.0)




def gcc_phat_map(waveform: torch.Tensor, rows: int = 128, max_lag: float = 20.0,
                 upsample: int = 4) -> torch.Tensor:
    """GCC-PHAT 지연 맵. 전처리이므로 연산량 제한 밖이다.

    현재 방향 입력의 위상 정보는 mel 대역으로 평균한 cos/sin(IPD)다. 이는 위상의
    **번짐 표현**이고, 지연을 직접 읽으려면 모델이 대역별 위상에서 ITD를 역산해야 한다.
    GCC-PHAT는 진폭을 정규화하고(PHAT) 역변환해 **지연 축에서 직접 첨두**를 준다.
    잡음·잔향에 강한 고전 추정량이고, 방위각 25개가 서로 다른 ITD에 대응하므로
    중앙 각도는 사실상 이 한 장으로 결정된다.

    n_fft를 4배로 영패딩해 지연 분해능을 0.25 샘플(약 15.6 us)까지 올린다.
    +-20 샘플(+-1.25 ms)이면 사람 머리 크기의 ITD를 모두 덮는다.
    좌우를 교환하면 지연 축이 뒤집힌다(좌우반전 증강과 일관).
    """
    window = torch.hann_window(400, dtype=waveform.dtype, device=waveform.device)
    spectra = torch.stft(waveform, n_fft=512, hop_length=320, win_length=400,
                         window=window, center=True, pad_mode="reflect",
                         return_complex=True)
    cross = spectra[0] * spectra[1].conj()
    phat = cross / cross.abs().clamp_min(1e-8)              # PHAT 가중
    size = 512 * upsample
    correlation = torch.fft.irfft(phat, n=size, dim=0)      # (size, T)
    span = int(round(max_lag * upsample))
    positive = correlation[: span + 1]
    negative = correlation[-span:]
    lag_map = torch.cat([negative, positive], dim=0)[None, None]   # (1,1,L,T)
    lag_map = F.interpolate(lag_map, size=(rows, lag_map.shape[-1]),
                            mode="bilinear", align_corners=False)[0]
    scale = lag_map.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-6)
    return (lag_map / scale).to(torch.float32)


def linear_band_ild(waveform: torch.Tensor, rows: int = 128, sample_rate: int = 16000,
                    f_lo: float = 2000.0, f_hi: float = 7800.0) -> torch.Tensor:
    """고역을 선형 주파수 축에서 본 ILD 채널.

    외곽 각도(+-55/65/80)의 ±5°가 89.10%로 중앙 19각도 97.13%보다 훨씬 낮다. 그 구간은
    ITD가 포화하는 측면이라 **HRTF 스펙트럼 노치**로 갈라야 하는데, mel 필터는 7 kHz
    부근에서 대역폭이 약 500 Hz라 폭 수백 Hz짜리 노치를 뭉갠다.

    같은 STFT(hop·win 동일)에서 2~7.8 kHz 구간의 선형 빈(간격 31.25 Hz)만 떼어
    좌우 레벨차를 만들고 128행으로 맞춘다. 시간 프레임 수가 mel 특징과 같으므로
    그대로 6번째 채널로 붙는다. 전처리라 신경망 연산량은 stem 입력 채널만 늘어난다.
    """
    window = torch.hann_window(400, dtype=waveform.dtype, device=waveform.device)
    spectra = torch.stft(waveform, n_fft=512, hop_length=320, win_length=400,
                         window=window, center=True, pad_mode="reflect",
                         return_complex=True)
    freqs = torch.fft.rfftfreq(512, 1.0 / sample_rate)
    keep = (freqs >= f_lo) & (freqs <= f_hi)
    power = spectra.abs().square()[:, keep]                       # (2, F, T)
    level = 10.0 * torch.log10(power.clamp_min(1e-10))
    ild = (level[0] - level[1])[None, None]                       # (1, 1, F, T)
    ild = F.interpolate(ild, size=(rows, ild.shape[-1]), mode="bilinear",
                        align_corners=False)[0]
    return (ild.clamp(-30.0, 30.0) / 30.0).to(torch.float32)


def speed_perturb(wave: torch.Tensor, low: float, high: float) -> torch.Tensor:
    """좌우를 같은 비율로 리샘플링해 음원의 빠르기와 음높이를 함께 바꾼다.

    지금까지의 증강은 전부 **채널 손상**(잡음·마스크·잔향·간섭)이었고 음원 정체는
    그대로였다. 속도 교란은 음색 자체를 바꿔 새 원천 음원을 만드는 쪽이다.
    로컬-Public 격차가 미학습 원천 음원에서 온다는 진단에 대응한다.

    좌우가 같은 비율이라 ILD는 그대로다. ITD는 같은 비율로 늘고 줄지만
    최대 0.7 ms의 ±15%라 격자 간격(5°=약 0.05 ms)보다 작지 않다. 즉 **방위각
    라벨을 흔든다.** 클래스 전용 모델에만 쓴다.
    """
    rate = random.uniform(low, high)
    samples = wave.shape[-1]
    length = max(2, int(round(samples / rate)))
    stretched = F.interpolate(wave[None], size=length, mode="linear",
                              align_corners=False)[0]
    if length > samples:
        start = random.randint(0, length - samples)
        return stretched[:, start: start + samples].contiguous()
    pad = samples - length
    left = random.randint(0, pad)
    return F.pad(stretched, (left, pad - left)).contiguous()


def diffuse_self_reverb(wave: torch.Tensor, rt60_range, drr_range,
                        sample_rate: int = 16000) -> torch.Tensor:
    """전경 자신의 늦은 잔향을 좌우 비상관 꼬리로 더한다.

    `apply_reverb`는 좌우에 **같은** RIR을 걸어 꼬리까지 방향 단서를 그대로 갖는다.
    실제 늦은 잔향은 확산장이라 양이 상관이 0에 가깝고, 그래서 IPD·ILD를 흐린다.
    직접음은 건드리지 않고 꼬리만 DRR만큼 낮춰 더하므로 **방위각 라벨은 유지된다.**

    미학습 실내 조건이 Private 평가 조건으로 명시돼 있고, 방향 모델은 지금까지
    정상 색잡음(c8)만 겪었다. 잔향은 그와 기전이 다른 손상이다.
    """
    mono = wave.mean(0, keepdim=True)
    rt60 = random.uniform(*rt60_range)
    drr = random.uniform(*drr_range)
    length = max(2, int(rt60 * sample_rate))
    times = torch.arange(length, dtype=torch.float32) / sample_rate
    decay = torch.exp(-6.907755 * times / rt60)
    size = 1 << (mono.shape[-1] + length - 2).bit_length()
    spectrum = torch.fft.rfft(mono, n=size)
    tails = []
    for _ in range(2):
        rir = torch.randn(length) * decay
        rir[0] = 0.0
        rir = rir / rir.square().sum().sqrt().clamp_min(1e-8)
        wet = torch.fft.irfft(spectrum * torch.fft.rfft(rir[None], n=size), n=size)
        tails.append(wet[..., :mono.shape[-1]])
    tail = torch.cat(tails, dim=0)
    dry_rms = wave.square().mean().sqrt().clamp_min(1e-8)
    tail_rms = tail.square().mean().sqrt().clamp_min(1e-8)
    tail = tail * (dry_rms / tail_rms) * (10.0 ** (-drr / 20.0))
    return (wave + tail).clamp(-1.0, 1.0)


def freq_mixstyle(features: torch.Tensor, alpha: float, probability: float,
                  generator=None) -> torch.Tensor:
    """주파수 밴드별 통계를 배치 안의 다른 표본 것과 섞는다(Freq-MixStyle).

    로그멜을 밴드마다 정규화한 뒤 다른 표본의 평균·표준편차를 입힌다. 모델이
    **밴드별 절대 스펙트럼 색**에 기대지 못하게 만드는 영역 일반화 기법이다.
    미학습 HRTF·배경 녹음·실내 조건이 정확히 그 색을 바꾸는 요인이다.

    좌우 로그멜에 같은 affine을 걸고 ILD 채널도 같은 배율로 맞춰 방향 단서의
    정합성을 지킨다. 학습 때만 쓰므로 추론 연산량은 그대로다.
    """
    if alpha <= 0.0 or probability <= 0.0:
        return features
    batch = features.shape[0]
    take = torch.rand(batch, 1, 1, 1, device=features.device) < probability
    mel = features[:, 0:2]
    mean = mel.mean(dim=(1, 3), keepdim=True)
    std = mel.std(dim=(1, 3), keepdim=True).clamp_min(1e-5)
    perm = torch.randperm(batch, device=features.device)
    weight = torch.distributions.Beta(alpha, alpha).sample((batch, 1, 1, 1)).to(features.device)
    weight = torch.where(take, weight, torch.ones_like(weight))
    mixed_mean = weight * mean + (1.0 - weight) * mean[perm]
    mixed_std = weight * std + (1.0 - weight) * std[perm]
    scale = mixed_std / std
    out = features.clone()
    out[:, 0:2] = ((mel - mean) * scale + mixed_mean).clamp(-1.0, 1.0)
    if features.shape[1] > 2:
        out[:, 2:3] = (features[:, 2:3] * scale[:, 0:1]).clamp(-1.0, 1.0)
    return out


def warp_frequency(features: torch.Tensor, low: float, high: float) -> torch.Tensor:
    """멜 축을 조각선형으로 늘리고 줄인다(VTLP 계열).

    속도 교란이 빠르기와 음높이를 함께 바꾸는 데 비해, 이쪽은 **빠르기를 그대로 두고
    스펙트럼 포락선만** 옮긴다. 같은 종류의 음원이라도 크기·재질이 다르면 공진
    주파수가 달라지므로, 미학습 원천 음원 쪽으로 데이터를 넓히는 두 번째 축이다.

    모든 채널에 같은 사상을 걸어 ILD·IPD가 로그멜과 같은 밴드를 가리키게 유지한다.
    """
    warp = random.uniform(low, high)
    bins = features.shape[-2]
    pivot = 0.7
    source = torch.linspace(0.0, 1.0, bins)
    knee = min(pivot * warp, 0.95)
    mapped = torch.where(source <= knee,
                         source / max(warp, 1e-3),
                         pivot + (source - knee) * (1.0 - pivot) / max(1.0 - knee, 1e-3))
    index = (mapped.clamp(0.0, 1.0) * (bins - 1))
    low_index = index.floor().long().clamp(0, bins - 1)
    high_index = (low_index + 1).clamp(0, bins - 1)
    weight = (index - low_index.float())[None, :, None]
    return features[:, low_index] * (1.0 - weight) + features[:, high_index] * weight


def spec_mask(features: torch.Tensor, time_width: int, freq_width: int,
              count: int, probability: float) -> torch.Tensor:
    """폭·개수를 조절할 수 있는 SpecAugment 마스크.

    기존 `T.apply_time_frequency_mask`는 시간 최대 20프레임·주파수 최대 8칸 고정이다.
    mel128 입력에서는 주파수 8칸이 전체의 6%뿐이라 사실상 걸려 있지 않다.
    모든 채널에 같은 자리를 지워 좌우 관계는 보존한다.
    """
    result = features.clone()
    for _ in range(count):
        if time_width > 0 and random.random() < probability:
            width = random.randint(1, min(time_width, result.shape[-1]))
            start = random.randint(0, result.shape[-1] - width)
            result[..., start: start + width] = 0.0
        if freq_width > 0 and random.random() < probability:
            width = random.randint(1, min(freq_width, result.shape[-2]))
            start = random.randint(0, result.shape[-2] - width)
            result[:, start: start + width, :] = 0.0
    return result


def common_eq_curve(n_mels: int, depth_db: float) -> torch.Tensor:
    """멜 축 위의 매끄러운 임의 이득 곡선. 좌우에 똑같이 더하므로 ILD·IPD는 그대로다."""
    knots = torch.randn(5) * depth_db
    curve = F.interpolate(knots[None, None], size=n_mels, mode="linear",
                          align_corners=True)[0, 0]
    return curve - curve.mean()


class WaveAugmentDataset(engine.AudioDataset):
    """v9의 AudioDataset과 같되 파형 단계 잡음과 좌우 공통 EQ를 선택적으로 넣는다."""

    def __init__(self, *args, noise_prob=0.0, snr_range=(10.0, 30.0),
                 eq_prob=0.0, eq_depth_db=4.0,
                 reverb_prob=0.0, rt60_range=(0.15, 0.6), drr_range=(0.0, 15.0),
                 hrtf_prob=0.0, itd_scale=(0.85, 1.15), ild_depth_db=3.0,
                 interf_prob=0.0, interf_snr=(10.0, 30.0), interf_diffuse=False,
                 mix_prob=0.0, mix_lambda=(0.35, 0.65), linear_ild=False,
                 gcc_phat=False,
                 speed_prob=0.0, speed_range=(0.88, 1.14),
                 warp_prob=0.0, warp_range=(0.9, 1.1),
                 mask_time=0, mask_freq=0, mask_count=1,
                 dfr_prob=0.0, dfr_rt60=(0.15, 0.55), dfr_drr=(3.0, 15.0),
                 two_view=False, feature_variant=None, **kwargs):
        super().__init__(*args, **kwargs)
        # D1(계획서 §8). None이면 기존 extractor를 그대로 쓴다.
        self.feature_variant = feature_variant
        self.noise_prob = float(noise_prob)
        self.snr_range = snr_range
        self.eq_prob = float(eq_prob)
        self.eq_depth_db = float(eq_depth_db)
        self.reverb_prob = float(reverb_prob)
        self.rt60_range = rt60_range
        self.drr_range = drr_range
        self.hrtf_prob = float(hrtf_prob)
        self.itd_scale = itd_scale
        self.ild_depth_db = float(ild_depth_db)
        self.interf_prob = float(interf_prob)
        self.interf_snr = interf_snr
        self.interf_diffuse = bool(interf_diffuse)
        self.mix_prob = float(mix_prob)
        self.mix_lambda = mix_lambda
        self.linear_ild = bool(linear_ild)
        self.gcc_phat = bool(gcc_phat)
        self.speed_prob = float(speed_prob)
        self.speed_range = speed_range
        self.warp_prob = float(warp_prob)
        self.warp_range = warp_range
        self.mask_time = int(mask_time)
        self.mask_freq = int(mask_freq)
        self.mask_count = int(mask_count)
        self.dfr_prob = float(dfr_prob)
        self.dfr_rt60 = dfr_rt60
        self.dfr_drr = dfr_drr
        self.cells = None
        if self.mix_prob and self.has_targets:
            groups = self.manifest.groupby(["sound_class", "azimuth"]).indices
            self.cells = {k: np.asarray(v) for k, v in groups.items()}
        self.two_view = bool(two_view)


    def _extract(self, waveform, target_rate):
        """D1 변종이면 r80_features를 쓴다. 기본은 기존 extractor와 완전히 같다.

        여기를 거치지 않는 특징 추출 경로가 남으면 d1b는 shape가 같아서
        **잘못된 채널로도 조용히 학습된다**. 그래서 추출은 이 한 곳으로만 한다.
        """
        if self.feature_variant is None:
            return T.extract_spatial_features(waveform, target_rate, self.feature_config)
        import r80_features as R
        return R.extract_r80_features(waveform, target_rate, self.feature_config,
                                      self.feature_variant)

    def _interferer(self, exclude_index):
        """fit 분할 안에서만 다른 클립 하나를 뽑는다. 검증 오디오는 절대 쓰지 않는다."""
        index = exclude_index
        while index == exclude_index:
            index = random.randrange(len(self.manifest))
        row = self.manifest.iloc[index]
        waveform, sample_rate = T.load_audio(self.audio_dir / str(row["filename"]))
        target_rate = int(self.feature_config["sample_rate"])
        target_samples = int(round(target_rate * float(self.feature_config["clip_seconds"])))
        waveform = T.prepare_waveform(waveform, sample_rate, target_rate, target_samples,
                                      random_crop=True)
        if random.random() < 0.5:
            waveform = torch.flip(waveform, dims=[0])
        return waveform

    def __getitem__(self, index):
        row = self.manifest.iloc[index]
        azimuth_value = int(row["azimuth"]) if self.has_targets else 0
        swap = self.augment and self.lr_swap and random.random() < 0.5

        waveform, sample_rate = T.load_audio(self.audio_dir / str(row["filename"]))
        target_rate = int(self.feature_config["sample_rate"])
        target_samples = int(round(target_rate * float(self.feature_config["clip_seconds"])))
        waveform = T.prepare_waveform(waveform, sample_rate, target_rate, target_samples,
                                      random_crop=self.augment)
        if self.augment and self.cells is not None and random.random() < self.mix_prob:
            pool = self.cells[(str(row["sound_class"]), int(row["azimuth"]))]
            if len(pool) > 1:
                partner = index
                while partner == index:
                    partner = int(pool[random.randrange(len(pool))])
                other, other_rate = T.load_audio(
                    self.audio_dir / str(self.manifest.iloc[partner]["filename"]))
                other = T.prepare_waveform(other, other_rate, target_rate, target_samples,
                                           random_crop=True)
                waveform = same_cell_mix(waveform, other, *self.mix_lambda)
        if self.augment and self.speed_prob and random.random() < self.speed_prob:
            # 좌우 동시 리샘플링. 클래스 전용 모델에서만 쓴다(ITD가 함께 늘어난다).
            waveform = speed_perturb(waveform, *self.speed_range)
        if swap:
            waveform = torch.flip(waveform, dims=[0])
        # 약한 시야(weak view): 크롭·좌우반전까지만 반영한 깨끗한 입력.
        # 평균 선생이 여기에 대해 낸 분포를 강한 시야의 목표로 쓴다.
        weak = (self._extract(waveform, target_rate)
                if (self.augment and self.two_view) else None)
        if self.augment and self.hrtf_prob and random.random() < self.hrtf_prob:
            # 좌우반전 뒤의 유효 방위각을 쓴다. swap이면 부호가 뒤집힌 상태다.
            effective = -azimuth_value if swap else azimuth_value
            waveform = hrtf_perturb(waveform, effective, self.itd_scale, self.ild_depth_db)
        if self.augment and self.reverb_prob and random.random() < self.reverb_prob:
            waveform = apply_reverb(waveform, self.rt60_range, self.drr_range)
        if self.augment and self.dfr_prob and random.random() < self.dfr_prob:
            waveform = diffuse_self_reverb(waveform, self.dfr_rt60, self.dfr_drr)
        if self.augment and self.interf_prob and random.random() < self.interf_prob:
            waveform = mix_interference(waveform, self._interferer(index),
                                        *self.interf_snr, diffuse=self.interf_diffuse)
        if self.augment and self.noise_prob and random.random() < self.noise_prob:
            waveform = colored_stereo_noise(waveform, *self.snr_range)
        features = self._extract(waveform, target_rate)
        if self.augment and self.eq_prob and random.random() < self.eq_prob:
            # 좌우 로그멜에 동일한 곡선을 더한다. ILD·cos/sin IPD 채널은 건드리지 않는다.
            curve = common_eq_curve(features.shape[-2], self.eq_depth_db)
            gain = (2.0 * curve / float(self.feature_config["dynamic_range_db"]))[:, None]
            features[0] = (features[0] + gain).clamp(-1.0, 1.0)
            features[1] = (features[1] + gain).clamp(-1.0, 1.0)
        if swap:
            azimuth_value = -azimuth_value
        if self.augment and self.warp_prob and random.random() < self.warp_prob:
            features = warp_frequency(features, *self.warp_range)
        if self.augment:
            features = (spec_mask(features, self.mask_time, self.mask_freq,
                                  self.mask_count, 0.5)
                        if (self.mask_time or self.mask_freq)
                        else T.apply_time_frequency_mask(features))

        if self.linear_ild:
            features = torch.cat([features, linear_band_ild(waveform, features.shape[-2])], 0)
        if self.gcc_phat:
            features = torch.cat([features, gcc_phat_map(waveform, features.shape[-2])], 0)
        item = {"features": features, "id": str(row["id"])}
        if weak is not None:
            item["weak"] = weak
        if self.has_targets:
            item["class_idx"] = self.class_to_index[str(row["sound_class"])]
            item["azimuth_idx"] = self.azimuth_to_index[azimuth_value]
        return item


class SqueezeExcite(torch.nn.Module):
    """채널 어텐션. 오디오 CNN에서 값싸고 안정적으로 듣는 블록이다.

    채널당 전역 평균을 내고 두 단 FC로 채널별 가중치를 만든다.
    160채널·reduction 8 기준 약 6,400 MAC이라 연산량은 사실상 공짜다.
    """

    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.fc1 = torch.nn.Linear(channels, hidden)
        self.fc2 = torch.nn.Linear(hidden, channels)

    def forward(self, x):
        weight = torch.sigmoid(self.fc2(F.silu(self.fc1(x.mean((2, 3))))))
        return x * weight[:, :, None, None]


class SEDepthwiseBlock(torch.nn.Module):
    """DepthwiseSeparableBlock에 SE만 추가한다. 나머지는 동일하다."""

    def __init__(self, in_channels, out_channels, stride=(1, 1), reduction=8):
        super().__init__()
        self.depthwise = T.ConvNormActivation(in_channels, in_channels, 3, stride, in_channels)
        self.pointwise = T.ConvNormActivation(in_channels, out_channels, 1, (1, 1))
        self.se = SqueezeExcite(out_channels, reduction)
        self.use_residual = stride == (1, 1) and in_channels == out_channels

    def forward(self, inputs):
        out = self.se(self.pointwise(self.depthwise(inputs)))
        return out + inputs if self.use_residual else out


class MonoClassAttentionTCN(B.MonoTCN):
    """학생의 시간 가중치를 클래스마다 분리한다. 본체와 초기 함수는 보존한다."""

    def __init__(self, hand_dim=0, **kwargs):
        if hand_dim:
            raise ValueError("클래스별 attention 후보는 수제 특징을 사용하지 않는다")
        super().__init__(hand_dim=0, **kwargs)
        attention, classify = self.attention, self.classify
        # 반복된 초기 가중치는 기존 head와 같은 함수를 만든다. 새 층 생성 때문에
        # 나머지 학습의 난수열까지 바뀌지 않도록 CPU 난수 상태를 복원한다.
        rng = torch.get_rng_state()
        self.attention = torch.nn.Conv2d(attention.in_channels, classify.out_features, 1)
        self.classify = torch.nn.Conv2d(classify.in_features, classify.out_features, 1)
        torch.set_rng_state(rng)
        with torch.no_grad():
            self.attention.weight.copy_(attention.weight.repeat(classify.out_features, 1, 1, 1))
            self.attention.bias.copy_(attention.bias.repeat(classify.out_features))
            self.classify.weight.copy_(classify.weight[:, :, None, None])
            self.classify.bias.copy_(classify.bias)

    def forward(self, x, hand=None):
        h = self.squeeze(self.blocks(self.stem(x)))
        for layer in self.temporal:
            h = h + layer(h)
        weights = self.attention(h).softmax(dim=-1)
        # 기존 pooled-feature dropout처럼 표본·특징마다 하나의 mask를 사용한다.
        # 모든 시간과 클래스에 같은 mask를 적용하므로 dropout 정책은 유지된다.
        mask = self.dropout(torch.ones_like(h[:, :, :1, :1]))
        frame_logits = self.classify(h * mask)
        return (weights * frame_logits).sum(dim=-1).flatten(1)


class MonoSETCN(torch.nn.Module):
    """학생 B(MonoTCN)와 같은 구조에 SE 채널 어텐션만 추가한다.

    클래스 모델은 학습 데이터를 100% 암기하고 검증은 88%대다. 용량이 아니라
    일반화가 병목이므로, 용량을 늘리는 대신 **채널 재보정**으로 표현을 정리한다.
    """

    def __init__(self, input_shape, channels=None, width=96, dilations=(1, 2, 4),
                 dropout=0.2):
        super().__init__()
        channels = channels or T.DEFAULT_CHANNELS
        strides = tuple(T.DEFAULT_STRIDES[:6]) + ((2, 1), (1, 1))
        self.stem = T.ConvNormActivation(input_shape[0], channels[0], 3, (2, 2))
        self.blocks = torch.nn.Sequential(*[
            SEDepthwiseBlock(i, o, st)
            for i, o, st in zip(channels[:-1], channels[1:], strides)])
        with torch.no_grad():
            freq_bins = self.blocks(self.stem(torch.zeros(1, *input_shape))).shape[2]
        self.squeeze = torch.nn.Sequential(
            torch.nn.Conv2d(channels[-1], width, (freq_bins, 1), bias=False),
            torch.nn.BatchNorm2d(width), torch.nn.SiLU())
        self.temporal = torch.nn.ModuleList([
            torch.nn.Sequential(
                torch.nn.Conv2d(width, width, (1, 3), padding=(0, d), dilation=(1, d),
                                bias=False),
                torch.nn.BatchNorm2d(width), torch.nn.SiLU())
            for d in dilations])
        self.attention = torch.nn.Conv2d(width, 1, 1)
        self.dropout = torch.nn.Dropout(dropout)
        self.classify = torch.nn.Linear(width, len(T.SOUND_CLASSES))

    def forward(self, x, hand=None):
        h = self.squeeze(self.blocks(self.stem(x)))
        for layer in self.temporal:
            h = h + layer(h)
        pooled = (h * torch.softmax(self.attention(h), dim=-1)).sum(-1).flatten(1)
        return self.classify(self.dropout(pooled))


class DirectionAttnCNN(torch.nn.Module):
    """방향 전용 모델의 pooling만 바꾼다. 몸통(stem + DepthwiseSeparable 8단)은 그대로다.

    기존 `engine.SpatialCNN`은 `AdaptiveAvgPool2d((1, 1))`로 주파수와 시간을 모두 평균한다.
    두 가지를 잃는다.

    - **주파수 평균**: 측면 방향의 핵심 단서인 주파수별 ILD 패턴이 지워진다.
      mel128이 외곽 각도에서 `+1.22%p`를 낸 이유가 주파수 해상도인데 마지막에 뭉갠다.
    - **시간 평균**: 잡음이 센 프레임과 약한 프레임을 똑같이 취급한다.
      c8이 통한 이유가 잡음 강건성인데 정작 프레임을 고르지 못한다.

    클래스 모델들(MonoTCN·StereoTCN·V4Up)은 이미 시간 어텐션을 쓴다.
    **방향 모델만 단순 평균으로 남아 있었다.**
    """

    def __init__(self, input_channels, channels, freq_keep=4, dropout=0.15, se=False,
                 time_stride=16):
        super().__init__()
        block = SEDepthwiseBlock if se else T.DepthwiseSeparableBlock
        # D2: 시간 해상도만 바꾼다. stem (2,2) + 블록의 (2,2) 세 번 = 총 stride 16이고
        # hop 320(20ms)·101프레임이 약 7프레임(≈320ms 간격)으로 줄어든다.
        # 마지막 시간 stride만 2->1로 두면 13프레임(≈160ms)이 된다. 주파수 stride는
        # 16으로 유지해 주파수 해상도와 연산량 배분을 그대로 둔다(수용영역과는 별개다).
        # T.DEFAULT_STRIDES는 보존 runtime이므로 전역 수정하지 않고 사본만 바꾼다.
        strides = tuple(T.DEFAULT_STRIDES)
        if time_stride == 8:
            strides = strides[:6] + ((2, 1),) + strides[7:]
        elif time_stride == 4:
            strides = strides[:4] + ((2, 1),) + strides[5:6] + ((2, 1),) + strides[7:]
        elif time_stride != 16:
            raise ValueError(f"지원하지 않는 time_stride: {time_stride}")
        self.time_stride = time_stride
        self.stem = T.ConvNormActivation(input_channels, channels[0], 3, (2, 2))
        self.blocks = torch.nn.Sequential(*[
            block(i, o, st)
            for i, o, st in zip(channels[:-1], channels[1:], strides)])
        self.attention = torch.nn.Conv2d(channels[-1], 1, 1)
        self.freq_pool = torch.nn.AdaptiveAvgPool2d((freq_keep, 1))
        self.dropout = torch.nn.Dropout(dropout)
        embed = channels[-1] * freq_keep
        self.sound_head = torch.nn.Linear(embed, len(T.SOUND_CLASSES))
        self.azimuth_head = torch.nn.Linear(embed, len(T.AZIMUTHS))

    def forward(self, inputs):
        h = self.blocks(self.stem(inputs))                 # (B, C, F, T)
        # 프레임별 중요도. 주파수축으로 평균해 시간 가중치만 뽑는다.
        weights = torch.softmax(self.attention(h).mean(2, keepdim=True), dim=-1)
        h = (h * weights).sum(-1, keepdim=True)            # 시간 가중합 → (B, C, F, 1)
        embedding = self.dropout(self.freq_pool(h).flatten(1))
        return self.sound_head(embedding), self.azimuth_head(embedding)


class StereoTCN(torch.nn.Module):
    """MonoTCN 구조 그대로, 입력만 5채널 spatial feature. 클래스 전용.

    V4Up 교체 후보다. V4Up의 클래스 머리는 다중작업의 부산물이라 단독 `82.342%`에
    그쳤다. 처음부터 클래스만 배우면서 스테레오 시야는 유지하는 것이 목표다.
    """

    def __init__(self, input_shape, channels=None, width=96, dilations=(1, 2, 4),
                 dropout=0.2, se=False, time_stride=8):
        super().__init__()
        channels = channels or T.DEFAULT_CHANNELS
        strides = tuple(T.DEFAULT_STRIDES[:6]) + ((2, 1), (1, 1))
        if time_stride == 4:
            # 시간축을 8배가 아니라 4배만 줄인다. mel128 입력에서 프레임이 160 ms에서
            # 80 ms로 촘촘해져 발소리·두드림의 개별 충격과 간격이 남는다.
            # 주파수 축소는 그대로 두고, 늘어난 프레임 수만큼 폭으로 예산을 맞춘다.
            strides = ((1, 1), (1, 1), (2, 2), (1, 1), (2, 1), (1, 1), (2, 1), (1, 1))
        elif time_stride != 8:
            raise ValueError(time_stride)
        block = SEDepthwiseBlock if se else T.DepthwiseSeparableBlock
        self.stem = T.ConvNormActivation(input_shape[0], channels[0], 3, (2, 2))
        self.blocks = torch.nn.Sequential(*[
            block(i, o, st)
            for i, o, st in zip(channels[:-1], channels[1:], strides)])
        with torch.no_grad():
            freq_bins = self.blocks(self.stem(torch.zeros(1, *input_shape))).shape[2]
        self.squeeze = torch.nn.Sequential(
            torch.nn.Conv2d(channels[-1], width, (freq_bins, 1), bias=False),
            torch.nn.BatchNorm2d(width), torch.nn.SiLU())
        self.temporal = torch.nn.ModuleList([
            torch.nn.Sequential(
                torch.nn.Conv2d(width, width, (1, 3), padding=(0, d), dilation=(1, d),
                                bias=False),
                torch.nn.BatchNorm2d(width), torch.nn.SiLU())
            for d in dilations])
        self.attention = torch.nn.Conv2d(width, 1, 1)
        self.dropout = torch.nn.Dropout(dropout)
        self.classify = torch.nn.Linear(width, len(T.SOUND_CLASSES))

    def forward(self, x):
        h = self.squeeze(self.blocks(self.stem(x)))
        for layer in self.temporal:
            h = h + layer(h)
        pooled = (h * torch.softmax(self.attention(h), dim=-1)).sum(-1).flatten(1)
        return self.classify(self.dropout(pooled))



# -----------------------------------------------------------------------------
# 클래스 분기 구조 탐색. 오차 분해상 클래스가 여전히 가장 큰 병목이다
# (클래스 완벽 시 joint 0.8746 -> 0.9745, 각도 완벽 시 0.8962).
# 같은 예산(약 37 MMAC)에서 구조만 바꿔 본다.
# -----------------------------------------------------------------------------
class BroadcastBlock(torch.nn.Module):
    """BC-ResNet 계열 블록. 주파수 depthwise 뒤 주파수 평균을 시간 축으로 방송한다.

    2D 표현을 유지하면서 시간 모델링을 1D로 처리해 같은 연산량에서 더 깊이 쌓는다.
    """

    def __init__(self, channels, dilation=1, dropout=0.1):
        super().__init__()
        self.freq = torch.nn.Sequential(
            torch.nn.Conv2d(channels, channels, (3, 1), padding=(1, 0),
                            groups=channels, bias=False),
            torch.nn.BatchNorm2d(channels))
        self.temporal = torch.nn.Sequential(
            torch.nn.Conv2d(channels, channels, (1, 3), padding=(0, dilation),
                            dilation=(1, dilation), groups=channels, bias=False),
            torch.nn.BatchNorm2d(channels), torch.nn.SiLU(),
            torch.nn.Conv2d(channels, channels, 1, bias=False),
            torch.nn.Dropout2d(dropout))

    def forward(self, x):
        h = self.freq(x)
        pooled = h.mean(dim=2, keepdim=True)
        return F.silu(x + h + self.temporal(pooled))


class BCResNetClass(torch.nn.Module):
    """stem으로 주파수를 줄이고 BroadcastBlock을 깊게 쌓은 클래스 전용 모델."""

    def __init__(self, input_shape, width=112, blocks=(1, 2, 4, 8, 1, 2, 4, 8),
                 dropout=0.2):
        super().__init__()
        self.stem = torch.nn.Sequential(
            T.ConvNormActivation(input_shape[0], width // 2, 3, (2, 2)),
            T.ConvNormActivation(width // 2, width, 3, (2, 2)))
        self.blocks = torch.nn.Sequential(*[BroadcastBlock(width, d) for d in blocks])
        self.reduce = torch.nn.Sequential(
            torch.nn.Conv2d(width, width, (3, 1), stride=(2, 1), padding=(1, 0),
                            groups=width, bias=False),
            torch.nn.BatchNorm2d(width), torch.nn.SiLU())
        self.attention = torch.nn.Conv2d(width, 1, 1)
        self.dropout = torch.nn.Dropout(dropout)
        self.classify = torch.nn.Linear(width, len(T.SOUND_CLASSES))

    def forward(self, x):
        h = self.reduce(self.blocks(self.stem(x)))
        h = h.mean(dim=2, keepdim=True)
        weights = torch.softmax(self.attention(h), dim=-1)
        pooled = (h * weights).sum(dim=-1).flatten(1)
        return self.classify(self.dropout(pooled))


class CRNNClass(torch.nn.Module):
    """CNN으로 주파수를 접고 양방향 GRU로 시간을 읽는다. 오디오 태깅의 표준 구성."""

    def __init__(self, input_shape, channels=(48, 96, 144, 192), hidden=96, dropout=0.2):
        super().__init__()
        layers, prev = [], input_shape[0]
        for i, c in enumerate(channels):
            stride = (2, 2) if i < 2 else (2, 1)
            layers += [T.ConvNormActivation(prev, c, 3, stride),
                       T.DepthwiseSeparableBlock(c, c, (1, 1))]
            prev = c
        self.features = torch.nn.Sequential(*layers)
        with torch.no_grad():
            shape = self.features(torch.zeros(1, *input_shape)).shape
        self.project = torch.nn.Conv2d(prev, hidden, (shape[2], 1), bias=False)
        self.rnn = torch.nn.GRU(hidden, hidden // 2, batch_first=True, bidirectional=True)
        self.attention = torch.nn.Linear(hidden, 1)
        self.dropout = torch.nn.Dropout(dropout)
        self.classify = torch.nn.Linear(hidden, len(T.SOUND_CLASSES))

    def forward(self, x):
        h = self.project(self.features(x)).squeeze(2).transpose(1, 2)
        h, _ = self.rnn(h)
        weights = torch.softmax(self.attention(h), dim=1)
        return self.classify(self.dropout((h * weights).sum(1)))


def build_class_model(arch, input_shape, dropout=0.2, se=False, width=None,
                      time_stride=8, dilations=(1, 2, 4)):
    """같은 슬롯(약 37 MMAC) 안에 들어가도록 폭으로 크기를 맞춘다."""
    if arch == "bcresnet":
        return BCResNetClass(input_shape, width=width or 84, dropout=dropout)
    if arch == "crnn":
        scale = (width or 64) / 96.0
        channels = tuple(max(8, int(round(c * scale))) for c in (48, 96, 144, 192))
        return CRNNClass(input_shape, channels=channels,
                         hidden=max(32, int(round(96 * scale))), dropout=dropout)
    if width:
        # width는 기본 폭 대비 비율(백분율)로 해석한다. 세 번째 클래스 구성원을
        # 남는 예산에 맞춰 줄일 때 쓴다.
        scale = width / 100.0
        channels = tuple(int(round(c * scale)) for c in T.DEFAULT_CHANNELS)
        return StereoTCN(input_shape, channels=channels, width=int(round(96 * scale)),
                         dropout=dropout, se=se, dilations=dilations,
                         time_stride=time_stride)
    return StereoTCN(input_shape, dropout=dropout, se=se, dilations=dilations,
                     time_stride=time_stride)


class RollDataset(torch.utils.data.Dataset):
    """v9 direction-roll과 같은 시간축 원형 이동."""

    def __init__(self, inner):
        self.inner = inner

    def __len__(self):
        return len(self.inner)

    def __getitem__(self, index):
        item = self.inner[index]
        features = item["features"]
        shift = random.randint(0, features.shape[-1] - 1)
        item["features"] = torch.roll(features, shift, dims=-1)
        if "weak" in item:
            # 두 시야가 같은 시간 정렬을 갖도록 같은 이동을 준다.
            item["weak"] = torch.roll(item["weak"], shift, dims=-1)
        return item


def augmented_loader(frame, seed, *, roll=False, config_name="v4",
                     feature_variant=None, batch_size=None, **augment):
    """augment는 WaveAugmentDataset이 그대로 받는다(noise_prob, reverb_prob, eq_prob 등).

    config_name으로 특징 해상도를 바꾼다. 예: "v4+mel96"은 mel 96칸·hop 240으로
    주파수를 1.5배 세밀하게, 시간을 1.5배 성기게 만든다(격자 크기는 같다).
    """
    config, _ = engine.resolve_config(config_name)
    dataset = WaveAugmentDataset(frame, T.train_audio, True, config,
                                 feature_variant=feature_variant, **augment)
    if roll:
        dataset = RollDataset(dataset)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(dataset, shuffle=True, generator=generator,
                      **loader_opts(batch_size)), generator


def loader_opts(batch_size=None):
    """batch_size만 바꾼 LOADER_OPTS 사본. None이면 기존 설정 그대로다."""
    opts = dict(engine.LOADER_OPTS)
    if batch_size is not None:
        opts["batch_size"] = int(batch_size)
    return opts


def plain_loader(frame, audio_dir, split, config_name="v4", linear_ild=False,
                 gcc_phat=False, feature_variant=None):
    config, _ = engine.resolve_config(config_name)
    if linear_ild or gcc_phat or feature_variant:
        # 추가 채널은 증강이 아니라 입력 정의이므로 추론에도 똑같이 붙어야 한다.
        #
        # D1 변종은 반드시 이 경로로 온다. `engine.make_dataset(..., split)`의 캐시 키는
        # 특징 **설정**만 해시하고 extractor 종류를 모른다. 그래서 split을 주면
        # d1b가 **조용히 기존 5채널 캐시를 읽는다** — shape가 같아 오류도 안 난다.
        # 캐시를 쓰지 않고 WAV에서 직접 뽑는다.
        dataset = WaveAugmentDataset(frame, audio_dir, False, config,
                                     linear_ild=linear_ild, gcc_phat=gcc_phat,
                                     feature_variant=feature_variant)
    else:
        dataset = engine.make_dataset(frame, audio_dir, False, config, split)
    return DataLoader(dataset, shuffle=False, **engine.LOADER_OPTS)


# -----------------------------------------------------------------------------
# 공통 유틸
# -----------------------------------------------------------------------------
def folds():
    frame = T.train.reset_index(drop=True)
    fold_of = engine.kfold_split(frame, N_SPLITS, SEED)
    return frame, fold_of


def make_logger(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)

    def log(message=""):
        print(message, flush=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(message + "\n")
    return log


@contextlib.contextmanager
def mono_input_shape(shape):
    """MonoTCN이 모듈 전역 INPUT_SHAPE로 freq_bins를 계산하므로 생성 동안만 바꿔 끼운다."""
    original = B.INPUT_SHAPE
    B.INPUT_SHAPE = shape
    try:
        yield
    finally:
        B.INPUT_SHAPE = original


def student_input_shape(config_name: str):
    _, mels, frames = engine.input_shape_of(engine.resolve_config(config_name)[0])
    return (1, mels, frames)


def load_extra_mono_teacher(fold: int | None, source: str):
    """앞선 실험의 학생을 선생으로 다시 쓴다(born-again). fold가 None이면 전량 가중치."""
    path = IMPROVE_ROOT / source / ("full_model.pt" if fold is None else f"fold{fold}_model.pt")
    if not path.exists():
        raise FileNotFoundError(f"추가 mono 선생 가중치가 없다: {path}")
    B.configure(use_hand=False)
    model = B.MonoTCN(0).to(T.DEVICE)
    model.load_state_dict(torch.load(path, map_location=T.DEVICE, weights_only=True))
    return model


def load_teachers(fold: int):
    """v9 증류에 쓴 선생 B 3개를 저장본에서 그대로 불러온다."""
    B.configure(use_hand=False)
    paths = [BASE_OOF / f"cascadeB_nohand_fold{fold}_model.pt",
             BASE_OOF / f"oof_fold{fold}_teacher_{SEED + fold + 1000}.pt",
             BASE_OOF / f"oof_fold{fold}_teacher_{SEED + fold + 2000}.pt"]
    teachers = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"선생 모델이 없다: {path}")
        model = B.MonoTCN(0).to(T.DEVICE)
        model.load_state_dict(torch.load(path, map_location=T.DEVICE, weights_only=True))
        teachers.append(model)
    return teachers


def load_stereo_teacher(fold: int | None, source: str):
    """V4Up 선생. fold가 None이면 전량 학습 가중치를 쓴다."""
    path = (IMPROVE_ROOT / source / ("full_model.pt" if fold is None
                                     else f"fold{fold}_model.pt")
            if source != "v9" else
            BASE_FULL / "v4up48_full_model.pt")
    if source == "v9" and fold is not None:
        raise FileNotFoundError("v9 V4Up은 fold별 가중치를 저장하지 않았다. v4up_* 실험을 쓴다.")
    if not path.exists():
        raise FileNotFoundError(f"V4Up 선생 가중치가 없다: {path}")
    model = Q.V4Up().to(T.DEVICE)
    model.load_state_dict(torch.load(path, map_location=T.DEVICE, weights_only=True))
    return model




class ModelEMA:
    """가중치 지수이동평균. 추론 비용은 0이고, 분포 이동에 강한 것으로 알려져 있다."""

    def __init__(self, model, decay=0.999):
        import copy
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = float(decay)

    @torch.no_grad()
    def update(self, model, step):
        # 초기에는 빠르게 따라가도록 warmup을 둔다.
        decay = min(self.decay, (1.0 + step) / (10.0 + step))
        for ema_p, p in zip(self.module.state_dict().values(), model.state_dict().values()):
            if ema_p.dtype.is_floating_point:
                ema_p.mul_(decay).add_(p.detach(), alpha=1.0 - decay)
            else:
                ema_p.copy_(p)


def consistency_ramp(epoch, epochs, ramp=0.3):
    """앞쪽 ramp 구간에서 일관성 가중치를 0에서 1로 올린다(Mean Teacher 관행)."""
    span = max(1.0, ramp * epochs)
    return float(min(1.0, (epoch - 1) / span) ** 2)


# -----------------------------------------------------------------------------
# 큰 선생 (배포되지 않으므로 연산량 제한을 받지 않는다)
# -----------------------------------------------------------------------------
def build_big_teacher(config_name: str, width_mult: float, width: int):
    """StereoTCN을 그대로 넓힌 것. 배포 모델이 아니므로 100 MMAC 제한 밖이다."""
    _, mels, frames = engine.input_shape_of(engine.resolve_config(config_name)[0])
    channels = tuple(int(round(c * width_mult)) for c in T.DEFAULT_CHANNELS)
    return StereoTCN((5, mels, frames), channels=channels, width=width, dropout=0.2)


def train_big_teacher(fit_frame, seed, epochs, log, label, config_name, width_mult,
                      width, **aug):
    """정답 라벨만 보고 배우는 큰 스테레오 클래스 모델. 증류 선생으로만 쓴다."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = build_big_teacher(config_name, width_mult, width).to(T.DEVICE)
    params = sum(p.numel() for p in model.parameters())
    log(f"  [{label}] 큰 선생 파라미터 {params:,}")
    loader, generator = augmented_loader(fit_frame, seed, config_name=config_name, **aug)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    for epoch in range(1, epochs + 1):
        generator.manual_seed(seed * 1000 + epoch)
        model.train()
        total, count = 0.0, 0
        for batch in loader:
            features = batch["features"].to(T.DEVICE, non_blocking=True)
            target = batch["class_idx"].to(T.DEVICE, non_blocking=True)
            logits = model(features)
            loss = F.cross_entropy(logits, target, label_smoothing=0.05)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach()) * len(features)
            count += len(features)
        scheduler.step()
        if epoch % 8 == 0 or epoch == epochs:
            log(f"  [{label}] epoch {epoch:02d}/{epochs} loss={total / count:.4f}")
    return model


BIGTEACHER_DIR = IMPROVE_ROOT / "_bigteacher"


def big_teacher_probs(fit_frame, fold, log, output, spec, extra_frames=()):
    """큰 선생 앙상블을 학습(또는 재사용)하고 깨끗한 입력에서 soft label을 만든다.

    반환: (fit_frame에 대한 평균 확률, [extra_frames 각각에 대한 평균 확률])
    """
    cfg = spec.get("teacher_config", "v4+mel128")
    mult = float(spec.get("teacher_width_mult", 2.0))
    width = int(spec.get("teacher_width", 192))
    epochs = int(spec.get("teacher_epochs", 64))
    aug = spec.get("teacher_aug", spec["aug"])
    tag = "full" if fold is None else f"fold{fold}"
    probs, extras = [], [[] for _ in extra_frames]
    loader = plain_loader(fit_frame, T.train_audio, "train", cfg)
    extra_loaders = [plain_loader(f, T.train_audio, "train", cfg) for f in extra_frames]
    for k, shift in enumerate(spec.get("teacher_seeds", (0, 1000))):
        seed = SEED + (fold if fold is not None else 0) + shift
        path = output / f"bigteacher_{tag}_{seed}.pt"
        model = build_big_teacher(cfg, mult, width).to(T.DEVICE)
        if path.exists():
            model.load_state_dict(torch.load(path, map_location=T.DEVICE, weights_only=True))
            log(f"  큰 선생 {seed}: 저장본 사용")
        else:
            model = train_big_teacher(fit_frame, seed, epochs, log,
                                      f"bigteacher-{tag}-{seed}", cfg, mult, width, **aug)
            torch.save(model.state_dict(), path)
        model.eval()
        probs.append(_predict_probs(model, loader))
        for j, el in enumerate(extra_loaders):
            extras[j].append(_predict_probs(model, el))
    return np.mean(probs, axis=0), [np.mean(e, axis=0) for e in extras]


def _predict_probs(model, loader):
    out = []
    with torch.inference_mode():
        for batch in loader:
            out.append(torch.softmax(model(batch["features"].to(T.DEVICE)), -1).cpu().numpy())
    return np.concatenate(out)


def student_features(features, mono_mode="logmean", dynamic_range_db=80.0):
    """좌우 로그멜 평균 또는 좌우 전력 평균의 로그를 학생 입력으로 만든다.

    특징 x=2*dB/range+1에서 공통 기준 에너지는 소거된다. 수치적으로 안정적인
    logsumexp를 쓰며, 이미 바닥값으로 잘린 멜 에너지의 산술평균에 해당한다.
    """
    if mono_mode == "logmean":
        return B.to_mono(features)
    if mono_mode == "power":
        scale = float(dynamic_range_db) * math.log(10.0) / 20.0
        return (torch.logsumexp(features[:, :2] * scale, dim=1, keepdim=True)
                - math.log(2.0)) / scale
    raise ValueError(f"지원하지 않는 mono_mode: {mono_mode}")


def train_student(teachers, fit_frame, seed, epochs, log, label,
                  stereo_teachers=(), mixup_alpha=0.0,
                  dropout=0.2, weight_decay=1e-4, config_name="v4", se=False,
                  teacher_probs=None, mono_mode="logmean", class_attention=False, **aug):
    """v9 학생 B와 같은 증류 설정. 다른 점은 학습 입력 증강과 선생 구성뿐이다."""
    B.configure(use_hand=False)
    hand = torch.zeros(len(fit_frame), 0, device=T.DEVICE)
    fit_row = {i: n for n, i in enumerate(fit_frame["id"].astype(str))}
    # 선생은 v9이 학습한 mel64 모델이므로 선생 예측은 항상 mel64 입력으로 뽑는다.
    if teacher_probs is not None:
        teacher_fit = teacher_probs
        log("  큰 선생 soft label 사용")
    else:
        fit_plain = plain_loader(fit_frame, T.train_audio, "train")
        probs = [B.predict(m, fit_plain, hand, fit_row) for m in teachers]
        probs += [engine.predict(m, fit_plain, False)[0] for m in stereo_teachers]
        teacher_fit = np.mean(probs, axis=0)
        log(f"  선생 {len(probs)}개 평균 (mono {len(teachers)} + stereo {len(stereo_teachers)})")
    teacher_t = torch.from_numpy(teacher_fit).float().to(T.DEVICE)

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    shape = student_input_shape(config_name)
    if se:
        student = MonoSETCN(shape, dropout=dropout).to(T.DEVICE)
    else:
        with mono_input_shape(shape):
            factory = MonoClassAttentionTCN if class_attention else B.MonoTCN
            student = factory(0, dropout=dropout).to(T.DEVICE)
    loader, generator = augmented_loader(fit_frame, seed, config_name=config_name, **aug)
    optimizer = torch.optim.AdamW(student.parameters(), lr=1.5e-3, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    for epoch in range(1, epochs + 1):
        generator.manual_seed(seed * 1000 + epoch)
        student.train()
        total, count = 0.0, 0
        for batch in loader:
            x = student_features(batch["features"].to(T.DEVICE, non_blocking=True), mono_mode)
            y = batch["class_idx"].to(T.DEVICE, non_blocking=True)
            rows = torch.as_tensor([fit_row[str(i)] for i in batch["id"]], device=T.DEVICE)
            if mixup_alpha > 0.0:
                lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                perm = torch.randperm(len(x), device=x.device)
                logits = student(lam * x + (1 - lam) * x[perm])
                soft = F.softmax(torch.log(teacher_t[rows] + 1e-8) / Q.DISTILL_T, dim=-1)
                soft_b = F.softmax(torch.log(teacher_t[rows[perm]] + 1e-8) / Q.DISTILL_T, dim=-1)
                log_p = F.log_softmax(logits / Q.DISTILL_T, dim=-1)
                kd = (lam * F.kl_div(log_p, soft, reduction="batchmean")
                      + (1 - lam) * F.kl_div(log_p, soft_b, reduction="batchmean")) \
                    * Q.DISTILL_T ** 2
                hard = lam * F.cross_entropy(logits, y) + (1 - lam) * F.cross_entropy(logits, y[perm])
                loss = (1 - Q.DISTILL_WEIGHT) * hard + Q.DISTILL_WEIGHT * kd
            else:
                logits = student(x)
                soft = F.softmax(torch.log(teacher_t[rows] + 1e-8) / Q.DISTILL_T, dim=-1)
                kd = F.kl_div(F.log_softmax(logits / Q.DISTILL_T, dim=-1), soft,
                              reduction="batchmean") * Q.DISTILL_T ** 2
                loss = (1 - Q.DISTILL_WEIGHT) * F.cross_entropy(logits, y) + Q.DISTILL_WEIGHT * kd
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach()) * len(x)
            count += len(x)
        scheduler.step()
        if epoch % 8 == 0 or epoch == epochs:
            log(f"  [{label}] epoch {epoch:02d}/{epochs} loss={total / count:.4f}")
    return student


def predict_student(student, frame, audio_dir, split, config_name="v4", mono_mode="logmean"):
    if mono_mode != "logmean":
        student.eval()
        predictions = []
        with torch.inference_mode():
            for batch in plain_loader(frame, audio_dir, split, config_name):
                inputs = student_features(batch["features"].to(T.DEVICE), mono_mode)
                predictions.append(student(inputs).softmax(-1).cpu().numpy())
        return np.concatenate(predictions)
    hand = torch.zeros(len(frame), 0, device=T.DEVICE)
    row_of = {i: n for n, i in enumerate(frame["id"].astype(str))}
    return B.predict(student, plain_loader(frame, audio_dir, split, config_name), hand, row_of)


class ToleranceHitLoss(torch.nn.Module):
    """채점식의 기대 적중을 직접 올리는 손실.

    채점은 `|예측 - 정답| <= δ`(δ∈{5,10,20})만 본다. 디코딩도 `Σ_δ P(|a-정답|<=δ)`를
    최대화하는 각도를 고른다. 그런데 학습 손실은 가우시안 soft-CE(σ·5 = 6°)여서
    **학습 목표와 디코딩 목표가 다르다.** 이 손실은 정답 기준 허용오차 안에 있는
    격자 각도들의 확률 합을 δ별로 키운다.

    soft-CE와 달리 허용오차 안에서는 어느 각도든 동등하게 본다. 정답에 붙이라고
    강요하지 않고 "δ 안에만 들어와라"를 가르친다.
    """

    def __init__(self, azimuths, tolerances=(5.0, 10.0, 20.0), weights=None):
        super().__init__()
        grid = torch.tensor(azimuths, dtype=torch.float32)
        # masks[t, 정답 인덱스, 격자 인덱스] = 허용오차 안이면 1
        masks = torch.stack([(grid[:, None] - grid[None, :]).abs() <= tol
                             for tol in tolerances]).float()
        self.register_buffer("masks", masks)
        self.weights = weights or [1.0 / len(tolerances)] * len(tolerances)

    def forward(self, logits, targets):
        probability = torch.softmax(logits, dim=-1)
        loss = 0.0
        for weight, mask in zip(self.weights, self.masks):
            inside = (probability * mask[targets]).sum(-1).clamp_min(1e-8)
            loss = loss + weight * -torch.log(inside).mean()
        return loss



class SoftExpectedHitLoss(torch.nn.Module):
    """soft CE - λ × 채점식 기대 적중. 팀원 h1(Public 0.77660)의 `s12_hit`와 같은 식이다.

    기대 적중 = Σ_a P(a) · (|a - 정답| <= δ 인 δ∈{5,10,20}의 개수) / 3.
    ToleranceHitLoss(δ별 -log 합)와 달리 **선형**이며 soft CE에 빼서 더한다.
    원본: origin/SON `work/try_azloss.py` make_loss (λ=HIT_WEIGHT, hit=C.TOLERANCE/3).
    """

    def __init__(self, azimuths, sigma=1.2, hit_weight=1.0, tolerances=(5.0, 10.0, 20.0)):
        super().__init__()
        self.soft = T.SoftAzimuthCELoss(azimuths=azimuths, sigma=sigma)
        grid = torch.tensor(azimuths, dtype=torch.float32)
        hit = torch.stack([(grid[:, None] - grid[None, :]).abs() <= tol
                           for tol in tolerances]).float().sum(0) / len(tolerances)
        self.register_buffer("hit", hit)
        self.hit_weight = float(hit_weight)

    def forward(self, logits, targets):
        expected = (torch.softmax(logits, dim=-1) * self.hit[targets]).sum(-1).mean()
        return self.soft(logits, targets) - self.hit_weight * expected


class DirectionFramePool(torch.nn.Module):
    """프레임마다 방위각을 정하고, 에너지로 가중해 로그확률을 합친다.

    오차 분해에서 alarm(협대역 정상음)은 클래스를 맞히고도 10.27%p를, knock(희소
    충격음)은 7.87%p를 각도에서 잃는다. 기존 SpatialCNN은 특징을 시간 평균한 뒤
    한 번 분류하므로, 정보가 몇 프레임에만 있는 knock 같은 경우 그 프레임이 묻힌다.

    여기서는 순서를 뒤집는다. 프레임별로 25개 로짓을 내고, 프레임 가중치를
    (학습된 어텐션 + 입력 에너지 사전)으로 만들어 **로그확률의 가중합**을 낸다.
    독립 관측의 결합에 해당해서 정보가 있는 프레임만 실제로 기여한다.

    에너지 사전은 입력 채널 0·1(정규화 log-mel)의 주파수 평균이라 별도 계산이 없다.
    """

    def __init__(self, channels, freq_keep=4, dropout=0.1, in_channels=5):
        super().__init__()
        # 시간축은 마지막까지 줄이지 않는다(프레임별 판정을 해야 하므로).
        strides = ((1, 1), (1, 1), (2, 2), (1, 1), (2, 1), (1, 1), (2, 1), (1, 1))
        self.stem = T.ConvNormActivation(in_channels, channels[0], 3, (2, 2))
        self.blocks = torch.nn.Sequential(*[
            T.DepthwiseSeparableBlock(i, o, st)
            for i, o, st in zip(channels[:-1], channels[1:], strides)])
        self.freq_pool = torch.nn.AdaptiveAvgPool2d((freq_keep, None))
        width = channels[-1] * freq_keep
        self.dropout = torch.nn.Dropout(dropout)
        self.frame_head = torch.nn.Conv1d(width, len(T.AZIMUTHS), 1)
        # 어텐션은 특징과 에너지 사전을 함께 본다.
        self.attention = torch.nn.Conv1d(width + 1, 1, 1)
        self.sound_head = torch.nn.Linear(width, len(T.SOUND_CLASSES))

    def forward(self, inputs):
        energy = inputs[:, :2].mean(dim=(1, 2))                    # (B, T_in)
        h = self.blocks(self.stem(inputs))                         # (B, C, F, T)
        h = self.freq_pool(h).flatten(1, 2)                        # (B, C*K, T)
        frames = h.shape[-1]
        prior = F.adaptive_avg_pool1d(energy[:, None], frames)     # (B, 1, T)
        weights = torch.softmax(self.attention(torch.cat([h, prior], 1)), dim=-1)
        logits = self.frame_head(self.dropout(h))                  # (B, 25, T)
        azimuth = (F.log_softmax(logits, dim=1) * weights).sum(-1)
        pooled = (h * weights).sum(-1)
        return self.sound_head(pooled), azimuth


def direction_in_channels(spec):
    """방향 모델의 실제 입력 채널 수. spec 하나에서 복원한다(§4.2)."""
    variant = spec.get("feature_variant")
    if variant:
        import r80_features as R
        base = R.VARIANTS[variant]["n_channels"]
    else:
        base = 5
    aug = spec.get("aug", {})
    return base + bool(aug.get("linear_ild")) + bool(aug.get("gcc_phat"))


def build_direction_model(channels, arch="gap", freq_keep=1, in_channels=5,
                          time_stride=16, dropout=0.15):
    """방향 전용 모델을 만든다.

    gap    : 기존 SpatialCNN (주파수·시간 전역 평균)
    attn   : 시간 어텐션 + 주파수 밴드 보존
    attnse : attn에 SE 채널 어텐션 추가

    time_stride는 attn 계열에서만 쓴다(D2). 기본 16은 기존 동작과 같다.
    """
    if arch == "attn":
        return DirectionAttnCNN(in_channels, channels, freq_keep, dropout=dropout,
                                time_stride=time_stride)
    if arch == "attnse":
        return DirectionAttnCNN(in_channels, channels, freq_keep, dropout=dropout,
                                se=True, time_stride=time_stride)
    if dropout != 0.15:
        raise ValueError(f"dropout은 attn 계열에서만 지원한다: arch={arch}")
    if time_stride != 16:
        raise ValueError(f"time_stride는 attn 계열에서만 지원한다: arch={arch}")
    if arch == "frame":
        return DirectionFramePool(channels, freq_keep, in_channels=in_channels)
    return engine.SpatialCNN(in_channels, channels, freq_keep, None)


def train_direction(fit_frame, seed, epochs, log, label, channels,
                    config_name="v4", azimuth_loss="soft", arch="gap", freq_keep=1,
                    sym_weight=0.0, ema=0.0, time_stride=16, feature_variant=None,
                    checkpoint_path=None, checkpoint_interval=8,
                    lr=1.5e-3, weight_decay=1e-4, eta_min=1e-5, clip_norm=5.0,
                    soft_sigma=1.2, dropout=0.15, batch_size=None, hit_weight=1.0,
                    **aug):
    """sym_weight > 0이면 좌우 대칭을 **학습 안에서** 강제한다.

    좌우반전 TTA(순전파 2회)는 저장된 `direction_attn`에 걸기만 해도 ±5°를
    95.933 -> 96.633, 외곽 6각도를 90.04 -> 91.46으로 올린다. 하지만 연산량이 2배라
    클래스 예산을 15 MMAC 깎아야 들어간다. 여기서는 같은 대칭을 **학습 목표**로 넣어
    추론 1회로 그 이득을 가져올 수 있는지 본다. 학습만 2배 느려지고 배포 비용은 그대로다.

    좌우 반전은 이 과제의 정확한 대칭이다(격자가 0에 대칭이고 반전은 방위각 부호를 뒤집는다).
    기존 학습도 반전 증강을 쓰지만 그것은 분포 수준이고, 여기서는 **표본마다** 두 예측이
    서로 맞도록 묶는다.
    """
    in_channels = direction_in_channels(
        {"feature_variant": feature_variant, "aug": aug})
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = build_direction_model(channels, arch, freq_keep, in_channels,
                                  time_stride, dropout).to(T.DEVICE)
    loader, generator = augmented_loader(fit_frame, seed, config_name=config_name,
                                         feature_variant=feature_variant,
                                         batch_size=batch_size, **aug)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs,
                                                           eta_min=eta_min)
    if azimuth_loss == "tolerance":
        loss_fn = ToleranceHitLoss(T.AZIMUTHS).to(T.DEVICE)
    elif azimuth_loss == "mixed":
        soft = T.SoftAzimuthCELoss(azimuths=T.AZIMUTHS, sigma=soft_sigma)
        hit = ToleranceHitLoss(T.AZIMUTHS).to(T.DEVICE)
        loss_fn = lambda logit, target: 0.5 * soft(logit, target) + 0.5 * hit(logit, target)
    elif azimuth_loss == "soft_hit":
        loss_fn = SoftExpectedHitLoss(T.AZIMUTHS, soft_sigma, hit_weight).to(T.DEVICE)
    else:
        loss_fn = T.SoftAzimuthCELoss(azimuths=T.AZIMUTHS, sigma=soft_sigma)
    mirror_index = torch.as_tensor(T.MIRROR_IDX, device=T.DEVICE)
    averager = ModelEMA(model, ema) if ema > 0.0 else None
    step = 0
    start_epoch = 0
    if checkpoint_path is not None:
        import training_checkpoint as checkpoint
        if checkpoint_interval < 1:
            raise ValueError("checkpoint_interval must be positive")
        contract = checkpoint.contract_for(fit_frame, {
            "seed": seed, "epochs": epochs, "channels": channels,
            "config_name": config_name, "azimuth_loss": azimuth_loss,
            "arch": arch, "freq_keep": freq_keep, "sym_weight": sym_weight,
            "ema": ema, "time_stride": time_stride, "dropout": dropout,
            "feature_variant": feature_variant, "aug": aug,
            "loader": loader_opts(batch_size),
            "optimizer": {"name": "AdamW", "lr": lr, "weight_decay": weight_decay},
            "scheduler": {"name": "CosineAnnealingLR", "eta_min": eta_min},
            "clip_norm": clip_norm, "soft_sigma": soft_sigma,
            **({"hit_weight": hit_weight} if azimuth_loss == "soft_hit" else {}),
            "source_sha256": checkpoint.source_hashes([
                __file__, checkpoint.__file__, engine.__file__, T.__file__]),
        })
        if Path(checkpoint_path).exists():
            start_epoch, step = checkpoint.restore_checkpoint(
                checkpoint_path, contract, model, optimizer, scheduler, generator, averager)
            log(f"  [{label}] resumed epoch={start_epoch}; persistent worker RNG restarts")
    for epoch in range(start_epoch + 1, epochs + 1):
        generator.manual_seed(seed * 1000 + epoch)
        model.train()
        total, count = 0.0, 0
        for batch in loader:
            features = batch["features"].to(T.DEVICE, non_blocking=True)
            target = batch["azimuth_idx"].to(T.DEVICE, non_blocking=True)
            _, logits = model(features)
            loss = loss_fn(logits, target)
            if sym_weight > 0.0:
                _, mirrored = model(T.mirror_features(features))
                # 반전 입력의 정답은 부호를 뒤집은 격자 칸이다.
                back = mirrored[:, mirror_index]
                loss = 0.5 * (loss + loss_fn(mirrored, mirror_index[target]))
                log_p = F.log_softmax(logits, dim=-1)
                log_q = F.log_softmax(back, dim=-1)
                consistency = 0.5 * (
                    F.kl_div(log_p, log_q.exp(), reduction="batchmean")
                    + F.kl_div(log_q, log_p.exp(), reduction="batchmean"))
                loss = loss + sym_weight * consistency
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            optimizer.step()
            if averager is not None:
                step += 1
                averager.update(model, step)
            total += float(loss.detach()) * len(features)
            count += len(features)
        scheduler.step()
        if epoch % 8 == 0 or epoch == epochs:
            log(f"  [{label}] epoch {epoch:02d}/{epochs} loss={total / count:.4f}")
        if checkpoint_path is not None and (epoch % checkpoint_interval == 0 or epoch == epochs):
            checkpoint.save_checkpoint(checkpoint_path, contract, model, optimizer,
                                       scheduler, epoch, generator, averager, step)
    return averager.module if averager is not None else model



def train_direction_mt(fit_frame, seed, epochs, log, label, channels, config_name="v4",
                       azimuth_loss="soft", arch="gap", freq_keep=1, ema_decay=0.999,
                       consistency_weight=1.0, **aug):
    """방향 전용 모델의 Mean Teacher. 약한 시야의 EMA 선생 각도 분포에 맞춘다.

    c8에서 Public으로 전달된 유일한 큰 이득이 방향 강건성이었다. 증강을 더 넣는 대신
    "손상 전후 각도 분포가 같아야 한다"는 제약을 직접 건다. 추론 비용은 그대로다.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = build_direction_model(channels, arch, freq_keep).to(T.DEVICE)
    ema = ModelEMA(model, ema_decay)
    loader, generator = augmented_loader(fit_frame, seed, config_name=config_name,
                                         two_view=True, **aug)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    loss_fn = T.SoftAzimuthCELoss(azimuths=T.AZIMUTHS, sigma=1.2)
    step = 0
    for epoch in range(1, epochs + 1):
        generator.manual_seed(seed * 1000 + epoch)
        model.train()
        weight = consistency_weight * consistency_ramp(epoch, epochs)
        total, count = 0.0, 0
        for batch in loader:
            x = batch["features"].to(T.DEVICE, non_blocking=True)
            xw = batch["weak"].to(T.DEVICE, non_blocking=True)
            y = batch["azimuth_idx"].to(T.DEVICE, non_blocking=True)
            _, logits = model(x)
            with torch.no_grad():
                soft = F.softmax(ema.module(xw)[1] / Q.DISTILL_T, dim=-1)
            kd = F.kl_div(F.log_softmax(logits / Q.DISTILL_T, dim=-1), soft,
                          reduction="batchmean") * Q.DISTILL_T ** 2
            loss = loss_fn(logits, y) + weight * kd
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            step += 1
            ema.update(model, step)
            total += float(loss.detach()) * len(x)
            count += len(x)
        scheduler.step()
        if epoch % 8 == 0 or epoch == epochs:
            log(f"  [{label}] epoch {epoch:02d}/{epochs} loss={total / count:.4f} w={weight:.2f}")
    return ema.module


def train_mono_teacher(fit_frame, seed, epochs, log, label, **aug):
    """선생 B 한 개를 학습한다. v9 선생과 같은 설정이고 학습 입력 증강만 다르다."""
    B.configure(use_hand=False)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = B.MonoTCN(0).to(T.DEVICE)
    loader, generator = augmented_loader(fit_frame, seed, **aug)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = torch.nn.CrossEntropyLoss()
    for epoch in range(1, epochs + 1):
        generator.manual_seed(seed * 1000 + epoch)
        model.train()
        total, count = 0.0, 0
        for batch in loader:
            x = B.to_mono(batch["features"].to(T.DEVICE, non_blocking=True))
            loss = criterion(model(x), batch["class_idx"].to(T.DEVICE, non_blocking=True))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach()) * len(x)
            count += len(x)
        scheduler.step()
        if epoch % 12 == 0 or epoch == epochs:
            log(f"  [{label}] epoch {epoch:02d}/{epochs} loss={total / count:.4f}")
    return model


def noisy_teachers(fit_frame, fold, log, name, output, epochs, **aug):
    """잡음 증강으로 선생 B 3개를 학습한다(저장본이 있으면 재사용)."""
    teachers = []
    for shift in (0, 1000, 2000):
        seed = SEED + (fold if fold is not None else 0) + shift
        tag = "full" if fold is None else f"fold{fold}"
        path = output / f"teacher_{tag}_{seed}.pt"
        B.configure(use_hand=False)
        model = B.MonoTCN(0).to(T.DEVICE)
        if path.exists():
            model.load_state_dict(torch.load(path, map_location=T.DEVICE, weights_only=True))
            log(f"  선생 {seed}: 저장본 사용")
        else:
            model = train_mono_teacher(fit_frame, seed, epochs, log, f"{name}-선생{seed}", **aug)
            torch.save(model.state_dict(), path)
        teachers.append(model)
    return teachers


def train_stereo_student(teachers, fit_frame, seed, epochs, log, label,
                         config_name="v4", distill=True, dropout=0.2, se=False,
                         teacher_probs=None, arch="tcn", width=None, **aug):
    """StereoTCN을 학습한다. V4Up 자리를 대신할 클래스 전용 모델이다.

    distill=True면 학생 B와 같은 증류 설정을 쓴다. 선생은 mel64 MonoTCN이므로
    선생 예측은 항상 mel64 입력으로 뽑고, 학생만 지정 해상도의 5채널 입력을 본다.
    distill=False면 V4Up처럼 정답만 보고 배운다(증류 학생과의 다양성을 위해).
    """
    _, mels, frames = engine.input_shape_of(engine.resolve_config(config_name)[0])
    teacher_t = None
    fit_row = {i: n for n, i in enumerate(fit_frame["id"].astype(str))}
    if distill and teacher_probs is not None:
        teacher_t = torch.from_numpy(teacher_probs).float().to(T.DEVICE)
        log("  큰 선생 soft label 사용")
    elif distill:
        B.configure(use_hand=False)
        hand = torch.zeros(len(fit_frame), 0, device=T.DEVICE)
        fit_plain = plain_loader(fit_frame, T.train_audio, "train")
        teacher_t = torch.from_numpy(
            np.mean([B.predict(m, fit_plain, hand, fit_row) for m in teachers], axis=0)
        ).float().to(T.DEVICE)
        log(f"  선생 {len(teachers)}개 평균 (mel64 입력)")

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = build_class_model(arch, (5, mels, frames), dropout=dropout,
                              se=se, width=width).to(T.DEVICE)
    loader, generator = augmented_loader(fit_frame, seed, config_name=config_name, **aug)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    for epoch in range(1, epochs + 1):
        generator.manual_seed(seed * 1000 + epoch)
        model.train()
        total, count = 0.0, 0
        for batch in loader:
            features = batch["features"].to(T.DEVICE, non_blocking=True)
            target = batch["class_idx"].to(T.DEVICE, non_blocking=True)
            logits = model(features)
            if teacher_t is None:
                loss = F.cross_entropy(logits, target)
            else:
                rows = torch.as_tensor([fit_row[str(i)] for i in batch["id"]], device=T.DEVICE)
                soft = F.softmax(torch.log(teacher_t[rows] + 1e-8) / Q.DISTILL_T, dim=-1)
                kd = F.kl_div(F.log_softmax(logits / Q.DISTILL_T, dim=-1), soft,
                              reduction="batchmean") * Q.DISTILL_T ** 2
                loss = (1 - Q.DISTILL_WEIGHT) * F.cross_entropy(logits, target) \
                    + Q.DISTILL_WEIGHT * kd
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach()) * len(features)
            count += len(features)
        scheduler.step()
        if epoch % 8 == 0 or epoch == epochs:
            log(f"  [{label}] epoch {epoch:02d}/{epochs} loss={total / count:.4f}")
    return model



# -----------------------------------------------------------------------------
# 온라인 증류 — 선생이 학생과 같은 증강 입력을 본다
# -----------------------------------------------------------------------------
def kd_teachers(fit_frame, fold, log, spec):
    """증류 선생 앙상블을 학습하거나 저장본에서 불러온다. 배포되지 않으므로 MMAC 제한 밖이다."""
    cfg = spec.get("teacher_config", "v4+mel128")
    mult = float(spec.get("teacher_width_mult", 2.0))
    width = int(spec.get("teacher_width", 256))
    epochs = int(spec.get("teacher_epochs", 48))
    aug = spec.get("teacher_aug", spec["aug"])
    tag = "full" if fold is None else f"fold{fold}"
    BIGTEACHER_DIR.mkdir(parents=True, exist_ok=True)
    models = []
    for shift in spec.get("teacher_seeds", (0,)):
        seed = SEED + (fold if fold is not None else 0) + shift
        path = BIGTEACHER_DIR / f"kdteacher_{cfg}_{mult}_{width}_{epochs}_{tag}_{seed}.pt"
        model = build_big_teacher(cfg, mult, width).to(T.DEVICE)
        if path.exists():
            model.load_state_dict(torch.load(path, map_location=T.DEVICE, weights_only=True))
            log(f"  증류 선생 {seed}: 저장본 사용")
        else:
            model = train_big_teacher(fit_frame, seed, epochs, log,
                                      f"kdteacher-{tag}-{seed}", cfg, mult, width, **aug)
            torch.save(model.state_dict(), path)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        models.append(model)
    return models


def train_class_kd(teachers, fit_frame, seed, epochs, log, label, config_name="v4",
                   mono=False, arch="tcn", width=None, se=False, dropout=0.2,
                   weight_decay=1e-4, kd_weight=0.5, temperature=2.0,
                   fms_alpha=0.0, fms_prob=0.5, label_smoothing=0.0, ema=0.0,
                   time_stride=8, dilations=(1, 2, 4), **aug):
    """선생이 **학생과 같은 증강 입력**을 보고 그 자리에서 목표 분포를 낸다.

    기존 증류는 깨끗한 입력에서 미리 뽑은 고정 확률을 썼다. 선생이 자기 학습셋을
    100% 암기하므로(평균 max prob 0.9968, entropy 0.019) 그 목표는 사실상 one-hot이었고
    증류가 label smoothing과 다르지 않았다 — `stereo_mel64_plain`이 -0.0088인 것이
    그 label smoothing 몫이다. 같은 손상 입력을 보여 주면 선생도 확신을 잃고
    **이 손상에서 어떤 클래스가 헷갈리는지**를 알려 준다. 그것이 진짜 dark knowledge다.

    선생은 배포되지 않으므로 100 MMAC 제한을 받지 않는다.
    """
    _, mels, frames = engine.input_shape_of(engine.resolve_config(config_name)[0])
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if mono:
        B.configure(use_hand=False)
        with mono_input_shape((1, mels, frames)):
            model = B.MonoTCN(0, dropout=dropout).to(T.DEVICE)
    else:
        model = build_class_model(arch, (5, mels, frames), dropout=dropout,
                                  se=se, width=width, time_stride=time_stride,
                                  dilations=dilations).to(T.DEVICE)
    loader, generator = augmented_loader(fit_frame, seed, config_name=config_name, **aug)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    log(f"  온라인 증류 선생 {len(teachers)}개, kd={kd_weight} T={temperature} "
        f"fms={fms_alpha} ema={ema}")
    # 가중치 지수이동평균. 배포 비용이 0인데도 마지막 epoch 가중치보다 평평한 지점을
    # 고르는 경우가 많다. 여기서는 EMA 쪽을 배포 가중치로 쓴다.
    averager = ModelEMA(model, ema) if ema > 0.0 else None
    step = 0
    for epoch in range(1, epochs + 1):
        generator.manual_seed(seed * 1000 + epoch)
        model.train()
        total, count, agree = 0.0, 0, 0.0
        for batch in loader:
            features = batch["features"].to(T.DEVICE, non_blocking=True)
            target = batch["class_idx"].to(T.DEVICE, non_blocking=True)
            if fms_alpha > 0.0:
                features = freq_mixstyle(features, fms_alpha, fms_prob)
            student_input = B.to_mono(features) if mono else features
            logits = model(student_input)
            loss = F.cross_entropy(logits, target, label_smoothing=label_smoothing)
            if teachers and kd_weight > 0.0:
                with torch.no_grad():
                    soft = torch.stack([
                        F.softmax(t(features) / temperature, dim=-1) for t in teachers
                    ]).mean(0)
                kd = F.kl_div(F.log_softmax(logits / temperature, dim=-1), soft,
                              reduction="batchmean") * temperature ** 2
                loss = (1 - kd_weight) * loss + kd_weight * kd
                agree += float(soft.max(-1).values.sum())
            total += float(loss.detach()) * len(features)
            count += len(features)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            if averager is not None:
                step += 1
                averager.update(model, step)
        scheduler.step()
        if epoch % 8 == 0 or epoch == epochs:
            log(f"  [{label}] epoch {epoch:02d}/{epochs} loss={total / count:.4f}"
                + (f" 선생 확신 {agree / count:.3f}" if teachers else ""))
    return averager.module if averager is not None else model


def predict_class_kd(model, frame, audio_dir, split, config_name="v4", mono=False):
    loader = plain_loader(frame, audio_dir, split, config_name)
    if mono:
        hand = torch.zeros(len(frame), 0, device=T.DEVICE)
        row_of = {i: n for n, i in enumerate(frame["id"].astype(str))}
        return B.predict(model, loader, hand, row_of)
    model.eval()
    chunks = []
    with torch.inference_mode():
        for batch in loader:
            chunks.append(torch.softmax(model(batch["features"].to(T.DEVICE)), -1).cpu().numpy())
    return np.concatenate(chunks)


def train_student_mt(fit_frame, seed, epochs, log, label, dropout=0.2, weight_decay=1e-4,
                     config_name="v4", se=False, ema_decay=0.999,
                     consistency_weight=1.0, **aug):
    """Mean Teacher. 강한 시야의 학생을 약한 시야의 EMA 선생에 맞춘다.

    기존 증류는 선생이 fit set을 100% 암기해(평균 max prob 0.9968) 정보가 없었다.
    EMA 선생은 학습과 함께 움직이고 약한 시야를 보므로, 목표가 "증강에 흔들리지 않는
    분포"가 된다. 추론 경로·연산량은 바뀌지 않는다(EMA 가중치를 그대로 배포).
    """
    B.configure(use_hand=False)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    shape = student_input_shape(config_name)
    if se:
        student = MonoSETCN(shape, dropout=dropout).to(T.DEVICE)
    else:
        with mono_input_shape(shape):
            student = B.MonoTCN(0, dropout=dropout).to(T.DEVICE)
    ema = ModelEMA(student, ema_decay)
    loader, generator = augmented_loader(fit_frame, seed, config_name=config_name,
                                         two_view=True, **aug)
    optimizer = torch.optim.AdamW(student.parameters(), lr=1.5e-3, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    step = 0
    for epoch in range(1, epochs + 1):
        generator.manual_seed(seed * 1000 + epoch)
        student.train()
        weight = consistency_weight * consistency_ramp(epoch, epochs)
        total, count = 0.0, 0
        for batch in loader:
            x = B.to_mono(batch["features"].to(T.DEVICE, non_blocking=True))
            xw = B.to_mono(batch["weak"].to(T.DEVICE, non_blocking=True))
            y = batch["class_idx"].to(T.DEVICE, non_blocking=True)
            logits = student(x)
            with torch.no_grad():
                soft = F.softmax(ema.module(xw) / Q.DISTILL_T, dim=-1)
            kd = F.kl_div(F.log_softmax(logits / Q.DISTILL_T, dim=-1), soft,
                          reduction="batchmean") * Q.DISTILL_T ** 2
            loss = F.cross_entropy(logits, y) + weight * kd
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
            optimizer.step()
            step += 1
            ema.update(student, step)
            total += float(loss.detach()) * len(x)
            count += len(x)
        scheduler.step()
        if epoch % 8 == 0 or epoch == epochs:
            log(f"  [{label}] epoch {epoch:02d}/{epochs} loss={total / count:.4f} w={weight:.2f}")
    return ema.module


def train_stereo_mt(fit_frame, seed, epochs, log, label, config_name="v4", dropout=0.2,
                    se=False, ema_decay=0.999, consistency_weight=1.0, **aug):
    """StereoTCN 판 Mean Teacher."""
    _, mels, frames = engine.input_shape_of(engine.resolve_config(config_name)[0])
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = StereoTCN((5, mels, frames), dropout=dropout, se=se).to(T.DEVICE)
    ema = ModelEMA(model, ema_decay)
    loader, generator = augmented_loader(fit_frame, seed, config_name=config_name,
                                         two_view=True, **aug)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    step = 0
    for epoch in range(1, epochs + 1):
        generator.manual_seed(seed * 1000 + epoch)
        model.train()
        weight = consistency_weight * consistency_ramp(epoch, epochs)
        total, count = 0.0, 0
        for batch in loader:
            x = batch["features"].to(T.DEVICE, non_blocking=True)
            xw = batch["weak"].to(T.DEVICE, non_blocking=True)
            y = batch["class_idx"].to(T.DEVICE, non_blocking=True)
            logits = model(x)
            with torch.no_grad():
                soft = F.softmax(ema.module(xw) / Q.DISTILL_T, dim=-1)
            kd = F.kl_div(F.log_softmax(logits / Q.DISTILL_T, dim=-1), soft,
                          reduction="batchmean") * Q.DISTILL_T ** 2
            loss = F.cross_entropy(logits, y) + weight * kd
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            step += 1
            ema.update(model, step)
            total += float(loss.detach()) * len(x)
            count += len(x)
        scheduler.step()
        if epoch % 8 == 0 or epoch == epochs:
            log(f"  [{label}] epoch {epoch:02d}/{epochs} loss={total / count:.4f} w={weight:.2f}")
    return ema.module


def predict_stereo_student(model, frame, audio_dir, split, config_name="v4"):
    model.eval()
    from torch.utils.data import DataLoader as _DL
    loader = plain_loader(frame, audio_dir, split, config_name)
    out = []
    with torch.inference_mode():
        for batch in loader:
            out.append(torch.softmax(model(batch["features"].to(T.DEVICE)), -1).cpu().numpy())
    return np.concatenate(out)


def train_direction_aux(fit_frame, seed, epochs, log, label, channels, aux_weight, **aug):
    """방향 전용 모델에 작은 가중치의 클래스 손실을 더해 sound_head도 학습시킨다.

    sound_head(160x8 = 0.00128 MMAC)는 이미 구조 안에 있으므로 추론 연산량은
    사실상 그대로다. v9은 이 머리를 쓰지 않고 버렸다.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = engine.SpatialCNN(5, channels, 1, None).to(T.DEVICE)
    loader, generator = augmented_loader(fit_frame, seed, **aug)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    az_loss = T.SoftAzimuthCELoss(azimuths=T.AZIMUTHS, sigma=1.2)
    class_loss = torch.nn.CrossEntropyLoss()
    for epoch in range(1, epochs + 1):
        generator.manual_seed(seed * 1000 + epoch)
        model.train()
        total, count = 0.0, 0
        for batch in loader:
            features = batch["features"].to(T.DEVICE, non_blocking=True)
            c, a = model(features)
            loss = az_loss(a, batch["azimuth_idx"].to(T.DEVICE, non_blocking=True)) \
                + aux_weight * class_loss(c, batch["class_idx"].to(T.DEVICE, non_blocking=True))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach()) * len(features)
            count += len(features)
        scheduler.step()
        if epoch % 8 == 0 or epoch == epochs:
            log(f"  [{label}] epoch {epoch:02d}/{epochs} loss={total / count:.4f}")
    return model


def train_v4up(fit_frame, seed, epochs, log, label, **aug):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = Q.V4Up().to(T.DEVICE)
    loader, generator = augmented_loader(fit_frame, seed, **aug)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    az_loss = T.SoftAzimuthCELoss(azimuths=T.AZIMUTHS, sigma=1.2)
    class_loss = torch.nn.CrossEntropyLoss()
    for epoch in range(1, epochs + 1):
        generator.manual_seed(seed * 1000 + epoch)
        model.train()
        total, count = 0.0, 0
        for batch in loader:
            features = batch["features"].to(T.DEVICE, non_blocking=True)
            c, a = model(features)
            loss = class_loss(c, batch["class_idx"].to(T.DEVICE, non_blocking=True)) \
                + az_loss(a, batch["azimuth_idx"].to(T.DEVICE, non_blocking=True))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach()) * len(features)
            count += len(features)
        scheduler.step()
        if epoch % 8 == 0 or epoch == epochs:
            log(f"  [{label}] epoch {epoch:02d}/{epochs} loss={total / count:.4f}")
    return model


# -----------------------------------------------------------------------------
# 실험 정의
# -----------------------------------------------------------------------------
SLIM95 = tuple(int(round(c * 0.95)) for c in T.DEFAULT_CHANNELS)
SLIM94 = tuple(int(round(c * 0.94)) for c in T.DEFAULT_CHANNELS)
# 프레임별 판정 모델은 시간축을 끝까지 줄이지 않아 같은 폭에서 더 비싸다.
SLIM82 = tuple(int(round(c * 0.82)) for c in T.DEFAULT_CHANNELS)
# GCC-PHAT가 방위각을 직접 주면 방향 분기를 줄여 예산을 클래스로 옮길 수 있다.
SLIM50 = tuple(int(round(c * 0.50)) for c in T.DEFAULT_CHANNELS)
# 좌우반전 TTA는 순전파가 2회라 연산량이 2배다. 폭 0.75면 2회 합이 38.97 MMAC로
# 지금의 폭 0.95 단일 순전파(29.24)보다 9.7 MMAC 비싸고, 클래스 3구성원이 들어간다.
SLIM75 = tuple(int(round(c * 0.75)) for c in T.DEFAULT_CHANNELS)
SLIM35 = tuple(int(round(c * 0.35)) for c in T.DEFAULT_CHANNELS)

EXPERIMENTS = {
    # 학생 B(클래스)만 바꾼다
    "student_noise": dict(kind="student", epochs=48,
                          aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0))),
    # 1순위: 합성 잔향 증강 (c2 위에 한 가지만 추가)
    "student_noise_reverb": dict(kind="student", epochs=48,
                                 aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0),
                                          reverb_prob=0.5, rt60_range=(0.15, 0.6),
                                          drr_range=(0.0, 15.0))),
    "student_reverb": dict(kind="student", epochs=48,
                           aug=dict(reverb_prob=0.5, rt60_range=(0.15, 0.6),
                                    drr_range=(0.0, 15.0))),
    # 2순위: 정규화 강도
    "student_noise_do3": dict(kind="student", epochs=48, dropout=0.3,
                              aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0))),
    "student_noise_wd3": dict(kind="student", epochs=48, weight_decay=1e-3,
                              aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0))),
    # 2순위: 클래스 모델 해상도. 선생은 mel64 그대로 두고 학생 입력만 바꾼다.
    # 3순위: V4Up 교체. 학생이 mel128 모노이므로 교체 모델은 mel64 스테레오로 둔다
    # (입력 채널·해상도 두 축에서 모두 달라진다).
    # 클래스 구조 실험: SE 채널 어텐션
    "stereo_se": dict(kind="stereo_student", epochs=48, config_name="v4", se=True, aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0))),
    "student_mel128_se": dict(kind="student", epochs=48, config_name="v4+mel128",
                              se=True, aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0))),
    "stereo_mel64": dict(kind="stereo_student", epochs=48, config_name="v4",
                         aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0))),
    "stereo_mel64_plain": dict(kind="stereo_student", epochs=48, config_name="v4",
                               distill=False,
                               aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0))),
    "student_mel128": dict(kind="student", epochs=48, config_name="v4+mel128",
                           aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0))),
    # C1a: 학생 입력만 전력 평균으로 바꾼다. 선생의 입력·가중치·KD는 그대로다.
    "student_mel128_power": dict(kind="student", epochs=48, config_name="v4+mel128",
                                 mono_mode="power",
                                 aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0))),
    # C2: 입력·KD·본체를 유지하고 클래스별 시간 attention만 분리한다.
    "student_mel128_classattn": dict(kind="student", epochs=48, config_name="v4+mel128",
                                     class_attention=True,
                                     aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0))),
    "student_mel96": dict(kind="student", epochs=48, config_name="v4+mel96",
                          aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0))),
    "student_noise_eq": dict(kind="student", epochs=48,
                             aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0),
                                      eq_prob=0.5, eq_depth_db=4.0)),
    "student_eq": dict(kind="student", epochs=48, aug=dict(eq_prob=0.5, eq_depth_db=4.0)),
    "student_noise_hetero": dict(kind="student", epochs=48, stereo_teacher="v4up_eq",
                                 aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0))),
    "student_hetero": dict(kind="student", epochs=48, stereo_teacher="v4up_eq", aug={}),
    "student_noise_teachers": dict(kind="student", epochs=48, teacher_epochs=24,
                                   noisy_teachers=True,
                                   aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0))),
    "student_noise_96ep": dict(kind="student", epochs=96,
                               aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0))),
    "student_noise_mixup": dict(kind="student", epochs=48, mixup_alpha=0.4,
                                aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0))),
    "student_noise_born": dict(kind="student", epochs=48, mono_teacher="student_noise",
                               aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0))),
    # 방향 전용만 바꾼다 (기준은 direction-roll)
    "direction_roll_eq": dict(kind="direction", epochs=48, channels=SLIM95,
                              aug=dict(roll=True, eq_prob=0.5, eq_depth_db=4.0)),
    "direction_aux02": dict(kind="direction_aux", epochs=48, channels=SLIM95,
                            aux_weight=0.2, aug=dict(roll=True)),
    "direction_aux05": dict(kind="direction_aux", epochs=48, channels=SLIM95,
                            aux_weight=0.5, aug=dict(roll=True)),
    # stress test에서 방향 모델이 잡음에 크게 약한 것이 드러나 추가한 실험
    "direction_roll_noise": dict(kind="direction", epochs=96, channels=SLIM95,
                                 aug=dict(roll=True, noise_prob=0.5,
                                          snr_range=(10.0, 30.0))),
    # 격자 크기를 유지한 채 주파수/시간 해상도만 바꾼다. 연산량은 거의 그대로다.
    # 오차가 몰린 외곽 각도(+-55/65/80, 격자 간격 10~15도)는 ITD가 포화하는 측면
    # 방향이라 스펙트럼 단서로 갈라야 한다. 64 mel로는 노치 분해가 어렵다는 가설.
    "direction_mel96": dict(kind="direction", epochs=96, channels=SLIM95,
                            config_name="v4+mel96", aug=dict(roll=True)),
    "direction_mel128": dict(kind="direction", epochs=96, channels=SLIM95,
                             config_name="v4+mel128", aug=dict(roll=True)),
    # stress 진단: 로컬 clean과 Public의 격차 0.119가 SNR 15 dB 잡음 조건과 거의 일치하고,
    # 그 격차가 전부 방위각에서 난다(클래스 -0.84%p, 방향 ±5° -16.3%p).
    # c7의 방향 모델은 time-roll만 받았고 잡음 증강이 없다. 그 구멍을 메운다.
    "direction_mel128_noise": dict(kind="direction", epochs=96, channels=SLIM95,
                                   config_name="v4+mel128",
                                   aug=dict(roll=True, noise_prob=0.5,
                                            snr_range=(10.0, 30.0))),
    # c8 위에 HRTF 교란을 더한다. c8이 회수한 것은 예측의 25%뿐이라 남은 격차(0.108)의
    # 상당 부분이 미학습 HRTF일 것으로 본다. 0도에서 교란이 0이라 라벨은 깨지지 않는다.
    # 구조 실험: c8 레시피 고정, pooling만 바꾼다
    "direction_fk4": dict(kind="direction", epochs=96, channels=SLIM95,
                          config_name="v4+mel128", freq_keep=4, aug=dict(roll=True, noise_prob=0.5, snr_range=(10.0, 30.0))),
    "direction_attn": dict(kind="direction", epochs=96, channels=SLIM95,
                           config_name="v4+mel128", arch="attn", freq_keep=4, aug=dict(roll=True, noise_prob=0.5, snr_range=(10.0, 30.0))),
    "direction_attnse": dict(kind="direction", epochs=96, channels=SLIM95,
                             config_name="v4+mel128", arch="attnse", freq_keep=4, aug=dict(roll=True, noise_prob=0.5, snr_range=(10.0, 30.0))),
    "direction_attn_fk8": dict(kind="direction", epochs=96, channels=SLIM95,
                               config_name="v4+mel128", arch="attn", freq_keep=8, aug=dict(roll=True, noise_prob=0.5, snr_range=(10.0, 30.0))),
    "direction_hrtf": dict(kind="direction", epochs=96, channels=SLIM95,
                           config_name="v4+mel128",
                           aug=dict(roll=True, noise_prob=0.5, snr_range=(10.0, 30.0),
                                    hrtf_prob=0.5, itd_scale=(0.90, 1.10),
                                    ild_depth_db=3.0)),
    "direction_hrtf_strong": dict(kind="direction", epochs=96, channels=SLIM95,
                                  config_name="v4+mel128",
                                  aug=dict(roll=True, noise_prob=0.5, snr_range=(10.0, 30.0),
                                           hrtf_prob=0.5, itd_scale=(0.85, 1.15),
                                           ild_depth_db=6.0)),
    "direction_mel128_noise_hard": dict(kind="direction", epochs=96, channels=SLIM95,
                                        config_name="v4+mel128",
                                        aug=dict(roll=True, noise_prob=0.7,
                                                 snr_range=(5.0, 25.0))),
    # 학습 목표를 디코딩 목표와 맞춘다. 순수 tolerance 손실과 soft-CE 절반씩 섞은 것.
    "direction_hit": dict(kind="direction", epochs=96, channels=SLIM95,
                          azimuth_loss="tolerance", aug=dict(roll=True)),
    "direction_hitmix": dict(kind="direction", epochs=96, channels=SLIM95,
                             azimuth_loss="mixed", aug=dict(roll=True)),
    "direction_roll_144ep": dict(kind="direction", epochs=144, channels=SLIM95,
                                 aug=dict(roll=True)),
    "direction_roll_96ep": dict(kind="direction", epochs=96, channels=SLIM95,
                                aug=dict(roll=True)),
    "direction_roll_s29": dict(kind="direction", epochs=48, channels=SLIM95,
                               seed_shift=12, aug=dict(roll=True)),
    # V4Up만 바꾼다
    "v4up_roll": dict(kind="v4up", epochs=48, aug=dict(roll=True)),
    # 세 모델 중 V4Up만 아직 잡음 증강을 받지 않았다. 다중작업이라 방향 머리가
    # 상할 수 있으므로 clean OOF뿐 아니라 stress test로 방향 머리를 함께 확인한다.
    "v4up_noise": dict(kind="v4up", epochs=48,
                       aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0))),
    # ------------------------------------------------------------------
    # c11: 구조적 배경 간섭 증강. 합성 색 잡음은 정상 신호라 실제 배경 "녹음"과
    # 성격이 다르다. c8이 회수한 것이 예측의 25%뿐이었던 이유가 손상 종류의
    # 불일치라고 보고, train 클립 자체를 10~30 dB 낮게 섞어 비정상 간섭을 만든다.
    # 세 구성원 모두 c8 레시피를 그대로 두고 interf_prob 하나만 추가한다.
    "direction_interf": dict(kind="direction", epochs=96, channels=SLIM95,
                             config_name="v4+mel128",
                             aug=dict(roll=True, noise_prob=0.5, snr_range=(10.0, 30.0),
                                      interf_prob=0.5, interf_snr=(10.0, 30.0))),
    "student_interf": dict(kind="student", epochs=48, config_name="v4+mel128",
                           aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0),
                                    interf_prob=0.5, interf_snr=(10.0, 30.0))),
    "stereo_interf": dict(kind="stereo_student", epochs=48, config_name="v4",
                          aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0),
                                   interf_prob=0.5, interf_snr=(10.0, 30.0))),
    # ------------------------------------------------------------------
    # c12: 큰 선생으로 증류 교체. 현재 선생 3개(MonoTCN mel64, 24ep, 무증강)의
    # 앙상블 정확도는 fold 0에서 87.667%로, 학생 단독(87.08%)과 거의 같다.
    # 학생이 선생보다 잘 배울 수 없으므로 클래스 분기가 여기서 막혀 있다.
    # 선생은 배포되지 않으므로 100 MMAC 제한을 받지 않는다. 폭 2배 StereoTCN을
    # mel128 5채널 입력으로 학습해 soft label을 만든다.
    "student_bigT": dict(kind="student", epochs=48, config_name="v4+mel128",
                         big_teachers=True, teacher_epochs=64,
                         teacher_config="v4+mel128", teacher_width_mult=2.0,
                         teacher_width=256, teacher_seeds=(0, 1000),
                         teacher_aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0),
                                          interf_prob=0.5, interf_snr=(10.0, 30.0)),
                         aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0),
                                  interf_prob=0.5, interf_snr=(10.0, 30.0))),
    "stereo_bigT": dict(kind="stereo_student", epochs=48, config_name="v4",
                        big_teachers=True, teacher_epochs=64,
                        teacher_config="v4+mel128", teacher_width_mult=2.0,
                        teacher_width=256, teacher_seeds=(0, 1000),
                        teacher_aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0),
                                         interf_prob=0.5, interf_snr=(10.0, 30.0)),
                        aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0),
                                 interf_prob=0.5, interf_snr=(10.0, 30.0))),
    # ------------------------------------------------------------------
    # c12: Mean Teacher 일관성 학습. 기존 증류 선생은 fit set을 100% 암기해
    # (평균 max prob 0.9968, entropy 0.019) 사실상 label smoothing이었다.
    # EMA 선생이 약한 시야에 대해 내는 분포를 강한 시야의 목표로 바꾼다.
    # 배포 가중치는 EMA 쪽이고 구조가 같으므로 연산량은 c8과 동일하다.
    "student_mt": dict(kind="student_mt", epochs=48, config_name="v4+mel128",
                       aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0))),
    "stereo_mt": dict(kind="stereo_mt", epochs=48, config_name="v4",
                      aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0))),
    "direction_mt": dict(kind="direction_mt", epochs=96, channels=SLIM95,
                         config_name="v4+mel128",
                         aug=dict(roll=True, noise_prob=0.5, snr_range=(10.0, 30.0))),
    # c11b: 간섭을 확산장으로. c11의 점음원 간섭은 방향 과제에 라벨 잡음이라
    # clean ±5°가 1.67%p 떨어졌다. 좌우 독립 잔향으로 방향 단서를 지우면
    # 비정상 스펙트럼만 남는다.
    "direction_interf2": dict(kind="direction", epochs=96, channels=SLIM95,
                              config_name="v4+mel128",
                              aug=dict(roll=True, noise_prob=0.5, snr_range=(10.0, 30.0),
                                       interf_prob=0.5, interf_snr=(10.0, 30.0),
                                       interf_diffuse=True)),
    # c14: 두 통과 축을 한 모델에 합친다. 간섭 증강(+0.117%p 단독)과 Mean Teacher
    # (+0.258%p 단독)는 서로 다른 기전이라 쌓일 여지가 있다.
    "student_mt_interf": dict(kind="student_mt", epochs=48, config_name="v4+mel128",
                              aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0),
                                       interf_prob=0.5, interf_snr=(10.0, 30.0))),
    "stereo_mt_interf": dict(kind="stereo_mt", epochs=48, config_name="v4",
                             aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0),
                                      interf_prob=0.5, interf_snr=(10.0, 30.0))),
    "direction_mt_interf2": dict(kind="direction_mt", epochs=96, channels=SLIM95,
                                 config_name="v4+mel128",
                                 aug=dict(roll=True, noise_prob=0.5, snr_range=(10.0, 30.0),
                                          interf_prob=0.5, interf_snr=(10.0, 30.0),
                                          interf_diffuse=True)),
    # c15: 같은 (클래스, 방위각) 칸 안에서 클립을 섞는다. 라벨이 정확히 보존되면서
    # 새 음원이 생긴다. 지금까지의 증강은 전부 채널 손상이었고 음원 정체는 그대로였다.
    "student_mix": dict(kind="student", epochs=48, config_name="v4+mel128",
                        aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0),
                                 mix_prob=0.5, mix_lambda=(0.35, 0.65))),
    "stereo_mix": dict(kind="stereo_student", epochs=48, config_name="v4",
                       aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0),
                                mix_prob=0.5, mix_lambda=(0.35, 0.65))),
    "direction_mix": dict(kind="direction", epochs=96, channels=SLIM95,
                          config_name="v4+mel128",
                          aug=dict(roll=True, noise_prob=0.5, snr_range=(10.0, 30.0),
                                   mix_prob=0.5, mix_lambda=(0.35, 0.65))),
    # c17: 후보 A의 방향(freq_keep=4)에 확산 간섭 증강을 더한다. 두 변경은
    # pooling과 증강이라 기전이 달라 쌓일 여지가 있다(하위20% 각각 +0.0031, +0.0026).
    "direction_fk4_interf2": dict(kind="direction", epochs=96, channels=SLIM95,
                                  config_name="v4+mel128", freq_keep=4,
                                  aug=dict(roll=True, noise_prob=0.5, snr_range=(10.0, 30.0),
                                           interf_prob=0.5, interf_snr=(10.0, 30.0),
                                           interf_diffuse=True)),
    # c19: 클래스 분기 구조 탐색. 같은 슬롯(36.9 MMAC)에 BC-ResNet 계열을 넣는다.
    # StereoTCN은 주파수를 한 번에 접고 시간 TCN을 태우는 구조라 주파수-시간 상호작용이
    # 얕다. BroadcastBlock은 2D를 유지한 채 시간만 1D로 처리해 같은 예산에서 더 깊다.
    "bcres_mel64": dict(kind="stereo_student", epochs=48, config_name="v4",
                        arch="bcresnet", width=84,
                        aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0))),
    "bcres_mel128": dict(kind="stereo_student", epochs=48, config_name="v4+mel128",
                         arch="bcresnet", width=84,
                         aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0))),
    "bcres_mel64_plain": dict(kind="stereo_student", epochs=48, config_name="v4",
                              arch="bcresnet", width=84, distill=False,
                              aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0))),
    # c20: 프레임별 방위각 판정 + 에너지 가중 로그확률 합. alarm·knock의 각도 손실
    # (10.27%p·7.87%p)이 시간 평균 pooling에서 온다는 오차 분해에 대응한다.
    "direction_frame": dict(kind="direction", epochs=96, channels=SLIM82,
                            config_name="v4+mel128", arch="frame", freq_keep=4,
                            aug=dict(roll=True, noise_prob=0.5, snr_range=(10.0, 30.0))),
    # c21: 고역 선형 주파수 ILD 채널 추가. 외곽 각도(+-55/65/80)의 ±5°가 89.10%로
    # 중앙 19각도 97.13%보다 8%p 낮다. 그 구간은 ITD가 포화해 HRTF 노치로 갈라야 하는데
    # mel은 7 kHz에서 대역폭 500 Hz라 노치를 뭉갠다. 2~7.8 kHz를 31.25 Hz 간격
    # 선형 축으로 본 ILD를 6번째 채널로 붙인다. 전처리이므로 stem 입력만 늘어난다.
    "direction_linild": dict(kind="direction", epochs=96, channels=SLIM95,
                             config_name="v4+mel128",
                             aug=dict(roll=True, noise_prob=0.5, snr_range=(10.0, 30.0),
                                      linear_ild=True)),
    # c22: 지금까지 방향 최고인 시간어텐션+4밴드(direction_attn) 위에 고역 선형 ILD를
    # 얹는다. attn은 외곽 6각도를 89.10 -> 90.04%로 올렸고 선형 ILD는 바로 그 구간의
    # 노치를 겨냥하므로 기전이 겹치지 않는다.
    "direction_attn_linild": dict(kind="direction", epochs=96, channels=SLIM95,
                                  config_name="v4+mel128", arch="attn", freq_keep=4,
                                  aug=dict(roll=True, noise_prob=0.5, snr_range=(10.0, 30.0),
                                           linear_ild=True)),
    # c23: GCC-PHAT 지연 맵을 6번째 채널로. 전처리라 연산량 제한 밖이고, 첨두 위치가
    # 방위각과 거의 선형 대응한다(-80도 32번 빈, 0도 64번, +80도 97번). 기존 입력의
    # 위상 정보는 mel 대역 평균 cos/sin(IPD)라 지연이 번져 있다.
    "direction_gcc": dict(kind="direction", epochs=96, channels=SLIM95,
                          config_name="v4+mel128", arch="attn", freq_keep=4,
                          aug=dict(roll=True, noise_prob=0.5, snr_range=(10.0, 30.0),
                                   gcc_phat=True)),
    # c24: 같은 입력으로 방향 분기를 절반·1/3 폭으로 줄인다. 기존 10 MMAC 실험은
    # GCC 없이 ±5°가 1.44%p 떨어졌다. GCC가 그 손실을 메우면 남는 예산을
    # 클래스(병목 5배)로 옮길 수 있다.
    "direction_gcc_half": dict(kind="direction", epochs=96, channels=SLIM50,
                               config_name="v4+mel128", arch="attn", freq_keep=4,
                               aug=dict(roll=True, noise_prob=0.5, snr_range=(10.0, 30.0),
                                        gcc_phat=True)),
    "direction_gcc_tiny": dict(kind="direction", epochs=96, channels=SLIM35,
                               config_name="v4+mel128", arch="attn", freq_keep=4,
                               aug=dict(roll=True, noise_prob=0.5, snr_range=(10.0, 30.0),
                                        gcc_phat=True)),
    # c25: GCC-PHAT로 방향 예산이 남으면 넣을 세 번째 클래스 구성원.
    # 기존 둘(모노 mel128 MonoTCN, 스테레오 mel64 StereoTCN)과 겹치지 않는
    # 스테레오 mel128 조합이다. 폭은 남는 예산에 맞춰 70%로 줄였다(19.54 MMAC).
    "stereo_mel128_third": dict(kind="stereo_student", epochs=48,
                                config_name="v4+mel128", width=70,
                                aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0))),
    # c26: 방향 예산을 건드리지 않는 4모델 구성. 클래스 3개를 작게 나눠 다양성을 산다.
    # 19.5 MMAC짜리 스테레오 mel128이 36.9 MMAC짜리 스테레오 mel64와 단독 성능이
    # 거의 같다(87.633% 대 87.875%). 클래스 분기는 크기보다 다양성이 남는 축이다.
    # 32.4160 + 19.8894 + 17.1973 + 29.2393 = 98.742 MMAC
    "stereo_mel64_slim": dict(kind="stereo_student", epochs=48, config_name="v4", width=70,
                              aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0))),
    "stereo_mel128_slim": dict(kind="stereo_student", epochs=48, config_name="v4+mel128",
                               width=65,
                               aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0))),
    "v4up_eq": dict(kind="v4up", epochs=48, aug=dict(eq_prob=0.5, eq_depth_db=4.0)),
    # ------------------------------------------------------------------
    # c33: 학습 길이. 리더보드 1위 0.79666 대 우리 0.76890은 4.7σ로 잡음이 아니다.
    # 우리 쪽에서 가장 표준에서 벗어난 것은 **48 epoch**이다. 방향은 자체 데이터로도
    # 96 -> 144에서 ±5°가 올랐고(93.625 -> 93.958), 지금까지의 증강 평가가 전부
    # 이 짧은 일정에서만 이뤄졌다. c27 구성원의 설정을 그대로 두고 길이만 4배로 둔다.
    # ------------------------------------------------------------------
    # c34: 예산 재배분. 오늘 로컬 클래스 정확도를 88.7~92.5%로 4%p 흔들었는데 Public은
    # 전혀 반응하지 않았다(c29~c33). 반면 Public을 실제로 움직인 두 번은 둘 다 방향이었다
    # (c8 +0.0112, c27 +0.0044). **클래스는 test에서 병목이 아니다**로 보고 예산을 뒤집는다.
    # 방향 폭 1.10 + 좌우반전 TTA = 78.40 MMAC (지금의 2.7배), 클래스는 17.20 MMAC 하나.
    "direction_w110_288ep": dict(kind="direction", epochs=288,
                                 channels=tuple(int(round(c * 1.10)) for c in T.DEFAULT_CHANNELS),
                                 config_name="v4+mel128", arch="attn", freq_keep=4,
                                 aug=dict(roll=True, noise_prob=0.5, snr_range=(10.0, 30.0))),
    "stereo_mel128_slim_192ep": dict(kind="stereo_student", epochs=192,
                                     config_name="v4+mel128", width=65,
                                     aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0))),
    "student_mel128_192ep": dict(kind="student", epochs=192, config_name="v4+mel128",
                                 aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0))),
    "stereo_mel64_192ep": dict(kind="stereo_student", epochs=192, config_name="v4",
                               aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0))),
    "direction_attn_288ep": dict(kind="direction", epochs=288, channels=SLIM95,
                                 config_name="v4+mel128", arch="attn", freq_keep=4,
                                 aug=dict(roll=True, noise_prob=0.5, snr_range=(10.0, 30.0))),
    # ------------------------------------------------------------------
    # c29: 클래스 분기 재설계. 오차 분해상 클래스가 5배 병목인데 지금까지의 클래스
    # 변경은 Public에 6전 0승이었다. 원인 셋을 각각 겨냥한다.
    #  (1) 증류가 고장나 있었다 — 선생 예측을 깨끗한 입력에서 미리 뽑아 one-hot이었다.
    #      같은 증강 입력을 보는 온라인 증류로 바꾼다.
    #  (2) 지금까지의 증강은 전부 채널 손상이고 음원 정체는 그대로였다. 속도 교란은
    #      음색을 바꿔 새 원천 음원을 만든다. 격차의 원인이 미학습 음원이라는 진단에 맞는다.
    #  (3) 밴드별 절대 스펙트럼 색에 기대는 것을 Freq-MixStyle로 막는다.
    # 공통 기반은 스테레오 mel128 70% 폭(19.54 MMAC). 단독 87.958%로 mel64 전폭
    # (36.93 MMAC, 88.042%)과 같은 성능을 절반 예산에 낸다.
    "k_base": dict(kind="class_kd", epochs=48, config_name="v4+mel128", width=70,
                   kd_weight=0.0, label_smoothing=0.05,
                   aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0))),
    "k_kd": dict(kind="class_kd", epochs=48, config_name="v4+mel128", width=70,
                 kd_weight=0.5, temperature=2.0,
                 teacher_config="v4+mel128", teacher_width_mult=2.0, teacher_width=256,
                 teacher_epochs=48, teacher_seeds=(0,),
                 teacher_aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0)),
                 aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0))),
    "k_speed": dict(kind="class_kd", epochs=48, config_name="v4+mel128", width=70,
                    kd_weight=0.0, label_smoothing=0.05,
                    aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0),
                             speed_prob=0.5, speed_range=(0.88, 1.14))),
    "k_fms": dict(kind="class_kd", epochs=48, config_name="v4+mel128", width=70,
                  kd_weight=0.0, label_smoothing=0.05, fms_alpha=0.3, fms_prob=0.5,
                  aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0))),
    "k_kd_speed": dict(kind="class_kd", epochs=48, config_name="v4+mel128", width=70,
                       kd_weight=0.5, temperature=2.0,
                       teacher_config="v4+mel128", teacher_width_mult=2.0,
                       teacher_width=256, teacher_epochs=48, teacher_seeds=(0,),
                       teacher_aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0)),
                       aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0),
                                speed_prob=0.5, speed_range=(0.88, 1.14))),
    # 배포 비용 0짜리 후보: 가중치 EMA. k_base와 학습이 완전히 같고 배포 가중치만 다르다.
    "k_base_ema": dict(kind="class_kd", epochs=48, config_name="v4+mel128", width=70,
                       kd_weight=0.0, label_smoothing=0.05, ema=0.999,
                       aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0))),
    # 속도 교란이 fold 0에서 단독 87.167 -> 89.583%(+2.42%p)를 냈다. 큰 선생(89.500%)보다
    # 높다. 이 축을 넓힌다: 같은 증강의 mel64 짝, 더 센 범위, 주파수 워프 병행, 긴 학습.
    "k_speed64": dict(kind="class_kd", epochs=48, config_name="v4", width=70,
                      kd_weight=0.0, label_smoothing=0.05,
                      aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0),
                               speed_prob=0.5, speed_range=(0.88, 1.14))),
    # mel64 전폭 짝. 지금 클래스 최고 단일(stereo_mel64 88.042%)에 같은 증강을 건다.
    "k_speed_mel64": dict(kind="class_kd", epochs=48, config_name="v4",
                          kd_weight=0.0, label_smoothing=0.05,
                          aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0),
                                   speed_prob=0.5, speed_range=(0.88, 1.14))),
    "k_speed_hard": dict(kind="class_kd", epochs=48, config_name="v4+mel128", width=70,
                         kd_weight=0.0, label_smoothing=0.05,
                         aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0),
                                  speed_prob=0.8, speed_range=(0.80, 1.25))),
    "k_speed_warp": dict(kind="class_kd", epochs=48, config_name="v4+mel128", width=70,
                         kd_weight=0.0, label_smoothing=0.05,
                         aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0),
                                  speed_prob=0.5, speed_range=(0.88, 1.14),
                                  warp_prob=0.5, warp_range=(0.9, 1.11))),
    # fold 0 선별 결과: 시간이동(roll) 단독 +1.96%p, 속도 +2.42%p, 속도+워프 +3.04%p.
    # 세 가지가 모두 "음원 정체/위치 단서를 깨는" 쪽이라 겹치는지 확인한다.
    "k_sw_roll": dict(kind="class_kd", epochs=48, config_name="v4+mel128", width=70,
                      kd_weight=0.0, label_smoothing=0.05,
                      aug=dict(roll=True, noise_prob=0.5, snr_range=(10.0, 30.0),
                               speed_prob=0.5, speed_range=(0.88, 1.14),
                               warp_prob=0.5, warp_range=(0.9, 1.11))),
    # 최종 구성용 짝 — 같은 속도+워프 레시피를 mel64 쪽에 건다(해상도 다양성).
    "k_sw64": dict(kind="class_kd", epochs=48, config_name="v4", width=70,
                   kd_weight=0.0, label_smoothing=0.05,
                   aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0),
                            speed_prob=0.5, speed_range=(0.88, 1.14),
                            warp_prob=0.5, warp_range=(0.9, 1.11))),
    # 방향 TTA 구성(클래스 예산 약 41 MMAC)에 맞는 짝: mel64 70% + 세 증강 전부.
    # c30 모노 대조군: c29 실패에 구조 교란이 섞여 있었다. c27의 클래스쌍은
    # 모노 MonoTCN(mel128) + 스테레오 StereoTCN(mel64)인데 c28·c29는 둘 다 스테레오였고
    # Public 순서가 그대로다(0.76890 > 0.76493 > 0.75714). c27과 **같은 구조·해상도·연산량**
    # 으로 두고 증강 레시피만 바꿔 원인을 가른다. 32.4160 + 36.9328 + 29.2393 = 98.59 MMAC.
    "k_mono_sw": dict(kind="class_kd", epochs=48, config_name="v4+mel128", mono=True,
                      kd_weight=0.0, label_smoothing=0.05,
                      aug=dict(roll=True, noise_prob=0.5, snr_range=(10.0, 30.0),
                               speed_prob=0.5, speed_range=(0.88, 1.14),
                               warp_prob=0.5, warp_range=(0.9, 1.11))),
    "k_sw_roll_mel64": dict(kind="class_kd", epochs=48, config_name="v4",
                            kd_weight=0.0, label_smoothing=0.05,
                            aug=dict(roll=True, noise_prob=0.5, snr_range=(10.0, 30.0),
                                     speed_prob=0.5, speed_range=(0.88, 1.14),
                                     warp_prob=0.5, warp_range=(0.9, 1.11))),
    "k_sw_roll64": dict(kind="class_kd", epochs=48, config_name="v4", width=70,
                        kd_weight=0.0, label_smoothing=0.05,
                        aug=dict(roll=True, noise_prob=0.5, snr_range=(10.0, 30.0),
                                 speed_prob=0.5, speed_range=(0.88, 1.14),
                                 warp_prob=0.5, warp_range=(0.9, 1.11))),
    "k_sw_mel64": dict(kind="class_kd", epochs=48, config_name="v4",
                       kd_weight=0.0, label_smoothing=0.05,
                       aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0),
                                speed_prob=0.5, speed_range=(0.88, 1.14),
                                warp_prob=0.5, warp_range=(0.9, 1.11))),
    "k_speed96": dict(kind="class_kd", epochs=96, config_name="v4+mel128", width=70,
                      kd_weight=0.0, label_smoothing=0.05,
                      aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0),
                               speed_prob=0.5, speed_range=(0.88, 1.14))),
    # mel128에서 기존 마스크는 주파수 8칸(전체의 6%)뿐이라 사실상 걸려 있지 않았다.
    "k_speed_mask": dict(kind="class_kd", epochs=48, config_name="v4+mel128", width=70,
                         kd_weight=0.0, label_smoothing=0.05,
                         aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0),
                                  speed_prob=0.5, speed_range=(0.88, 1.14),
                                  mask_time=25, mask_freq=24, mask_count=2)),
    "k_speed_ema": dict(kind="class_kd", epochs=48, config_name="v4+mel128", width=70,
                        kd_weight=0.0, label_smoothing=0.05, ema=0.999,
                        aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0),
                                 speed_prob=0.5, speed_range=(0.88, 1.14))),
    # 시간 해상도 재배분. mel128 입력에서 지금 구조는 시간을 8배 줄여 프레임 하나가
    # 160 ms다. 발소리(1~2회/s)·두드림의 개별 충격과 간격이 그 안에서 뭉개진다.
    # 주파수 축소는 그대로 두고 시간만 4배로 남긴 뒤, 늘어난 비용을 폭으로 되돌린다.
    "k_time": dict(kind="class_kd", epochs=48, config_name="v4+mel128", width=62,
                   time_stride=4, dilations=(1, 2, 4, 8),
                   kd_weight=0.0, label_smoothing=0.05,
                   aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0))),
    "k_roll": dict(kind="class_kd", epochs=48, config_name="v4+mel128", width=70,
                   kd_weight=0.0, label_smoothing=0.05,
                   aug=dict(roll=True, noise_prob=0.5, snr_range=(10.0, 30.0))),
    "k_warp": dict(kind="class_kd", epochs=48, config_name="v4+mel128", width=70,
                   kd_weight=0.0, label_smoothing=0.05,
                   aug=dict(noise_prob=0.5, snr_range=(10.0, 30.0),
                            warp_prob=0.5, warp_range=(0.88, 1.14))),
    # c29 방향: 좌우반전 TTA용 좁은 폭. TTA 자체는 학습과 무관하지만(저장된
    # direction_attn에 걸어 보니 ±5° 95.933 -> 96.633, 외곽6 90.04 -> 91.46),
    # 순전파가 2배라 폭을 줄여 예산을 맞춰야 한다. 0.95 -> 0.75에서 잃는 양을 잰다.
    "direction_attn_w75": dict(kind="direction", epochs=96, channels=SLIM75,
                               config_name="v4+mel128", arch="attn", freq_keep=4,
                               aug=dict(roll=True, noise_prob=0.5, snr_range=(10.0, 30.0))),
    "direction_attn_w80": dict(kind="direction", epochs=96,
                               channels=tuple(int(round(c * 0.80)) for c in T.DEFAULT_CHANNELS),
                               config_name="v4+mel128", arch="attn", freq_keep=4,
                               aug=dict(roll=True, noise_prob=0.5, snr_range=(10.0, 30.0))),
    # ------------------------------------------------------------------
    # D2: 시간 해상도. 계획서 §7.
    # 현재 stem(2,2) + 블록 (2,2) 3회 = 총 stride 16이라 hop320(20ms)·101프레임이
    # 약 7프레임(출력 간격 ≈320ms)으로 줄어든다. 마지막 시간 stride만 2->1로 두면
    # 13프레임(≈160ms)이 된다. 짧은 knock의 유효 구간 보존이 가설이다.
    # (수용영역 크기와는 구분한다. 바뀌는 것은 출력 시간 간격이다.)
    #
    # 폭 0.94는 Conv2d/Linear 기준 <100 MMAC 안에서 이 격자의 최대 폭이다
    # (c27 클래스쌍 69.348768 + stride8 방향 29.969400 = 99.318168).
    # 대조군은 **같은 폭 0.94의 stride16**이다. 폭과 stride를 함께 바꾸면
    # 두 요소가 섞이므로, stride 효과를 분리하려면 동일폭 대조가 필요하다.
    # 입력·loss·freq_keep=4·attention·96ep·증강은 direction_attn과 같게 고정한다.
    # ------------------------------------------------------------------
    "r80_d2_t16_control": dict(kind="direction", epochs=96, channels=SLIM94,
                               config_name="v4+mel128", arch="attn", freq_keep=4,
                               time_stride=16,
                               aug=dict(roll=True, noise_prob=0.5, snr_range=(10.0, 30.0))),
    "r80_d2_t8": dict(kind="direction", epochs=96, channels=SLIM94,
                      config_name="v4+mel128", arch="attn", freq_keep=4,
                      time_stride=8,
                      aug=dict(roll=True, noise_prob=0.5, snr_range=(10.0, 30.0))),
    # T0-4 (계획서 §6.4): direction_attn_w80의 깊은 복사에서 epochs만 288로 바꾼다.
    # 근거는 T0-1의 확인된 Public 0.77036(c27 0.76890 대비 +0.00146)이다 — 방향
    # 학습 일정 96->288ep가 Public에서 실제로 작동했고, label이 c27과 동일했으므로
    # 그 이득은 방향 분기에서 나왔다. w80 TTA는 같은 폭에서 로컬 +0.002721
    # (95% [+0.0016, +0.0038])이다. 두 요소를 결합하되 **효과가 독립이라고 가정하지 않는다**.
    # cosine T_max=epochs도 함께 바뀌므로 "학습 일정" 비교다(순수 epoch 효과가 아니다).
    "direction_attn_w80_288ep": dict(kind="direction", epochs=288,
                                     channels=tuple(int(round(c * 0.80))
                                                    for c in T.DEFAULT_CHANNELS),
                                     config_name="v4+mel128", arch="attn", freq_keep=4,
                                     aug=dict(roll=True, noise_prob=0.5,
                                              snr_range=(10.0, 30.0))),
    # ------------------------------------------------------------------
    # D1: 위상 신뢰도 입력 (계획서 §8). 구조·폭0.95·stride16·96ep·증강을 c27의
    # direction_attn과 **완전히 같게** 두고 입력 채널 의미만 바꾼다.
    # 기존 cos/sin IPD는 |C|로 나눠 길이가 항상 1이라, 위상이 무너진 대역과
    # 또렷한 대역이 구별되지 않는다. 좌우 에너지 기하평균으로 나누면 길이가
    # 대역 내 복소 일관성 rho가 된다. rho는 SNR도 직접음 정답도 아니다.
    # d1b -> d1a 순. d1b는 shape가 기존과 같아 잘못 연결해도 돌아가므로
    # r80_features.verify_against_baseline과 plain_loader의 캐시 우회로 막는다.
    # ------------------------------------------------------------------
    "r80_d1b_weighted_phase": dict(kind="direction", epochs=96, channels=SLIM95,
                                   config_name="v4+mel128", arch="attn", freq_keep=4,
                                   feature_variant="d1b",
                                   aug=dict(roll=True, noise_prob=0.5,
                                            snr_range=(10.0, 30.0))),
    "r80_d1a_coherence": dict(kind="direction", epochs=96, channels=SLIM95,
                              config_name="v4+mel128", arch="attn", freq_keep=4,
                              feature_variant="d1a",
                              aug=dict(roll=True, noise_prob=0.5,
                                       snr_range=(10.0, 30.0))),
    # 학습 일정 연장 2단계. c27 -> T0-1(96->288ep)이 Public +0.00146으로 **유일하게
    # 확인된 방향 축**이라 같은 축이 더 가는지 본다. 추론 비용은 0이다(모델 크기 동일).
    # 로그선형이면 288->576은 96->288보다 작은 이득이어야 하고, 과적합이면 음수다.
    # c33에서 클래스 48->192ep가 크게 실패했으므로 "길면 좋다"의 일반화는 아니다.
    # cosine T_max도 함께 바뀌므로 순수 epoch 효과가 아니라 학습 일정 비교다.
    "direction_attn_576ep": dict(kind="direction", epochs=576, channels=SLIM95,
                                 config_name="v4+mel128", arch="attn", freq_keep=4,
                                 aug=dict(roll=True, noise_prob=0.5,
                                          snr_range=(10.0, 30.0))),
    # 학습 일정 연장 3단계. 96->288 +0.003070, 288->576 +0.002714로 아직 포화가
    # 안 보여 어디서 꺾이는지 본다. 이것도 추론 비용 0이다.
    # 음수가 나오면 576이 정점이라는 뜻이고, 그 자체가 필요한 정보다.
    "direction_attn_1152ep": dict(kind="direction", epochs=1152, channels=SLIM95,
                                  config_name="v4+mel128", arch="attn", freq_keep=4,
                                  aug=dict(roll=True, noise_prob=0.5,
                                           snr_range=(10.0, 30.0))),
    # 같은 대칭을 학습 안에서 강제해 추론 1회로 TTA 이득을 가져올 수 있는지.
    "direction_sym": dict(kind="direction", epochs=96, channels=SLIM95, sym_weight=1.0,
                          config_name="v4+mel128", arch="attn", freq_keep=4,
                          aug=dict(roll=True, noise_prob=0.5, snr_range=(10.0, 30.0))),
    # 대칭 학습 + 확산 늦은잔향. 둘 다 배포 비용 0이고 기전이 다르다
    # (전자는 좌우 등변성, 후자는 잔향 강건성). fold 0에서 각각 +0.42%p, +0.17%p.
    "direction_sym_dfr": dict(kind="direction", epochs=96, channels=SLIM95, sym_weight=1.0,
                              config_name="v4+mel128", arch="attn", freq_keep=4,
                              aug=dict(roll=True, noise_prob=0.5, snr_range=(10.0, 30.0),
                                       dfr_prob=0.5, dfr_rt60=(0.15, 0.55),
                                       dfr_drr=(5.0, 18.0))),
    # ------------------------------------------------------------------
    # c29 방향: 확산 늦은잔향. 방향 모델이 겪은 손상은 정상 색잡음(c8)뿐이다.
    # 실제 늦은 잔향은 확산장이라 양이 상관이 0에 가깝고 IPD·ILD를 흐린다.
    # `apply_reverb`는 좌우 같은 RIR이라 꼬리까지 방향 단서를 남겨 이 손상을 못 만든다.
    "direction_dfr": dict(kind="direction", epochs=96, channels=SLIM95,
                          config_name="v4+mel128", arch="attn", freq_keep=4,
                          aug=dict(roll=True, noise_prob=0.5, snr_range=(10.0, 30.0),
                                   dfr_prob=0.5, dfr_rt60=(0.15, 0.55),
                                   dfr_drr=(5.0, 18.0))),
}


# -----------------------------------------------------------------------------
# 방향 하이퍼파라미터 스윕 — 2026-09-23
#
# T06(Public 0.77353)의 방향 모델 `direction_attn_576ep`만 깎는다. 클래스 모델 2개와
# 기하평균 비중 0.55/0.45는 동결이므로 라벨 예측은 T06과 byte-identical하게 남고,
# 바뀌는 것은 azimuth뿐이다. 즉 제출 하나하나가 방향 축의 깨끗한 A/B다.
# 각 후보는 기준에서 **키 하나만** 다르다(bs64만 예외: batch를 바꾸면 LR을 같이
# 재조정하지 않으면 batch 효과와 LR 효과가 섞이므로 sqrt 배율을 함께 적용한다).
#
# seed 후보는 **선택용이 아니다.** 같은 설정을 seed만 바꿔 돌려 로컬 지표의 잡음
# 바닥 sigma_seed를 재고, 다른 후보의 차이가 그보다 큰지 판정하는 데만 쓴다.
# 여러 seed 중 로컬 최고를 고르는 것은 c16에서 이미 실패한 선택 편향이다.
# -----------------------------------------------------------------------------
DIRECTION_HP_BASE = "direction_attn_576ep"
DIRECTION_HP_SEEDS = {
    "dhp_seed100": dict(seed_shift=100),
    "dhp_seed200": dict(seed_shift=200),
    "dhp_seed300": dict(seed_shift=300),
}
DIRECTION_HP_SWEEP = {
    "dhp_lr1000":   dict(lr=1.0e-3),
    "dhp_lr2200":   dict(lr=2.2e-3),
    "dhp_wd3e4":    dict(weight_decay=3e-4),
    "dhp_wd1e3":    dict(weight_decay=1e-3),
    "dhp_etamin0":  dict(eta_min=0.0),
    "dhp_ema9999":  dict(ema=0.9999),
    "dhp_ep768":    dict(epochs=768),
    "dhp_ep864":    dict(epochs=864),
    "dhp_bs64":     dict(batch_size=64, lr=1.5e-3 * 2 ** 0.5),
    "dhp_sigma09":  dict(soft_sigma=0.9),
    "dhp_drop25":   dict(dropout=0.25),
    # 팀원 h1의 손실을 576ep 기준 위에 얹는다. 기준 대비 손실 하나만 다르다.
    "dhp_hit":      dict(azimuth_loss="soft_hit", hit_weight=1.0),
}
for _name, _override in {**DIRECTION_HP_SEEDS, **DIRECTION_HP_SWEEP}.items():
    if _name in EXPERIMENTS:
        raise RuntimeError(f"스윕 이름이 기존 실험과 충돌한다: {_name}")
    _spec = dict(EXPERIMENTS[DIRECTION_HP_BASE])
    _spec["aug"] = dict(_spec["aug"])
    unknown = set(_override) - {"seed_shift", "lr", "weight_decay", "eta_min",
                                "clip_norm", "soft_sigma", "dropout", "batch_size",
                                "ema", "epochs", "azimuth_loss", "hit_weight"}
    if unknown:
        raise RuntimeError(f"{_name}: 배선되지 않은 키 {unknown}")
    EXPERIMENTS[_name] = {**_spec, **_override}
del _name, _override, _spec


def run_experiment(name: str, folds_to_run):
    spec = EXPERIMENTS[name]
    output = PROJECT_ROOT / "output" / "improve" / name
    output.mkdir(parents=True, exist_ok=True)
    log = make_logger(output / "train.log")
    frame, fold_of = folds()
    kind = spec["kind"]
    shift = spec.get("seed_shift", 0)
    log(f"=== {name} ({kind}) 시작 {time.strftime('%Y-%m-%d %H:%M:%S')} 장치 {T.DEVICE} ===")

    for fold in folds_to_run:
        path = output / f"fold{fold}_pred.npz"
        if path.exists():
            log(f"fold {fold}: 저장 예측 재사용")
            continue
        fit = frame[fold_of != fold].reset_index(drop=True)
        val = frame[fold_of == fold].reset_index(drop=True)
        seed = SEED + fold + shift
        started = time.time()
        log(f"fold {fold}: 학습 {len(fit):,} / 검증 {len(val):,} seed={seed}")
        big_probs = None
        if spec.get("big_teachers"):
            BIGTEACHER_DIR.mkdir(parents=True, exist_ok=True)
            big_probs, _ = big_teacher_probs(fit, fold, log, BIGTEACHER_DIR, spec)
        if kind == "student":
            teachers = (noisy_teachers(fit, fold, log, name, output, spec["teacher_epochs"],
                                       **spec["aug"])
                        if spec.get("noisy_teachers") else
                        ([] if big_probs is not None else load_teachers(fold)))
            stereo = ([load_stereo_teacher(fold, spec["stereo_teacher"])]
                      if spec.get("stereo_teacher") else [])
            if spec.get("mono_teacher"):
                teachers.append(load_extra_mono_teacher(fold, spec["mono_teacher"]))
            model = train_student(teachers, fit, seed, spec["epochs"], log,
                                  f"{name}-f{fold}", stereo_teachers=stereo,
                                  mixup_alpha=spec.get("mixup_alpha", 0.0),
                                  dropout=spec.get("dropout", 0.2),
                                  weight_decay=spec.get("weight_decay", 1e-4),
                                  config_name=spec.get("config_name", "v4"),
                                  se=spec.get("se", False), teacher_probs=big_probs,
                                  mono_mode=spec.get("mono_mode", "logmean"),
                                  class_attention=spec.get("class_attention", False),
                                  **spec["aug"])
            preds = {"class_prob": predict_student(model, val, T.train_audio, "train",
                                                   spec.get("config_name", "v4"),
                                                   spec.get("mono_mode", "logmean"))}
        elif kind == "direction":
            cfg = spec.get("config_name", "v4")
            model = train_direction(fit, seed, spec["epochs"], log, f"{name}-f{fold}",
                                    spec["channels"], config_name=cfg,
                                    checkpoint_path=output / f"fold{fold}_state.pt",
                                    azimuth_loss=spec.get("azimuth_loss", "soft"),
                                    arch=spec.get("arch", "gap"),
                                    freq_keep=spec.get("freq_keep", 1),
                                    sym_weight=spec.get("sym_weight", 0.0),
                                    ema=spec.get("ema", 0.0),
                                    time_stride=spec.get("time_stride", 16),
                                    feature_variant=spec.get("feature_variant"),
                                    lr=spec.get("lr", 1.5e-3),
                                    weight_decay=spec.get("weight_decay", 1e-4),
                                    eta_min=spec.get("eta_min", 1e-5),
                                    clip_norm=spec.get("clip_norm", 5.0),
                                    soft_sigma=spec.get("soft_sigma", 1.2),
                                    dropout=spec.get("dropout", 0.15),
                                    batch_size=spec.get("batch_size"),
                                    hit_weight=spec.get("hit_weight", 1.0),
                                    **spec["aug"])
            preds = {"az_prob": engine.predict(
                model, plain_loader(val, T.train_audio, "train", cfg,
                                    spec["aug"].get("linear_ild", False),
                                    spec["aug"].get("gcc_phat", False),
                                    spec.get("feature_variant")), False)[1]}
        elif kind == "direction_mt":
            cfg = spec.get("config_name", "v4")
            model = train_direction_mt(fit, seed, spec["epochs"], log, f"{name}-f{fold}",
                                       spec["channels"], config_name=cfg,
                                       arch=spec.get("arch", "gap"),
                                       freq_keep=spec.get("freq_keep", 1),
                                       ema_decay=spec.get("ema_decay", 0.999),
                                       consistency_weight=spec.get("consistency_weight", 1.0),
                                       **spec["aug"])
            preds = {"az_prob": engine.predict(
                model, plain_loader(val, T.train_audio, "train", cfg), False)[1]}
        elif kind == "student_mt":
            model = train_student_mt(fit, seed, spec["epochs"], log, f"{name}-f{fold}",
                                     dropout=spec.get("dropout", 0.2),
                                     config_name=spec.get("config_name", "v4"),
                                     se=spec.get("se", False),
                                     ema_decay=spec.get("ema_decay", 0.999),
                                     consistency_weight=spec.get("consistency_weight", 1.0),
                                     **spec["aug"])
            preds = {"class_prob": predict_student(model, val, T.train_audio, "train",
                                                   spec.get("config_name", "v4"))}
        elif kind == "stereo_mt":
            cfg = spec.get("config_name", "v4")
            model = train_stereo_mt(fit, seed, spec["epochs"], log, f"{name}-f{fold}",
                                    config_name=cfg, se=spec.get("se", False),
                                    ema_decay=spec.get("ema_decay", 0.999),
                                    consistency_weight=spec.get("consistency_weight", 1.0),
                                    **spec["aug"])
            preds = {"class_prob": predict_stereo_student(model, val, T.train_audio,
                                                          "train", cfg)}
        elif kind == "stereo_student":
            teachers = ([] if big_probs is not None else
                        (load_teachers(fold) if spec.get("distill", True) else []))
            cfg = spec.get("config_name", "v4")
            model = train_stereo_student(teachers, fit, seed, spec["epochs"], log,
                                         f"{name}-f{fold}", config_name=cfg,
                                         distill=spec.get("distill", True),
                                         se=spec.get("se", False),
                                         arch=spec.get("arch", "tcn"),
                                         width=spec.get("width"),
                                         teacher_probs=big_probs, **spec["aug"])
            preds = {"class_prob": predict_stereo_student(model, val, T.train_audio,
                                                          "train", cfg)}
        elif kind == "class_kd":
            cfg = spec.get("config_name", "v4")
            teachers = kd_teachers(fit, fold, log, spec) if spec.get("kd_weight", 0.5) > 0 else []
            model = train_class_kd(teachers, fit, seed, spec["epochs"], log,
                                   f"{name}-f{fold}", config_name=cfg,
                                   mono=spec.get("mono", False),
                                   arch=spec.get("arch", "tcn"), width=spec.get("width"),
                                   se=spec.get("se", False),
                                   dropout=spec.get("dropout", 0.2),
                                   weight_decay=spec.get("weight_decay", 1e-4),
                                   kd_weight=spec.get("kd_weight", 0.5),
                                   temperature=spec.get("temperature", 2.0),
                                   fms_alpha=spec.get("fms_alpha", 0.0),
                                   fms_prob=spec.get("fms_prob", 0.5),
                                   label_smoothing=spec.get("label_smoothing", 0.0),
                                   ema=spec.get("ema", 0.0),
                                   time_stride=spec.get("time_stride", 8),
                                   dilations=spec.get("dilations", (1, 2, 4)),
                                   **spec["aug"])
            preds = {"class_prob": predict_class_kd(model, val, T.train_audio, "train", cfg,
                                                    spec.get("mono", False))}
        elif kind == "direction_aux":
            model = train_direction_aux(fit, seed, spec["epochs"], log, f"{name}-f{fold}",
                                        spec["channels"], spec["aux_weight"], **spec["aug"])
            c, a = engine.predict(model, plain_loader(val, T.train_audio, "train"), False)
            preds = {"class_prob": c, "az_prob": a}
        elif kind == "v4up":
            model = train_v4up(fit, seed, spec["epochs"], log, f"{name}-f{fold}", **spec["aug"])
            c, a = engine.predict(model, plain_loader(val, T.train_audio, "train"), False)
            preds = {"class_prob": c, "az_prob": a}
        else:
            raise ValueError(kind)
        torch.save(model.state_dict(), output / f"fold{fold}_model.pt")
        np.savez(path, **preds)
        log(f"fold {fold}: {engine.format_seconds(time.time() - started)}")
    log(f"=== {name} 끝 {time.strftime('%Y-%m-%d %H:%M:%S')} ===")


def run_full(name: str):
    """전체 12,000개로 다시 학습해 제출용 가중치를 만든다."""
    spec = EXPERIMENTS[name]
    output = PROJECT_ROOT / "output" / "improve" / name
    output.mkdir(parents=True, exist_ok=True)
    log = make_logger(output / "train.log")
    path = output / "full_model.pt"
    if path.exists():
        log(f"{name}: 전량 모델 재사용")
        return
    frame = T.train.reset_index(drop=True)
    seed = SEED + spec.get("seed_shift", 0)
    started = time.time()
    log(f"{name}: 전량 학습 {len(frame):,} seed={seed}")
    kind = spec["kind"]
    big_probs = None
    if spec.get("big_teachers"):
        BIGTEACHER_DIR.mkdir(parents=True, exist_ok=True)
        big_probs, _ = big_teacher_probs(frame, None, log, BIGTEACHER_DIR, spec)
    if kind == "student":
        if spec.get("noisy_teachers"):
            teachers = noisy_teachers(frame, None, log, name, output, spec["teacher_epochs"],
                                      **spec["aug"])
        elif big_probs is not None:
            teachers = []
        else:
            teachers = [B.MonoTCN(0).to(T.DEVICE) for _ in range(3)]
            names = ["v5_nohand_B_full_model.pt", "v5_nohand_s2_B_full_model.pt",
                     "v8_teacher_2017_full_model.pt"]
            B.configure(use_hand=False)
            for model, fname in zip(teachers, names):
                model.load_state_dict(torch.load(BASE_FULL / fname, map_location=T.DEVICE,
                                                 weights_only=True))
        stereo = ([load_stereo_teacher(None, spec["stereo_teacher"])]
                  if spec.get("stereo_teacher") else [])
        if spec.get("mono_teacher"):
            teachers.append(load_extra_mono_teacher(None, spec["mono_teacher"]))
        model = train_student(teachers, frame, seed, spec["epochs"], log, f"{name}-full",
                              stereo_teachers=stereo,
                              mixup_alpha=spec.get("mixup_alpha", 0.0),
                              dropout=spec.get("dropout", 0.2),
                              weight_decay=spec.get("weight_decay", 1e-4),
                              config_name=spec.get("config_name", "v4"),
                              se=spec.get("se", False), teacher_probs=big_probs,
                              mono_mode=spec.get("mono_mode", "logmean"),
                              class_attention=spec.get("class_attention", False),
                              **spec["aug"])
    elif kind == "direction":
        model = train_direction(frame, seed, spec["epochs"], log, f"{name}-full",
                                spec["channels"], config_name=spec.get("config_name", "v4"),
                                checkpoint_path=output / "full_state.pt",
                                azimuth_loss=spec.get("azimuth_loss", "soft"),
                                arch=spec.get("arch", "gap"),
                                freq_keep=spec.get("freq_keep", 1),
                                sym_weight=spec.get("sym_weight", 0.0),
                                ema=spec.get("ema", 0.0),
                                time_stride=spec.get("time_stride", 16),
                                feature_variant=spec.get("feature_variant"),
                                lr=spec.get("lr", 1.5e-3),
                                weight_decay=spec.get("weight_decay", 1e-4),
                                eta_min=spec.get("eta_min", 1e-5),
                                clip_norm=spec.get("clip_norm", 5.0),
                                soft_sigma=spec.get("soft_sigma", 1.2),
                                dropout=spec.get("dropout", 0.15),
                                batch_size=spec.get("batch_size"),
                                hit_weight=spec.get("hit_weight", 1.0),
                                **spec["aug"])
    elif kind == "direction_mt":
        model = train_direction_mt(frame, seed, spec["epochs"], log, f"{name}-full",
                                   spec["channels"], config_name=spec.get("config_name", "v4"),
                                   arch=spec.get("arch", "gap"),
                                   freq_keep=spec.get("freq_keep", 1),
                                   ema_decay=spec.get("ema_decay", 0.999),
                                   consistency_weight=spec.get("consistency_weight", 1.0),
                                   **spec["aug"])
    elif kind == "student_mt":
        model = train_student_mt(frame, seed, spec["epochs"], log, f"{name}-full",
                                 dropout=spec.get("dropout", 0.2),
                                 config_name=spec.get("config_name", "v4"),
                                 se=spec.get("se", False),
                                 ema_decay=spec.get("ema_decay", 0.999),
                                 consistency_weight=spec.get("consistency_weight", 1.0),
                                 **spec["aug"])
    elif kind == "stereo_mt":
        model = train_stereo_mt(frame, seed, spec["epochs"], log, f"{name}-full",
                                config_name=spec.get("config_name", "v4"),
                                se=spec.get("se", False),
                                ema_decay=spec.get("ema_decay", 0.999),
                                consistency_weight=spec.get("consistency_weight", 1.0),
                                **spec["aug"])
    elif kind == "stereo_student":
        teachers = []
        if spec.get("distill", True) and big_probs is None:
            teachers = [B.MonoTCN(0).to(T.DEVICE) for _ in range(3)]
            names = ["v5_nohand_B_full_model.pt", "v5_nohand_s2_B_full_model.pt",
                     "v8_teacher_2017_full_model.pt"]
            B.configure(use_hand=False)
            for model_, fname in zip(teachers, names):
                model_.load_state_dict(torch.load(BASE_FULL / fname, map_location=T.DEVICE,
                                                  weights_only=True))
        model = train_stereo_student(teachers, frame, seed, spec["epochs"], log,
                                     f"{name}-full", config_name=spec.get("config_name", "v4"),
                                     distill=spec.get("distill", True),
                                     se=spec.get("se", False),
                                     arch=spec.get("arch", "tcn"), width=spec.get("width"),
                                     teacher_probs=big_probs, **spec["aug"])
    elif kind == "class_kd":
        cfg = spec.get("config_name", "v4")
        teachers = kd_teachers(frame, None, log, spec) if spec.get("kd_weight", 0.5) > 0 else []
        model = train_class_kd(teachers, frame, seed, spec["epochs"], log, f"{name}-full",
                               config_name=cfg, mono=spec.get("mono", False),
                               arch=spec.get("arch", "tcn"), width=spec.get("width"),
                               se=spec.get("se", False), dropout=spec.get("dropout", 0.2),
                               weight_decay=spec.get("weight_decay", 1e-4),
                               kd_weight=spec.get("kd_weight", 0.5),
                               temperature=spec.get("temperature", 2.0),
                               fms_alpha=spec.get("fms_alpha", 0.0),
                               fms_prob=spec.get("fms_prob", 0.5),
                               label_smoothing=spec.get("label_smoothing", 0.0),
                               ema=spec.get("ema", 0.0),
                               time_stride=spec.get("time_stride", 8),
                               dilations=spec.get("dilations", (1, 2, 4)),
                               **spec["aug"])
    elif kind == "direction_aux":
        model = train_direction_aux(frame, seed, spec["epochs"], log, f"{name}-full",
                                    spec["channels"], spec["aux_weight"], **spec["aug"])
    elif kind == "v4up":
        model = train_v4up(frame, seed, spec["epochs"], log, f"{name}-full", **spec["aug"])
    else:
        raise ValueError(kind)
    torch.save(model.state_dict(), path)
    log(f"{name}: 전량 학습 {engine.format_seconds(time.time() - started)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=sorted(EXPERIMENTS))
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--full", action="store_true", help="5-fold 대신 전량 학습")
    args = parser.parse_args()
    if args.full:
        run_full(args.name)
    else:
        run_experiment(args.name, [int(f) for f in args.folds.split(",") if f != ""])


if __name__ == "__main__":
    main()
