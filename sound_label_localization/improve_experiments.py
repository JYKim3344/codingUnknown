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
                 hrtf_prob=0.0, itd_scale=(0.85, 1.15), ild_depth_db=3.0, **kwargs):
        super().__init__(*args, **kwargs)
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

    def __getitem__(self, index):
        row = self.manifest.iloc[index]
        azimuth_value = int(row["azimuth"]) if self.has_targets else 0
        swap = self.augment and self.lr_swap and random.random() < 0.5

        waveform, sample_rate = T.load_audio(self.audio_dir / str(row["filename"]))
        target_rate = int(self.feature_config["sample_rate"])
        target_samples = int(round(target_rate * float(self.feature_config["clip_seconds"])))
        waveform = T.prepare_waveform(waveform, sample_rate, target_rate, target_samples,
                                      random_crop=self.augment)
        if swap:
            waveform = torch.flip(waveform, dims=[0])
        if self.augment and self.hrtf_prob and random.random() < self.hrtf_prob:
            # 좌우반전 뒤의 유효 방위각을 쓴다. swap이면 부호가 뒤집힌 상태다.
            effective = -azimuth_value if swap else azimuth_value
            waveform = hrtf_perturb(waveform, effective, self.itd_scale, self.ild_depth_db)
        if self.augment and self.reverb_prob and random.random() < self.reverb_prob:
            waveform = apply_reverb(waveform, self.rt60_range, self.drr_range)
        if self.augment and self.noise_prob and random.random() < self.noise_prob:
            waveform = colored_stereo_noise(waveform, *self.snr_range)
        features = T.extract_spatial_features(waveform, target_rate, self.feature_config)
        if self.augment and self.eq_prob and random.random() < self.eq_prob:
            # 좌우 로그멜에 동일한 곡선을 더한다. ILD·cos/sin IPD 채널은 건드리지 않는다.
            curve = common_eq_curve(features.shape[-2], self.eq_depth_db)
            gain = (2.0 * curve / float(self.feature_config["dynamic_range_db"]))[:, None]
            features[0] = (features[0] + gain).clamp(-1.0, 1.0)
            features[1] = (features[1] + gain).clamp(-1.0, 1.0)
        if swap:
            azimuth_value = -azimuth_value
        if self.augment:
            features = T.apply_time_frequency_mask(features)

        item = {"features": features, "id": str(row["id"])}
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

    def __init__(self, input_channels, channels, freq_keep=4, dropout=0.15, se=False):
        super().__init__()
        block = SEDepthwiseBlock if se else T.DepthwiseSeparableBlock
        self.stem = T.ConvNormActivation(input_channels, channels[0], 3, (2, 2))
        self.blocks = torch.nn.Sequential(*[
            block(i, o, st)
            for i, o, st in zip(channels[:-1], channels[1:], T.DEFAULT_STRIDES)])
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
                 dropout=0.2, se=False):
        super().__init__()
        channels = channels or T.DEFAULT_CHANNELS
        strides = tuple(T.DEFAULT_STRIDES[:6]) + ((2, 1), (1, 1))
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


class RollDataset(torch.utils.data.Dataset):
    """v9 direction-roll과 같은 시간축 원형 이동."""

    def __init__(self, inner):
        self.inner = inner

    def __len__(self):
        return len(self.inner)

    def __getitem__(self, index):
        item = self.inner[index]
        features = item["features"]
        item["features"] = torch.roll(features, random.randint(0, features.shape[-1] - 1),
                                      dims=-1)
        return item


def augmented_loader(frame, seed, *, roll=False, config_name="v4", **augment):
    """augment는 WaveAugmentDataset이 그대로 받는다(noise_prob, reverb_prob, eq_prob 등).

    config_name으로 특징 해상도를 바꾼다. 예: "v4+mel96"은 mel 96칸·hop 240으로
    주파수를 1.5배 세밀하게, 시간을 1.5배 성기게 만든다(격자 크기는 같다).
    """
    config, _ = engine.resolve_config(config_name)
    dataset = WaveAugmentDataset(frame, T.train_audio, True, config, **augment)
    if roll:
        dataset = RollDataset(dataset)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(dataset, shuffle=True, generator=generator, **engine.LOADER_OPTS), generator


def plain_loader(frame, audio_dir, split, config_name="v4"):
    config, _ = engine.resolve_config(config_name)
    return DataLoader(engine.make_dataset(frame, audio_dir, False, config, split),
                      shuffle=False, **engine.LOADER_OPTS)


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


def train_student(teachers, fit_frame, seed, epochs, log, label,
                  stereo_teachers=(), mixup_alpha=0.0,
                  dropout=0.2, weight_decay=1e-4, config_name="v4", se=False, **aug):
    """v9 학생 B와 같은 증류 설정. 다른 점은 학습 입력 증강과 선생 구성뿐이다."""
    B.configure(use_hand=False)
    hand = torch.zeros(len(fit_frame), 0, device=T.DEVICE)
    fit_row = {i: n for n, i in enumerate(fit_frame["id"].astype(str))}
    # 선생은 v9이 학습한 mel64 모델이므로 선생 예측은 항상 mel64 입력으로 뽑는다.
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
            student = B.MonoTCN(0, dropout=dropout).to(T.DEVICE)
    loader, generator = augmented_loader(fit_frame, seed, config_name=config_name, **aug)
    optimizer = torch.optim.AdamW(student.parameters(), lr=1.5e-3, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    for epoch in range(1, epochs + 1):
        generator.manual_seed(seed * 1000 + epoch)
        student.train()
        total, count = 0.0, 0
        for batch in loader:
            x = B.to_mono(batch["features"].to(T.DEVICE, non_blocking=True))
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


def predict_student(student, frame, audio_dir, split, config_name="v4"):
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


def build_direction_model(channels, arch="gap", freq_keep=1):
    """방향 전용 모델을 만든다.

    gap    : 기존 SpatialCNN (주파수·시간 전역 평균)
    attn   : 시간 어텐션 + 주파수 밴드 보존
    attnse : attn에 SE 채널 어텐션 추가
    """
    if arch == "attn":
        return DirectionAttnCNN(5, channels, freq_keep)
    if arch == "attnse":
        return DirectionAttnCNN(5, channels, freq_keep, se=True)
    return engine.SpatialCNN(5, channels, freq_keep, None)


def train_direction(fit_frame, seed, epochs, log, label, channels,
                    config_name="v4", azimuth_loss="soft", arch="gap", freq_keep=1, **aug):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = build_direction_model(channels, arch, freq_keep).to(T.DEVICE)
    loader, generator = augmented_loader(fit_frame, seed, config_name=config_name, **aug)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    if azimuth_loss == "tolerance":
        loss_fn = ToleranceHitLoss(T.AZIMUTHS).to(T.DEVICE)
    elif azimuth_loss == "mixed":
        soft = T.SoftAzimuthCELoss(azimuths=T.AZIMUTHS, sigma=1.2)
        hit = ToleranceHitLoss(T.AZIMUTHS).to(T.DEVICE)
        loss_fn = lambda logit, target: 0.5 * soft(logit, target) + 0.5 * hit(logit, target)
    else:
        loss_fn = T.SoftAzimuthCELoss(azimuths=T.AZIMUTHS, sigma=1.2)
    for epoch in range(1, epochs + 1):
        generator.manual_seed(seed * 1000 + epoch)
        model.train()
        total, count = 0.0, 0
        for batch in loader:
            features = batch["features"].to(T.DEVICE, non_blocking=True)
            _, logits = model(features)
            loss = loss_fn(logits, batch["azimuth_idx"].to(T.DEVICE, non_blocking=True))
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
                         config_name="v4", distill=True, dropout=0.2, se=False, **aug):
    """StereoTCN을 학습한다. V4Up 자리를 대신할 클래스 전용 모델이다.

    distill=True면 학생 B와 같은 증류 설정을 쓴다. 선생은 mel64 MonoTCN이므로
    선생 예측은 항상 mel64 입력으로 뽑고, 학생만 지정 해상도의 5채널 입력을 본다.
    distill=False면 V4Up처럼 정답만 보고 배운다(증류 학생과의 다양성을 위해).
    """
    _, mels, frames = engine.input_shape_of(engine.resolve_config(config_name)[0])
    teacher_t = None
    fit_row = {i: n for n, i in enumerate(fit_frame["id"].astype(str))}
    if distill:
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
    model = StereoTCN((5, mels, frames), dropout=dropout).to(T.DEVICE)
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
    "v4up_eq": dict(kind="v4up", epochs=48, aug=dict(eq_prob=0.5, eq_depth_db=4.0)),
}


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
        if kind == "student":
            teachers = (noisy_teachers(fit, fold, log, name, output, spec["teacher_epochs"],
                                       **spec["aug"])
                        if spec.get("noisy_teachers") else load_teachers(fold))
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
                                  se=spec.get("se", False), **spec["aug"])
            preds = {"class_prob": predict_student(model, val, T.train_audio, "train",
                                                   spec.get("config_name", "v4"))}
        elif kind == "direction":
            cfg = spec.get("config_name", "v4")
            model = train_direction(fit, seed, spec["epochs"], log, f"{name}-f{fold}",
                                    spec["channels"], config_name=cfg,
                                    azimuth_loss=spec.get("azimuth_loss", "soft"),
                                    arch=spec.get("arch", "gap"),
                                    freq_keep=spec.get("freq_keep", 1), **spec["aug"])
            preds = {"az_prob": engine.predict(
                model, plain_loader(val, T.train_audio, "train", cfg), False)[1]}
        elif kind == "stereo_student":
            teachers = load_teachers(fold) if spec.get("distill", True) else []
            cfg = spec.get("config_name", "v4")
            model = train_stereo_student(teachers, fit, seed, spec["epochs"], log,
                                         f"{name}-f{fold}", config_name=cfg,
                                         distill=spec.get("distill", True),
                                         se=spec.get("se", False), **spec["aug"])
            preds = {"class_prob": predict_stereo_student(model, val, T.train_audio,
                                                          "train", cfg)}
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
    if kind == "student":
        if spec.get("noisy_teachers"):
            teachers = noisy_teachers(frame, None, log, name, output, spec["teacher_epochs"],
                                      **spec["aug"])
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
                              se=spec.get("se", False), **spec["aug"])
    elif kind == "direction":
        model = train_direction(frame, seed, spec["epochs"], log, f"{name}-full",
                                spec["channels"], config_name=spec.get("config_name", "v4"),
                                azimuth_loss=spec.get("azimuth_loss", "soft"),
                                arch=spec.get("arch", "gap"),
                                freq_keep=spec.get("freq_keep", 1), **spec["aug"])
    elif kind == "stereo_student":
        teachers = []
        if spec.get("distill", True):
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
                                     se=spec.get("se", False), **spec["aug"])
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
