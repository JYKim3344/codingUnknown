"""분류 전용 로그멜+PCEN 입력. 방향 분기의 공간 특징은 바꾸지 않는다.

PCEN은 clipping 전 좌우 mel power 평균에서 계산한다. 에너지 기준은 fit만으로
계산해 모델 buffer에 저장한다. 공식: https://arxiv.org/abs/1607.05666
"""

from __future__ import annotations

import math
import torch

import improve_experiments as X

CONFIG = "v4+mel128"
FEATURE_CONFIG = {**X.T.DEFAULT_FEATURE_CONFIG,
                  **X.engine.resolve_config(CONFIG)[0]["feature"]}
DESCRIPTION = "original clipped L/R logmean plus PCEN from unclipped power mean"
PARAMETERS = {"alpha": .8, "delta": 2., "r": .5, "eps": 1e-6, "tau": .4}


def extract_views(waveform, sample_rate, config=None):
    cfg = dict(X.T.DEFAULT_FEATURE_CONFIG)
    cfg.update(config or FEATURE_CONFIG)
    waveform = X.T.prepare_waveform(waveform, sample_rate, cfg["sample_rate"],
                                   int(cfg["sample_rate"] * cfg["clip_seconds"]))
    window = torch.hann_window(cfg["win_length"], dtype=waveform.dtype,
                               device=waveform.device)
    spectra = torch.stft(waveform, n_fft=cfg["n_fft"], hop_length=cfg["hop_length"],
                         win_length=cfg["win_length"], window=window, center=True,
                         pad_mode="reflect", return_complex=True)
    filters = X.T._mel_filterbank(cfg["sample_rate"], cfg["n_fft"], cfg["n_mels"],
                                  cfg["f_min"], cfg["f_max"], waveform.dtype).to(waveform.device)
    power = torch.einsum("mf,cft->cmt", filters, spectra.abs().square())
    eps = float(cfg["eps"])
    db = (10.0 / math.log(10.0)) * torch.log(power.clamp_min(eps))
    reference = db.max() if power.max().item() > 10 * eps else db.new_tensor(0.0)
    dynamic_range = float(cfg["dynamic_range_db"])
    logmel = 2 * ((db - reference).clamp(-dynamic_range, 0) + dynamic_range) / dynamic_range - 1
    return torch.stack([logmel.mean(0), power.mean(0)])


class FrontendDataset(X.WaveAugmentDataset):
    def _extract(self, waveform, target_rate):
        return extract_views(waveform, target_rate, self.feature_config)


def pcen(energy, smoothing, alpha=.8, delta=2., exponent=.5, eps=1e-6):
    # 101 frame에서 안정적인 EMA 폐형식. M_0=E_0이며 마지막 축이 시간이다.
    decay = 1. - smoothing
    factors = decay ** torch.arange(energy.shape[-1], device=energy.device,
                                    dtype=energy.dtype)
    smoothed = factors * (decay * energy[..., :1]
                          + smoothing * torch.cumsum(energy / factors, dim=-1))
    return (energy / (eps + smoothed).pow(alpha) + delta).pow(exponent) - delta ** exponent


class FrontendStudent(torch.nn.Module):
    def __init__(self, mode="logpcen", energy_scale=1.):
        super().__init__()
        if mode not in {"log", "pcen", "logpcen"}:
            raise ValueError(mode)
        self.mode = mode
        self.register_buffer("energy_scale", torch.tensor(float(energy_scale)))
        self.smoothing = 1. - math.exp(-FEATURE_CONFIG["hop_length"] /
                                      FEATURE_CONFIG["sample_rate"] / .4)
        channels = 2 if mode == "logpcen" else 1
        X.B.configure(use_hand=False)
        with X.mono_input_shape((channels, 128, 101)):
            self.network = X.B.MonoTCN(0)

    def inputs(self, features):
        log = features[:, :1]
        if self.mode == "log":
            return log
        normalized = features[:, 1:2].clamp_min(0) / self.energy_scale.clamp_min(1e-12)
        adaptive = pcen(normalized, self.smoothing)
        return torch.cat([log, adaptive], 1) if self.mode == "logpcen" else adaptive

    def forward(self, features):
        return self.network(self.inputs(features))


def mmac(mode):
    model = FrontendStudent(mode)
    return X.engine.count_mmac(model, (2, 128, 101))
