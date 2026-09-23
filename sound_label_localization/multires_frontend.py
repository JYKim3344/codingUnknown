"""소리 분류에 짧은 창의 시간 정보와 긴 창의 주파수 정보를 함께 제공한다."""

import torch

import class_frontend as BASE

X = BASE.X
CONFIG = BASE.CONFIG
FEATURE_CONFIG = BASE.FEATURE_CONFIG
DESCRIPTION = "original 25 ms logmean plus 50 ms logmean; shared 20 ms hop, 128 mel"
PARAMETERS = {"short_fft": 512, "short_window": 400,
              "long_fft": 1024, "long_window": 800, "hop": 320, "mel": 128}


def extract_views(waveform, sample_rate, config):
    short = BASE.extract_views(waveform, sample_rate, config)[0]
    extended = {**config, "n_fft": 1024, "win_length": 800}
    long = BASE.extract_views(waveform, sample_rate, extended)[0]
    return torch.stack([short, long])


class FrontendDataset(X.WaveAugmentDataset):
    def _extract(self, waveform, target_rate):
        return extract_views(waveform, target_rate, self.feature_config)


class FrontendStudent(torch.nn.Module):
    def __init__(self, mode="dual", energy_scale=1.):
        super().__init__()
        if mode not in {"dual", "long"}:
            raise ValueError(mode)
        self.mode = mode
        self.register_buffer("energy_scale", torch.tensor(float(energy_scale)))
        channels = 2 if mode == "dual" else 1
        X.B.configure(use_hand=False)
        with X.mono_input_shape((channels, 128, 101)):
            self.network = X.B.MonoTCN(0)

    def forward(self, features):
        return self.network(features if self.mode == "dual" else features[:, 1:2])


def mmac(mode):
    return X.engine.count_mmac(FrontendStudent(mode), (2, 128, 101))
