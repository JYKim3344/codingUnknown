"""시간 특징의 attention 평균과 표준편차를 함께 사용하는 분류 head.

기전 참고: https://arxiv.org/abs/1803.10963
새 std 가중치를 0으로 시작해 초기 추론 함수는 기존 평균 pooling과 같다.
"""

import torch

import multires_frontend as M

X = M.X
CONFIG = M.CONFIG
FEATURE_CONFIG = M.FEATURE_CONFIG
FrontendDataset = M.FrontendDataset
DESCRIPTION = "attentive mean and standard deviation pooling; original or dual-window input"
PARAMETERS = {"std_initial_weight": 0., "variance_floor": 1e-5,
              "windows": [400, 800], "hop": 320, "mel": 128}


class StatisticsTCN(X.B.MonoTCN):
    def __init__(self):
        super().__init__(0)
        previous = self.classify
        rng = torch.get_rng_state()
        self.classify = torch.nn.Linear(previous.in_features * 2, previous.out_features)
        torch.set_rng_state(rng)
        with torch.no_grad():
            self.classify.weight[:, :previous.in_features].copy_(previous.weight)
            self.classify.weight[:, previous.in_features:].zero_()
            self.classify.bias.copy_(previous.bias)

    def forward(self, x):
        h = self.squeeze(self.blocks(self.stem(x)))
        for layer in self.temporal:
            h = h + layer(h)
        weights = self.attention(h).softmax(-1)
        mean = (weights * h).sum(-1, keepdim=True)
        std = (weights * (h - mean).square()).sum(-1).clamp_min(1e-5).sqrt()
        return self.classify(self.dropout(torch.cat([mean.flatten(1), std.flatten(1)], 1)))


class FrontendStudent(torch.nn.Module):
    def __init__(self, mode="dual", energy_scale=1.):
        super().__init__()
        if mode not in {"dual", "short"}:
            raise ValueError(mode)
        self.mode = mode
        self.register_buffer("energy_scale", torch.tensor(float(energy_scale)))
        X.B.configure(use_hand=False)
        with X.mono_input_shape((2 if mode == "dual" else 1, 128, 101)):
            self.network = StatisticsTCN()

    def forward(self, features):
        return self.network(features if self.mode == "dual" else features[:, :1])


def mmac(mode):
    return X.engine.count_mmac(FrontendStudent(mode), (2, 128, 101))
