#!/usr/bin/env python3
"""전력 평균 입력의 수식·기존 경로 보존·학습/추론 연결을 검증한다."""

from __future__ import annotations

import os
os.environ["V9_WORKERS"] = "0"

import numpy as np
import torch
from torch.utils.data import DataLoader

import improve_experiments as X
import build_candidate as C


def main():
    torch.set_num_threads(4)
    torch.manual_seed(170922)
    features = torch.rand(16, 5, 128, 101) * 2 - 1
    power = X.student_features(features, "power")
    logarithmic = X.student_features(features)
    decibels = (features[:, :2] - 1) * 40
    expected = 10 * torch.log10(torch.pow(10., decibels / 10).mean(1, keepdim=True)) / 40 + 1
    assert torch.allclose(power, expected, atol=3e-7)
    assert torch.equal(logarithmic, X.B.to_mono(features))
    assert torch.allclose(power, X.student_features(X.T.mirror_features(features), "power"), atol=1e-7)
    assert torch.isfinite(power).all() and (power >= logarithmic-3e-7).all()
    features[:, 1] = features[:, 0]
    assert torch.allclose(X.student_features(features, "power"), features[:, :1], atol=2e-7)
    reference = X.EXPERIMENTS["student_mel128"]
    candidate = X.EXPERIMENTS["student_mel128_power"]
    assert reference == {key: value for key, value in candidate.items() if key != "mono_mode"}

    model, config, head, mono, mmac, _ = C.member_model("student_mel128")
    frame = X.T.train.iloc[:16]
    dataset = X.engine.make_dataset(frame, X.T.train_audio, False, X.engine.resolve_config(config)[0], None)
    batch = next(iter(DataLoader(dataset, batch_size=16, num_workers=0)))
    inputs = batch["features"].to(X.T.DEVICE)
    with torch.inference_mode():
        original = model(X.B.to_mono(inputs)).softmax(-1).cpu().numpy()
    restored = C.predict(model, [batch], head, mono, False)
    assert np.array_equal(original, restored)
    captured = []
    hook = model.register_forward_pre_hook(lambda module, args: captured.append(args[0].detach()))
    C.predict(model, [batch], head, mono, False, "power")
    hook.remove()
    assert torch.equal(captured[0], X.student_features(inputs, "power"))

    modes = []
    transform = X.student_features
    def observed(inputs, mono_mode="logmean", **kwargs):
        modes.append(mono_mode)
        return transform(inputs, mono_mode, **kwargs)
    X.student_features = observed
    try:
        # 저장·채점하지 않는 한 minibatch 연결 검사. 외부 가중치·test는 사용하지 않는다.
        smoke = X.train_student([], frame, 170922, 1, print, "power-smoke",
                                config_name="v4+mel128", mono_mode="power",
                                teacher_probs=np.full((len(frame), 8), 1/8, dtype=np.float32))
    finally:
        X.student_features = transform
    assert modes and set(modes) == {"power"}
    assert all(torch.isfinite(p).all() for p in smoke.parameters())
    print(f"PASS power formula, symmetry, defaults, inference, training; student_mmac={mmac}")


if __name__ == "__main__":
    main()
