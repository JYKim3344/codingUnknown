#!/usr/bin/env python3
"""클래스별 attention의 초기 동등성·학습 연결·전체 연산량을 검사한다."""

import os
os.environ["V9_WORKERS"] = "0"

import numpy as np
import torch

import improve_experiments as X


def main():
    torch.set_num_threads(4)
    shape = (1, 128, 101)
    with X.mono_input_shape(shape):
        torch.manual_seed(170923)
        base = X.B.MonoTCN(0)
        reference_rng = torch.get_rng_state().clone()
        torch.manual_seed(170923)
        candidate = X.MonoClassAttentionTCN(0)
        assert torch.equal(reference_rng, torch.get_rng_state())
    for key, value in base.state_dict().items():
        if not key.startswith(("attention.", "classify.")):
            assert torch.equal(value, candidate.state_dict()[key]), key
    base.eval()
    candidate.eval()
    inputs = torch.randn(8, *shape)
    with torch.no_grad():
        expected = base(inputs)
        actual = candidate(inputs)
    error = float((expected - actual).abs().max())
    assert torch.allclose(expected, actual, rtol=1e-5, atol=1e-6), error
    captured = []
    hook = candidate.attention.register_forward_hook(
        lambda module, args, output: captured.append(output))
    candidate(inputs).square().mean().backward()
    hook.remove()
    weights = captured[0].softmax(-1)
    assert weights.shape[1] == 8 and torch.allclose(weights.sum(-1), torch.ones_like(weights[..., 0]))
    gradient = candidate.attention.weight.grad
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    assert not torch.equal(gradient[0], gradient[1])
    mmac = X.engine.count_mmac(candidate, shape)
    baseline_mmac = X.engine.count_mmac(base, shape)
    total = 36.9328 + mmac + 29.239304
    assert total < 100
    spec = X.EXPERIMENTS["student_mel128_classattn"]
    assert {key: value for key, value in spec.items() if key != "class_attention"} == \
        X.EXPERIMENTS["student_mel128"]
    frame = X.T.train.iloc[:16]
    # 경로 검사에만 쓰는 균등 target이며 checkpoint·제출을 생성하지 않는다.
    smoke = X.train_student([], frame, 170923, 1, print, "class-attention-smoke",
                            config_name="v4+mel128", class_attention=True,
                            teacher_probs=np.full((len(frame), 8), 1/8, dtype=np.float32))
    assert isinstance(smoke, X.MonoClassAttentionTCN)
    assert all(torch.isfinite(parameter).all() for parameter in smoke.parameters())
    print(f"PASS initial_equivalence_max_error={error:.9g} "
          f"student_mmac={mmac:.6f} baseline_mmac={baseline_mmac:.6f} total_mmac={total:.6f}")


if __name__ == "__main__":
    main()
