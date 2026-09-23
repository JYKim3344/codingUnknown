"""PCEN 수식·원본 로그멜 보존·좌우 불변·실제 학습 연결을 검사한다."""

import math
import torch

import class_frontend as C


def main():
    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(71)
    wave = torch.randn(2, 32000, generator=generator) * .05
    features = C.extract_views(wave, 16000)
    original = C.X.T.extract_spatial_features(wave, 16000, C.FEATURE_CONFIG)
    assert torch.allclose(features[0], original[:2].mean(0), atol=1e-7, rtol=0)
    assert torch.allclose(features, C.extract_views(wave.flip(0), 16000), atol=1e-6)
    assert torch.isfinite(C.extract_views(torch.zeros_like(wave), 16000)).all()
    energy = torch.rand(3, 128, 101, generator=generator) * 100
    s = 1-math.exp(-.02/.4)
    smooth = energy[..., 0]
    reference = []
    for t in range(101):
        if t:
            smooth = (1-s)*smooth + s*energy[..., t]
        reference.append((energy[..., t]/(1e-6+smooth).pow(.8)+2).sqrt()-math.sqrt(2))
    assert torch.allclose(C.pcen(energy, s), torch.stack(reference, -1), atol=2e-6, rtol=1e-5)
    for mode in ["pcen", "logpcen"]:
        model = C.FrontendStudent(mode, float(features[1].mean()))
        batch = features[None].repeat(2, 1, 1, 1)
        loss = torch.nn.functional.cross_entropy(model(batch), torch.tensor([0, 1]))
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        cost = C.mmac(mode) + 36.9328 + 29.239304
        assert cost < 100
        print(f"PASS: {mode}, total Conv2d/Linear MMAC={cost:.6f}")
    print("PASS: original logmel, channel swap, silence, PCEN recurrence, training gradients")


if __name__ == "__main__":
    main()
