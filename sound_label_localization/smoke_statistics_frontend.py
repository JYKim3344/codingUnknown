"""std head의 초기 함수 보존과 새 입력으로의 gradient를 검사한다."""

import torch

import statistics_frontend as F
import multires_frontend as M


def main():
    torch.set_num_threads(2)
    torch.manual_seed(17)
    baseline = M.FrontendStudent("dual").eval()
    torch.manual_seed(17)
    candidate = F.FrontendStudent("dual").eval()
    inputs = torch.randn(3, 2, 128, 101)
    with torch.no_grad():
        difference = float((baseline(inputs)-candidate(inputs)).abs().max())
    assert difference < 1e-6, difference
    candidate.train()
    loss = torch.nn.functional.cross_entropy(candidate(inputs), torch.tensor([0, 1, 2]))
    loss.backward()
    grad = candidate.network.classify.weight.grad[:, 96:]
    assert torch.isfinite(grad).all() and float(grad.abs().sum()) > 0
    for mode in ["dual", "short"]:
        cost = F.mmac(mode)+36.9328+29.239304
        assert cost < 100
        print(f"PASS: {mode} total Conv2d/Linear MMAC={cost:.6f}")
    print(f"PASS: initial function max error={difference:.3e}, std gradient nonzero and finite")


if __name__ == "__main__":
    main()
