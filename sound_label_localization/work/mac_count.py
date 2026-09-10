"""
[파일 역할]
    모델의 연산량(MAC)을 층별로 계산한다. 대회 제한이 100 MMAC이므로 구조를 키우기 전에
    현재 예산이 어디에 쓰이는지 확인하고, 키운 뒤에도 제한 안에 있는지 검증하는 용도다.

[주요 함수/로직]
    count_macs : 모듈에 forward hook을 걸어 Conv2d / Linear의 MAC을 실측한다.
                 Conv2d MAC = H_out * W_out * C_out * (C_in/groups) * k * k
                 Linear MAC = in_features * out_features
                 BatchNorm / SiLU / Pooling은 곱셈누산이 아니므로 세지 않는다(관례).
    입력은 [1, 5, 64, 201] (5채널 x 64 mel x 201 프레임) 한 클립 기준.

[데이터 소스 / 의존성]
    torch 만 필요. 학습 데이터 불필요.

[알려진 한계]
    - 대회 주최측의 공식 계수 방식(예: FLOPs=2*MAC 인지, BN을 포함하는지)이 명시돼 있지
      않다. 여기서는 Conv/Linear의 MAC만 세는 가장 일반적인 정의를 쓴다. 공식 기준이
      다르면 절대값이 달라질 수 있으므로, 상대 비교와 여유폭 확보용으로 쓸 것.
    - 베이스라인 주석에 "약 31 MMAC"라고 적혀 있어 그 값과 대조해 검증한다.
"""

import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402


def count_macs(model, input_shape=(1, 5, 64, 201), verbose=True):
    records = []
    hooks = []

    def make_hook(name, module):
        def hook(_m, inputs, output):
            if isinstance(module, nn.Conv2d):
                out_h, out_w = output.shape[-2:]
                k = module.kernel_size[0] * module.kernel_size[1]
                macs = out_h * out_w * module.out_channels \
                    * (module.in_channels // module.groups) * k
                shape = f"{tuple(inputs[0].shape[1:])} -> {tuple(output.shape[1:])}"
            elif isinstance(module, nn.Linear):
                macs = module.in_features * module.out_features
                shape = f"{module.in_features} -> {module.out_features}"
            else:
                return
            records.append((name, type(module).__name__, shape, macs))
        return hook

    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            hooks.append(module.register_forward_hook(make_hook(name, module)))

    model.eval()
    with torch.inference_mode():
        model(torch.zeros(*input_shape))
    for h in hooks:
        h.remove()

    total = sum(r[3] for r in records)
    if verbose:
        print(f"{'layer':<34} {'type':<7} {'shape':<28} {'MMAC':>8} {'%':>6}")
        for name, kind, shape, macs in records:
            print(f"{name:<34} {kind:<7} {shape:<28} {macs/1e6:>8.2f} {macs/total*100:>5.1f}%")
        print(f"{'TOTAL':<34} {'':<7} {'':<28} {total/1e6:>8.2f} {100.0:>5.1f}%")
    return total


def summarize(model, label, limit_mmac=100.0):
    total = count_macs(model, verbose=False)
    params = sum(p.numel() for p in model.parameters())
    status = "OK" if total / 1e6 <= limit_mmac else "초과!"
    print(f"  {label:<28} {total/1e6:>7.2f} MMAC  ({total/1e6/limit_mmac*100:>5.1f}% 사용)  "
          f"파라미터 {params/1e6:.2f}M  [{status}]")
    return total


if __name__ == "__main__":
    import sys
    from pathlib import Path

    HERE = Path(__file__).resolve().parent
    sys.path.insert(0, str(HERE))
    os.environ.setdefault("KAGGLE_DATA_DIR", str(HERE.parent))
    os.environ.setdefault("KAGGLE_WORK_DIR", str(HERE / "out"))
    os.environ.setdefault("NOTEBOOK_NUM_WORKERS", "0")

    import gunwoo as T

    print("=== 현재 베이스라인/팀원 구조의 층별 연산량 ===")
    base = T.SpatialBaselineCNN(num_classes=8, num_azimuths=25)
    total = count_macs(base)
    print(f"\n제한 100 MMAC 대비 사용률: {total/1e6:.2f} / 100 = {total/1e6:.1f}%")
    print(f"남는 예산: {100 - total/1e6:.2f} MMAC\n")

    print("=== 채널 폭을 키웠을 때 연산량 (구조는 동일, 폭만 배수) ===")
    base_ch = T.DEFAULT_CHANNELS
    for mult in (1.0, 1.25, 1.5, 1.75, 2.0, 2.25):
        ch = tuple(max(8, int(round(c * mult / 8)) * 8) for c in base_ch)
        m = T.SpatialBaselineCNN(num_classes=8, num_azimuths=25, channels=ch)
        summarize(m, f"x{mult:.2f}  {ch}")
