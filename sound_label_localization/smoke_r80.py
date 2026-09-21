#!/usr/bin/env python3
"""D1/D2 연결 smoke 검사 (계획서 §8.2·§4.2).

가장 위험한 실패는 "spec만 선언하고 loader는 여전히 기존 5채널을 뽑는" 상태다.
d1b는 shape가 기존과 같아 **오류 없이 잘못 학습된다**. 그래서 shape가 아니라
실제로 배치에 실린 채널 값을 원래 extractor와 대조한다.

  python smoke_r80.py
"""

from __future__ import annotations

import torch

import improve_experiments as X
import r80_features as R

engine, T = X.engine, X.T
failures = []


def check(label, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}{(' — ' + detail) if detail else ''}")
    if not ok:
        failures.append(label)


def batch_from(loader):
    return next(iter(loader))["features"]


def main():
    frame, fold_of = X.folds()
    sub = frame.head(32).reset_index(drop=True)
    cfg = "v4+mel128"

    print("\n=== 1. 추론 loader(plain_loader)가 실제로 D1 특징을 싣는가 ===")
    base = batch_from(X.plain_loader(sub, T.train_audio, "train", cfg))
    for variant, n_channels in (("d1b", 5), ("d1a", 6)):
        got = batch_from(X.plain_loader(sub, T.train_audio, "train", cfg,
                                        feature_variant=variant))
        check(f"[{variant}] 채널 수 {n_channels}", got.shape[1] == n_channels,
              f"shape={tuple(got.shape)}")
        check(f"[{variant}] 공유채널(0,1,2)은 기존과 동일",
              torch.allclose(base[:, :3], got[:, :3], atol=0, rtol=0),
              f"max|Δ|={float((base[:, :3] - got[:, :3]).abs().max()):.3e}")
        if variant == "d1b":
            changed = not torch.allclose(base[:, 3:5], got[:, 3:5], atol=1e-6)
            check("[d1b] 위상채널이 실제로 교체됨 (연결 안 되면 여기서 FAIL)", changed,
                  f"max|Δ|={float((base[:, 3:5] - got[:, 3:5]).abs().max()):.4f}")
            magnitude = got[:, 3:5].square().sum(1).sqrt()
        else:
            check("[d1a] 기존 5채널 보존",
                  torch.allclose(base, got[:, :5], atol=0, rtol=0))
            magnitude = got[:, 5]
        check(f"[{variant}] 일관성 0~1 범위·유한",
              bool(torch.isfinite(got).all()) and float(magnitude.min()) >= 0.0
              and float(magnitude.max()) <= 1.0 + 1e-6,
              f"[{float(magnitude.min()):.4f}, {float(magnitude.max()):.4f}] "
              f"평균 {float(magnitude.mean()):.4f}")

        # 기존 5채널 loader의 위상 길이는 1이어야 한다 (대조)
        if variant == "d1b":
            # 대조: 기존 채널은 |C|로 나눠 길이가 1이다. 다만 |C| < eps인 저에너지
            # 대역은 clamp_min이 걸려 1 미만이 된다(전체의 약 6%, 전부 저에너지).
            # 그래서 평균이 아니라 중앙값과 분위를 본다.
            base_magnitude = base[:, 3:5].square().sum(1).sqrt()
            near_one = float((base_magnitude >= 0.999).float().mean())
            check("기존 cos/sin IPD는 사실상 단위길이 (중앙값 1, 대다수 ≥0.999)",
                  abs(float(base_magnitude.median()) - 1.0) < 1e-6 and near_one > 0.90,
                  f"중앙값 {float(base_magnitude.median()):.4f}  "
                  f"≥0.999 비율 {100 * near_one:.2f}%  평균 {float(base_magnitude.mean()):.4f}")

    print("\n=== 2. 학습 loader(augmented_loader)가 D1 특징을 싣는가 ===")
    for variant, n_channels in (("d1b", 5), ("d1a", 6)):
        spec = X.EXPERIMENTS["r80_d1b_weighted_phase" if variant == "d1b"
                             else "r80_d1a_coherence"]
        loader, _ = X.augmented_loader(sub, 17, config_name=cfg,
                                       feature_variant=spec["feature_variant"],
                                       **spec["aug"])
        got = batch_from(loader)
        check(f"[{variant}] 학습 배치 채널 수 {n_channels}",
              got.shape[1] == n_channels, f"shape={tuple(got.shape)}")
        check(f"[{variant}] 학습 배치 유한", bool(torch.isfinite(got).all()))

    print("\n=== 3. 모델이 실제 입력 채널로 복원되는가 ===")
    for name in ("r80_d1b_weighted_phase", "r80_d1a_coherence",
                 "r80_d2_t8", "r80_d2_t16_control"):
        spec = X.EXPERIMENTS[name]
        channels = X.direction_in_channels(spec)
        model = X.build_direction_model(spec["channels"], spec["arch"],
                                        spec["freq_keep"], channels,
                                        spec.get("time_stride", 16))
        shape = engine.input_shape_of(engine.resolve_config(spec["config_name"])[0])
        shape = (channels,) + shape[1:]
        with torch.no_grad():
            sound, azimuth = model(torch.randn(2, *shape))
        mmac = engine.count_mmac(model, shape)
        ok = azimuth.shape == (2, len(T.AZIMUTHS))
        check(f"{name} 순전파 in_ch={channels} MMAC={mmac:.6f}", ok,
              f"출력 {tuple(azimuth.shape)}")

    print("\n=== 4. 좌우반전 규칙이 D1 채널에서도 성립하는가 ===")
    for variant in ("d1b", "d1a"):
        got = batch_from(X.plain_loader(sub.head(8), T.train_audio, "train", cfg,
                                        feature_variant=variant))
        twice = engine.mirror_features(engine.mirror_features(got))
        check(f"[{variant}] mirror 두 번 = 항등",
              torch.allclose(twice, got, atol=0, rtol=0))
        feature_config = engine.resolve_config(cfg)[0]["feature"]
        worst = 0.0
        for i in range(8):
            waveform, rate = T.load_audio(T.train_audio / str(sub.iloc[i]["filename"]))
            direct = R.extract_r80_features(waveform, rate, feature_config, variant)[None]
            swapped = R.extract_r80_features(torch.flip(waveform, dims=[0]), rate,
                                             feature_config, variant)[None]
            worst = max(worst, float((engine.mirror_features(direct) - swapped).abs().max()))
        check(f"[{variant}] 파형 L/R 교환 == mirror_features", worst < 1e-5,
              f"max|Δ|={worst:.3e}")

    print()
    if failures:
        print(f"FAIL {len(failures)}건: {failures}")
        raise SystemExit(1)
    print("모든 smoke 검사 PASS")


if __name__ == "__main__":
    main()
