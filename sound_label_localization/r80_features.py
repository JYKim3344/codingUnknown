#!/usr/bin/env python3
"""D1 — 위상 신뢰도 입력 (계획서 §8).

기존 `gunwoo.extract_spatial_features`는 mel cross-spectrum을 **자기 크기로** 나눈다.

    cos_ipd = Re(C)/|C|,  sin_ipd = Im(C)/|C|

그래서 위상 벡터의 길이가 항상 1이다. 잡음·잔향으로 좌우 위상이 무너진 대역과
직접음이 또렷한 대역이 입력에서 구별되지 않는다. 크기로 정규화하는 대신
**좌우 에너지의 기하평균**으로 나누면 길이가 대역 내 복소 일관성이 된다.

    P_L = M|L|²,  P_R = M|R|²,  C = M(L·conj(R))
    q   = C / max(sqrt(P_L·P_R), eps)
    rho = clip(|q|, 0, 1)

rho는 **mel 대역 내부의 복소 일관성**이다. 실제 SNR도, 배경 없을 확률도,
직접음 정답도 아니다. 단일 bin에 가까운 저역 대역에서는 신호가 약해도 1에 가깝다.

두 후보:
  d1b — 기존 cos/sin IPD를 Re(q)/Im(q)로 **교체**한다 (5채널, shape 불변)
  d1a — 기존 5채널을 두고 rho를 **추가**한다 (6채널)

d1b는 shape가 기존과 같아서 **잘못 연결해도 그냥 돌아간다**. 그래서 이 모듈은
채널 의미까지 검사할 수 있도록 spec을 함께 제공하고, `verify_against_baseline()`로
공유 채널이 원래 extractor와 일치하는지 확인한다.

좌우 반전 규칙 (L↔R 교환 시):
  C' = R·conj(L) = conj(C)  ⇒  Re(q) 유지, Im(q) 부호 반전, rho 유지
기존 cos/sin IPD와 같은 규칙이므로 `engine.mirror_features`가 그대로 맞다.
rho는 6번째 채널로 붙고 mirror가 손대지 않으므로 유지된다(= 올바른 동작).
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import torch

import gunwoo as T

MODULE_PATH = Path(__file__).resolve()

VARIANTS = {
    "d1b": {
        "channels": ("Llog", "Rlog", "ILD", "Re_q", "Im_q"),
        "n_channels": 5,
        "설명": "cos/sin IPD를 일관성 가중 Re(q)/Im(q)로 교체",
    },
    "d1a": {
        "channels": ("Llog", "Rlog", "ILD", "cos_ipd", "sin_ipd", "rho"),
        "n_channels": 6,
        "설명": "기존 5채널 + 복소 일관성 rho 1채널 추가",
    },
}


def code_hash() -> str:
    return hashlib.sha256(MODULE_PATH.read_bytes()).hexdigest()[:16]


def feature_spec(variant: str, feature_config: dict | None = None) -> dict:
    """학습·검증·stress·TTA·full·제출이 **같은 것**을 쓰는지 확인할 spec."""
    if variant not in VARIANTS:
        raise ValueError(f"알 수 없는 D1 변종: {variant}")
    cfg = dict(T.DEFAULT_FEATURE_CONFIG)
    if feature_config:
        cfg.update(feature_config)
    fields = ("sample_rate", "clip_seconds", "n_fft", "win_length", "hop_length",
              "n_mels", "f_min", "f_max", "dynamic_range_db", "ild_clip_db", "eps")
    info = VARIANTS[variant]
    return {
        "variant": variant,
        "channels": list(info["channels"]),
        "n_channels": info["n_channels"],
        "stft_mel": {k: cfg[k] for k in fields},
        "eps": float(cfg.get("eps", 1e-6)),
        "energy_floor": float(cfg.get("eps", 1e-6)),
        "code_hash": code_hash(),
        "mirror_rule": "L↔R 교환, ILD 부호반전, Re(q)/cos 유지, Im(q)/sin 부호반전, rho 유지",
    }


def extract_r80_features(waveform, sample_rate=16000, feature_config=None,
                         variant="d1b"):
    """원래 extractor와 같은 STFT·mel 경로를 쓰고 위상 채널만 바꾼다.

    공유 채널(Llog, Rlog, ILD)은 `T.extract_spatial_features`와 비트 단위로 같아야 한다.
    `verify_against_baseline()`가 그것을 검사한다.
    """
    if variant not in VARIANTS:
        raise ValueError(f"알 수 없는 D1 변종: {variant}")
    cfg = dict(T.DEFAULT_FEATURE_CONFIG)
    if feature_config:
        cfg.update(feature_config)
    target_rate = int(cfg["sample_rate"])
    target_samples = int(round(target_rate * float(cfg["clip_seconds"])))
    waveform = T.prepare_waveform(waveform, sample_rate, target_rate, target_samples)

    n_fft = int(cfg["n_fft"])
    win_length = int(cfg["win_length"])
    hop_length = int(cfg["hop_length"])
    window_key = (win_length, waveform.dtype)
    if window_key not in T._WINDOW_CACHE:
        T._WINDOW_CACHE[window_key] = torch.hann_window(win_length, dtype=waveform.dtype)
    window = T._WINDOW_CACHE[window_key].to(waveform.device)

    spectra = torch.stft(waveform, n_fft=n_fft, hop_length=hop_length,
                         win_length=win_length, window=window, center=True,
                         pad_mode="reflect", return_complex=True)
    mel_filters = T._mel_filterbank(target_rate, n_fft, int(cfg["n_mels"]),
                                    float(cfg["f_min"]), float(cfg["f_max"]),
                                    waveform.dtype).to(waveform.device)

    power = spectra.abs().square()
    mel_power = torch.einsum("mf,cft->cmt", mel_filters, power)
    eps = float(cfg.get("eps", 1.0e-6))
    scale = 10.0 / math.log(10.0)
    mel_db = scale * torch.log(mel_power.clamp_min(eps))

    cross_spectrum = spectra[0] * spectra[1].conj()
    cross_real = torch.einsum("mf,ft->mt", mel_filters, cross_spectrum.real)
    cross_imag = torch.einsum("mf,ft->mt", mel_filters, cross_spectrum.imag)
    ild_db = mel_db[0] - mel_db[1]

    common_reference = (mel_db.max() if mel_power.max().item() > eps * 10
                        else mel_db.new_tensor(0.0))
    dynamic_range = float(cfg.get("dynamic_range_db", 80.0))
    relative_db = (mel_db - common_reference).clamp(-dynamic_range, 0.0)
    log_mel = 2.0 * (relative_db + dynamic_range) / dynamic_range - 1.0
    ild_clip = float(cfg.get("ild_clip_db", 30.0))
    ild = ild_db.clamp(-ild_clip, ild_clip) / ild_clip

    # --- 여기서부터가 D1 ---
    # 좌우 에너지의 기하평균으로 나눈다. 길이가 대역 내 복소 일관성이 된다.
    geometric = torch.sqrt(mel_power[0] * mel_power[1])
    denominator = geometric.clamp_min(eps)
    q_real = cross_real / denominator
    q_imag = cross_imag / denominator
    rho = torch.sqrt(q_real.square() + q_imag.square()).clamp(0.0, 1.0)
    # 무음·에너지 하한 미만은 위상 정보가 없다. 0으로 둔다(1로 두면 거짓 확신이 된다).
    silent = geometric <= eps
    q_real = torch.where(silent, torch.zeros_like(q_real), q_real)
    q_imag = torch.where(silent, torch.zeros_like(q_imag), q_imag)
    rho = torch.where(silent, torch.zeros_like(rho), rho)

    if variant == "d1b":
        stacked = (log_mel[0], log_mel[1], ild, q_real, q_imag)
    else:                                   # d1a — 기존 채널 보존 + rho 추가
        cross_norm = torch.sqrt(cross_real.square() + cross_imag.square()).clamp_min(eps)
        stacked = (log_mel[0], log_mel[1], ild,
                   cross_real / cross_norm, cross_imag / cross_norm, rho)

    features = torch.stack(stacked, dim=0)
    return torch.nan_to_num(features, nan=0.0, posinf=1.0, neginf=-1.0).to(torch.float32)


def verify_against_baseline(waveform, sample_rate, feature_config, variant,
                            atol=0.0, rtol=0.0):
    """공유 채널이 원래 extractor와 같은지, 위상 채널이 실제로 달라졌는지 검사한다.

    d1b는 shape가 기존과 같아 잘못 연결해도 실행되므로, shape가 아니라
    **채널 의미**를 본다. 반환값의 `phase_changed`가 False면 연결이 안 된 것이다.
    """
    baseline = T.extract_spatial_features(waveform, sample_rate, feature_config)
    new = extract_r80_features(waveform, sample_rate, feature_config, variant)
    shared = torch.allclose(baseline[:3], new[:3], atol=atol, rtol=rtol)
    if variant == "d1b":
        phase_changed = not torch.allclose(baseline[3:5], new[3:5], atol=1e-6)
        magnitude = new[3:5].square().sum(0).sqrt()
    else:
        phase_changed = (new.shape[0] == 6
                         and torch.allclose(baseline[3:5], new[3:5], atol=atol, rtol=rtol))
        magnitude = new[5]
    return {
        "shared_channels_identical": bool(shared),
        "shared_max_abs_diff": float((baseline[:3] - new[:3]).abs().max()),
        "phase_changed": bool(phase_changed),
        "n_channels": int(new.shape[0]),
        "finite": bool(torch.isfinite(new).all()),
        "coherence_min": float(magnitude.min()),
        "coherence_max": float(magnitude.max()),
        "coherence_mean": float(magnitude.mean()),
    }
