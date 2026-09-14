#!/usr/bin/env python3
"""Analyze train-only acoustic descriptors for residual label confusions."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from label_experiments import (
    CLASSES,
    Config,
    FeatureExtractor,
    ROOT,
    load_fixed_split,
    make_loader,
)


DESCRIPTOR_NAMES = [
    "active_ratio",
    "temporal_crest",
    "temporal_cv",
    "envelope_autocorr_50ms",
    "envelope_autocorr_100ms",
    "envelope_autocorr_200ms",
    "envelope_autocorr_400ms",
    "delta_abs_mean",
    "delta_abs_p90",
    "positive_flux_mean",
    "positive_flux_p90",
    "onset_peak_rate",
    "low_band_ratio",
    "low_mid_band_ratio",
    "high_mid_band_ratio",
    "high_band_ratio",
    "spectral_centroid_mean",
    "spectral_centroid_std",
    "spectral_flatness_mean",
    "spectral_entropy_mean",
    "wave_crest",
    "zero_crossing_rate",
]


def safe_cv(value: torch.Tensor, dim: int) -> torch.Tensor:
    return value.std(dim=dim, unbiased=False) / value.mean(dim=dim).clamp_min(1e-8)


def normalized_autocorrelation(envelope: torch.Tensor, lag: int) -> torch.Tensor:
    centered = envelope - envelope.mean(dim=1, keepdim=True)
    left = centered[:, :-lag]
    right = centered[:, lag:]
    numerator = (left * right).mean(dim=1)
    denominator = (left.square().mean(dim=1) * right.square().mean(dim=1)).sqrt().clamp_min(1e-8)
    return numerator / denominator


@torch.no_grad()
def descriptors(wave: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
    # Recover relative linear mel power from the normalized log-mel channels.
    relative_db = ((features[:, :2] - 1.0) * 40.0).clamp(-80, 0)
    power = torch.pow(10.0, relative_db / 10.0).mean(dim=1)
    envelope = power.mean(dim=1)
    envelope_mean = envelope.mean(dim=1).clamp_min(1e-8)
    active_ratio = (envelope > envelope.amax(dim=1, keepdim=True) * 0.1).float().mean(dim=1)
    temporal_crest = envelope.amax(dim=1) / envelope_mean
    temporal_cv = safe_cv(envelope, 1)

    delta = power[:, :, 1:] - power[:, :, :-1]
    delta_abs = delta.abs().mean(dim=1)
    positive_flux = delta.clamp_min(0).mean(dim=1) / envelope_mean[:, None]
    flux_threshold = positive_flux.mean(dim=1, keepdim=True) + positive_flux.std(
        dim=1, keepdim=True, unbiased=False
    )
    local_peak = (
        (positive_flux[:, 1:-1] > positive_flux[:, :-2])
        & (positive_flux[:, 1:-1] >= positive_flux[:, 2:])
        & (positive_flux[:, 1:-1] > flux_threshold)
    )
    onset_peak_rate = local_peak.float().mean(dim=1)

    total_band = power.sum(dim=(1, 2)).clamp_min(1e-8)
    band_edges = ((0, 5), (5, 18), (18, 49), (49, 64))
    band_ratios = [power[:, lo:hi].sum(dim=(1, 2)) / total_band for lo, hi in band_edges]
    mel_frequency = torch.linspace(50, 7800, power.shape[1], device=power.device)
    frame_sum = power.sum(dim=1).clamp_min(1e-8)
    centroid = (power * mel_frequency[None, :, None]).sum(dim=1) / frame_sum
    probability = power / frame_sum[:, None, :]
    entropy = -(probability * probability.clamp_min(1e-12).log()).sum(dim=1) / math.log(power.shape[1])
    flatness = power.clamp_min(1e-12).log().mean(dim=1).exp() / power.mean(dim=1).clamp_min(1e-12)

    mono = wave.mean(dim=1)
    wave_rms = mono.square().mean(dim=1).sqrt().clamp_min(1e-8)
    wave_crest = mono.abs().amax(dim=1) / wave_rms
    zero_crossing = ((mono[:, 1:] >= 0) != (mono[:, :-1] >= 0)).float().mean(dim=1)

    values = [
        active_ratio,
        temporal_crest,
        temporal_cv,
        *[normalized_autocorrelation(envelope, lag) for lag in (5, 10, 20, 40)],
        delta_abs.mean(dim=1),
        torch.quantile(delta_abs, 0.9, dim=1),
        positive_flux.mean(dim=1),
        torch.quantile(positive_flux, 0.9, dim=1),
        onset_peak_rate,
        *band_ratios,
        centroid.mean(dim=1) / 7800.0,
        centroid.std(dim=1, unbiased=False) / 7800.0,
        flatness.mean(dim=1),
        entropy.mean(dim=1),
        wave_crest,
        zero_crossing,
    ]
    result = torch.stack(values, dim=1)
    if result.shape[1] != len(DESCRIPTOR_NAMES) or not torch.isfinite(result).all():
        raise ValueError("Invalid descriptors")
    return result


def effect_size(left: np.ndarray, right: np.ndarray) -> float:
    denominator = math.sqrt((left.var(ddof=1) + right.var(ddof=1)) / 2)
    return float((left.mean() - right.mean()) / denominator) if denominator > 0 else 0.0


def extract_all(frame: pd.DataFrame, split_name: str) -> pd.DataFrame:
    cfg = Config(name="descriptor_analysis", batch_size=64, workers=4)
    extractor = FeatureExtractor().cuda().eval()
    rows = []
    for batch in make_loader(frame, cfg, shuffle=False):
        wave = batch["wave"].cuda(non_blocking=True)
        feature = extractor(wave)
        value = descriptors(wave, feature).cpu().numpy()
        for ident, target, vector in zip(batch["id"], batch["target"].numpy(), value):
            row = {"id": ident, "split": split_name, "class_idx": int(target), "sound_class": CLASSES[target]}
            row.update({name: float(number) for name, number in zip(DESCRIPTOR_NAMES, vector)})
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction-run", default="noise_mask_s17")
    args = parser.parse_args()
    output = ROOT / "output" / "label_feature_analysis"
    output.mkdir(parents=True, exist_ok=True)
    fit, valid = load_fixed_split()
    descriptor_frame = pd.concat(
        [extract_all(fit, "train"), extract_all(valid, "validation")], ignore_index=True
    )
    descriptor_frame.to_csv(output / "descriptors.csv", index=False)

    prediction_path = ROOT / "output" / "label_experiments" / args.prediction_run / "best_predictions.npz"
    prediction = np.load(prediction_path)
    predicted = prediction["probabilities"].argmax(1)
    prediction_frame = pd.DataFrame({
        "id": prediction["ids"].astype(str),
        "true_idx": prediction["targets"].astype(int),
        "pred_idx": predicted.astype(int),
        "confidence": prediction["probabilities"].max(1),
    })
    validation_features = descriptor_frame[descriptor_frame.split == "validation"].merge(
        prediction_frame, on="id", validate="one_to_one"
    )
    confusion = pd.crosstab(validation_features.true_idx, validation_features.pred_idx).reindex(
        index=range(len(CLASSES)), columns=range(len(CLASSES)), fill_value=0
    )
    confusion.index = CLASSES
    confusion.columns = CLASSES
    confusion.to_csv(output / "confusion_matrix.csv")
    pairs = []
    for true_idx in range(len(CLASSES)):
        for pred_idx in range(len(CLASSES)):
            if true_idx != pred_idx:
                count = int(((validation_features.true_idx == true_idx) & (validation_features.pred_idx == pred_idx)).sum())
                pairs.append((count, true_idx, pred_idx))
    pairs.sort(reverse=True)
    top_pairs = pairs[:12]

    train_features = descriptor_frame[descriptor_frame.split == "train"]
    pair_rows = []
    error_rows = []
    for count, true_idx, pred_idx in top_pairs:
        pair_train = train_features[train_features.class_idx.isin([true_idx, pred_idx])]
        binary = (pair_train.class_idx == true_idx).astype(int).to_numpy()
        for feature in DESCRIPTOR_NAMES:
            values = pair_train[feature].to_numpy()
            auc = roc_auc_score(binary, values)
            auc_separation = max(auc, 1 - auc)
            true_values = pair_train[pair_train.class_idx == true_idx][feature].to_numpy()
            predicted_values = pair_train[pair_train.class_idx == pred_idx][feature].to_numpy()
            pair_rows.append({
                "true_class": CLASSES[true_idx],
                "confused_as": CLASSES[pred_idx],
                "validation_count": count,
                "feature": feature,
                "train_auc_separation": float(auc_separation),
                "train_effect_size": effect_size(true_values, predicted_values),
                "true_median": float(np.median(true_values)),
                "other_median": float(np.median(predicted_values)),
            })
        same_true = validation_features[validation_features.true_idx == true_idx]
        correct = same_true[same_true.pred_idx == true_idx]
        mistaken = same_true[same_true.pred_idx == pred_idx]
        if len(mistaken):
            for feature in DESCRIPTOR_NAMES:
                error_rows.append({
                    "true_class": CLASSES[true_idx],
                    "confused_as": CLASSES[pred_idx],
                    "validation_count": len(mistaken),
                    "feature": feature,
                    "error_vs_correct_effect_size": effect_size(
                        mistaken[feature].to_numpy(), correct[feature].to_numpy()
                    ),
                    "error_median": float(mistaken[feature].median()),
                    "correct_median": float(correct[feature].median()),
                    "error_confidence_median": float(mistaken.confidence.median()),
                })
    pair_frame = pd.DataFrame(pair_rows)
    error_frame = pd.DataFrame(error_rows)
    pair_frame.to_csv(output / "pair_feature_comparison.csv", index=False)
    error_frame.to_csv(output / "error_feature_comparison.csv", index=False)

    report = {
        "prediction_run": args.prediction_run,
        "top_confusions": [
            {"count": count, "true_class": CLASSES[true_idx], "confused_as": CLASSES[pred_idx]}
            for count, true_idx, pred_idx in top_pairs
        ],
        "top_pair_features": {},
        "top_error_features": {},
    }
    for count, true_idx, pred_idx in top_pairs:
        key = f"{CLASSES[true_idx]}->{CLASSES[pred_idx]}"
        selected = pair_frame[
            (pair_frame.true_class == CLASSES[true_idx]) & (pair_frame.confused_as == CLASSES[pred_idx])
        ].nlargest(5, "train_auc_separation")
        report["top_pair_features"][key] = selected.to_dict("records")
        selected_error = error_frame[
            (error_frame.true_class == CLASSES[true_idx]) & (error_frame.confused_as == CLASSES[pred_idx])
        ].assign(abs_effect=lambda x: x.error_vs_correct_effect_size.abs()).nlargest(5, "abs_effect")
        report["top_error_features"][key] = selected_error.drop(columns="abs_effect").to_dict("records")
    (output / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
