#!/usr/bin/env python3
"""Train-only label experiments for the spatial-audio challenge.

The script intentionally never opens test.csv or test_audio.  It recovers the
fixed 9,600/2,400 split embedded in final_submission.ipynb so results remain
directly comparable with the documented baseline.
"""

from __future__ import annotations

import argparse
import ast
import base64
import gzip
import hashlib
import io
import json
import math
import random
import time
import wave
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CLASSES = [
    "speech", "dog_bark", "alarm", "knock", "footsteps",
    "running_water", "engine", "typing",
]
CHANNELS = [30, 60, 60, 90, 120, 180, 180]
FEATURE = {
    "sample_rate": 16000,
    "samples": 32000,
    "n_fft": 512,
    "win_length": 400,
    "hop_length": 160,
    "n_mels": 64,
    "f_min": 50,
    "f_max": 7800,
    "dynamic_range_db": 80,
    "ild_clip_db": 30,
    "eps": 1e-10,
}


@dataclass
class Config:
    name: str
    seed: int = 17
    epochs: int = 50
    patience: int = 12
    batch_size: int = 64
    workers: int = 4
    lr: float = 1e-3
    weight_decay: float = 1e-3
    dropout: float = 0.1
    mirror_prob: float = 0.5
    head: str = "global"
    feature_mode: str = "none"
    noise_prob: float = 0.0
    snr_min: float = 10.0
    snr_max: float = 30.0
    gain_prob: float = 0.0
    shift_prob: float = 0.0
    mask_prob: float = 0.0
    label_smoothing: float = 0.0
    device: str = "cuda"
    limit_train: int = 0
    limit_valid: int = 0


def parse_args() -> Config:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--mirror-prob", type=float, default=0.5)
    parser.add_argument("--head", choices=["global", "tpp", "attention"], default="global")
    parser.add_argument(
        "--feature-mode",
        choices=["none", "temporal_maps", "temporal_desc", "spectral_desc", "combined_desc"],
        default="none",
    )
    parser.add_argument("--noise-prob", type=float, default=0.0)
    parser.add_argument("--snr-min", type=float, default=10.0)
    parser.add_argument("--snr-max", type=float, default=30.0)
    parser.add_argument("--gain-prob", type=float, default=0.0)
    parser.add_argument("--shift-prob", type=float, default=0.0)
    parser.add_argument("--mask-prob", type=float, default=0.0)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-valid", type=int, default=0)
    return Config(**vars(parser.parse_args()))


def validate_config(cfg: Config) -> None:
    for name in ("mirror_prob", "noise_prob", "gain_prob", "shift_prob", "mask_prob"):
        value = getattr(cfg, name)
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must be in [0, 1]")
    if not 0 <= cfg.label_smoothing < 1:
        raise ValueError("label_smoothing must be in [0, 1)")
    if cfg.snr_min > cfg.snr_max:
        raise ValueError("snr_min must not exceed snr_max")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def load_fixed_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    notebook = json.loads((ROOT / "final_submission.ipynb").read_text())
    source = next(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if "SPLIT_CSV =" in "".join(cell.get("source", []))
    )
    tree = ast.parse(source)
    payload = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "b64decode" and node.args and isinstance(node.args[0], ast.Constant):
                payload = node.args[0].value
                break
    if not isinstance(payload, str):
        raise RuntimeError("Could not recover fixed split from final_submission.ipynb")
    split = pd.read_csv(io.StringIO(gzip.decompress(base64.b64decode(payload)).decode()))
    original = pd.read_csv(DATA / "train.csv")
    pd.testing.assert_frame_equal(
        split[original.columns].set_index("id").sort_index(),
        original.set_index("id").sort_index(),
    )
    split["class_idx"] = split.sound_class.map({v: i for i, v in enumerate(CLASSES)})
    if split.isna().any().any():
        raise ValueError("Invalid fixed split")
    fit = split[split.split == "train"].reset_index(drop=True)
    valid = split[split.split == "validation"].reset_index(drop=True)
    if (len(fit), len(valid)) != (9600, 2400):
        raise ValueError("Unexpected split sizes")
    return fit, valid


def read_wave(path: Path) -> torch.Tensor:
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        rate = handle.getframerate()
        width = handle.getsampwidth()
        frames = handle.getnframes()
        raw = handle.readframes(frames)
    expected = (2, FEATURE["sample_rate"], FEATURE["samples"])
    if (channels, rate, frames) != expected or width != 2:
        raise ValueError(f"Unexpected WAV format: {path}")
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return torch.from_numpy(x.reshape(-1, 2).T.copy())


class WaveDataset(Dataset):
    def __init__(self, frame: pd.DataFrame):
        self.frame = frame.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.frame.iloc[index]
        filename = str(row.filename)
        if Path(filename).name != filename:
            raise ValueError("Expected a plain WAV filename")
        return {
            "wave": read_wave(DATA / "train_audio" / filename),
            "target": int(row.class_idx),
            "id": str(row.id),
        }


class FeatureExtractor(nn.Module):
    def __init__(self, temporal_maps: bool = False):
        super().__init__()
        self.temporal_maps = temporal_maps
        freq = torch.linspace(0, FEATURE["sample_rate"] / 2, FEATURE["n_fft"] // 2 + 1)
        lo = 2595 * math.log10(1 + FEATURE["f_min"] / 700)
        hi = 2595 * math.log10(1 + FEATURE["f_max"] / 700)
        edges = 700 * (10 ** (torch.linspace(lo, hi, FEATURE["n_mels"] + 2) / 2595) - 1)
        mel = torch.minimum(
            (freq[None] - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None],
            (edges[2:, None] - freq[None]) / (edges[2:] - edges[1:-1])[:, None],
        ).clamp_min(0)
        mel = mel / mel.sum(1, keepdim=True).clamp_min(1e-12)
        self.register_buffer("mel", mel)
        self.register_buffer("window", torch.hann_window(FEATURE["win_length"]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, samples = x.shape
        z = torch.stft(
            x.reshape(batch * channels, samples),
            n_fft=FEATURE["n_fft"],
            hop_length=FEATURE["hop_length"],
            win_length=FEATURE["win_length"],
            window=self.window,
            return_complex=True,
        ).reshape(batch, channels, FEATURE["n_fft"] // 2 + 1, -1)
        power = torch.einsum("mf,bcft->bcmt", self.mel, z.abs().square())
        db = 10 * torch.log10(power.clamp_min(FEATURE["eps"]))
        peak = db.amax(dim=(1, 2, 3), keepdim=True)
        logmel = 2 * (db - peak).clamp(-FEATURE["dynamic_range_db"], 0) / FEATURE["dynamic_range_db"] + 1
        ild = (db[:, 0] - db[:, 1]).clamp(
            -FEATURE["ild_clip_db"], FEATURE["ild_clip_db"]
        ) / FEATURE["ild_clip_db"]
        cross = z[:, 0] * z[:, 1].conj()
        real = torch.einsum("mf,bft->bmt", self.mel, cross.real)
        imag = torch.einsum("mf,bft->bmt", self.mel, cross.imag)
        norm = (real.square() + imag.square()).sqrt().clamp_min(FEATURE["eps"])
        features = torch.stack([logmel[:, 0], logmel[:, 1], ild, real / norm, imag / norm], dim=1)
        if self.temporal_maps:
            mono = logmel.mean(dim=1)
            delta = F.pad(mono[:, :, 1:] - mono[:, :, :-1], (1, 0))
            features = torch.cat([features, delta[:, None], delta.clamp_min(0)[:, None]], dim=1)
        return features


def random_time_shift(x: torch.Tensor, probability: float) -> torch.Tensor:
    if probability == 0:
        return x
    apply = torch.rand(x.shape[0], device=x.device) < probability
    max_shift = FEATURE["sample_rate"] // 4
    shifts = torch.randint(-max_shift, max_shift + 1, (x.shape[0],), device=x.device)
    shifts = shifts * apply
    indices = (torch.arange(x.shape[-1], device=x.device)[None] - shifts[:, None]) % x.shape[-1]
    return x.gather(2, indices[:, None].expand(-1, x.shape[1], -1))


def add_colored_stereo_noise(
    x: torch.Tensor, probability: float, snr_min: float, snr_max: float
) -> torch.Tensor:
    if probability == 0:
        return x
    batch, _, samples = x.shape
    apply = (torch.rand(batch, 1, 1, device=x.device) < probability).to(x.dtype)
    common = torch.randn(batch, 1, samples, device=x.device, dtype=x.dtype)
    independent = torch.randn_like(x)
    kernel = random.choice((1, 5, 17))
    if kernel > 1:
        common = F.avg_pool1d(common, kernel, stride=1, padding=kernel // 2)
        independent = F.avg_pool1d(independent, kernel, stride=1, padding=kernel // 2)
    mix = torch.rand(batch, 1, 1, device=x.device, dtype=x.dtype) * 0.8
    noise = mix.sqrt() * common + (1 - mix).sqrt() * independent
    noise_rms = noise.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-8)
    signal_rms = x.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-5)
    snr = torch.empty(batch, 1, 1, device=x.device).uniform_(snr_min, snr_max)
    scale = signal_rms * torch.pow(10.0, -snr / 20.0) / noise_rms
    return (x + apply * scale * noise).clamp(-1, 1)


def augment_wave(x: torch.Tensor, cfg: Config) -> torch.Tensor:
    if cfg.gain_prob:
        apply = (torch.rand(x.shape[0], 1, 1, device=x.device) < cfg.gain_prob).to(x.dtype)
        gain = torch.empty(x.shape[0], 1, 1, device=x.device).uniform_(0.7, 1.3)
        x = x * (1 + apply * (gain - 1))
    x = random_time_shift(x, cfg.shift_prob)
    return add_colored_stereo_noise(x, cfg.noise_prob, cfg.snr_min, cfg.snr_max)


def mask_features(x: torch.Tensor, probability: float) -> torch.Tensor:
    if probability == 0:
        return x
    result = x.clone()
    for i in range(len(result)):
        if torch.rand((), device=x.device) >= probability:
            continue
        time_width = int(torch.randint(4, 21, (), device=x.device))
        time_start = int(torch.randint(0, x.shape[-1] - time_width + 1, (), device=x.device))
        result[i, :, :, time_start:time_start + time_width] = 0
        freq_width = int(torch.randint(2, 9, (), device=x.device))
        freq_start = int(torch.randint(0, x.shape[-2] - freq_width + 1, (), device=x.device))
        result[i, :, freq_start:freq_start + freq_width, :] = 0
    return result


def mirror_features(x: torch.Tensor, probability: float) -> torch.Tensor:
    mask = torch.rand(len(x), device=x.device) < probability
    if not mask.any():
        return x
    result = x.clone()
    swapped = x[mask].clone()
    swapped[:, 0] = x[mask, 1]
    swapped[:, 1] = x[mask, 0]
    swapped[:, 2].neg_()
    swapped[:, 4].neg_()
    result[mask] = swapped
    return result


class ConvBNAct(nn.Sequential):
    def __init__(self, cin: int, cout: int, kernel: int = 3, stride: int = 1, groups: int = 1):
        super().__init__(
            nn.Conv2d(cin, cout, kernel, stride, kernel // 2, groups=groups, bias=False),
            nn.BatchNorm2d(cout),
            nn.SiLU(),
        )


class SpatialBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.body = nn.Sequential(
            ConvBNAct(cin, cin, stride=stride, groups=cin),
            nn.Conv2d(cin, cout, 1, bias=False),
            nn.BatchNorm2d(cout),
        )
        self.skip = nn.Identity() if cin == cout and stride == 1 else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout)
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.body(x) + self.skip(x))


class LabelCNN(nn.Module):
    def __init__(self, head: str, dropout: float, feature_mode: str = "none"):
        super().__init__()
        self.head_type = head
        self.feature_mode = feature_mode
        input_channels = 7 if feature_mode == "temporal_maps" else 5
        self.stem = ConvBNAct(input_channels, CHANNELS[0], stride=2)
        self.blocks = nn.Sequential(*[
            SpatialBlock(a, b, stride)
            for a, b, stride in zip(CHANNELS[:-1], CHANNELS[1:], [1, 1, 2, 2, 1, 1])
        ])
        channels = CHANNELS[-1]
        if head == "global":
            head_features = channels * 2
        elif head == "tpp":
            head_features = channels * 2 * (1 + 2 + 4)
        elif head == "attention":
            self.attention = nn.Sequential(
                nn.Conv1d(channels, channels // 4, 1),
                nn.SiLU(),
                nn.Conv1d(channels // 4, 1, 1),
            )
            head_features = channels * 2
        else:
            raise ValueError(head)
        descriptor_dims = {"none": 0, "temporal_maps": 0, "temporal_desc": 11,
                           "spectral_desc": 8, "combined_desc": 19}
        descriptor_dim = descriptor_dims[feature_mode]
        if descriptor_dim:
            self.descriptor_projection = nn.Sequential(
                nn.BatchNorm1d(descriptor_dim),
                nn.Linear(descriptor_dim, 32),
                nn.SiLU(),
                nn.Dropout(dropout),
            )
            head_features += 32
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(head_features, len(CLASSES))

    @staticmethod
    def stats(x: torch.Tensor, dims: tuple[int, ...]) -> torch.Tensor:
        average = x.mean(dim=dims)
        variance = (x.square().mean(dim=dims) - average.square()).clamp_min(1e-6)
        return torch.cat([average, variance.sqrt()], dim=1)

    @staticmethod
    def autocorrelation(envelope: torch.Tensor, lag: int) -> torch.Tensor:
        centered = envelope - envelope.mean(dim=1, keepdim=True)
        left, right = centered[:, :-lag], centered[:, lag:]
        denominator = (left.square().mean(1) * right.square().mean(1)).sqrt().clamp_min(1e-8)
        return (left * right).mean(1) / denominator

    @classmethod
    def temporal_descriptors(cls, inputs: torch.Tensor) -> torch.Tensor:
        relative_db = ((inputs[:, :2] - 1.0) * 40.0).clamp(-80, 0)
        power = torch.pow(10.0, relative_db / 10.0).mean(dim=1)
        envelope = power.mean(dim=1)
        envelope_mean = envelope.mean(dim=1).clamp_min(1e-8)
        delta = power[:, :, 1:] - power[:, :, :-1]
        delta_abs = delta.abs().mean(dim=1)
        positive_flux = delta.clamp_min(0).mean(dim=1) / envelope_mean[:, None]
        threshold = positive_flux.mean(1, keepdim=True) + positive_flux.std(1, keepdim=True, unbiased=False)
        peaks = ((positive_flux[:, 1:-1] > positive_flux[:, :-2])
                 & (positive_flux[:, 1:-1] >= positive_flux[:, 2:])
                 & (positive_flux[:, 1:-1] > threshold)).float().mean(1)
        return torch.stack([
            envelope.amax(1) / envelope_mean,
            envelope.std(1, unbiased=False) / envelope_mean,
            *[cls.autocorrelation(envelope, lag) for lag in (5, 10, 20, 40)],
            delta_abs.mean(1),
            torch.quantile(delta_abs, 0.9, dim=1),
            positive_flux.mean(1),
            torch.quantile(positive_flux, 0.9, dim=1),
            peaks,
        ], dim=1)

    @staticmethod
    def spectral_descriptors(inputs: torch.Tensor) -> torch.Tensor:
        relative_db = ((inputs[:, :2] - 1.0) * 40.0).clamp(-80, 0)
        power = torch.pow(10.0, relative_db / 10.0).mean(dim=1)
        total = power.sum(dim=(1, 2)).clamp_min(1e-8)
        ratios = [power[:, lo:hi].sum(dim=(1, 2)) / total
                  for lo, hi in ((0, 5), (5, 18), (18, 49), (49, 64))]
        frequencies = torch.linspace(50 / 7800, 1, power.shape[1], device=power.device)
        frame_sum = power.sum(1).clamp_min(1e-8)
        centroid = (power * frequencies[None, :, None]).sum(1) / frame_sum
        probability = power / frame_sum[:, None]
        entropy = -(probability * probability.clamp_min(1e-12).log()).sum(1) / math.log(power.shape[1])
        flatness = power.clamp_min(1e-12).log().mean(1).exp() / power.mean(1).clamp_min(1e-12)
        return torch.stack([
            *ratios,
            centroid.mean(1),
            centroid.std(1, unbiased=False),
            flatness.mean(1),
            entropy.mean(1),
        ], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        descriptor = None
        if self.feature_mode in ("temporal_desc", "combined_desc"):
            descriptor = self.temporal_descriptors(x)
        if self.feature_mode in ("spectral_desc", "combined_desc"):
            spectral = self.spectral_descriptors(x)
            descriptor = spectral if descriptor is None else torch.cat([descriptor, spectral], dim=1)
        x = self.blocks(self.stem(x))
        if self.head_type == "global":
            pooled = self.stats(x, (2, 3))
        elif self.head_type == "tpp":
            temporal = x.mean(dim=2)
            pieces = []
            for bins in (1, 2, 4):
                for segment in torch.tensor_split(temporal, bins, dim=2):
                    pieces.append(self.stats(segment, (2,)))
            pooled = torch.cat(pieces, dim=1)
        else:
            temporal = x.mean(dim=2)
            weights = self.attention(temporal).softmax(dim=2)
            mean = (temporal * weights).sum(dim=2)
            second = (temporal.square() * weights).sum(dim=2)
            pooled = torch.cat([mean, (second - mean.square()).clamp_min(1e-6).sqrt()], dim=1)
        if descriptor is not None:
            pooled = torch.cat([pooled, self.descriptor_projection(descriptor)], dim=1)
        return self.classifier(self.dropout(pooled))


def measure_mmac(model: nn.Module) -> float:
    rows: list[int] = []
    handles = []

    def count(layer: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        if isinstance(layer, nn.Conv2d):
            value = output.numel() * math.prod(layer.kernel_size) * layer.in_channels // layer.groups
        elif isinstance(layer, nn.Conv1d):
            value = output.numel() * layer.kernel_size[0] * layer.in_channels // layer.groups
        else:
            value = output.numel() * layer.in_features
        rows.append(int(value))

    mode = model.training
    try:
        for layer in model.modules():
            if isinstance(layer, (nn.Conv1d, nn.Conv2d, nn.Linear)):
                handles.append(layer.register_forward_hook(count))
        model.eval()
        with torch.no_grad():
            channels = 7 if getattr(model, "feature_mode", "none") == "temporal_maps" else 5
            model(torch.zeros(1, channels, 64, 201, device=next(model.parameters()).device))
    finally:
        for handle in handles:
            handle.remove()
        model.train(mode)
    return sum(rows) / 1e6


def class_metrics(targets: np.ndarray, predictions: np.ndarray) -> dict[str, object]:
    true_count = np.bincount(targets, minlength=len(CLASSES))
    pred_count = np.bincount(predictions, minlength=len(CLASSES))
    tp = np.bincount(targets[targets == predictions], minlength=len(CLASSES))
    precision = np.divide(tp, pred_count, out=np.zeros(len(CLASSES), dtype=float), where=pred_count > 0)
    recall = np.divide(tp, true_count, out=np.zeros(len(CLASSES), dtype=float), where=true_count > 0)
    f1 = np.divide(2 * tp, true_count + pred_count, out=np.zeros(len(CLASSES), dtype=float), where=true_count + pred_count > 0)
    return {
        "macro_f1": float(f1.mean()),
        "accuracy": float((targets == predictions).mean()),
        "per_class": {
            name: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i])}
            for i, name in enumerate(CLASSES)
        },
    }


def make_loader(frame: pd.DataFrame, cfg: Config, shuffle: bool) -> DataLoader:
    return DataLoader(
        WaveDataset(frame),
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        num_workers=cfg.workers,
        pin_memory=True,
        persistent_workers=cfg.workers > 0,
        generator=torch.Generator().manual_seed(cfg.seed),
    )


def run_epoch(
    model: nn.Module,
    extractor: FeatureExtractor,
    batches: DataLoader,
    cfg: Config,
    optimizer: torch.optim.Optimizer | None,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    all_ids: list[str] = []
    all_targets: list[int] = []
    all_probabilities: list[np.ndarray] = []
    for batch in batches:
        wave = batch["wave"].to(cfg.device, non_blocking=True)
        target = batch["target"].to(cfg.device, non_blocking=True)
        if training:
            wave = augment_wave(wave, cfg)
        with torch.no_grad():
            features = extractor(wave)
            if training:
                features = mirror_features(features, cfg.mirror_prob)
                features = mask_features(features, cfg.mask_prob)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(features)
            loss = F.cross_entropy(logits, target, label_smoothing=cfg.label_smoothing)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                optimizer.step()
        total_loss += float(loss.detach()) * len(target)
        all_ids.extend(batch["id"])
        all_targets.extend(target.cpu().tolist())
        all_probabilities.append(logits.detach().softmax(1).cpu().numpy())
    targets = np.asarray(all_targets)
    probabilities = np.concatenate(all_probabilities)
    metrics = class_metrics(targets, probabilities.argmax(1))
    metrics["loss"] = total_loss / len(targets)
    return metrics, {
        "ids": np.asarray(all_ids),
        "targets": targets,
        "probabilities": probabilities,
    }


def main() -> None:
    cfg = parse_args()
    validate_config(cfg)
    if cfg.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    seed_everything(cfg.seed)
    output = ROOT / "output" / "label_experiments" / cfg.name
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty run: {output}")
    output.mkdir(parents=True, exist_ok=True)
    fit, valid = load_fixed_split()
    if cfg.limit_train:
        fit = fit.iloc[:cfg.limit_train].copy()
    if cfg.limit_valid:
        valid = valid.iloc[:cfg.limit_valid].copy()
    model = LabelCNN(cfg.head, cfg.dropout, cfg.feature_mode).to(cfg.device)
    extractor = FeatureExtractor(cfg.feature_mode == "temporal_maps").to(cfg.device).eval()
    mmac = measure_mmac(model)
    parameters = sum(p.numel() for p in model.parameters())
    print(json.dumps({"config": asdict(cfg), "parameters": parameters, "mmac": mmac}, indent=2))
    train_loader = make_loader(fit, cfg, shuffle=True)
    valid_loader = make_loader(valid, cfg, shuffle=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    best_score = -1.0
    stale = 0
    best_weights = None
    history: list[dict[str, object]] = []
    for epoch in range(1, cfg.epochs + 1):
        started = time.monotonic()
        train_metrics, _ = run_epoch(model, extractor, train_loader, cfg, optimizer)
        valid_metrics, arrays = run_epoch(model, extractor, valid_loader, cfg, None)
        row = {
            "epoch": epoch,
            "seconds": time.monotonic() - started,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": train_metrics["loss"],
            "train_macro_f1": train_metrics["macro_f1"],
            "valid_loss": valid_metrics["loss"],
            "valid_macro_f1": valid_metrics["macro_f1"],
            "valid_accuracy": valid_metrics["accuracy"],
        }
        history.append(row)
        improved = valid_metrics["macro_f1"] > best_score
        if improved:
            best_score = float(valid_metrics["macro_f1"])
            stale = 0
            best_weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            np.savez_compressed(output / "best_predictions.npz", **arrays)
            (output / "best_metrics.json").write_text(json.dumps(valid_metrics, indent=2))
        else:
            stale += 1
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        print(json.dumps({**row, "best": best_score, "stale": stale}), flush=True)
        scheduler.step()
        if stale >= cfg.patience:
            break
    if best_weights is None:
        raise RuntimeError("Training produced no checkpoint")
    torch.save({"config": asdict(cfg), "state_dict": best_weights}, output / "best_model.pt")
    summary = {
        "name": cfg.name,
        "best_macro_f1": best_score,
        "best_epoch": int(pd.DataFrame(history).loc[pd.DataFrame(history).valid_macro_f1.idxmax(), "epoch"]),
        "epochs_ran": len(history),
        "parameters": parameters,
        "mmac": mmac,
        "config": asdict(cfg),
        "config_sha256": hashlib.sha256(json.dumps(asdict(cfg), sort_keys=True).encode()).hexdigest(),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print("SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
