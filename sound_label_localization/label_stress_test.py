#!/usr/bin/env python3
"""Compare saved label checkpoints under train-only synthetic noise."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from label_experiments import (
    Config,
    FeatureExtractor,
    LabelCNN,
    ROOT,
    add_colored_stereo_noise,
    class_metrics,
    load_fixed_split,
    make_loader,
    seed_everything,
)


def evaluate(run: str, snr: float | None, seed: int) -> dict[str, object]:
    checkpoint_path = ROOT / "output" / "label_experiments" / run / "best_model.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    saved = checkpoint["config"]
    cfg = Config(name=f"stress_{run}", seed=seed, batch_size=64, workers=4)
    feature_mode = saved.get("feature_mode", "none")
    model = LabelCNN(saved["head"], saved["dropout"], feature_mode).cuda().eval()
    model.load_state_dict(checkpoint["state_dict"])
    extractor = FeatureExtractor(feature_mode == "temporal_maps").cuda().eval()
    _, valid = load_fixed_split()
    loader = make_loader(valid, cfg, shuffle=False)
    seed_everything(seed)
    targets: list[int] = []
    probabilities: list[np.ndarray] = []
    with torch.inference_mode():
        for batch in loader:
            wave = batch["wave"].cuda(non_blocking=True)
            if snr is not None:
                wave = add_colored_stereo_noise(wave, 1.0, snr, snr)
            logits = model(extractor(wave))
            targets.extend(batch["target"].numpy().tolist())
            probabilities.append(logits.softmax(1).cpu().numpy())
    y = np.asarray(targets)
    pred = np.concatenate(probabilities).argmax(1)
    result = class_metrics(y, pred)
    result.update(run=run, snr_db=snr, stress_seed=seed)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--snr", nargs="+", type=float, default=[20.0, 10.0, 5.0])
    parser.add_argument("--seed", type=int, default=20260914)
    args = parser.parse_args()
    results = []
    for run in args.runs:
        clean_path = ROOT / "output" / "label_experiments" / run / "best_metrics.json"
        clean = json.loads(clean_path.read_text())
        clean.update(run=run, snr_db=None, stress_seed=args.seed)
        results.append(clean)
        for snr in args.snr:
            result = evaluate(run, snr, args.seed)
            results.append(result)
            print(json.dumps({k: result[k] for k in ("run", "snr_db", "macro_f1", "accuracy")}), flush=True)
    destination = ROOT / "output" / "label_experiments" / "stress_results.json"
    destination.write_text(json.dumps(results, indent=2))
    print("Created", destination)


if __name__ == "__main__":
    main()
