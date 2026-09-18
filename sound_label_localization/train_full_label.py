#!/usr/bin/env python3
"""Train the selected augmented label model on all provided train data."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

import pandas as pd
import torch

from label_experiments import (
    CLASSES,
    Config,
    DATA,
    FeatureExtractor,
    LabelCNN,
    ROOT,
    make_loader,
    measure_mmac,
    run_epoch,
    seed_everything,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="noise_mask_full_s17")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument(
        "--feature-mode",
        choices=["none", "temporal_maps", "temporal_desc", "spectral_desc", "combined_desc"],
        default="none",
    )
    args = parser.parse_args()
    cfg = Config(
        name=args.name,
        seed=args.seed,
        epochs=args.epochs,
        patience=args.epochs,
        feature_mode=args.feature_mode,
        noise_prob=0.5,
        snr_min=10.0,
        snr_max=30.0,
        mask_prob=0.25,
    )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    seed_everything(cfg.seed)
    output = ROOT / "output" / "label_experiments" / cfg.name
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty run: {output}")
    output.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(DATA / "train.csv")
    train["class_idx"] = train.sound_class.map({v: i for i, v in enumerate(CLASSES)})
    if len(train) != 12000 or train.class_idx.isna().any():
        raise ValueError("Unexpected training data")
    model = LabelCNN("global", cfg.dropout, cfg.feature_mode).cuda()
    extractor = FeatureExtractor(cfg.feature_mode == "temporal_maps").cuda().eval()
    loader = make_loader(train, cfg, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    history = []
    for epoch in range(1, cfg.epochs + 1):
        metrics, _ = run_epoch(model, extractor, loader, cfg, optimizer)
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": metrics["loss"],
            "train_macro_f1": metrics["macro_f1"],
            "train_accuracy": metrics["accuracy"],
        }
        history.append(row)
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        print(json.dumps(row), flush=True)
        scheduler.step()
    checkpoint = {
        "config": asdict(cfg),
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "training_rows": len(train),
        "parameters": sum(p.numel() for p in model.parameters()),
        "mmac": measure_mmac(model),
    }
    torch.save(checkpoint, output / "final_model.pt")
    (output / "summary.json").write_text(json.dumps({k: v for k, v in checkpoint.items() if k != "state_dict"}, indent=2))
    print("Created", output / "final_model.pt")


if __name__ == "__main__":
    main()
