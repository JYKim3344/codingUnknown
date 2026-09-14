#!/usr/bin/env python3
"""Replace only labels in an existing submission using a saved label model."""

from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from label_experiments import CLASSES, DATA, FEATURE, FeatureExtractor, LabelCNN, ROOT


class TestWaveDataset(Dataset):
    def __init__(self, frame: pd.DataFrame):
        self.frame = frame.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.frame.iloc[index]
        filename = str(row.filename)
        if Path(filename).name != filename:
            raise ValueError("Expected a plain WAV filename")
        path = DATA / "test_audio" / filename
        with wave.open(str(path), "rb") as handle:
            shape = (handle.getnchannels(), handle.getframerate(), handle.getnframes(), handle.getsampwidth())
            raw = handle.readframes(handle.getnframes())
        if shape != (2, FEATURE["sample_rate"], FEATURE["samples"], 2):
            raise ValueError(f"Unexpected WAV format: {path}")
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        return {"wave": torch.from_numpy(x.reshape(-1, 2).T.copy()), "id": str(row.id)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--base-submission", default=str(ROOT / "submission.csv"))
    parser.add_argument("--output", default=str(ROOT / "submission_label_aug_full.csv"))
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    saved = checkpoint["config"]
    feature_mode = saved.get("feature_mode", "none")
    model = LabelCNN(saved.get("head", "global"), saved.get("dropout", 0.1), feature_mode).cuda().eval()
    model.load_state_dict(checkpoint["state_dict"])
    extractor = FeatureExtractor(feature_mode == "temporal_maps").cuda().eval()
    test = pd.read_csv(DATA / "test.csv", dtype={"id": str})
    sample = pd.read_csv(DATA / "sample_submission.csv", dtype={"id": str})
    base = pd.read_csv(args.base_submission, dtype={"id": str})
    if not base.id.equals(sample.id) or len(test) != len(sample) or set(test.id) != set(sample.id):
        raise ValueError("Submission IDs do not match")
    loader = DataLoader(TestWaveDataset(test), batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    labels: dict[str, str] = {}
    with torch.inference_mode():
        for batch in loader:
            features = extractor(batch["wave"].cuda(non_blocking=True))
            prediction = model(features).argmax(1).cpu().tolist()
            labels.update({ident: CLASSES[index] for ident, index in zip(batch["id"], prediction)})
    output = base.copy()
    output["sound_class"] = output.id.map(labels)
    if output.sound_class.isna().any() or set(output.sound_class) - set(CLASSES):
        raise ValueError("Invalid label predictions")
    destination = Path(args.output)
    output.to_csv(destination, index=False, lineterminator="\n")
    saved_output = pd.read_csv(destination, dtype={"id": str})
    pd.testing.assert_frame_equal(saved_output, output)
    changes = int((output.sound_class != base.sound_class).sum())
    print(json.dumps({"output": str(destination), "rows": len(output), "label_changes": changes}))


if __name__ == "__main__":
    main()
