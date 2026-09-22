#!/usr/bin/env python3
"""학습 데이터로만 방향 모델의 BatchNorm 통계를 재추정한다.

잡음·마스크·dropout 학습과 깨끗한 추론의 통계 차이를 검사한다.
기존 가중치는 보존하며 validation/test는 통계 추정에 사용하지 않는다.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("V9_WORKERS", "0")

import numpy as np
import torch
from torch.utils.data import DataLoader

import improve_experiments as X
import evaluate_oof as E


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_model(name, split):
    spec = X.EXPERIMENTS[name]
    model = X.build_direction_model(
        spec["channels"], spec.get("arch", "gap"), spec.get("freq_keep", 1),
        X.direction_in_channels(spec), spec.get("time_stride", 16))
    path = X.IMPROVE_ROOT / name / f"{split}_model.pt"
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(X.T.DEVICE).eval(), path, spec


def loader(frame, spec):
    config = X.engine.resolve_config(spec.get("config_name", "v4"))[0]
    dataset = X.engine.make_dataset(frame, X.T.train_audio, False, config, None)
    return DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)


@torch.inference_mode()
def refresh(model, fit, spec):
    """평균·분산만 갱신한다. 각 배치에 실제 좌우반전 표본도 넣는다."""
    model.eval()
    layers = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    for layer in layers:
        layer.reset_running_stats()
        layer.momentum = None
        layer.train()
    started = time.monotonic()
    for step, batch in enumerate(loader(fit, spec), 1):
        features = batch["features"].to(X.T.DEVICE)
        model(torch.cat((features, X.T.mirror_features(features))))
        if step % 50 == 0:
            print(f"refresh batches={step} seconds={time.monotonic()-started:.1f}", flush=True)
    model.eval()
    return model


def interpolate_stats(original, refreshed, fraction):
    state = {key: value.clone() for key, value in original.items()}
    for key in state:
        if key.endswith(("running_mean", "running_var")):
            state[key] = torch.lerp(original[key], refreshed[key], fraction)
        elif key.endswith("num_batches_tracked"):
            state[key] = refreshed[key].clone()
    return state


@torch.inference_mode()
def predict_variants(model, states, validation, spec):
    outputs = {str(fraction): [] for fraction in states}
    for batch in loader(validation, spec):
        features = batch["features"].to(X.T.DEVICE)
        for fraction, state in states.items():
            model.load_state_dict(state)
            outputs[str(fraction)].append(model(features)[1].softmax(-1).cpu().numpy())
    return {key: np.concatenate(value) for key, value in outputs.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="direction_attn_576ep")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--fractions", default="0,0.5,1")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    frame, folds = X.folds()
    fit = frame[folds != args.fold].reset_index(drop=True)
    val = frame[folds == args.fold].reset_index(drop=True)
    assert set(fit.id).isdisjoint(val.id)
    output = X.PROJECT_ROOT / "output" / "bn_refresh" / args.source / f"fold{args.fold}"
    output.mkdir(parents=True, exist_ok=True)
    model, source_path, spec = make_model(args.source, f"fold{args.fold}")
    original = copy.deepcopy(model.state_dict())
    started = time.monotonic()
    refresh(model, fit, spec)
    refreshed = copy.deepcopy(model.state_dict())
    fractions = [float(value) for value in args.fractions.split(",")]
    states = {value: interpolate_stats(original, refreshed, value) for value in fractions}
    predictions = predict_variants(model, states, val, spec)
    baseline = E.assemble(["stereo_mel64", "student_mel128"], args.source, [args.fold], .55)
    original_prob = np.load(X.IMPROVE_ROOT / args.source / f"fold{args.fold}_pred.npz")["az_prob"]
    report = {"source": args.source, "source_sha256": digest(source_path),
              "fold": args.fold, "fit_ids": fit.id.tolist(), "val_ids": val.id.tolist(),
              "mmac": X.engine.count_mmac(copy.deepcopy(model).cpu(), (5, 128, 101)),
              "variants": {}}
    for fraction in fractions:
        tag = str(fraction)
        part = dict(baseline)
        part["pred_az"] = E.fusion.decode_azimuth(predictions[tag])
        metrics = E.metrics(part)
        report["variants"][tag] = metrics
        np.savez(output / f"fraction_{tag}_pred.npz", ids=val.id.to_numpy(dtype=str),
                 az_prob=predictions[tag])
        torch.save(states[fraction], output / f"fraction_{tag}_model.pt")
        print(json.dumps({"fraction": fraction, "joint": metrics["joint"],
                          "angle5": metrics["azimuth_5"], "mae": metrics["mae"]}), flush=True)
    if "0.0" in predictions:
        report["baseline_max_abs_diff"] = float(np.abs(predictions["0.0"] - original_prob).max())
        # 보존된 CUDA 예측과 CPU 재추론에는 최대 약 8e-4 수치 차이가 있었다.
        # 확률 허용오차 외에 실제 두 디코더의 예측 불변도 따로 확인한다.
        report["baseline_argmax_changes"] = int(np.sum(
            predictions["0.0"].argmax(1) != original_prob.argmax(1)))
        report["baseline_expected_changes"] = int(np.sum(
            E.fusion.decode_azimuth(predictions["0.0"]) != E.fusion.decode_azimuth(original_prob)))
    report["seconds"] = time.monotonic() - started
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if "0.0" in predictions:
        assert np.allclose(predictions["0.0"], original_prob, atol=1e-3, rtol=1e-3)
        assert report["baseline_argmax_changes"] == report["baseline_expected_changes"] == 0
    print(f"saved {output} seconds={report['seconds']:.1f}", flush=True)


if __name__ == "__main__":
    main()
