#!/usr/bin/env python3
"""방향 CNN을 고정하고 마지막 각도 head만 학습 데이터로 재학습한다.

깨끗한 특징과 좌우반전 특징을 한 번 추출해 CPU에서도 반복 학습한다.
추론 구조·연산량은 기존 모델과 같으며 기존 체크포인트는 수정하지 않는다.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

import direction_bn_refresh as R

X, E = R.X, R.E


@torch.inference_mode()
def embeddings(model, frame, spec):
    captured = []
    hook = model.azimuth_head.register_forward_pre_hook(
        lambda module, args: captured.append(args[0].detach().cpu()))
    started = time.monotonic()
    try:
        for step, batch in enumerate(R.loader(frame, spec), 1):
            features = batch["features"].to(X.T.DEVICE)
            # (표본, 좌우반전 여부, 특징) 순서를 보존한다.
            inputs = torch.stack((features, X.T.mirror_features(features)), dim=1)
            model(inputs.flatten(0, 1))
            if step % 50 == 0:
                print(f"embedding batches={step} seconds={time.monotonic()-started:.1f}", flush=True)
    finally:
        hook.remove()
    return torch.cat(captured).reshape(len(frame), 2, -1)


def fit_head(original, features, targets, sigma, epochs=48, seed=1709):
    """고정 일정의 마지막 head 학습. validation으로 epoch를 고르지 않는다."""
    torch.manual_seed(seed)
    head = copy.deepcopy(original).cpu().train()
    prior_weight, prior_bias = original.weight.detach().cpu(), original.bias.detach().cpu()
    optimizer = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=1e-5)
    angles = torch.as_tensor(X.T.AZIMUTHS, dtype=torch.float32)
    soft = torch.exp(-.5 * ((angles[targets, None] - angles[None]) / sigma) ** 2)
    soft /= soft.sum(1, keepdim=True)
    rng = torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        permutation = torch.randperm(len(features), generator=rng)
        total = 0.
        for indices in permutation.split(512):
            # backbone에 dropout을 다시 넣지 않고 head 입력에만 기존 0.15를 적용한다.
            logits = head(F.dropout(features[indices], .15, training=True))
            loss = -(soft[indices] * F.log_softmax(logits, -1)).sum(-1).mean()
            anchor = ((head.weight-prior_weight).square().sum()
                      + (head.bias-prior_bias).square().sum())
            loss = loss + .01 * anchor
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(indices)
        scheduler.step()
        if (epoch+1) % 16 == 0:
            print(f"head sigma={sigma} epoch={epoch+1}/{epochs} loss={total/len(features):.6f}", flush=True)
    return head.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="direction_attn_576ep")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--sigmas", default="6,3")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    frame, fold_of = X.folds()
    split = "full" if args.full else f"fold{args.fold}"
    output = X.PROJECT_ROOT / "output" / "head_refit" / args.source / split
    output.mkdir(parents=True, exist_ok=True)
    model, source_path, spec = R.make_model(args.source, split)
    source_hash = R.digest(source_path)
    cache = output / "embeddings.npz"
    ids = frame.id.to_numpy(dtype=str)
    if cache.exists():
        stored = np.load(cache, allow_pickle=False)
        assert stored["source_sha256"].item() == source_hash
        assert np.array_equal(stored["ids"], ids)
        features = torch.from_numpy(stored["features"])
    else:
        features = embeddings(model, frame, spec)
        np.savez(cache, features=features.numpy(), ids=ids, source_sha256=source_hash)
    fit_mask = np.ones(len(frame), bool) if args.full else fold_of != args.fold
    targets = np.searchsorted(np.asarray(X.T.AZIMUTHS), frame.azimuth.to_numpy())
    paired_targets = np.stack((targets, len(X.T.AZIMUTHS)-1-targets), axis=1)
    fit_features = features[fit_mask].flatten(0, 1)
    fit_targets = torch.as_tensor(paired_targets[fit_mask].reshape(-1))
    report = {"source": args.source, "source_sha256": source_hash, "split": split,
              "epochs": 48, "seed": 1709, "lr": 3e-4, "weight_decay": 1e-4,
              "anchor_penalty": .01, "dropout": .15,
              "fit_ids": ids[fit_mask].tolist(), "val_ids": ids[~fit_mask].tolist(),
              "mmac": X.engine.count_mmac(copy.deepcopy(model).cpu(), (5, 128, 101)),
              "variants": {}}
    baseline = None if args.full else E.assemble(
        ["stereo_mel64", "student_mel128"], args.source, [args.fold], .55)
    original_head = copy.deepcopy(model.azimuth_head).cpu()
    if baseline is not None:
        with torch.inference_mode():
            original_prob = original_head(features[~fit_mask, 0]).softmax(-1).numpy()
        report["baseline_expected_changes"] = int(np.sum(
            E.fusion.decode_azimuth(original_prob) != baseline["pred_az"]))
        assert report["baseline_expected_changes"] == 0, "특징·ID 순서 재현 실패"
    for sigma in [float(value) for value in args.sigmas.split(",")]:
        head = fit_head(original_head, fit_features, fit_targets, sigma)
        model.azimuth_head.load_state_dict(head.state_dict())
        path = output / f"sigma_{sigma}_model.pt"
        torch.save(model.state_dict(), path)
        info = {"sigma_degrees": sigma, "checkpoint_sha256": R.digest(path)}
        if baseline is not None:
            with torch.inference_mode():
                probs = head(features[~fit_mask, 0]).softmax(-1).numpy()
            np.savez(output / f"sigma_{sigma}_pred.npz", az_prob=probs, ids=ids[~fit_mask])
            part = dict(baseline)
            part["pred_az"] = E.fusion.decode_azimuth(probs)
            info["metrics"] = E.metrics(part)
            print(json.dumps({"sigma": sigma, "joint": info["metrics"]["joint"],
                              "angle5": info["metrics"]["azimuth_5"],
                              "mae": info["metrics"]["mae"]}), flush=True)
        report["variants"][str(sigma)] = info
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"saved {output}", flush=True)


if __name__ == "__main__":
    main()
