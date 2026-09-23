#!/usr/bin/env python3
"""분류 입력의 신규 후보를 R0/R1에서 평가한다. Kaggle 제출 기능은 없다."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import time

os.environ.setdefault("V9_WORKERS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import class_frontend as C
import class_frontend as RESOURCE_FRONTEND
import evaluate_oof as E
import training_checkpoint as K

X, T = C.X, C.X.T
OUT = X.PROJECT_ROOT / "output" / "class_frontend_study"
RESOURCE_DIR = OUT
SPECS = {
    "r81_logpcen": {"mode": "logpcen", "epochs": 48},
    "r81_pcen": {"mode": "pcen", "epochs": 48},
}


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def loader(frame, augment, seed=17, audio_dir=None):
    config = X.engine.resolve_config(C.CONFIG)[0]
    dataset = C.FrontendDataset(frame, audio_dir or T.train_audio, augment, config,
                               noise_prob=.5 if augment else 0., snr_range=(10., 30.))
    generator = torch.Generator().manual_seed(seed)
    options = dict(X.engine.LOADER_OPTS)
    return DataLoader(dataset, shuffle=augment, generator=generator, **options), generator


def fit_resources(fit, fold):
    # 같은 fold의 두 입력 후보는 fit 전용 에너지 기준과 기존 선생 확률을 공유한다.
    tag = "full" if fold is None else f"fold{fold}"
    path = RESOURCE_DIR / f"{tag}_resources.npz"
    RESOURCE_DIR.mkdir(parents=True, exist_ok=True)
    ids = fit.id.to_numpy(dtype=str)
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            assert np.array_equal(ids, data["ids"])
            return float(data["energy_scale"]), data["teacher_prob"].copy()
    resource_data = RESOURCE_FRONTEND.FrontendDataset(
        fit, T.train_audio, False, X.engine.resolve_config(RESOURCE_FRONTEND.CONFIG)[0])
    clean = DataLoader(resource_data, shuffle=False, **X.engine.LOADER_OPTS)
    total, elements = 0., 0
    for batch in clean:
        power = batch["features"][:, 1].double()
        total += float(power.sum())
        elements += power.numel()
    scale = total / elements
    assert np.isfinite(scale) and scale > 0
    if fold is None:
        teachers = X.load_teachers(0)
        names = ["v5_nohand_B_full_model.pt", "v5_nohand_s2_B_full_model.pt",
                 "v8_teacher_2017_full_model.pt"]
        for model, name in zip(teachers, names):
            model.load_state_dict(torch.load(X.BASE_FULL / name, map_location=T.DEVICE,
                                             weights_only=True))
    else:
        teachers = X.load_teachers(fold)
    plain = X.plain_loader(fit, T.train_audio, "train")
    hand = torch.zeros(len(fit), 0, device=T.DEVICE)
    rows = {str(name): index for index, name in enumerate(fit.id)}
    teacher = np.mean([X.B.predict(model, plain, hand, rows) for model in teachers], axis=0)
    np.savez(path, ids=ids, energy_scale=np.array(scale), teacher_prob=teacher)
    print(f"Resources ready: {tag} fit={len(fit)}", flush=True)
    return scale, teacher


def predict(model, frame, audio_dir=None):
    model.eval()
    batches, _ = loader(frame, False, audio_dir=audio_dir)
    result = []
    with torch.inference_mode():
        for batch in batches:
            result.append(model(batch["features"].to(T.DEVICE)).softmax(-1).cpu().numpy())
    return np.concatenate(result)


def train(name, fold):
    spec = SPECS[name]
    directory = X.IMPROVE_ROOT / name
    directory.mkdir(parents=True, exist_ok=True)
    tag = "full" if fold is None else f"fold{fold}"
    prediction_path = directory / f"{tag}_pred.npz"
    model_path = directory / f"{tag}_model.pt"
    frame, fold_of = X.folds()
    fit = frame if fold is None else frame[fold_of != fold].reset_index(drop=True)
    val = None if fold is None else frame[fold_of == fold].reset_index(drop=True)
    if model_path.exists() and (fold is None or prediction_path.exists()):
        if fold is not None:
            with np.load(prediction_path, allow_pickle=False) as data:
                assert np.array_equal(val.id.to_numpy(dtype=str), data["ids"])
        print(f"Reuse {name} {tag}", flush=True)
        return
    energy_scale, teacher_prob = fit_resources(fit, fold)
    seed = X.SEED + (0 if fold is None else fold) + spec.get("seed_shift", 0)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = C.FrontendStudent(spec["mode"], energy_scale).to(T.DEVICE)
    fit_loader, generator = loader(fit, True, seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, spec["epochs"], eta_min=.00001)
    target = torch.from_numpy(teacher_prob).float().to(T.DEVICE)
    target = (target.clamp_min(1e-8).log() / X.Q.DISTILL_T).softmax(-1)
    row_of = {str(value): index for index, value in enumerate(fit.id)}
    contract = K.contract_for(fit, {
        "name": name, "spec": spec, "seed": seed, "energy_scale": energy_scale,
        "aug": {"noise_prob": .5, "snr_range": [10., 30.]},
        "kd_weight": X.Q.DISTILL_WEIGHT, "temperature": X.Q.DISTILL_T,
        "source_hashes": K.source_hashes([__file__, C.__file__, RESOURCE_FRONTEND.__file__,
                                           X.__file__, K.__file__]),
    })
    save(directory / f"{tag}_contract.json", {**contract, "fit_ids": fit.id.tolist(),
         "validation_ids": [] if val is None else val.id.tolist(), "test_used": False})
    state_path = directory / f"{tag}_state.pt"
    epoch0 = 0
    if state_path.exists():
        epoch0, _ = K.restore_checkpoint(state_path, contract, model, optimizer, scheduler, generator)
    log = X.make_logger(directory / "train.log")
    log(f"START {name} {tag} seed={seed} fit={len(fit)} time={time.strftime('%Y-%m-%d %H:%M:%S')}")
    started = time.monotonic()
    for epoch in range(epoch0 + 1, spec["epochs"] + 1):
        generator.manual_seed(seed * 1000 + epoch)
        model.train()
        loss_sum, count = 0., 0
        for batch in fit_loader:
            features = batch["features"].to(T.DEVICE, non_blocking=True)
            labels = batch["class_idx"].to(T.DEVICE, non_blocking=True)
            rows = torch.as_tensor([row_of[name] for name in batch["id"]], device=T.DEVICE)
            logits = model(features)
            hard = F.cross_entropy(logits, labels)
            kd = F.kl_div(F.log_softmax(logits / X.Q.DISTILL_T, -1), target[rows],
                          reduction="batchmean") * X.Q.DISTILL_T ** 2
            loss = (1 - X.Q.DISTILL_WEIGHT) * hard + X.Q.DISTILL_WEIGHT * kd
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(labels)
            count += len(labels)
        scheduler.step()
        if epoch % 4 == 0 or epoch == spec["epochs"]:
            log(f"{name} {tag} epoch={epoch}/{spec['epochs']} loss={loss_sum/count:.6f} elapsed={time.monotonic()-started:.1f}s")
            K.save_checkpoint(state_path, contract, model, optimizer, scheduler, epoch, generator)
    temporary = model_path.with_suffix(".tmp")
    torch.save(model.state_dict(), temporary)
    temporary.replace(model_path)
    if val is not None:
        probability = predict(model, val)
        assert np.isfinite(probability).all() and np.allclose(probability.sum(1), 1., atol=2e-6)
        np.savez(prediction_path, ids=val.id.to_numpy(dtype=str), class_prob=probability)
    save(directory / f"{tag}_provenance.json", {
        "contract": contract, "seconds": time.monotonic()-started,
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "mmac_conv_linear": C.mmac(spec["mode"]),
        "frontend": C.DESCRIPTION,
        "frontend_parameters": C.PARAMETERS,
    })


def evaluate(name, folds):
    baseline = E.assemble(["stereo_mel64", "student_mel128"], "direction_attn_576ep", folds, .55)
    candidate = E.assemble(["stereo_mel64", name], "direction_attn_576ep", folds, .55)
    return {"baseline": E.metrics(baseline), "candidate": E.metrics(candidate),
            "comparison": E.paired_bootstrap(candidate, baseline)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", choices=list(SPECS))
    parser.add_argument("--fold", type=int)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    assert torch.cuda.is_available(), "GPU is required"
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    contract = {"candidates": SPECS, "direction": "direction_attn_576ep",
                "partner": "stereo_mel64", "class_weight": .55,
                "r0_min_delta": .003, "r1_min_delta": 0., "combined_min_delta": .005,
                "combined_ci95_low_must_be_positive": True, "automatic_submission": False}
    path = OUT / "contract.json"
    if path.exists():
        assert json.loads(path.read_text()) == contract
    else:
        save(path, contract)
    if args.full:
        assert args.name
        train(args.name, None)
        return
    for name in [args.name] if args.name else SPECS:
        cost = C.mmac(SPECS[name]["mode"]) + 36.9328 + 29.239304
        assert cost < 100., cost
        print(f"Candidate {name} Conv2d/Linear MMAC={cost:.6f}", flush=True)
        if args.fold is not None:
            train(name, args.fold)
            continue
        train(name, 0)
        r0 = evaluate(name, [0])
        save(OUT / f"{name}_r0.json", r0)
        delta0 = r0["comparison"]["observed_delta"]
        print(f"R0 {name} joint_delta={delta0:+.6f}", flush=True)
        if delta0 < contract["r0_min_delta"]:
            save(OUT / f"{name}_selection.json", {"passed": False, "stage": "R0", "delta": delta0})
            continue
        train(name, 1)
        r1, combined = evaluate(name, [1]), evaluate(name, [0, 1])
        passed = (r1["comparison"]["observed_delta"] >= 0
                  and combined["comparison"]["observed_delta"] >= .005
                  and combined["comparison"]["ci95_low"] > 0)
        save(OUT / f"{name}_selection.json", {"passed": passed, "r0": r0, "r1": r1, "combined": combined})
        print(f"CONFIRM {name} passed={passed} delta={combined['comparison']['observed_delta']:+.6f}", flush=True)


if __name__ == "__main__":
    main()
