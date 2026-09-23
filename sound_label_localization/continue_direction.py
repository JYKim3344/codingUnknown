#!/usr/bin/env python3
"""576 epoch 방향 모델에서 낮은 학습률로 96 epoch를 추가 학습한다.

마지막 모델과 마지막 32 epoch의 가중치 평균을 R0에서 선별한 뒤 R1에서 확인한다.
학습 설정은 사전 동결하며 test는 승격·전체 학습 이후 exporter에서만 사용한다.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("V9_WORKERS", "10")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch

import improve_experiments as X
import evaluate_oof as E

PARENT = "direction_attn_576ep"
LAST = "direction_attn_576_ft96"
TAIL = "direction_attn_576_ft96_tail"
NAMES = [LAST, TAIL]
ROOT = X.PROJECT_ROOT / "output" / "continue_direction"
RECIPE = {
    "parent": PARENT, "epochs": 96, "learning_rate": 3e-4, "min_learning_rate": 1e-5,
    "optimizer": "AdamW", "optimizer_reset": True, "weight_decay": 1e-4,
    "scheduler": "CosineAnnealingLR", "grad_clip": 5., "seed_base": 1000017,
    "loss": "soft_azimuth_ce", "sigma_degrees": 6.,
    "tail_epochs": [68, 72, 76, 80, 84, 88, 92, 96],
    "tail_batchnorm": "average floating-point buffers with weights",
    "augmentation": X.EXPERIMENTS[PARENT]["aug"],
    "class_pair": ["stereo_mel64", "student_mel128"], "class_weight": .55,
    "promotion": {"r0_min_delta": .001, "each_fold_nonnegative": True,
                  "combined_min_delta": .001},
    "test_used_for_selection": False,
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def train_split(fold=None):
    split = "full" if fold is None else f"fold{fold}"
    frame, fold_of = X.folds()
    fit = frame if fold is None else frame[fold_of != fold].reset_index(drop=True)
    val = None if fold is None else frame[fold_of == fold].reset_index(drop=True)
    if val is not None:
        assert set(fit.id).isdisjoint(val.id)
    parent_path = X.IMPROVE_ROOT / PARENT / f"{split}_model.pt"
    if not parent_path.exists():
        # 현재 최고 후보의 확인 fold 자체도 새로 학습한다.
        assert fold is not None
        X.run_experiment(PARENT, [fold])
    parent_hash = sha256(parent_path)
    directories = [X.IMPROVE_ROOT / name for name in NAMES]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
    report_path = ROOT / f"{split}_training.json"
    if report_path.exists():
        saved = json.loads(report_path.read_text())
        assert saved["parent_sha256"] == parent_hash
        assert saved["recipe"] == json.loads(json.dumps(RECIPE))
        if all((directory / f"{split}_model.pt").exists() and
               (fold is None or (directory / f"{split}_pred.npz").exists())
               for directory in directories):
            print(f"reuse completed {split}", flush=True)
            return
    seed = RECIPE["seed_base"] + (fold or 0)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    spec = X.EXPERIMENTS[PARENT]
    model = X.build_direction_model(spec["channels"], spec["arch"], spec["freq_keep"])
    mmac = X.engine.count_mmac(model, (5, 128, 101))
    model.load_state_dict(torch.load(parent_path, map_location="cpu", weights_only=True))
    model.to(X.T.DEVICE)
    loader, generator = X.augmented_loader(
        fit, seed, config_name=spec["config_name"], **spec["aug"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=RECIPE["learning_rate"],
                                  weight_decay=RECIPE["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, RECIPE["epochs"], eta_min=RECIPE["min_learning_rate"])
    loss_fn = X.T.SoftAzimuthCELoss(azimuths=X.T.AZIMUTHS, sigma=1.2)
    average, count = None, 0
    started = time.monotonic()
    history = []
    for epoch in range(1, RECIPE["epochs"] + 1):
        generator.manual_seed(seed * 1000 + epoch)
        model.train()
        total, samples = 0., 0
        for batch in loader:
            features = batch["features"].to(X.T.DEVICE, non_blocking=True)
            targets = batch["azimuth_idx"].to(X.T.DEVICE, non_blocking=True)
            loss = loss_fn(model(features)[1], targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), RECIPE["grad_clip"])
            optimizer.step()
            total += float(loss.detach()) * len(features)
            samples += len(features)
        scheduler.step()
        if epoch in RECIPE["tail_epochs"]:
            snapshot = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            count += 1
            if average is None:
                average = snapshot
            else:
                for key, value in snapshot.items():
                    if value.is_floating_point():
                        average[key].lerp_(value, 1. / count)
                    else:
                        average[key].copy_(value)
        history.append({"epoch": epoch, "loss": total / samples,
                        "seconds": time.monotonic() - started})
        if epoch % 8 == 0:
            print(f"{split} epoch={epoch}/96 loss={total/samples:.6f} "
                  f"seconds={time.monotonic()-started:.1f}", flush=True)
            atomic_json(ROOT / f"{split}_progress.json", history)
    last_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    assert count == len(RECIPE["tail_epochs"])
    saved_hashes = {}
    for name, state in zip(NAMES, [last_state, average]):
        directory = X.IMPROVE_ROOT / name
        model_path = directory / f"{split}_model.pt"
        torch.save(state, model_path)
        saved_hashes[name] = sha256(model_path)
        if val is not None:
            model.load_state_dict(state)
            prob = X.engine.predict(model, X.plain_loader(
                val, X.T.train_audio, "train", spec["config_name"]), False)[1]
            np.savez(directory / f"{split}_pred.npz", ids=val.id.to_numpy(dtype=str),
                     az_prob=prob, parent_sha256=parent_hash)
    assert sha256(parent_path) == parent_hash
    atomic_json(report_path, {
        "recipe": RECIPE, "parent_checkpoint": str(parent_path), "parent_sha256": parent_hash,
        "seed": seed, "split": split, "fit_ids": fit.id.tolist(),
        "val_ids": [] if val is None else val.id.tolist(), "direction_mmac": mmac,
        "checkpoint_sha256": saved_hashes, "history": history,
        "code_sha256": sha256(__file__), "workers": X.engine.LOADER_OPTS["num_workers"],
        "seconds": time.monotonic() - started})


def evaluate(name, folds):
    baseline = E.assemble(RECIPE["class_pair"], PARENT, folds, RECIPE["class_weight"])
    candidate = E.assemble(RECIPE["class_pair"], name, folds, RECIPE["class_weight"])
    return {"baseline": E.metrics(baseline), "candidate": E.metrics(candidate),
            "comparison": E.paired_bootstrap(candidate, baseline)}


def main():
    assert torch.cuda.is_available(), "kaggle GPU 환경이 필요하다"
    ROOT.mkdir(parents=True, exist_ok=True)
    contract = ROOT / "recipe.json"
    # JSON은 tuple을 list로 바꾸므로 JSON 표준 형태로 동결한다.
    canonical = json.loads(json.dumps(RECIPE))
    if contract.exists():
        assert json.loads(contract.read_text()) == canonical
    else:
        atomic_json(contract, canonical)
    train_split(0)
    reports = {name: evaluate(name, [0]) for name in NAMES}
    atomic_json(ROOT / "r0.json", reports)
    winner = max(NAMES, key=lambda name: reports[name]["comparison"]["observed_delta"])
    delta0 = reports[winner]["comparison"]["observed_delta"]
    print(f"R0 winner={winner} joint_delta={delta0:.9f}", flush=True)
    if delta0 < RECIPE["promotion"]["r0_min_delta"]:
        atomic_json(ROOT / "selection.json", {"passed": False, "stage": "R0",
                    "winner": winner, "joint_delta": delta0})
        print("No candidate passed R0. Full training and export skipped.", flush=True)
        return
    train_split(1)
    # R1 점수로 last/tail 선택을 바꾸지 않는다.
    r1 = evaluate(winner, [1])
    combined = evaluate(winner, [0, 1])
    passed = (r1["comparison"]["observed_delta"] >= 0 and
              combined["comparison"]["observed_delta"] >= RECIPE["promotion"]["combined_min_delta"])
    selection = {"passed": passed, "winner": winner, "r0": reports[winner],
                 "r1": r1, "combined": combined}
    atomic_json(ROOT / "selection.json", selection)
    print(json.dumps(selection), flush=True)
    if not passed:
        print("Confirmation failed. Full training and export skipped.", flush=True)
        return
    train_split(None)
    subprocess.run([
        sys.executable, str(X.PROJECT_ROOT / "export_direction_candidate.py"),
        "--name", "t08_dir_continue96", "--source", PARENT,
        "--checkpoint", str(X.IMPROVE_ROOT / winner / "full_model.pt"),
        "--recipe", str(ROOT / "full_training.json")], check=True, cwd=X.PROJECT_ROOT)


if __name__ == "__main__":
    main()
