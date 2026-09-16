#!/usr/bin/env python3
"""v9 방향 전용 모델의 time-roll 학습과 MMAC 축소 실험을 재현한다."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent


def configure(mode: str, direction_budget: float | None) -> tuple[Path, Path, Path, str]:
    smoke = mode == "smoke"
    baseline_oof = PROJECT_ROOT / "output" / "v9_reproduction" / ("smoke" if smoke else "oof")
    baseline_full = PROJECT_ROOT / "output" / "v9_reproduction" / ("smoke" if smoke else "full")
    experiment = "v9_direction_roll_10mmac" if direction_budget is not None else "v9_direction_roll"
    output = PROJECT_ROOT / "output" / experiment / mode
    prefix = "smoke_" if smoke else ""
    output.mkdir(parents=True, exist_ok=True)
    os.environ["KAGGLE_DATA_DIR"] = str(PROJECT_ROOT / "data")
    os.environ["KAGGLE_WORK_DIR"] = str(baseline_oof)
    os.environ["NOTEBOOK_NUM_WORKERS"] = os.environ.get("V9_WORKERS", "4")
    os.environ["FAST_DEV_RUN"] = "1" if smoke else "0"
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
    sys.path.insert(0, str(baseline_oof / "runtime"))
    return baseline_oof, baseline_full, output, prefix


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "run"), default="smoke")
    parser.add_argument(
        "--direction-budget-mmac",
        type=float,
        default=None,
        help="방향 전용 분기의 엄격한 MMAC 상한. 설정 시 해당 예산 미만의 가장 큰 폭을 자동 선택한다.",
    )
    args = parser.parse_args()
    if args.direction_budget_mmac is not None and args.direction_budget_mmac <= 0:
        parser.error("--direction-budget-mmac must be positive")
    baseline_oof, baseline_full, output, prefix = configure(
        args.mode, args.direction_budget_mmac
    )

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset

    import engine
    import gunwoo as T
    import try_cascade_b as B
    import try_quick as Q

    cuda_available = torch.cuda.is_available()

    epochs = 1 if args.mode == "smoke" else 48
    log_path = output / "train.log"

    def log(message: str = "") -> None:
        print(message, flush=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(message + "\n")

    if not cuda_available:
        log("경고: CUDA를 사용할 수 없어 CPU로 실행합니다.")

    class RollDataset(Dataset):
        """기존 좌우반전·mask 뒤에 시간축 원형 이동 하나만 추가한다."""

        def __init__(self, inner: Dataset):
            self.inner = inner

        def __len__(self) -> int:
            return len(self.inner)

        def __getitem__(self, index: int):
            item = self.inner[index]
            features = item["features"]
            item["features"] = torch.roll(
                features, random.randint(0, features.shape[-1] - 1), dims=-1
            )
            return item

    default_slim = tuple(int(round(channel * 0.95)) for channel in T.DEFAULT_CHANNELS)

    if args.direction_budget_mmac is None:
        slim = default_slim
    else:
        # 라벨을 보지 않고 연산량만으로 예산 미만 최대 채널 폭을 결정한다.
        width_candidates = []
        for percent in range(5, 96):
            channels = tuple(
                max(4, int(round(channel * percent / 100)))
                for channel in T.DEFAULT_CHANNELS
            )
            mmac = engine.count_mmac(engine.SpatialCNN(5, channels, 1, None), (5, 64, 201))
            if mmac < args.direction_budget_mmac:
                width_candidates.append((mmac, channels, percent))
        if not width_candidates:
            raise RuntimeError(f"MMAC 예산 {args.direction_budget_mmac}에 맞는 모델이 없습니다.")
        _, slim, selected_percent = max(width_candidates, key=lambda item: item[0])

    def build_direction():
        return engine.SpatialCNN(5, slim, 1, None)

    def train_direction(frame: pd.DataFrame, seed: int, label: str):
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        config, _ = engine.resolve_config("v4")
        dataset = engine.make_dataset(frame, T.train_audio, True, config, "train")
        loader = DataLoader(
            RollDataset(dataset), shuffle=True, generator=torch.Generator(), **engine.LOADER_OPTS
        )
        loader.generator.manual_seed(seed)
        model = build_direction().to(T.DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=1e-5
        )
        loss_fn = T.SoftAzimuthCELoss(azimuths=T.AZIMUTHS, sigma=1.2)
        for epoch in range(1, epochs + 1):
            loader.generator.manual_seed(seed * 1000 + epoch)
            model.train()
            total = 0.0
            count = 0
            for batch in loader:
                features = batch["features"].to(T.DEVICE, non_blocking=True)
                _, logits = model(features)
                loss = loss_fn(logits, batch["azimuth_idx"].to(T.DEVICE, non_blocking=True))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                total += float(loss.detach()) * len(features)
                count += len(features)
            scheduler.step()
            if epoch % 6 == 0 or epoch == epochs:
                log(f"  [{label}] epoch {epoch:02d}/{epochs} loss={total / count:.4f}")
        return model

    def predict_direction(model, frame: pd.DataFrame, audio_dir: Path, split: str):
        config, _ = engine.resolve_config("v4")
        loader = DataLoader(
            engine.make_dataset(frame, audio_dir, False, config, split),
            shuffle=False,
            **engine.LOADER_OPTS,
        )
        return engine.predict(model, loader, False)[1]

    def metrics(true_class, true_azimuth, class_prob, azimuth_prob):
        prediction = engine.AZ[azimuth_prob.argmax(1)]
        error = np.abs(prediction - true_azimuth)
        return {
            "joint": float(engine.score(true_class, true_azimuth, class_prob, azimuth_prob)),
            "class_accuracy": float(
                (engine.CLASS_NAMES[class_prob.argmax(1)] == true_class).mean() * 100
            ),
            "azimuth_5": float((error <= 5).mean() * 100),
            "azimuth_10": float((error <= 10).mean() * 100),
            "azimuth_20": float((error <= 20).mean() * 100),
        }

    B.configure(use_hand=False)
    direction_mmac = engine.count_mmac(build_direction(), (5, 64, 201))
    total_mmac = (
        engine.count_mmac(Q.V4Up(), (5, 64, 201))
        + engine.count_mmac(B.MonoTCN(0), (1, 64, 201))
        + direction_mmac
    )
    if total_mmac >= engine.MMAC_LIMIT:
        raise RuntimeError(f"MMAC 제한 위반: {total_mmac:.6f}")
    if args.direction_budget_mmac is not None and direction_mmac >= args.direction_budget_mmac:
        raise RuntimeError(
            f"방향 분기 MMAC 제한 위반: {direction_mmac:.6f} >= "
            f"{args.direction_budget_mmac:.6f}"
        )
    width_text = (
        f" selected_width={selected_percent}% channels={slim}"
        if args.direction_budget_mmac is not None else f" channels={slim}"
    )
    log(
        f"mode={args.mode} epochs={epochs} direction_mmac={direction_mmac:.6f} "
        f"total_mmac={total_mmac:.6f}{width_text}"
    )

    artifact_stem = (
        "direction_roll_10mmac" if args.direction_budget_mmac is not None else "direction_roll"
    )

    fold_rows = []
    parts = []
    frame = T.train.reset_index(drop=True)
    if args.mode == "smoke":
        frame = frame.groupby(["sound_class", "azimuth"], sort=True).head(engine.N_SPLITS)
    fold_of = engine.kfold_split(frame, engine.N_SPLITS, engine.SEED)

    for fold in range(engine.N_SPLITS):
        fit = frame[fold_of != fold].reset_index(drop=True)
        validation = frame[fold_of == fold].reset_index(drop=True)
        prediction_path = output / f"{artifact_stem}_fold{fold}_pred.npz"
        model_path = output / f"{artifact_stem}_fold{fold}_model.pt"
        if prediction_path.exists():
            roll_azimuth = np.load(prediction_path, allow_pickle=False)["azimuth"]
            log(f"fold {fold}: 저장 예측 재사용")
        else:
            started = time.time()
            log(f"fold {fold}: 학습 {len(fit):,} / 검증 {len(validation):,}")
            model = train_direction(fit, engine.SEED + fold, f"fold{fold}")
            roll_azimuth = predict_direction(model, validation, T.train_audio, "train")
            torch.save(model.state_dict(), model_path)
            np.savez(prediction_path, azimuth=roll_azimuth)
            log(f"fold {fold}: {engine.format_seconds(time.time() - started)}")

        baseline_path = baseline_oof / f"{prefix}oof_v89_fold{fold}_pred.npz"
        baseline = np.load(baseline_path, allow_pickle=False)
        class_prob = (baseline["up_c"] + baseline["student"]) / 2
        if args.direction_budget_mmac is None:
            base_direction_prob = baseline["dir_a"]
        else:
            reference_path = (
                PROJECT_ROOT / "output" / "v9_direction_roll" / args.mode
                / f"direction_roll_fold{fold}_pred.npz"
            )
            if not reference_path.exists():
                raise FileNotFoundError(f"기준 direction-roll 예측이 없습니다: {reference_path}")
            base_direction_prob = np.load(reference_path, allow_pickle=False)["azimuth"]
        base_azimuth = (baseline["up_a"] + base_direction_prob) / 2
        candidate_azimuth = (baseline["up_a"] + roll_azimuth) / 2
        true_class = validation["sound_class"].astype(str).to_numpy()
        true_azimuth = validation["azimuth"].astype(int).to_numpy()
        base_metrics = metrics(true_class, true_azimuth, class_prob, base_azimuth)
        candidate_metrics = metrics(true_class, true_azimuth, class_prob, candidate_azimuth)
        base_direction = metrics(true_class, true_azimuth, class_prob, base_direction_prob)
        roll_direction = metrics(true_class, true_azimuth, class_prob, roll_azimuth)
        fold_rows.append(
            {
                "fold": fold,
                "base_joint": base_metrics["joint"],
                "candidate_joint": candidate_metrics["joint"],
                "joint_delta": candidate_metrics["joint"] - base_metrics["joint"],
                "base_azimuth_5": base_metrics["azimuth_5"],
                "candidate_azimuth_5": candidate_metrics["azimuth_5"],
                "azimuth_5_delta": candidate_metrics["azimuth_5"] - base_metrics["azimuth_5"],
                "base_direction_only_azimuth_5": base_direction["azimuth_5"],
                "roll_direction_only_azimuth_5": roll_direction["azimuth_5"],
            }
        )
        parts.append(
            {
                "true_class": true_class,
                "true_azimuth": true_azimuth,
                "class_prob": class_prob,
                "base_azimuth": base_azimuth,
                "candidate_azimuth": candidate_azimuth,
            }
        )

    combined = {
        key: np.concatenate([part[key] for part in parts])
        for key in parts[0]
    }
    base_oof = metrics(
        combined["true_class"], combined["true_azimuth"],
        combined["class_prob"], combined["base_azimuth"]
    )
    candidate_oof = metrics(
        combined["true_class"], combined["true_azimuth"],
        combined["class_prob"], combined["candidate_azimuth"]
    )
    improved_folds = sum(row["azimuth_5_delta"] > 0 for row in fold_rows)
    if args.direction_budget_mmac is None:
        acceptance = {
            "azimuth_5_improved_in_4_of_5_folds": improved_folds >= 4,
            "azimuth_5_gain_at_least_0_5pp": (
                candidate_oof["azimuth_5"] - base_oof["azimuth_5"] >= 0.5
            ),
            "joint_noninferior_within_0_002": (
                candidate_oof["joint"] - base_oof["joint"] >= -0.002
            ),
            "mmac_under_100": total_mmac < engine.MMAC_LIMIT,
        }
    else:
        acceptance = {
            "azimuth_5_drop_at_most_1pp": (
                candidate_oof["azimuth_5"] - base_oof["azimuth_5"] >= -1.0
            ),
            "joint_drop_at_most_0_005": (
                candidate_oof["joint"] - base_oof["joint"] >= -0.005
            ),
            "direction_mmac_under_budget": direction_mmac < args.direction_budget_mmac,
            "total_mmac_under_100": total_mmac < engine.MMAC_LIMIT,
        }
    pd.DataFrame(fold_rows).to_csv(output / "oof_fold_results.csv", index=False)
    log(json.dumps({"base": base_oof, "candidate": candidate_oof,
                    "acceptance": acceptance}, ensure_ascii=False, indent=2))

    train = T.train.reset_index(drop=True)
    test = T.test_run.reset_index(drop=True)
    if args.mode == "smoke":
        train = train.groupby(["sound_class", "azimuth"], sort=True).head(2).reset_index(drop=True)
    if not all(acceptance.values()):
        report = {
            "experiment": artifact_stem,
            "mode": args.mode,
            "change": "direction-only time-roll model width reduction",
            "epochs": epochs,
            "channels": slim,
            "selected_width_percent": (
                selected_percent if args.direction_budget_mmac is not None else 95
            ),
            "mmac": {"direction": direction_mmac, "total": total_mmac},
            "folds": fold_rows,
            "oof": {"baseline": base_oof, "candidate": candidate_oof},
            "acceptance": acceptance,
            "passed": False,
            "submission": None,
        }
        (output / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        log("사전 승격 기준을 통과하지 못해 전체 학습과 제출 생성을 중단합니다.")
        return

    full_model_path = output / f"{artifact_stem}_full_model.pt"
    if full_model_path.exists():
        full_model = build_direction().to(T.DEVICE)
        full_model.load_state_dict(torch.load(full_model_path, map_location=T.DEVICE, weights_only=True))
        log("전량 direction-roll 모델 재사용")
    else:
        log(f"전량 direction-roll 학습: {len(train):,}개")
        full_model = train_direction(train, engine.SEED, "full")
        torch.save(full_model.state_dict(), full_model_path)

    up = Q.V4Up().to(T.DEVICE)
    up.load_state_dict(torch.load(
        baseline_full / f"{prefix}v4up48_full_model.pt", map_location=T.DEVICE, weights_only=True
    ))
    student = B.MonoTCN(0).to(T.DEVICE)
    student.load_state_dict(torch.load(
        baseline_full / f"{prefix}v8_B_student_full_model.pt", map_location=T.DEVICE,
        weights_only=True
    ))
    config, _ = engine.resolve_config("v4")
    test_loader = DataLoader(
        engine.make_dataset(test, T.test_audio, False, config, "test"),
        shuffle=False,
        **engine.LOADER_OPTS,
    )
    ids = test["id"].astype(str).tolist()
    row_of = {value: index for index, value in enumerate(ids)}
    hand = torch.zeros(len(ids), 0, device=T.DEVICE)
    up_class, up_azimuth = engine.predict(up, test_loader, False)
    student_class = B.predict(student, test_loader, hand, row_of)
    roll_azimuth = engine.predict(full_model, test_loader, False)[1]
    class_prob = (up_class + student_class) / 2
    azimuth_prob = (up_azimuth + roll_azimuth) / 2
    submission = pd.DataFrame(
        {
            "id": ids,
            "sound_class": engine.CLASS_NAMES[class_prob.argmax(1)],
            "azimuth": engine.AZ[azimuth_prob.argmax(1)].astype(int),
        }
    )
    submission_name = (
        "submission_v9_direction_roll_10mmac.csv"
        if args.direction_budget_mmac is not None else "submission_v9_direction_roll.csv"
    )
    submission_path = output / submission_name
    submission.to_csv(submission_path, index=False)
    sample = T.sample.copy()
    if args.mode == "smoke":
        sample = sample.iloc[:len(submission)].reset_index(drop=True)
    checks = {
        "columns": submission.columns.tolist() == ["id", "sound_class", "azimuth"],
        "rows": len(submission) == len(sample),
        "id_order": submission["id"].tolist() == sample["id"].astype(str).tolist(),
        "id_unique": submission["id"].is_unique,
        "no_nulls": not submission.isna().any().any(),
        "class_values": set(submission["sound_class"]).issubset(set(T.SOUND_CLASSES)),
        "azimuth_values": set(submission["azimuth"]).issubset(set(int(a) for a in T.AZIMUTHS)),
    }
    if not all(checks.values()):
        raise RuntimeError(f"제출 검증 실패: {checks}")
    report = {
        "experiment": artifact_stem,
        "mode": args.mode,
        "baseline_source_commit": "b3dcedf",
        "evidence_commit": "52fd790",
        "change": (
            "direction-only time-roll model width reduction"
            if args.direction_budget_mmac is not None
            else "direction-only model training adds time-axis circular roll"
        ),
        "epochs": epochs,
        "channels": slim,
        "selected_width_percent": (
            selected_percent if args.direction_budget_mmac is not None else 95
        ),
        "mmac": {"direction": direction_mmac, "total": total_mmac},
        "folds": fold_rows,
        "oof": {"baseline": base_oof, "candidate": candidate_oof},
        "acceptance": acceptance,
        "passed": all(acceptance.values()),
        "submission": {
            "path": str(submission_path),
            "checks": checks,
            "sha256": hashlib.sha256(submission_path.read_bytes()).hexdigest(),
        },
    }
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log(json.dumps(report["submission"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
