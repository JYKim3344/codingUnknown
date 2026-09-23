"""방향 예측으로 선택한 train 전용 위상 패턴을 분류 입력의 완만한 마스크로 쓴다.

원래 로그멜을 함께 유지한다. 좌우 반전에 불변하도록 ±방향의 위상 일치도 중 큰 값을
사용하며, fit에서 불확실했던 주파수는 거의 억제하지 않는다. test 통계는 사용하지 않는다.
"""

from pathlib import Path
import hashlib
import json

import numpy as np
import torch

import class_frontend as BASE
import multires_frontend as NETWORK

X = BASE.X
CONFIG = BASE.CONFIG
FEATURE_CONFIG = BASE.FEATURE_CONFIG
DESCRIPTION = "original logmean plus azimuth-guided phase mask, fitted on outer train only"
PARAMETERS = {"direction": "direction_attn_576ep", "mask_floor": .05,
              "symmetric_phase_match": True, "class_weight": .55}
ABS_ANGLES = np.array(sorted({abs(int(x)) for x in X.T.AZIMUTHS}))
PROFILE = None
CONDITION = {}


def masked_views(features, profile):
    original = features[:2].mean(0)
    cosine, sine, reliability = profile
    similarity = (features[3] * cosine[:, None]
                  + (features[4] * sine[:, None]).abs()).clamp(-1, 1)
    mask = .05 + .95 * ((similarity + 1) * .5).square()
    mask = 1 - reliability[:, None] * (1 - mask)
    offset = 20. / (FEATURE_CONFIG["dynamic_range_db"] * np.log(10.)) * mask.log()
    filtered = (original + offset).clamp(-1, 1)
    return torch.stack([original, filtered])


class FrontendDataset(X.WaveAugmentDataset):
    def __init__(self, frame, *args, **kwargs):
        super().__init__(frame, *args, **kwargs)
        if PROFILE is None or not set(frame.id.astype(str)).issubset(CONDITION):
            raise ValueError("Missing fit-only spatial profile or direction predictions")

    def __getitem__(self, index):
        # 각 worker의 dataset은 순차 접근한다. 실제 좌우반전은 마스크 정의에서 상쇄된다.
        self.current_id = str(self.manifest.iloc[index].id)
        return super().__getitem__(index)

    def _extract(self, waveform, target_rate):
        features = X.T.extract_spatial_features(waveform, target_rate, self.feature_config)
        index = int(np.flatnonzero(ABS_ANGLES == abs(CONDITION[self.current_id]))[0])
        return masked_views(features, PROFILE[index])


class FrontendStudent(NETWORK.FrontendStudent):
    def __init__(self, mode="dual", energy_scale=1.):
        super().__init__(mode, energy_scale)
        self.register_buffer("spatial_profile", PROFILE.clone() if PROFILE is not None
                             else torch.zeros(len(ABS_ANGLES), 3, 128))


def mmac(mode):
    return X.engine.count_mmac(FrontendStudent(mode), (2, 128, 101))


def prepare(fold):
    global PROFILE, CONDITION
    import fusion
    frame, fold_of = X.folds()
    fit = frame if fold is None else frame[fold_of != fold].reset_index(drop=True)
    val = None if fold is None else frame[fold_of == fold].reset_index(drop=True)
    tag = "full" if fold is None else f"fold{fold}"
    out = X.PROJECT_ROOT / "output" / "spatial_guided_study"
    out.mkdir(parents=True, exist_ok=True)
    cache = out / f"{tag}_conditioning.npz"
    direction_dir = X.IMPROVE_ROOT / PARAMETERS["direction"]
    model_path = direction_dir / f"{tag}_model.pt"
    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            assert np.array_equal(data["fit_ids"], fit.id.to_numpy(dtype=str))
            assert str(data["direction_model_sha256"]) == model_hash
            PROFILE = torch.from_numpy(data["profile"].copy())
            CONDITION = dict(zip(data["ids"].astype(str), data["angles"].astype(int)))
        return
    spec = X.EXPERIMENTS[PARAMETERS["direction"]]
    direction = X.build_direction_model(spec["channels"], spec["arch"], spec["freq_keep"])
    direction.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    direction.to(X.T.DEVICE).eval()
    batches = X.plain_loader(fit, X.T.train_audio, "train", CONFIG)
    sums = torch.zeros(len(ABS_ANGLES), 2, 128, dtype=torch.float64)
    counts = torch.zeros(len(ABS_ANGLES), dtype=torch.float64)
    predictions, ids = [], []
    truth_angles = {str(row.id): int(row.azimuth) for row in fit.itertuples()}
    with torch.inference_mode():
        for batch in batches:
            features = batch["features"]
            mono = features[:, :2].mean(1)
            # 클립별·주파수별 정규화로 큰 소리 한 개가 prototype을 독점하지 않게 한다.
            weight = torch.exp((mono - 1) * np.log(10.) * 2)
            phase = (features[:, 3:5] * weight[:, None]).sum(-1) / weight.sum(-1)[:, None].clamp_min(1e-12)
            for index, identifier in enumerate(batch["id"]):
                angle = truth_angles[identifier]
                phase[index, 1] *= np.sign(angle)
                group = int(np.flatnonzero(ABS_ANGLES == abs(angle))[0])
                sums[group] += phase[index].double()
                counts[group] += 1
            probability = direction(features.to(X.T.DEVICE))[1].softmax(-1).cpu().numpy()
            predictions.append(fusion.decode_azimuth(probability, "expected").astype(int))
            ids.extend(batch["id"])
    mean = (sums / counts[:, None, None].clamp_min(1)).float()
    strength = mean.square().sum(1).sqrt().clamp(0, 1)
    profile = torch.cat([mean / strength[:, None].clamp_min(1e-6), strength[:, None]], 1)
    if val is not None:
        with np.load(direction_dir / f"fold{fold}_pred.npz") as data:
            predictions.append(fusion.decode_azimuth(data["az_prob"], "expected").astype(int))
        ids.extend(val.id.astype(str))
    angles = np.concatenate(predictions)
    assert len(ids) == len(set(ids)) == len(angles)
    np.savez(cache, fit_ids=fit.id.to_numpy(dtype=str), profile=profile.numpy(),
             ids=np.asarray(ids), angles=angles, direction_model_sha256=np.array(model_hash))
    (out / f"{tag}_conditioning.json").write_text(json.dumps({
        "fit_ids_sha256": hashlib.sha256("\n".join(fit.id).encode()).hexdigest(),
        "fit_rows": len(fit), "validation_rows": 0 if val is None else len(val),
        "profile_source": "outer fit labels/features only",
        "conditioning": "predicted azimuth on both fit and validation; no validation truth used",
        "direction_checkpoint": str(model_path), "direction_sha256": model_hash,
        "test_used": False}, indent=2))
    PROFILE = profile
    CONDITION = dict(zip(ids, angles))
    print(f"Spatial profile ready: {tag}, fit={len(fit)}", flush=True)
