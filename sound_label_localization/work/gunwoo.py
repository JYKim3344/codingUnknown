# ==============================================================================
#  건우 버전 — 베이스라인에서 8가지를 한꺼번에 바꾼 것 (별개 계보)
#  리더보드  0.69131
#  연산량    62.74 MMAC (Mirror TTA 포함)
# ==============================================================================
"""
[파일 역할]
    건우 버전 재현본 + 공용 도구 모음. 두 가지 역할을 한다.

      1) 이 파일을 직접 ▶ 로 실행하면 건우 버전을 그대로 재현한다(약 25분).
         베이스라인에서 8가지를 한꺼번에 바꾼 것이라 원인 분리는 되지 않는다.
         리더보드 0.69131. 우리 실험선(v0 -> v1 -> v2)과는 별개 계보다.

      2) engine.py가 이 파일에서 오디오 읽기·특징 추출·블록·손실·채점 함수를
         가져다 쓴다. 그래서 지우면 안 된다.

    이하는 원래 설명이다.

    팀원이 작성한 개선 버전(좌우반전 증강 + soft azimuth loss + cosine 스케줄 + Mirror TTA)을
    로컬에서 그대로 재현한다. 리더보드 0.69131이 나온 코드가 실제로 어떤 내부 구조로
    점수를 내는지 분해하기 위한 기준 실행본이다.

[주요 함수/로직]
    학습 로직은 팀원 코드와 동일하게 유지한다(시드/증강/손실/스케줄/에폭 모두 동일).
    다음 세 가지만 추가했다. 어느 것도 학습에는 영향을 주지 않는다.
      1) 매 에폭 val 점수를 기록해 out/v2_history.csv 로 저장
      2) 학습 종료 후 validation에서 TTA 유/무를 각각 측정 -> TTA 실효값 분리
      3) 최종 예측(클래스/각도)과 azimuth 확률분포를 out/v2_val_pred.npz 로 저장
         -> 재학습 없이 점수 분해와 디코딩 실험을 할 수 있게 함

[데이터 소스 / 의존성]
    KAGGLE_DATA_DIR / KAGGLE_WORK_DIR 환경변수, torch, numpy, pandas

[알려진 한계]
    - 원본 코드에 있던 제출 파일 검증 assert가 팀원 버전에서 빠져 있었다. 여기서는
      제출 직전에 다시 넣었다(순서/유효값 검사). 실패하면 즉시 멈춘다.
    - NOTEBOOK_NUM_WORKERS=0 으로 실행해야 한다. DataLoader 생성이 모듈 최상단에 있어
      Windows spawn 방식과 충돌한다.
"""

import math
import os
import random
import wave
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# -----------------------------------------------------------------------------
# 1. 시드 및 환경 설정
# -----------------------------------------------------------------------------
SEED = 17
FAST_DEV_RUN = os.environ.get("FAST_DEV_RUN", "0") == "1"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

WORK = Path(os.environ.get("KAGGLE_WORK_DIR", "/kaggle/working"))
if not WORK.parent.exists():
    WORK = Path("artifacts/kaggle_notebook_run").resolve()
WORK.mkdir(parents=True, exist_ok=True)


def find_data_root():
    override = os.environ.get("KAGGLE_DATA_DIR")
    search_root = Path(override) if override else Path("/kaggle/input")
    candidates = [search_root] + [p.parent for p in search_root.rglob("train.csv")]
    valid = []
    for candidate in candidates:
        if all((candidate / name).is_file() for name in (
            "train.csv", "test.csv", "sample_submission.csv", "class_map.csv"
        )):
            valid.append(candidate.resolve())
    valid = list(dict.fromkeys(valid))
    if len(valid) != 1:
        raise RuntimeError(f"데이터 디렉터리를 하나로 결정할 수 없습니다: {valid}")
    return valid[0]


DATA = find_data_root()
train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")
sample = pd.read_csv(DATA / "sample_submission.csv")
class_map = pd.read_csv(DATA / "class_map.csv").sort_values("class_id")

SOUND_CLASSES = tuple(class_map["sound_class"].astype(str))
AZIMUTHS = tuple(sorted(train["azimuth"].astype(int).unique().tolist()))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 윈도우에서 DataLoader 워커는 이 모듈을 다시 import한다. 그때마다 같은 줄이
# 찍히면 학습 로그가 파묻히므로, 메인 프로세스에서만 출력한다.
import multiprocessing as _mp  # noqa: E402

_IS_MAIN = _mp.current_process().name == "MainProcess"


def _say(*args):
    if _IS_MAIN:
        print(*args)


_say("data:", DATA)
_say("train/test:", len(train), len(test), "device:", DEVICE)

# -----------------------------------------------------------------------------
# 2. 오디오 디렉터리 준비 및 데이터 분할
# -----------------------------------------------------------------------------
def stratified_split(frame):
    rng = np.random.default_rng(SEED)
    fit_indices, validation_indices = [], []
    for _, indices in frame.groupby(["sound_class", "azimuth"], sort=True).groups.items():
        indices = np.asarray(list(indices), dtype=np.int64)
        rng.shuffle(indices)
        validation_count = 1 if FAST_DEV_RUN else max(1, int(round(0.20 * len(indices))))
        validation_indices.extend(indices[:validation_count])
        remaining = indices[validation_count:]
        fit_indices.extend(remaining[:2] if FAST_DEV_RUN else remaining)
    fit = frame.loc[fit_indices].sort_values("id").reset_index(drop=True)
    validation = frame.loc[validation_indices].sort_values("id").reset_index(drop=True)
    return fit, validation


fit, validation = stratified_split(train)
test_run = test.head(min(200, len(test))).copy() if FAST_DEV_RUN else test.copy()
train_audio = DATA / "train_audio"
test_audio = DATA / "test_audio"
_say("fit/validation/inference:", len(fit), len(validation), len(test_run))

# -----------------------------------------------------------------------------
# 3. 음향 전처리 및 Feature Extractor
# -----------------------------------------------------------------------------
DEFAULT_FEATURE_CONFIG = {
    'sample_rate': 16000, 'clip_seconds': 2.0, 'n_fft': 512, 'win_length': 400,
    'hop_length': 160, 'n_mels': 64, 'f_min': 50.0, 'f_max': 7800.0,
    'center': True, 'normalization': 'fixed', 'dynamic_range_db': 80.0,
    'ild_clip_db': 30.0, 'eps': 1e-6
}
_WINDOW_CACHE = {}
_MEL_CACHE = {}


def _pcm_bytes_to_float(raw, sample_width, channels):
    values = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return values.reshape(-1, channels).T.copy()


def load_audio(path):
    with wave.open(str(path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_rate = wav_file.getframerate()
        sample_width = wav_file.getsampwidth()
        raw = wav_file.readframes(wav_file.getnframes())
    array = _pcm_bytes_to_float(raw, sample_width, channels)
    return torch.from_numpy(array), int(sample_rate)


def prepare_waveform(waveform, sample_rate, target_sample_rate=16000,
                     target_samples=32000, random_crop=False):
    waveform = waveform.to(torch.float32)
    difference = waveform.shape[-1] - int(target_samples)
    if difference > 0:
        start = random.randint(0, difference) if random_crop else difference // 2
        waveform = waveform[:, start: start + target_samples]
    elif difference < 0:
        pad = -difference
        left_pad = random.randint(0, pad) if random_crop else pad // 2
        waveform = F.pad(waveform, (left_pad, pad - left_pad))
    return waveform.contiguous()


def _hz_to_mel(hz):
    return 2595.0 * torch.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel):
    return 700.0 * (torch.pow(10.0, mel / 2595.0) - 1.0)


def _mel_filterbank(sample_rate, n_fft, n_mels, f_min, f_max, dtype):
    key = (sample_rate, n_fft, n_mels, f_min, f_max, dtype)
    if key in _MEL_CACHE:
        return _MEL_CACHE[key]
    fft_frequencies = torch.linspace(0.0, sample_rate / 2, n_fft // 2 + 1, dtype=dtype)
    mel_min = _hz_to_mel(torch.tensor(float(f_min), dtype=dtype))
    mel_max = _hz_to_mel(torch.tensor(float(f_max), dtype=dtype))
    edges_hz = _mel_to_hz(torch.linspace(mel_min, mel_max, n_mels + 2, dtype=dtype))
    lower, center, upper = edges_hz[:-2, None], edges_hz[1:-1, None], edges_hz[2:, None]
    up_slope = (fft_frequencies[None, :] - lower) / (center - lower).clamp_min(1.0e-12)
    down_slope = (upper - fft_frequencies[None, :]) / (upper - center).clamp_min(1.0e-12)
    filters = torch.minimum(up_slope, down_slope).clamp_min(0.0)
    filters = filters / filters.sum(dim=1, keepdim=True).clamp_min(1.0e-12)
    _MEL_CACHE[key] = filters
    return filters


def extract_spatial_features(waveform, sample_rate=16000, feature_config=None):
    cfg = dict(DEFAULT_FEATURE_CONFIG)
    if feature_config:
        cfg.update(feature_config)
    target_rate = int(cfg["sample_rate"])
    target_samples = int(round(target_rate * float(cfg["clip_seconds"])))
    waveform = prepare_waveform(waveform, sample_rate, target_rate, target_samples)

    n_fft, win_length, hop_length = int(cfg["n_fft"]), int(cfg["win_length"]), int(cfg["hop_length"])
    window_key = (win_length, waveform.dtype)
    if window_key not in _WINDOW_CACHE:
        _WINDOW_CACHE[window_key] = torch.hann_window(win_length, dtype=waveform.dtype)
    window = _WINDOW_CACHE[window_key].to(waveform.device)

    spectra = torch.stft(waveform, n_fft=n_fft, hop_length=hop_length,
                         win_length=win_length, window=window, center=True,
                         pad_mode="reflect", return_complex=True)
    mel_filters = _mel_filterbank(target_rate, n_fft, int(cfg["n_mels"]),
                                  float(cfg["f_min"]), float(cfg["f_max"]),
                                  waveform.dtype).to(waveform.device)

    power = spectra.abs().square()
    mel_power = torch.einsum("mf,cft->cmt", mel_filters, power)
    eps = float(cfg.get("eps", 1.0e-6))
    scale = 10.0 / math.log(10.0)
    mel_db = scale * torch.log(mel_power.clamp_min(eps))

    cross_spectrum = spectra[0] * spectra[1].conj()
    cross_real = torch.einsum("mf,ft->mt", mel_filters, cross_spectrum.real)
    cross_imag = torch.einsum("mf,ft->mt", mel_filters, cross_spectrum.imag)
    cross_norm = torch.sqrt(cross_real.square() + cross_imag.square()).clamp_min(eps)
    cos_ipd = cross_real / cross_norm
    sin_ipd = cross_imag / cross_norm
    ild_db = mel_db[0] - mel_db[1]

    common_reference = mel_db.max() if mel_power.max().item() > eps * 10 else mel_db.new_tensor(0.0)
    dynamic_range = float(cfg.get("dynamic_range_db", 80.0))
    relative_db = (mel_db - common_reference).clamp(-dynamic_range, 0.0)
    log_mel = 2.0 * (relative_db + dynamic_range) / dynamic_range - 1.0
    ild_clip = float(cfg.get("ild_clip_db", 30.0))
    ild = ild_db.clamp(-ild_clip, ild_clip) / ild_clip

    features = torch.stack((log_mel[0], log_mel[1], ild, cos_ipd, sin_ipd), dim=0)
    return torch.nan_to_num(features, nan=0.0, posinf=1.0, neginf=-1.0).to(torch.float32)


def apply_time_frequency_mask(features, max_time_frames=20, max_frequency_bins=8,
                              probability=0.5):
    result = features.clone()
    if max_time_frames > 0 and random.random() < probability:
        width = random.randint(1, min(max_time_frames, result.shape[-1]))
        start = random.randint(0, result.shape[-1] - width)
        result[..., start: start + width] = 0.0
    if max_frequency_bins > 0 and random.random() < probability:
        width = random.randint(1, min(max_frequency_bins, result.shape[-2]))
        start = random.randint(0, result.shape[-2] - width)
        result[:, start: start + width, :] = 0.0
    return result


# -----------------------------------------------------------------------------
# 4. Dataset (Left-Right Channel Swap 증강 포함)
# -----------------------------------------------------------------------------
class SpatialAudioDataset(Dataset):
    def __init__(self, manifest, audio_dir=None, class_names=SOUND_CLASSES,
                 azimuths=AZIMUTHS, feature_config=None, augment=False):
        self.manifest = manifest.reset_index(drop=True).copy()
        self.audio_dir = Path(audio_dir) if audio_dir is not None else None
        self.class_names = tuple(str(name) for name in class_names)
        self.azimuths = tuple(int(angle) for angle in azimuths)
        self.class_to_index = {name: i for i, name in enumerate(self.class_names)}
        self.azimuth_to_index = {a: i for i, a in enumerate(self.azimuths)}
        self.feature_config = dict(DEFAULT_FEATURE_CONFIG)
        if feature_config:
            self.feature_config.update(feature_config)
        self.augment = bool(augment)
        self.has_targets = {"sound_class", "azimuth"}.issubset(self.manifest.columns)

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, index):
        row = self.manifest.iloc[index]
        audio_path = self.audio_dir / str(row["filename"]) if self.audio_dir else Path(row["filename"])
        waveform, sample_rate = load_audio(audio_path)

        target_rate = int(self.feature_config["sample_rate"])
        target_samples = int(round(target_rate * float(self.feature_config["clip_seconds"])))
        waveform = prepare_waveform(waveform, sample_rate, target_rate, target_samples,
                                    random_crop=self.augment)

        azimuth_val = int(row["azimuth"]) if self.has_targets else 0
        if self.augment and random.random() < 0.5:
            waveform = torch.flip(waveform, dims=[0])   # L/R swap
            azimuth_val = -azimuth_val

        features = extract_spatial_features(waveform, target_rate, self.feature_config)
        if self.augment:
            features = apply_time_frequency_mask(features)

        item = {"features": features, "id": str(row["id"]), "filename": str(row["filename"])}
        if self.has_targets:
            sound_class = str(row["sound_class"])
            item.update({
                "class_idx": self.class_to_index[sound_class],
                "azimuth_idx": self.azimuth_to_index[azimuth_val],
                "sound_class": sound_class,
                "azimuth": azimuth_val,
            })
        return item


# -----------------------------------------------------------------------------
# 5. 아키텍처 및 손실 함수
# -----------------------------------------------------------------------------
DEFAULT_CHANNELS = (32, 48, 48, 64, 64, 96, 96, 128, 160)
DEFAULT_STRIDES = ((1, 1), (1, 1), (2, 2), (1, 1), (2, 2), (1, 1), (2, 2), (1, 1))


class ConvNormActivation(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=(1, 1), groups=1):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride,
                      padding=kernel_size // 2, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )


class DepthwiseSeparableBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=(1, 1)):
        super().__init__()
        self.depthwise = ConvNormActivation(in_channels, in_channels, 3, stride, in_channels)
        self.pointwise = ConvNormActivation(in_channels, out_channels, 1, (1, 1))
        self.use_residual = stride == (1, 1) and in_channels == out_channels

    def forward(self, inputs):
        outputs = self.pointwise(self.depthwise(inputs))
        return outputs + inputs if self.use_residual else outputs


class SpatialBaselineCNN(nn.Module):
    def __init__(self, input_channels=5, num_classes=8, num_azimuths=25,
                 channels=DEFAULT_CHANNELS, dropout=0.15):
        super().__init__()
        self.stem = ConvNormActivation(input_channels, channels[0], 3, (2, 2))
        self.blocks = nn.Sequential(*[
            DepthwiseSeparableBlock(i, o, s)
            for i, o, s in zip(channels[:-1], channels[1:], DEFAULT_STRIDES)
        ])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.sound_head = nn.Linear(channels[-1], num_classes)
        self.azimuth_head = nn.Linear(channels[-1], num_azimuths)

    def forward(self, inputs):
        embedding = self.pool(self.blocks(self.stem(inputs))).flatten(1)
        embedding = self.dropout(embedding)
        return self.sound_head(embedding), self.azimuth_head(embedding)


class SoftAzimuthCELoss(nn.Module):
    def __init__(self, azimuths=AZIMUTHS, sigma=1.2):
        super().__init__()
        self.azimuths = torch.tensor(azimuths, dtype=torch.float32)
        self.sigma = sigma

    def forward(self, logits, targets):
        device = logits.device
        azimuths = self.azimuths.to(device)
        angle_diff = torch.abs(azimuths[targets].unsqueeze(1) - azimuths.unsqueeze(0))
        soft_targets = torch.exp(-0.5 * (angle_diff / (self.sigma * 5.0)) ** 2)
        soft_targets = soft_targets / soft_targets.sum(dim=-1, keepdim=True)
        return -(soft_targets * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()


# -----------------------------------------------------------------------------
# 6. DataLoader & 평가 지표
# -----------------------------------------------------------------------------
NUM_WORKERS = int(os.environ.get("NOTEBOOK_NUM_WORKERS", "0"))
BATCH_SIZE = 32

train_dataset = SpatialAudioDataset(fit, audio_dir=train_audio, augment=True)
validation_dataset = SpatialAudioDataset(validation, audio_dir=train_audio, augment=False)
test_dataset = SpatialAudioDataset(test_run, audio_dir=test_audio, augment=False)

loader_options = dict(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
                      pin_memory=DEVICE.type == "cuda")
train_loader = DataLoader(train_dataset, shuffle=True,
                          generator=torch.Generator().manual_seed(SEED), **loader_options)
validation_loader = DataLoader(validation_dataset, shuffle=False, **loader_options)
test_loader = DataLoader(test_dataset, shuffle=False, **loader_options)

MIRROR_IDX = [AZIMUTHS.index(-a) for a in AZIMUTHS]


def mirror_features(features):
    flipped = features.clone()
    flipped[:, 0] = features[:, 1]
    flipped[:, 1] = features[:, 0]
    flipped[:, 2] = -features[:, 2]
    flipped[:, 4] = -features[:, 4]
    return flipped


def joint_macro_f1(true_class, true_azimuth, pred_class, pred_azimuth):
    true_class, pred_class = np.asarray(true_class), np.asarray(pred_class)
    true_azimuth = np.asarray(true_azimuth, dtype=float)
    pred_azimuth = np.asarray(pred_azimuth, dtype=float)
    tolerance_scores = []
    for tolerance in (5.0, 10.0, 20.0):
        matched = (true_class == pred_class) & (np.abs(true_azimuth - pred_azimuth) <= tolerance)
        class_scores = []
        for label in SOUND_CLASSES:
            tp = int(np.sum(matched & (true_class == label)))
            fn = int(np.sum(true_class == label)) - tp
            fp = int(np.sum(pred_class == label)) - tp
            denom = 2 * tp + fp + fn
            class_scores.append(2 * tp / denom if denom else 0.0)
        tolerance_scores.append(float(np.mean(class_scores)))
    return float(np.mean(tolerance_scores))


def predict(model, loader, use_tta):
    """(클래스확률, azimuth확률) 반환. use_tta면 좌우반전 앙상블."""
    model.eval()
    cps, aps = [], []
    with torch.inference_mode():
        for batch in loader:
            features = batch["features"].to(DEVICE)
            c1, a1 = model(features)
            cp = F.softmax(c1, dim=-1)
            ap = F.softmax(a1, dim=-1)
            if use_tta:
                c2, a2 = model(mirror_features(features))
                cp = (cp + F.softmax(c2, dim=-1)) / 2.0
                ap = (ap + F.softmax(a2, dim=-1)[:, MIRROR_IDX]) / 2.0
            cps.append(cp.cpu().numpy())
            aps.append(ap.cpu().numpy())
    return np.concatenate(cps), np.concatenate(aps)


def evaluate(model, loader, use_tta=False):
    cp, ap = predict(model, loader, use_tta)
    true_c = [b for batch in loader for b in batch["class_idx"].tolist()]
    true_a = [b for batch in loader for b in batch["azimuth_idx"].tolist()]
    return joint_macro_f1(
        [SOUND_CLASSES[i] for i in true_c], [AZIMUTHS[i] for i in true_a],
        [SOUND_CLASSES[i] for i in cp.argmax(1)], [AZIMUTHS[i] for i in ap.argmax(1)],
    )


# -----------------------------------------------------------------------------
# 7. 학습
# -----------------------------------------------------------------------------
def main():
    model = SpatialBaselineCNN(num_classes=len(SOUND_CLASSES),
                               num_azimuths=len(AZIMUTHS)).to(DEVICE)

    criterion_class = nn.CrossEntropyLoss(label_smoothing=0.05)
    criterion_azimuth = SoftAzimuthCELoss(azimuths=AZIMUTHS, sigma=1.2)

    epochs = 1 if FAST_DEV_RUN else 24
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    checkpoint = WORK / "v2_best_model.pt"
    best_score = -1.0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum, count = 0.0, 0
        for batch in train_loader:
            features = batch["features"].to(DEVICE, non_blocking=True)
            class_target = batch["class_idx"].to(DEVICE, non_blocking=True)
            azimuth_target = batch["azimuth_idx"].to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            sound_logits, azimuth_logits = model(features)
            loss = criterion_class(sound_logits, class_target) \
                + 1.2 * criterion_azimuth(azimuth_logits, azimuth_target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            loss_sum += float(loss.detach()) * len(features)
            count += len(features)

        scheduler.step()
        score = evaluate(model, validation_loader)
        if score > best_score:
            best_score = score
            torch.save(model.state_dict(), checkpoint)
        history.append({"epoch": epoch, "loss": loss_sum / count, "joint": score,
                        "lr": scheduler.get_last_lr()[0]})
        print(f"epoch={epoch:02d} loss={loss_sum / count:.4f} joint={score:.4f} "
              f"lr={scheduler.get_last_lr()[0]:.6f}", flush=True)

    pd.DataFrame(history).to_csv(WORK / "v2_history.csv", index=False)
    model.load_state_dict(torch.load(checkpoint, map_location=DEVICE, weights_only=True))
    print("Best validation Joint Macro-F1 (TTA 없음):", round(best_score, 4))

    # --- TTA 실효값 분리 측정 ---
    no_tta = evaluate(model, validation_loader, use_tta=False)
    with_tta = evaluate(model, validation_loader, use_tta=True)
    print(f"\n=== validation에서 TTA 효과 ===")
    print(f"  TTA 없음 : {no_tta:.4f}")
    print(f"  TTA 있음 : {with_tta:.4f}")
    print(f"  차이     : {with_tta - no_tta:+.4f}")

    # --- 분해/디코딩 실험용 저장 ---
    cp, ap = predict(model, validation_loader, use_tta=True)
    cp0, ap0 = predict(model, validation_loader, use_tta=False)
    true_c = np.array([b for batch in validation_loader for b in batch["class_idx"].tolist()])
    true_a = np.array([b for batch in validation_loader for b in batch["azimuth_idx"].tolist()])
    np.savez(WORK / "v2_val_pred.npz", class_prob_tta=cp, az_prob_tta=ap,
             class_prob=cp0, az_prob=ap0, true_class=true_c, true_azimuth=true_a,
             azimuths=np.array(AZIMUTHS))
    print("saved:", WORK / "v2_val_pred.npz")

    # --- 제출 ---
    cpt, apt = predict(model, test_loader, use_tta=True)
    submission = pd.DataFrame({
        "id": test_run["id"].astype(str).tolist(),
        "sound_class": [SOUND_CLASSES[i] for i in cpt.argmax(1)],
        "azimuth": [AZIMUTHS[i] for i in apt.argmax(1)],
    })
    expected = sample.set_index(sample["id"].astype(str)).loc[
        submission["id"]].reset_index(drop=True)
    assert submission.columns.tolist() == ["id", "sound_class", "azimuth"]
    assert submission["id"].tolist() == expected["id"].astype(str).tolist()
    assert submission["id"].is_unique and not submission.isna().any().any()
    assert set(submission["sound_class"]).issubset(SOUND_CLASSES)
    assert set(submission["azimuth"]).issubset(AZIMUTHS)
    assert len(submission) == len(test) == len(sample)
    path = WORK / "v2_submission.csv"
    submission.to_csv(path, index=False)
    print("Submission saved:", path, "rows:", len(submission))


if __name__ == "__main__":
    main()
