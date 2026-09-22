# ==============================================================================
#  파형 학습 가속 — 파형을 미리 읽어 두고 특징 추출을 GPU에서 배치로 한다
#  (직접 실행하면 CPU 결과와 같은지 검증만 한다. 약 1분)
# ==============================================================================
"""
[파일 역할]
    팀원 c2~c8이 쓰는 **파형 단계 잡음 증강**을 우리 쪽에서도 현실적인 시간에 돌리기 위한 도구다.

    문제
      파형에 잡음을 섞으려면 특징 캐시를 못 쓰고 매 표본마다 wav를 읽어 STFT를 돌려야 한다.
      그러면 학습이 약 10배 느려진다(방향 모델 96에폭 × 5조각 = 7시간 이상).

    해결
      ① 파형 12,000개를 int16 memmap 한 덩어리로 미리 저장한다(1.5GB, 처음 한 번 약 3분).
      ② DataLoader는 파형만 넘기고, **특징 추출은 GPU에서 배치로** 한다.
      ③ 잡음·좌우 뒤집기도 GPU에서 배치로 처리한다.
    결과적으로 캐시를 쓸 때와 비슷한 속도로 파형 증강 학습을 할 수 있다.

    gunwoo.extract_spatial_features와 수치가 같은지 이 파일을 직접 실행해 검증한다.

[주요 함수/로직]
    preload_waveforms : wav -> int16 memmap (N, 2, 32000) + id 목록
    WaveDataset       : 파형과 정답만 돌려주는 가벼운 Dataset
    batch_features    : (B, 2, N) 파형 -> (B, 5, mel, time) 특징. gunwoo와 같은 식, GPU에서 배치 처리
    colored_noise     : 팀원 improve_experiments.colored_stereo_noise의 배치판 (공통+독립 성분, SNR 지정)
    mirror_waveform   : 좌우 뒤집기 (방위각 정답도 뒤집어야 한다)
    verify            : CPU(gunwoo) 결과와 최대 오차 비교

[데이터 소스 / 의존성]
    engine.py, gunwoo.py, ../train_audio/*.wav
    출력: out/cache/wave_train.npy, out/cache/wave_train_ids.npy

[알려진 한계]
    - 2초 고정 길이만 다룬다(대회 데이터가 전부 2초다). 무작위 크롭은 쓰지 않는다.
    - float32 GPU 연산이라 CPU 결과와 소수점 아래에서 미세하게 다를 수 있다. verify로 확인한다.
"""

import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import math  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import Dataset  # noqa: E402

import engine  # noqa: E402
import gunwoo as T  # noqa: E402

RATE = 16000
SAMPLES = 32000
PREFIX = "smoke_" if T.FAST_DEV_RUN else ""   # 동작 확인용이 진짜 캐시를 건드리지 않게


def wave_files(split="train"):
    return (engine.CACHE_DIR / f"{PREFIX}wave_{split}.npy",
            engine.CACHE_DIR / f"{PREFIX}wave_{split}_ids.npy")


def preload_waveforms(frame, audio_dir, split="train", log=print):
    """wav를 한 번만 읽어 int16 memmap으로 저장한다. 이미 있으면 그대로 쓴다."""
    array_path, ids_path = wave_files(split)
    if array_path.exists() and ids_path.exists():
        ids = np.load(ids_path, allow_pickle=False)
        if len(ids) == len(frame):
            return {"path": str(array_path), "row_of": {str(v): i for i, v in enumerate(ids)}}
    log(f"  파형 미리 읽기: {len(frame):,}개 ({split})")
    started = time.time()
    tmp = array_path.with_suffix(".tmp.npy")
    array = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.int16,
                                      shape=(len(frame), 2, SAMPLES))
    for n, row in enumerate(frame.itertuples(index=False)):
        waveform, rate = T.load_audio(Path(audio_dir) / str(row.filename))
        waveform = T.prepare_waveform(waveform, rate, RATE, SAMPLES)
        array[n] = (waveform.clamp(-1.0, 1.0) * 32767.0).round().numpy().astype(np.int16)
        if (n + 1) % 4000 == 0:
            log(f"    {n + 1:,}/{len(frame):,}  ({time.time() - started:.0f}초)")
    array.flush()
    array._mmap.close()          # 윈도우에서는 열려 있으면 이름을 못 바꾼다
    del array
    os.replace(tmp, array_path)
    np.save(ids_path, frame["id"].astype(str).to_numpy(dtype="U32"))
    log(f"  완료 ({time.time() - started:.0f}초)")
    return {"path": str(array_path), "row_of": {str(v): i for i, v in enumerate(frame["id"].astype(str))}}


class WaveDataset(Dataset):
    """파형(int16)과 정답만 돌려준다. 증강·특징 추출은 GPU에서 한다."""

    def __init__(self, frame, store, has_targets=True):
        self.ids = frame["id"].astype(str).tolist()
        self.rows = [store["row_of"][i] for i in self.ids]
        self.path = store["path"]
        self.has_targets = has_targets and {"sound_class", "azimuth"}.issubset(frame.columns)
        if self.has_targets:
            index = {name: i for i, name in enumerate(T.SOUND_CLASSES)}
            self.cls = [index[c] for c in frame["sound_class"].astype(str)]
            az_index = {a: i for i, a in enumerate(T.AZIMUTHS)}
            self.az = [az_index[int(a)] for a in frame["azimuth"]]
        self._array = None

    def __len__(self):
        return len(self.ids)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_array"] = None
        return state

    def __getitem__(self, index):
        if self._array is None:
            self._array = np.load(self.path, mmap_mode="r")
        item = {"wave": torch.from_numpy(np.array(self._array[self.rows[index]])),
                "id": self.ids[index], "row": index}
        if self.has_targets:
            item["class_idx"] = self.cls[index]
            item["azimuth_idx"] = self.az[index]
        return item


# -----------------------------------------------------------------------------
# GPU 배치 특징 추출 (gunwoo.extract_spatial_features와 같은 식)
# -----------------------------------------------------------------------------
_CACHE = {}


def _window_and_mel(config, device, dtype=torch.float32):
    cfg = dict(T.DEFAULT_FEATURE_CONFIG)
    cfg.update(config["feature"])
    key = (tuple(sorted(cfg.items())), str(device))
    if key not in _CACHE:
        window = torch.hann_window(int(cfg["win_length"]), dtype=dtype, device=device)
        mel = T._mel_filterbank(int(cfg["sample_rate"]), int(cfg["n_fft"]), int(cfg["n_mels"]),
                                float(cfg["f_min"]), float(cfg["f_max"]), dtype).to(device)
        _CACHE[key] = (cfg, window, mel)
    return _CACHE[key]


def batch_features(waves, config):
    """(B, 2, N) 파형 -> (B, 5, mel, time). 채널 순서는 L, R, ILD, cos IPD, sin IPD."""
    cfg, window, mel = _window_and_mel(config, waves.device, waves.dtype)
    batch = waves.shape[0]
    spectra = torch.stft(waves.reshape(batch * 2, -1), n_fft=int(cfg["n_fft"]),
                         hop_length=int(cfg["hop_length"]), win_length=int(cfg["win_length"]),
                         window=window, center=True, pad_mode="reflect", return_complex=True)
    spectra = spectra.reshape(batch, 2, spectra.shape[-2], spectra.shape[-1])
    eps = float(cfg.get("eps", 1.0e-6))
    power = spectra.abs().square()
    mel_power = torch.einsum("mf,bcft->bcmt", mel, power)
    mel_db = (10.0 / math.log(10.0)) * torch.log(mel_power.clamp_min(eps))

    cross = spectra[:, 0] * spectra[:, 1].conj()
    cross_real = torch.einsum("mf,bft->bmt", mel, cross.real)
    cross_imag = torch.einsum("mf,bft->bmt", mel, cross.imag)
    norm = torch.sqrt(cross_real.square() + cross_imag.square()).clamp_min(eps)
    cos_ipd, sin_ipd = cross_real / norm, cross_imag / norm
    ild_db = mel_db[:, 0] - mel_db[:, 1]

    peak = mel_power.flatten(1).max(dim=1).values
    reference = mel_db.flatten(1).max(dim=1).values
    reference = torch.where(peak > eps * 10, reference, torch.zeros_like(reference))
    dynamic = float(cfg.get("dynamic_range_db", 80.0))
    relative = (mel_db - reference[:, None, None, None]).clamp(-dynamic, 0.0)
    log_mel = 2.0 * (relative + dynamic) / dynamic - 1.0
    ild_clip = float(cfg.get("ild_clip_db", 30.0))
    ild = ild_db.clamp(-ild_clip, ild_clip) / ild_clip
    features = torch.stack((log_mel[:, 0], log_mel[:, 1], ild, cos_ipd, sin_ipd), dim=1)
    return torch.nan_to_num(features, nan=0.0, posinf=1.0, neginf=-1.0)


# -----------------------------------------------------------------------------
# 파형 증강 (배치 단위)
# -----------------------------------------------------------------------------
def mirror_waveform(waves, mask):
    """mask가 True인 표본만 좌우를 바꾼다. 방위각 정답도 뒤집어야 한다(호출자 책임)."""
    flipped = waves.flip(1)
    return torch.where(mask[:, None, None], flipped, waves)


def colored_noise(waves, snr_range=(10.0, 30.0), prob=0.5):
    """팀원 colored_stereo_noise의 배치판. 공통 성분과 좌우 독립 성분을 섞은 색 잡음."""
    batch, _, samples = waves.shape
    common = torch.randn(batch, 1, samples, device=waves.device)
    independent = torch.randn_like(waves)
    kernel = random.choice((1, 5, 17))
    if kernel > 1:
        common = F.avg_pool1d(common, kernel, 1, kernel // 2)
        independent = F.avg_pool1d(independent, kernel, 1, kernel // 2)
    mix = torch.rand(batch, 1, 1, device=waves.device) * 0.8
    noise = mix.sqrt() * common + (1.0 - mix).sqrt() * independent
    noise_rms = noise.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-8)
    signal_rms = waves.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-5)
    snr = torch.empty(batch, 1, 1, device=waves.device).uniform_(*snr_range)
    scale = signal_rms * torch.pow(10.0, -snr / 20.0) / noise_rms
    noisy = (waves + scale * noise).clamp(-1.0, 1.0)
    keep = torch.rand(batch, 1, 1, device=waves.device) < prob
    return torch.where(keep, noisy, waves)


def time_mask_and_freq_mask(features, max_time=20, max_freq=8, probability=0.5):
    """gunwoo.apply_time_frequency_mask와 같은 규칙. 표본마다 따로 적용한다."""
    out = features.clone()
    batch, _, bins, frames = out.shape
    for i in range(batch):
        if max_time > 0 and random.random() < probability:
            width = random.randint(1, min(max_time, frames))
            start = random.randint(0, frames - width)
            out[i, :, :, start:start + width] = 0.0
        if max_freq > 0 and random.random() < probability:
            width = random.randint(1, min(max_freq, bins))
            start = random.randint(0, bins - width)
            out[i, :, start:start + width, :] = 0.0
    return out


def roll_time(features):
    """표본마다 시간축을 무작위로 원형 이동 (방향 모델의 time-roll)."""
    out = torch.empty_like(features)
    frames = features.shape[-1]
    for i in range(features.shape[0]):
        out[i] = torch.roll(features[i], random.randint(0, frames - 1), dims=-1)
    return out


# -----------------------------------------------------------------------------
def verify(n=8, config_names=("v4", "v4+mel128")):
    """gunwoo 원본과 같은 식인지 확인한다.

    같은 CPU에서 배치판을 돌리면 오차가 정확히 0이어야 한다(식이 같다는 뜻).
    GPU는 float32 FFT 반올림 때문에 위상차 채널에서 최대 1e-3 수준의 차이가 난다(평균 5e-7).
    """
    frame = T.train.reset_index(drop=True).head(n)
    device = T.DEVICE
    waves = []
    for row in frame.itertuples(index=False):
        waveform, rate = T.load_audio(T.train_audio / str(row.filename))
        waves.append(T.prepare_waveform(waveform, rate, RATE, SAMPLES))
    batch = torch.stack(waves).to(device)
    for name in config_names:
        config, _ = engine.resolve_config(name)
        mine = batch_features(batch, config).cpu()
        same_cpu = batch_features(torch.stack(waves), config)
        cfg = dict(T.DEFAULT_FEATURE_CONFIG)
        cfg.update(config["feature"])
        theirs = torch.stack([T.extract_spatial_features(w, RATE, cfg) for w in waves])
        exact = (same_cpu - theirs).abs().max().item()
        gap = (mine - theirs).abs().max().item()
        mean = (mine - theirs).abs().mean().item()
        print(f"  {name:<12} 모양 {tuple(mine.shape[1:])}  CPU 배치판 오차 {exact:.1e} "
              f"({'식이 같음' if exact < 1e-5 else '식이 다름 — 확인 필요'})  "
              f"GPU 오차 최대 {gap:.1e} 평균 {mean:.1e} (float32 FFT 반올림)")


if __name__ == "__main__":
    print("GPU 배치 특징 추출 검증 (gunwoo.extract_spatial_features와 비교)")
    verify()
