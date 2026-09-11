# ==============================================================================
#  잡음 증강 실험  —  시끄러운 테스트에 강한 B 모델을 만든다
#  try_candidates.py 목록에 "noise"로 적거나, 이 파일을 ▶로 돌린다 (약 20분)
# ==============================================================================
"""
[파일 역할]
    잡음 증강 실험. 세 단계를 차례로 한다.

    1단계  가짜 테스트 만들기 (처음 한 번만, 약 2분)
        학습 데이터 12,000개 원본 소리에 잡음을 섞고 특징을 다시 뽑아
        out/cache/noisyval_train.npy 에 저장한다. 채점할 때만 쓴다(학습에는 안 쓴다).

        왜 필요한가: 우리 검증 데이터는 학습 데이터처럼 조용하다. 그래서 "잡음에 강해졌나"를
        로컬에서 잴 방법이 없었다. 대회 공지에 "배경음과 실내 잔향이 포함될 수 있다"고
        적혀 있다. 이 공지만 근거로, 흔히 쓰는 넓은 조건(SNR 0~20dB, 흰색~갈색 잡음)의
        스트레스 테스트를 만든다. 좌우 마이크에 서로 다른 잡음을 넣는다(주변 소음처럼).

        대회 규칙상 test 데이터는 제출 예측을 만드는 데만 쓴다(../대회규칙.md 5번).
        그래서 가짜 테스트 조건을 test 통계에 맞추지 않는다.

    2단계  지금 모델들을 가짜 테스트로 채점 (학습 없음, 약 1분)
        v4 폴드 모델과 손 특징 없는 B 폴드 모델(cascadeB_nohand)을 조용한 검증과
        시끄러운 검증에서 각각 잰다. 리더보드에서 본 현상(v5가 로컬만큼 안 오름)이
        가짜 테스트에서도 보이면, 가짜 테스트를 믿고 쓸 수 있다.

    3단계  잡음 증강으로 B를 새로 학습 (5겹, 약 15분)
        학습 때 샘플마다 50% 확률로 잡음을 섞는다. 정답은 그대로 둔다.
        잡음 크기(SNR 5~25dB)와 색(흰색~갈색)은 매번 무작위다.
        B의 입력은 모노 스펙트로그램 1장이라, 저장된 특징에 잡음 전력을 바로 더한다
        (GPU에서 즉시 처리. 원본 파형에서 다시 뽑지 않아 느려지지 않는다).
        가짜 테스트는 원본 파형에 섞어 만들었으므로, 학습 방식과 채점 방식이 달라서
        "같은 잡음 생성기에 맞춘 것"이 아닌지 한 번 걸러진다.

    판정
        조용한 점수와 시끄러운 점수를 둘 다 본다. 결합 방식은 v5와 같다(모든 샘플에서
        v4 확률과 B 확률의 평균). 기준값을 고르지 않으므로 선택에 따른 낙관이 없다.
          - 시끄러운 점수가 노이즈(0.013) 이상 오르고 조용한 점수가 크게 안 떨어지면 채택.

[주요 함수/로직]
    colored_noise     : 흰 잡음을 주파수 기울기 beta로 색칠한다 (0=흰색, -1=분홍, -2=갈색).
    build_noisy_val   : 1단계. 원본 + 잡음 -> gunwoo.extract_spatial_features -> float16 저장.
    NoisyDataset      : 가짜 테스트 캐시를 읽는 데이터셋. engine/try_cascade_b의 예측
                        함수가 그대로 쓸 수 있는 모양으로 내준다.
    FeatureNoise      : 3단계 증강. 모노 로그멜을 전력으로 되돌려 색 잡음 전력을 더하고
                        다시 로그멜로. 원래 피크 높이는 유지한다.
    main              : 1~3단계 실행, 표 출력, results.csv 기록.

[데이터 소스 / 의존성]
    ../train_audio/*.wav, out/cache/ (특징 캐시), out/v4_fold{k}_best.pt,
    out/cascadeB_nohand_fold{k}_model.pt, out/v4_fold{k}_pred.npz
    engine.py, gunwoo.py, try_cascade.py, try_cascade_b.py
    출력: out/cache/noisyval_train.npy, out/noiseB_fold{k}_pred.npz, out/noiseB_fold{k}_model.pt,
          out/noiseB_train.log, out/results.csv 에 "v4+cascadeB_nohand+noise" 한 줄

[알려진 한계]
    - 처음 버전은 가짜 테스트의 잡음 크기를 test 데이터의 바닥 소음 통계에 맞췄다.
      규칙(test는 예측 생성 용도로만)에 어긋난다고 보고, test와 무관한 넓은 조건으로 바꿨다.
    - 실제 test의 잡음이 무엇인지(주변 소음, 잔향, 녹음기 잡음)는 모른다. 가짜 테스트는
      "넓게 퍼진 잡음" 하나만 흉내 낸다. 잔향은 다루지 않는다.
    - 가짜 테스트 점수가 리더보드와 같은 방향으로 움직이는지는 제출 결과로만 확인할 수 있다.
      Public LB는 test의 20%(1,000개)라, 0.008 안쪽 차이는 운으로 본다.
    - 3단계 증강은 모노 한 장에 전력을 더하는 근사다. 좌우에 서로 다른 잡음이 들어갔을 때
      생기는 좌우 차이 채널(방향 정보)의 변화는 흉내 내지 않는다. B는 모노만 쓰므로
      문제없지만, v4에 같은 증강을 걸려면 원본 파형 단계에서 해야 한다.
    - 손 특징 있는 B는 여기서 다루지 않는다(시끄러운 소리의 손 특징을 새로 뽑아야 해서).
"""

# =============================================================================
# 여기만 바꾸면 됩니다
# =============================================================================
WORKERS = 4
EPOCHS = 24
NOISE_PROB = 0.5           # 학습 샘플 중 잡음을 섞는 비율
TRAIN_SNR = (5.0, 25.0)    # 학습 잡음 크기 범위 (dB, 작을수록 시끄럽다)
TRAIN_BETA = (-2.0, 0.0)   # 학습 잡음 색 범위 (0 흰색, -1 분홍, -2 갈색)
# =============================================================================

import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("NOTEBOOK_NUM_WORKERS", str(WORKERS))

import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

import engine  # noqa: E402
import gunwoo as T  # noqa: E402
import try_cascade_b as B  # noqa: E402

STAGE1 = "v4"
EXP_NAME = "v4+cascadeB_nohand+noise"
BASELINE_B = "cascadeB_nohand"         # 비교 대상: 잡음 증강 없는 같은 B
TAG = ("smoke_" if T.FAST_DEV_RUN else "") + "noiseB"
LOG_PATH = engine.WORK / f"{TAG}_train.log"
_PREFIX = "smoke_" if T.FAST_DEV_RUN else ""      # 동작 확인용이 진짜 캐시를 덮어쓰지 않게
NOISY_PATH = engine.CACHE_DIR / f"{_PREFIX}noisyval_train.npy"
NOISY_IDS = engine.CACHE_DIR / f"{_PREFIX}noisyval_train_ids.npy"
VAL_SNR = (0.0, 20.0)                  # 가짜 테스트 잡음 크기. test와 무관한 넓은 조건
VAL_BETA = (-2.0, 0.0)                 # 가짜 테스트 잡음 색 (흰색~갈색)
RATE = 16000


def log(message=""):
    print(message, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as handle:
        handle.write(message + "\n")


# -----------------------------------------------------------------------------
# 1단계: 가짜 테스트
# -----------------------------------------------------------------------------
def colored_noise(n, beta, rng):
    """평균 전력 1인 색 잡음. 전력 스펙트럼이 f^beta에 비례한다."""
    spectrum = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n, 1 / RATE)
    freqs[0] = freqs[1]
    spectrum *= freqs ** (beta / 2)
    noise = np.fft.irfft(spectrum, n)
    return noise / np.sqrt((noise ** 2).mean())


def build_noisy_val(frame):
    """원본 소리 + 잡음 -> 특징. 표본마다 시드를 고정해 다시 만들어도 같다."""
    if NOISY_PATH.exists() and NOISY_IDS.exists():
        ids = np.load(NOISY_IDS, allow_pickle=False)
        if set(map(str, frame["id"])).issubset(set(map(str, ids))):
            return
    log(f"  가짜 테스트 만들기: {len(frame)}개 (처음 한 번만, 약 {len(frame) // 100}초)")
    started = time.time()
    shape = engine.input_shape_of(engine.resolve_config(STAGE1)[0])
    array = np.lib.format.open_memmap(NOISY_PATH.with_suffix(".tmp.npy"), mode="w+",
                                      dtype=np.float16, shape=(len(frame), *shape))
    for n, row in enumerate(frame.itertuples(index=False)):
        rng = np.random.default_rng(int(str(row.id).split("_")[-1]) % (2 ** 32))
        waveform, rate = T.load_audio(T.train_audio / row.filename)
        waveform = waveform.numpy()
        rms = np.sqrt((waveform ** 2).mean())
        snr = rng.uniform(*VAL_SNR)
        beta = rng.uniform(*VAL_BETA)
        noise = np.stack([colored_noise(waveform.shape[1], beta, rng) for _ in range(2)])
        noisy = (waveform + noise * rms / 10 ** (snr / 20)).astype(np.float32)
        array[n] = T.extract_spatial_features(torch.from_numpy(noisy), rate).numpy()
        if (n + 1) % 3000 == 0:
            log(f"    {n + 1}/{len(frame)}  ({time.time() - started:.0f}초)")
    array.flush()
    del array
    os.replace(NOISY_PATH.with_suffix(".tmp.npy"), NOISY_PATH)
    np.save(NOISY_IDS, np.asarray(frame["id"].astype(str), dtype="U32"))


TRAIN_COPIES = 3           # v4 학습용 잡음 복사본 수 (파형 단계에서 섞음)


def build_train_noise_copies(frame, copies=TRAIN_COPIES):
    """v4 잡음 증강용. 원본 파형 + 색 잡음 -> 5채널 특징, 표본마다 복사본 여러 개.

    v4는 좌우 차이 채널(방향)까지 쓰므로 특징 단계 근사를 쓸 수 없다. 원본 파형에
    좌우 서로 다른 잡음을 섞고 특징을 다시 뽑는다. 학습 중에 매번 하면 느려서
    (캐시 대비 약 9배) 미리 만들어 둔다. 크기는 학습 잡음 조건(TRAIN_SNR, TRAIN_BETA)을
    따르고, 가짜 테스트와 다른 시드를 쓴다.
    """
    config = engine.resolve_config("v4+noise")[0]
    path, ids_path = engine.noise_cache_files(config)
    if path.exists() and ids_path.exists():
        ids = np.load(ids_path, allow_pickle=False)
        if set(map(str, frame["id"])).issubset(set(map(str, ids))):
            return
    log(f"  v4 학습용 잡음 복사본 만들기: {len(frame)}개 x {copies}벌 "
        f"(처음 한 번만, 약 {len(frame) * copies // 150}초, {len(frame) * copies * 0.13 / 1000:.1f}GB)")
    started = time.time()
    shape = engine.input_shape_of(config)
    tmp = path.with_suffix(".tmp.npy")
    array = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16,
                                      shape=(len(frame), copies, *shape))
    for n, row in enumerate(frame.itertuples(index=False)):
        waveform, rate = T.load_audio(T.train_audio / row.filename)
        waveform = waveform.numpy()
        rms = np.sqrt((waveform ** 2).mean())
        for j in range(copies):
            rng = np.random.default_rng([int(str(row.id).split("_")[-1]), j, 7])
            snr = rng.uniform(*TRAIN_SNR)
            beta = rng.uniform(*TRAIN_BETA)
            noise = np.stack([colored_noise(waveform.shape[1], beta, rng) for _ in range(2)])
            noisy = (waveform + noise * rms / 10 ** (snr / 20)).astype(np.float32)
            array[n, j] = T.extract_spatial_features(torch.from_numpy(noisy), rate).numpy()
        if (n + 1) % 2000 == 0:
            log(f"    {n + 1}/{len(frame)}  ({time.time() - started:.0f}초)")
    array.flush()
    del array
    os.replace(tmp, path)
    np.save(ids_path, np.asarray(frame["id"].astype(str), dtype="U32"))


def noisy_val_check(frame):
    """가짜 테스트의 바닥 소음이 원본보다 얼마나 올라갔는지 보여준다 (train끼리 비교)."""
    clean = np.load(engine.cache_files(engine.resolve_config(STAGE1)[0], "train")[0],
                    mmap_mode="r")
    clean_row = engine.load_cache(engine.resolve_config(STAGE1)[0], "train")["row_of"]
    noisy = np.load(NOISY_PATH, mmap_mode="r")
    noisy_row = {str(v): i for i, v in enumerate(np.load(NOISY_IDS, allow_pickle=False))}
    picks = frame["id"].astype(str).to_numpy()[:: max(1, len(frame) // 1000)]

    def floor(array, row_of):
        values = [np.percentile((np.asarray(array[row_of[i], :2], np.float32).mean(0) + 1)
                                * 40 - 80, 10, axis=1) for i in picks]
        return np.median(np.stack(values), axis=0)

    rise = floor(noisy, noisy_row) - floor(clean, clean_row)
    bands = (0, 8, 24, 40, 56, 63)
    log("  가짜 테스트 바닥 소음 상승 (mel 대역별 dB)")
    log("    대역       " + "".join(f"{b:>7}" for b in bands))
    log("    가짜 테스트" + "".join(f"{rise[b]:+7.1f}" for b in bands))


class NoisyDataset(Dataset):
    """가짜 테스트 캐시를 읽는다. 워커마다 memmap을 따로 연다(engine.AudioDataset과 같은 이유)."""

    def __init__(self, frame):
        self.ids = frame["id"].astype(str).tolist()
        self._array = None
        self._row_of = None

    def __len__(self):
        return len(self.ids)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_array"] = None
        return state

    def __getitem__(self, index):
        if self._array is None:
            self._array = np.load(NOISY_PATH, mmap_mode="r")
            self._row_of = {str(v): i for i, v in
                            enumerate(np.load(NOISY_IDS, allow_pickle=False))}
        clip_id = self.ids[index]
        features = np.asarray(self._array[self._row_of[clip_id]], dtype=np.float32)
        return {"features": torch.from_numpy(features), "id": clip_id}


# -----------------------------------------------------------------------------
# 3단계: 학습용 잡음 (특징 단계, GPU)
# -----------------------------------------------------------------------------
class FeatureNoise:
    """모노 로그멜 (B, 1, 64, 201)에 색 잡음 전력을 더한다.

    로그멜 [-1, 1] -> 피크 기준 dB [-80, 0] -> 전력. 여기에 잡음 전력을 더하고 다시 되돌린다.
    잡음 전체 전력 = 소리 전체 전력 / 10^(SNR/10). 대역별 모양은 f^beta를 mel 필터로 거른 것.
    mel 필터가 대역 평균이라(합이 1) 흰 잡음은 모든 대역에 같은 높이로 들어간다.
    칸마다 전력이 조금씩 흔들리게 감마 분포(모양 4)를 곱한다.
    """

    def __init__(self, prob, snr_range, beta_range):
        self.prob, self.snr_range, self.beta_range = prob, snr_range, beta_range
        cfg = T.DEFAULT_FEATURE_CONFIG
        filters = T._mel_filterbank(cfg["sample_rate"], cfg["n_fft"], cfg["n_mels"],
                                    cfg["f_min"], cfg["f_max"], torch.float32)
        freqs = torch.linspace(0.0, cfg["sample_rate"] / 2, cfg["n_fft"] // 2 + 1)
        freqs[0] = freqs[1]
        self.filters = filters.to(T.DEVICE)                   # (64, 257)
        self.log_freqs = torch.log(freqs).to(T.DEVICE)        # (257,)
        self.gamma = torch.distributions.Gamma(torch.tensor(4.0, device=T.DEVICE),
                                               torch.tensor(4.0, device=T.DEVICE))

    def __call__(self, x):
        batch = x.shape[0]
        chosen = torch.rand(batch, device=x.device) < self.prob
        if not chosen.any():
            return x
        beta = torch.empty(batch, device=x.device).uniform_(*self.beta_range)
        snr = torch.empty(batch, device=x.device).uniform_(*self.snr_range)

        db = (x + 1.0) * 40.0 - 80.0                                     # (B,1,F,T)
        power = torch.pow(10.0, db / 10.0)
        shape = torch.exp(beta[:, None] * self.log_freqs[None, :])      # (B,257)
        band = shape @ self.filters.T                                     # (B,64)
        band = band / band.sum(dim=1, keepdim=True)
        total = power.mean(dim=-1).sum(dim=-1).squeeze(1)                 # 대역별 평균의 합
        level = band * (total / torch.pow(10.0, snr / 10.0))[:, None]    # (B,64)
        noise = level[:, None, :, None] * self.gamma.sample(power.shape)

        noisy_db = 10.0 * torch.log10(power + noise)
        # 원래 피크 높이를 유지한다(특징은 피크 기준으로 정규화돼 있으므로).
        peak_shift = noisy_db.amax(dim=(2, 3), keepdim=True) - db.amax(dim=(2, 3), keepdim=True)
        noisy_db = (noisy_db - peak_shift).clamp(-80.0, 0.0)
        noisy_x = (noisy_db + 80.0) / 40.0 - 1.0
        return torch.where(chosen[:, None, None, None], noisy_x, x)


# -----------------------------------------------------------------------------
def v4_predict(k, config, loader):
    model = engine.build_model(config, engine.input_shape_of(config)[0]).to(T.DEVICE)
    model.load_state_dict(torch.load(engine.WORK / f"{STAGE1}_fold{k}_best.pt",
                                     map_location=T.DEVICE, weights_only=True))
    return engine.predict(model, loader, True)


def b_predict(path, loader, hand, row_of):
    model = B.MonoTCN(0).to(T.DEVICE)
    model.load_state_dict(torch.load(path, map_location=T.DEVICE, weights_only=True))
    return B.predict(model, loader, hand, row_of)


def joint(true_class, true_az, class_prob, az_prob):
    return engine.score(true_class, true_az, class_prob, az_prob)


def main(target="B"):
    """target="B": B에 잡음 증강 (try_candidates의 "noise").
    target="v4": v4에 잡음 증강 (try_candidates의 "noise_v4") -> main_v4()."""
    if target == "v4":
        return main_v4()
    started = time.time()
    B.configure(use_hand=False)
    B.LOG_PATH = LOG_PATH          # B의 학습 로그도 이 실험 로그에 남긴다
    config, _ = engine.resolve_config(STAGE1)
    frame = T.train.reset_index(drop=True)
    if T.FAST_DEV_RUN:
        frame = frame.groupby(["sound_class", "azimuth"], sort=True).head(engine.N_SPLITS)
    fold_of = engine.kfold_split(frame, engine.N_SPLITS, engine.SEED)
    epochs = 1 if T.FAST_DEV_RUN else EPOCHS

    log("")
    log("=" * 86)
    log(f"잡음 증강 실험 [{EXP_NAME}]   {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"  학습 잡음: 확률 {NOISE_PROB:.0%}, SNR {TRAIN_SNR[0]:.0f}~{TRAIN_SNR[1]:.0f}dB, "
        f"색 {TRAIN_BETA[0]}~{TRAIN_BETA[1]}")
    log(f"  가짜 테스트 잡음: SNR {VAL_SNR[0]:.0f}~{VAL_SNR[1]:.0f}dB, 색 {VAL_BETA[0]}~{VAL_BETA[1]}"
        f"  (원본 파형에 섞음)")
    log(f"  워커 {engine.LOADER_OPTS.get('num_workers', 0)} / 장치 {T.DEVICE}")
    log("=" * 86)
    log(f"  연산량: 추론 구조는 v5와 같다 (95.95 MMAC). 증강은 학습 때만 쓴다.")

    build_noisy_val(frame)
    noisy_val_check(frame)

    empty_hand = torch.zeros(len(frame), 0, device=T.DEVICE)
    row_of = {str(i): n for n, i in enumerate(frame["id"])}
    augment = FeatureNoise(NOISE_PROB, TRAIN_SNR, TRAIN_BETA)

    parts = {key: [] for key in ("v4_c", "v4_a", "v4_nc", "v4_na", "b_c", "b_n", "nb_c", "nb_n")}
    true_class, true_az, fold_idx = [], [], []
    for k in range(engine.N_SPLITS):
        val_df = frame[fold_of == k].reset_index(drop=True)
        fit_df = frame[fold_of != k].reset_index(drop=True)
        clean_loader = DataLoader(engine.make_dataset(val_df, T.train_audio, False, config,
                                                      "train"),
                                  shuffle=False, **engine.LOADER_OPTS)
        noisy_loader = DataLoader(NoisyDataset(val_df), shuffle=False, **engine.LOADER_OPTS)
        pred_path = engine.WORK / f"{TAG}_fold{k}_pred.npz"

        if pred_path.exists():
            saved = dict(np.load(pred_path, allow_pickle=False))
            log(f"\n--- fold {k}: 이미 완료됨, 건너뜀 ---")
        else:
            log(f"\n--- fold {k}: 학습 {len(fit_df)} / 검증 {len(val_df)} ---")
            saved = {}
            # 2단계: 지금 모델들을 가짜 테스트로
            if T.FAST_DEV_RUN:
                saved["v4_c"], saved["v4_a"] = v4_predict(k, config, clean_loader)
            else:
                v4_saved = np.load(engine.WORK / f"{STAGE1}_fold{k}_pred.npz")
                saved["v4_c"], saved["v4_a"] = v4_saved["val_class"], v4_saved["val_az"]
            saved["v4_nc"], saved["v4_na"] = v4_predict(k, config, noisy_loader)
            base_path = engine.WORK / f"{BASELINE_B}_fold{k}_model.pt"
            if base_path.exists():
                saved["b_c"] = b_predict(base_path, clean_loader, empty_hand, row_of)
                saved["b_n"] = b_predict(base_path, noisy_loader, empty_hand, row_of)
            else:
                log(f"  [주의] {base_path.name}이 없어 '증강 없는 B' 비교를 건너뛴다")
            # 3단계: 잡음 증강으로 새로 학습
            model = train_with_noise(k, config, fit_df, empty_hand, row_of, epochs, augment)
            saved["nb_c"] = B.predict(model, clean_loader, empty_hand, row_of)
            saved["nb_n"] = B.predict(model, noisy_loader, empty_hand, row_of)
            np.savez(pred_path, **saved)
            torch.save(model.state_dict(), engine.WORK / f"{TAG}_fold{k}_model.pt")

        truth = val_df["sound_class"].to_numpy()
        acc = lambda p: (engine.CLASS_NAMES[p.argmax(1)] == truth).mean() * 100  # noqa: E731
        log(f"  -> fold {k}: 클래스 정확도 (조용 / 시끄러움)  v4 {acc(saved['v4_c']):.1f}/"
            f"{acc(saved['v4_nc']):.1f}   증강B {acc(saved['nb_c']):.1f}/{acc(saved['nb_n']):.1f}"
            + (f"   기존B {acc(saved['b_c']):.1f}/{acc(saved['b_n']):.1f}" if "b_c" in saved else ""))
        for key in parts:
            if key in saved:
                parts[key].append(saved[key])
        true_class += val_df["sound_class"].astype(str).tolist()
        true_az.append(val_df["azimuth"].astype(int).to_numpy())
        fold_idx.append(np.full(len(val_df), k))

    report(np.asarray(true_class), np.concatenate(true_az), np.concatenate(fold_idx),
           {k: np.concatenate(v) for k, v in parts.items() if len(v) == engine.N_SPLITS})
    log(f"\n완료. 총 소요 {engine.format_seconds(time.time() - started)}")


def train_with_noise(k, config, fit_df, hand, row_of, epochs, augment):
    """try_cascade_b.train_fold와 같되, 학습 때 모노 입력에 잡음 증강을 건다."""
    model, _ = B.train_fold(f"fold {k}", engine.SEED + k, config, fit_df, None, hand,
                            row_of, epochs, augment=augment)
    return model


def report(true_class, true_az, fold_idx, P):
    names = engine.CLASS_NAMES

    def row(label, class_c, class_n):
        jc = joint(true_class, true_az, class_c, P["v4_a"])
        jn = joint(true_class, true_az, class_n, P["v4_na"])
        ac = (names[class_c.argmax(1)] == true_class).mean() * 100
        an = (names[class_n.argmax(1)] == true_class).mean() * 100
        log(f"  {label:<30}{jc:>9.4f}{jn:>9.4f}{ac:>10.2f}%{an:>9.2f}%")
        return jc, jn

    log("")
    log("=" * 86)
    log(f"  잡음 증강 결과 — 로컬 OOF {len(true_class)}개   (결합은 v5와 같이 모든 샘플 평균)")
    log("=" * 86)
    log(f"  {'':<30}{'joint':>9}{'joint':>9}{'클래스':>11}{'클래스':>10}")
    log(f"  {'':<30}{'조용':>8}{'시끄러움':>8}{'조용':>10}{'시끄러움':>8}")
    v4 = row("v4 혼자", P["v4_c"], P["v4_nc"])
    base = None
    if "b_c" in P:
        row("기존 B 혼자 (증강 없음)", P["b_c"], P["b_n"])
    row("증강 B 혼자", P["nb_c"], P["nb_n"])
    if "b_c" in P:
        base = row("v4 + 기존 B  (지금 v5_nohand)", (P["v4_c"] + P["b_c"]) / 2,
                   (P["v4_nc"] + P["b_n"]) / 2)
    new = row("v4 + 증강 B", (P["v4_c"] + P["nb_c"]) / 2, (P["v4_nc"] + P["nb_n"]) / 2)

    log("")
    log("  [가짜 테스트가 믿을 만한가] 리더보드에서는 v4 -> v5가 +0.0079만 올랐다.")
    if base is not None:
        log(f"    가짜 테스트에서 v4 -> v5_nohand: 조용 {base[0] - v4[0]:+.4f}, "
            f"시끄러움 {base[1] - v4[1]:+.4f}")
        log("    시끄러움 쪽 상승이 조용 쪽보다 확 작으면, 가짜 테스트가 리더보드 현상을 재현한 것이다.")
    reference = base if base is not None else v4
    label = "v5_nohand" if base is not None else "v4"
    dc, dn = new[0] - reference[0], new[1] - reference[1]
    verdict = ("개선" if dn >= engine.NOISE_FLOOR and dc > -engine.NOISE_FLOOR
               else "악화" if dn <= -engine.NOISE_FLOOR else "판별 불가 (노이즈 안)")
    log("")
    log(f"  증강 B의 효과 ({label} 대비): 조용 {dc:+.4f} / 시끄러움 {dn:+.4f}"
        f"   (노이즈 바닥 {engine.NOISE_FLOOR})")
    log(f"  판정: {verdict}  (시끄러운 점수로 판정, 조용한 점수가 노이즈 이상 떨어지면 불채택)")

    ensemble = (P["v4_c"] + P["nb_c"]) / 2
    fold_scores = [joint(true_class[fold_idx == k], true_az[fold_idx == k],
                         ensemble[fold_idx == k], P["v4_a"][fold_idx == k])
                   for k in np.unique(fold_idx)]
    if not T.FAST_DEV_RUN:
        record = {"exp": EXP_NAME,
                  "설명": f"v5_nohand의 B에 잡음 증강 (확률 {NOISE_PROB}, SNR {TRAIN_SNR})",
                  "oof": round(new[0], 4), "기준": label,
                  "기준대비": round(dc, 4), "판정": verdict,
                  "클래스정확도": round(float((names[((P['v4_c'] + P['nb_c']) / 2).argmax(1)]
                                         == true_class).mean() * 100), 2),
                  "단일MMAC": 33.21, "총MMAC": 95.95, "순전파": 3, "에폭": EPOCHS,
                  "추가채널": "-", "파라미터": sum(p.numel() for p in B.MonoTCN(0).parameters()),
                  "폴드편차": round(float(np.ptp(fold_scores)), 4),
                  "시각": time.strftime("%Y-%m-%d %H:%M"),
                  "잡음OOF": round(new[1], 4)}
        results = pd.DataFrame([record])
        if engine.RESULTS_PATH.exists():
            previous = pd.read_csv(engine.RESULTS_PATH)
            previous = previous[previous["exp"] != EXP_NAME]
            if "잡음OOF" not in previous.columns:
                previous["잡음OOF"] = np.nan
            if base is not None:
                previous.loc[previous["exp"] == "v4+cascadeB_nohand", "잡음OOF"] = round(base[1], 4)
            previous.loc[previous["exp"] == "v4", "잡음OOF"] = round(v4[1], 4)
            results = pd.concat([previous, results], ignore_index=True)
        results.to_csv(engine.RESULTS_PATH, index=False)
        log(f"  results.csv에 '{EXP_NAME}' 기록 (oof = 조용한 점수, 잡음OOF = 시끄러운 점수)")


# -----------------------------------------------------------------------------
# v4에도 잡음 증강 (try_candidates.py 목록의 "noise_v4")
# -----------------------------------------------------------------------------
V4_NOISE_EXP = "v4+noise"
FULL_EXP = "v4+noise+cascadeB_nohand+noise"     # v5_noise의 v4 쪽까지 잡음 증강한 것


def main_v4():
    """v4를 잡음 증강으로 다시 학습하고, 조용한 검증 + 가짜 테스트로 v5_noise와 비교한다.

    1) 가짜 테스트와 v4 학습용 잡음 복사본을 만든다(처음 한 번만).
    2) engine.run("v4+noise")로 5겹 학습 (v4와 똑같고, 학습 샘플의 50%만 잡음 복사본).
    3) 새 v4 폴드 모델로 가짜 테스트를 채점하고, 잡음 증강 B(noiseB)와 합쳐 본다.
       방향은 각 v4의 답을 쓴다. 방향도 v4가 맡으므로 이번 실험의 핵심이다.
    """
    global LOG_PATH
    LOG_PATH = engine.WORK / f"{_PREFIX}v4noise_eval.log"
    started = time.time()
    config, _ = engine.resolve_config(V4_NOISE_EXP)
    frame = T.train.reset_index(drop=True)
    if T.FAST_DEV_RUN:
        frame = frame.groupby(["sound_class", "azimuth"], sort=True).head(engine.N_SPLITS)
    fold_of = engine.kfold_split(frame, engine.N_SPLITS, engine.SEED)

    log("")
    log("=" * 86)
    log(f"v4 잡음 증강 실험 [{V4_NOISE_EXP}]   {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"  학습 샘플의 {config['noise']:.0%}를 잡음 복사본({TRAIN_COPIES}벌 중 무작위)에서 읽는다.")
    log(f"  학습 잡음: SNR {TRAIN_SNR[0]:.0f}~{TRAIN_SNR[1]:.0f}dB, 색 {TRAIN_BETA[0]}~{TRAIN_BETA[1]}"
        f"   가짜 테스트: SNR {VAL_SNR[0]:.0f}~{VAL_SNR[1]:.0f}dB (다른 시드)")
    log("=" * 86)
    build_noisy_val(frame)
    build_train_noise_copies(frame)

    engine.run(V4_NOISE_EXP, mode="measure")       # 학습·조용한 OOF·results.csv 한 줄
    tag = engine.TAG                               # "v4_noise" (동작 확인 때는 smoke_ 붙음)

    parts = {key: [] for key in ("new_c", "new_a", "new_nc", "new_na",
                                 "v4_c", "v4_a", "v4_nc", "v4_na", "nb_c", "nb_n")}
    true_class, true_az, fold_idx = [], [], []
    for k in range(engine.N_SPLITS):
        val_df = frame[fold_of == k].reset_index(drop=True)
        cache_path = engine.WORK / f"{tag}_fold{k}_noisy.npz"
        if cache_path.exists():
            noisy = dict(np.load(cache_path, allow_pickle=False))
        else:
            model = engine.build_model(config, engine.input_shape_of(config)[0]).to(T.DEVICE)
            model.load_state_dict(torch.load(engine.WORK / f"{tag}_fold{k}_best.pt",
                                             map_location=T.DEVICE, weights_only=True))
            loader = DataLoader(NoisyDataset(val_df), shuffle=False, **engine.LOADER_OPTS)
            noisy = dict(zip(("new_nc", "new_na"), engine.predict(model, loader, True)))
            np.savez(cache_path, **noisy)
        clean = np.load(engine.WORK / f"{tag}_fold{k}_pred.npz", allow_pickle=False)
        parts["new_c"].append(clean["val_class"])
        parts["new_a"].append(clean["val_az"])
        parts["new_nc"].append(noisy["new_nc"])
        parts["new_na"].append(noisy["new_na"])

        base_path = engine.WORK / f"{TAG}_fold{k}_pred.npz"      # 잡음 증강 B 실험 결과
        if base_path.exists():
            base = np.load(base_path, allow_pickle=False)
            for key in ("v4_c", "v4_a", "v4_nc", "v4_na", "nb_c", "nb_n"):
                parts[key].append(base[key])
        true_class += val_df["sound_class"].astype(str).tolist()
        true_az.append(val_df["azimuth"].astype(int).to_numpy())
        fold_idx.append(np.full(len(val_df), k))

    P = {k: np.concatenate(v) for k, v in parts.items() if len(v) == engine.N_SPLITS}
    report_v4(np.asarray(true_class), np.concatenate(true_az), np.concatenate(fold_idx), P)
    log(f"\n완료. 총 소요 {engine.format_seconds(time.time() - started)}")


def report_v4(true_class, true_az, fold_idx, P):
    names = engine.CLASS_NAMES

    def row(label, cc, ca, nc, na):
        jc, jn = joint(true_class, true_az, cc, ca), joint(true_class, true_az, nc, na)
        azc = (np.abs(engine.AZ[ca.argmax(1)] - true_az) <= 10).mean() * 100
        azn = (np.abs(engine.AZ[na.argmax(1)] - true_az) <= 10).mean() * 100
        log(f"  {label:<30}{jc:>9.4f}{jn:>9.4f}{azc:>10.1f}%{azn:>9.1f}%")
        return jc, jn

    log("")
    log("=" * 86)
    log(f"  v4 잡음 증강 결과 — 로컬 OOF {len(true_class)}개")
    log("=" * 86)
    log(f"  {'':<30}{'joint':>9}{'joint':>9}{'방향 ±10°':>11}{'방향 ±10°':>10}")
    log(f"  {'':<30}{'조용':>8}{'시끄러움':>8}{'조용':>10}{'시끄러움':>8}")
    have_base = "v4_c" in P
    if have_base:
        v4 = row("v4 혼자", P["v4_c"], P["v4_a"], P["v4_nc"], P["v4_na"])
    new = row("증강 v4 혼자", P["new_c"], P["new_a"], P["new_nc"], P["new_na"])
    if not have_base:
        log("  (잡음 증강 B 결과가 없어 v5 비교를 건너뛴다. 먼저 'noise'를 돌릴 것)")
        return
    ref = row("v4 + 증강 B  (v5_noise)", (P["v4_c"] + P["nb_c"]) / 2, P["v4_a"],
              (P["v4_nc"] + P["nb_n"]) / 2, P["v4_na"])
    full = row("증강 v4 + 증강 B  (후보)", (P["new_c"] + P["nb_c"]) / 2, P["new_a"],
               (P["new_nc"] + P["nb_n"]) / 2, P["new_na"])

    log("")
    log(f"  증강 v4 혼자의 효과 (v4 대비): 조용 {new[0] - v4[0]:+.4f} / 시끄러움 {new[1] - v4[1]:+.4f}")
    dc, dn = full[0] - ref[0], full[1] - ref[1]
    verdict = ("개선" if dn >= engine.NOISE_FLOOR and dc > -engine.NOISE_FLOOR
               else "악화" if dn <= -engine.NOISE_FLOOR or dc <= -engine.NOISE_FLOOR
               else "판별 불가 (노이즈 안)")
    log(f"  후보의 효과 (v5_noise 대비): 조용 {dc:+.4f} / 시끄러움 {dn:+.4f}"
        f"   (노이즈 바닥 {engine.NOISE_FLOOR})")
    log(f"  판정: {verdict}  (시끄러운 점수로 판정, 조용한 점수가 노이즈 이상 떨어지면 불채택)")

    if T.FAST_DEV_RUN:
        return
    ensemble = (P["new_c"] + P["nb_c"]) / 2
    fold_scores = [joint(true_class[fold_idx == k], true_az[fold_idx == k],
                         ensemble[fold_idx == k], P["new_a"][fold_idx == k])
                   for k in np.unique(fold_idx)]
    record = {"exp": FULL_EXP, "설명": "v5_noise에서 v4 쪽도 잡음 증강 (복사본 50%)",
              "oof": round(full[0], 4), "기준": EXP_NAME, "기준대비": round(dc, 4),
              "판정": verdict,
              "클래스정확도": round(float((names[ensemble.argmax(1)] == true_class).mean() * 100), 2),
              "단일MMAC": 33.21, "총MMAC": 95.95, "순전파": 3, "에폭": EPOCHS, "추가채널": "-",
              "파라미터": sum(p.numel() for p in B.MonoTCN(0).parameters()),
              "폴드편차": round(float(np.ptp(fold_scores)), 4),
              "시각": time.strftime("%Y-%m-%d %H:%M"), "잡음OOF": round(full[1], 4)}
    previous = pd.read_csv(engine.RESULTS_PATH)
    previous = previous[previous["exp"] != FULL_EXP]
    if "잡음OOF" not in previous.columns:
        previous["잡음OOF"] = np.nan
    previous.loc[previous["exp"] == V4_NOISE_EXP, "잡음OOF"] = round(new[1], 4)
    pd.concat([previous, pd.DataFrame([record])], ignore_index=True).to_csv(
        engine.RESULTS_PATH, index=False)
    log(f"  results.csv에 '{FULL_EXP}' 기록, '{V4_NOISE_EXP}' 줄에 잡음OOF 추가")


if __name__ == "__main__":
    main()
