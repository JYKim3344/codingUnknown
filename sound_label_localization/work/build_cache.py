"""
[파일 역할]
    특징(5채널 로그멜/ILD/IPD)을 미리 계산해 파일로 저장한다.
    파일을 열고 ▶ 버튼을 누르면 된다.

    왜 필요한가:
      지금은 매 에폭마다 wav 12,000개를 다시 읽고 STFT·mel을 CPU에서 다시 계산한다.
      16에폭이면 같은 계산을 16번 한다. 실측으로 배치 하나에 CPU 113.5ms, GPU 12.1ms라
      **전체 시간의 90%를 CPU가 쓰고 GPU는 놀고 있다.**
      한 번만 계산해 저장해 두면 그 90%가 사라진다.

    안전 조건 — 이게 지켜져야 이전 실험과 비교할 수 있다:
      1) 저장 정밀도가 같아야 한다        -> float32로 저장한다(float16은 반올림 오차).
      2) 난수 호출 횟수가 같아야 한다     -> 캐시 경로는 prepare_waveform을 건너뛰는데,
                                            이 데이터는 모든 클립이 정확히 32,000샘플이라
                                            그 함수가 난수를 쓰지 않는다(if difference > 0).
      3) 좌우반전이 같아야 한다           -> 파형에서 뒤집는 것과 특징에서 뒤집는 것이
                                            같아야 한다. 아래에서 직접 잰다.

    그래서 이 파일은 캐시를 만든 뒤 **반드시 검증까지 한다.** 오차가 0이 아니면
    경고하고, 그 경우 캐시를 쓰면 안 된다.

[주요 함수/로직]
    build     : train/test 전체의 특징을 계산해 out/cache/{키}_{split}.npy 로 저장한다.
                키는 특징 설정(mel 수, hop 길이 등)의 해시라, 설정이 바뀌면 새로 만든다.
    verify    : 세 가지를 잰다.
                (1) 캐시에서 읽은 특징 vs 그 자리에서 계산한 특징
                (2) 파형을 뒤집고 계산한 특징 vs 특징을 뒤집은 것
                (3) 증강을 켠 상태로 같은 시드에서 데이터셋을 돌려, 캐시 사용/미사용의
                    출력이 완전히 같은지 (난수 흐름까지 포함한 최종 확인)
    speed     : 캐시 사용 전후의 배치 처리 속도를 비교한다.

[데이터 소스 / 의존성]
    engine.py, gunwoo.py, ../train_audio, ../test_audio
    출력: out/cache/{키}_train.npy (약 3.1 GB), {키}_test.npy (약 1.3 GB), 각 _ids.npy

[알려진 한계]
    - 용량이 크다. 특징 설정을 바꾸면(mel96 등) 그 설정용 캐시가 따로 생긴다.
      안 쓰는 캐시는 out/cache/ 에서 직접 지워야 한다.
    - 증강 중 좌우반전만 특징 단계로 옮긴다. 마스킹은 원래부터 특징 단계였다.
      랜덤 크롭은 이 데이터에서 아무 일도 하지 않는다(길이가 전부 딱 맞음).
    - 검증은 표본을 뽑아서 한다. 전수 조사가 아니다.
"""

# =============================================================================
# 여기만 바꾸면 됩니다
# =============================================================================
EXPERIMENT = "v1"      # 어떤 특징 설정으로 캐시를 만들까.
                       # v1, v2, swap 등은 특징이 같아서 캐시를 공유한다.
                       # mel96 / mel128 은 특징이 달라 따로 만들어야 한다.
VERIFY_SAMPLES = 200   # 검증에 쓸 표본 수
# =============================================================================

import os
import random
import time

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("NOTEBOOK_NUM_WORKERS", "0")

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import engine  # noqa: E402
import gunwoo as T  # noqa: E402


def section(title):
    print()
    print("=" * 66)
    print(f"  {title}")
    print("=" * 66)


def build_split(config, frame, audio_dir, split):
    array_path, ids_path = engine.cache_files(config, split)
    if array_path.exists() and ids_path.exists():
        print(f"  {split}: 이미 있음 ({array_path.name}, "
              f"{array_path.stat().st_size / 1e9:.2f} GB) — 건너뜀")
        return

    engine.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    shape = engine.input_shape_of({**config, "extra": ()})   # 원본 5채널만 저장
    total = len(frame)
    print(f"  {split}: {total}개 x {shape} 계산 중... "
          f"(약 {total * shape[0] * shape[1] * shape[2] * 4 / 1e9:.2f} GB)")

    tmp = array_path.with_suffix(".npy.tmp")
    array = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32,
                                      shape=(total, *shape))
    feature_config = dict(T.DEFAULT_FEATURE_CONFIG)
    feature_config.update(config["feature"])
    rate = int(feature_config["sample_rate"])
    samples = int(round(rate * float(feature_config["clip_seconds"])))

    started = time.time()
    for i, row in enumerate(frame.itertuples(index=False)):
        waveform, sample_rate = T.load_audio(Path(audio_dir) / str(row.filename))
        waveform = T.prepare_waveform(waveform, sample_rate, rate, samples,
                                      random_crop=False)
        array[i] = T.extract_spatial_features(waveform, rate,
                                              feature_config).numpy()
        if (i + 1) % 2000 == 0 or i + 1 == total:
            done = i + 1
            speed = done / (time.time() - started)
            print(f"    {done}/{total}  ({speed:.0f}개/초, "
                  f"남은 시간 약 {(total - done) / speed:.0f}초)", flush=True)

    array.flush()
    del array
    os.replace(tmp, array_path)
    # dtype을 명시하지 않으면 object 배열로 저장되어 allow_pickle 없이는 못 읽는다.
    np.save(ids_path, frame["id"].astype(str).to_numpy(dtype="U32"))
    print(f"    저장 완료: {array_path.name}")


def verify(config, frame, audio_dir):
    section("검증 — 캐시를 써도 결과가 같은가")
    cache = engine.load_cache(config, "train")
    if cache is None:
        print("  캐시를 못 찾았습니다.")
        return False

    rng = np.random.default_rng(0)
    picks = rng.choice(len(frame), min(VERIFY_SAMPLES, len(frame)), replace=False)
    feature_config = dict(T.DEFAULT_FEATURE_CONFIG)
    feature_config.update(config["feature"])
    rate = int(feature_config["sample_rate"])
    samples = int(round(rate * float(feature_config["clip_seconds"])))

    worst_cache, worst_mirror = 0.0, 0.0
    for index in picks:
        row = frame.iloc[index]
        waveform, sample_rate = T.load_audio(Path(audio_dir) / str(row["filename"]))
        waveform = T.prepare_waveform(waveform, sample_rate, rate, samples,
                                      random_crop=False)
        direct = T.extract_spatial_features(waveform, rate, feature_config)

        cached = torch.from_numpy(
            np.array(np.load(cache["path"], mmap_mode="r")[
                cache["row_of"][str(row["id"])]]))
        worst_cache = max(worst_cache, float((direct - cached).abs().max()))

        # 파형을 뒤집고 계산한 것 vs 특징을 뒤집은 것
        flipped_wave = T.extract_spatial_features(
            torch.flip(waveform, dims=[0]), rate, feature_config)
        flipped_feat = engine.mirror_one(direct)
        worst_mirror = max(worst_mirror, float((flipped_wave - flipped_feat).abs().max()))

    print(f"  (1) 캐시에서 읽은 특징 vs 그 자리에서 계산   최대 오차 {worst_cache:.3e}")
    print(f"  (2) 파형을 뒤집은 것 vs 특징을 뒤집은 것     최대 오차 {worst_mirror:.3e}")

    # (3) 증강까지 켜고 같은 시드에서 데이터셋 출력이 완전히 같은가
    subset = frame.iloc[picks[:50]].reset_index(drop=True)
    swap_config = {**config, "lr_swap": True}
    plain = engine.AudioDataset(subset, audio_dir, True, swap_config, cache=None)
    cached_ds = engine.AudioDataset(subset, audio_dir, True, swap_config, cache=cache)

    worst_full, label_mismatch = 0.0, 0
    for i in range(len(subset)):
        random.seed(1234 + i)
        a = plain[i]
        random.seed(1234 + i)
        b = cached_ds[i]
        worst_full = max(worst_full,
                         float((a["features"] - b["features"]).abs().max()))
        label_mismatch += int(a["azimuth_idx"] != b["azimuth_idx"])

    print(f"  (3) 증강 포함 전체 경로 (같은 시드)          최대 오차 {worst_full:.3e}")
    print(f"      방위각 라벨 불일치                       {label_mismatch}개")

    print()
    ok = worst_cache == 0.0 and worst_mirror < 1e-5 and worst_full < 1e-5 \
        and label_mismatch == 0
    if ok:
        print("  [정상] 캐시를 써도 결과가 같습니다. 이전 실험과 비교할 수 있습니다.")
    else:
        print("  [문제] 값이 달라집니다. 캐시를 쓰면 v1/v2와 비교할 수 없습니다.")
        print("         out/cache/ 를 지우고 캐시 없이 진행하세요.")
    return ok


def speed(config, frame, audio_dir):
    section("속도 비교")
    from torch.utils.data import DataLoader

    cache = engine.load_cache(config, "train")
    for label, c in (("캐시 없음", None), ("캐시 사용", cache)):
        dataset = engine.AudioDataset(frame, audio_dir, True, config, cache=c)
        loader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=0)
        iterator = iter(loader)
        next(iterator)
        start, total = time.time(), 0
        for _ in range(20):
            total += len(next(iterator)["features"])
        elapsed = time.time() - start
        print(f"  {label} : {total / elapsed:7.1f} 표본/초")
    print()
    print("  (워커 0 기준. 실제 학습은 워커 4를 쓰므로 절대값은 더 크다)")


def main():
    config, 설명 = engine.resolve_config(EXPERIMENT)
    key = engine.cache_key(config)
    section(f"특징 캐시 만들기 — 설정 [{EXPERIMENT}] (키 {key})")
    print(f"  {설명}")
    cfg = dict(T.DEFAULT_FEATURE_CONFIG)
    cfg.update(config["feature"])
    print(f"  mel {cfg['n_mels']} / hop {cfg['hop_length']} / n_fft {cfg['n_fft']}")
    print(f"  저장 위치: {engine.CACHE_DIR}")
    print()

    train_frame = T.train.reset_index(drop=True)
    build_split(config, train_frame, T.train_audio, "train")
    build_split(config, T.test.reset_index(drop=True), T.test_audio, "test")

    ok = verify(config, train_frame, T.train_audio)
    if ok:
        speed(config, train_frame, T.train_audio)
        section("정리")
        print("  캐시가 준비됐습니다. 이제 v1_fulldata.py / v2_swap.py 를 그대로")
        print("  돌리면 자동으로 캐시를 씁니다. 코드를 더 고칠 필요는 없습니다.")
        print()
        print("  주의: 워커 수는 이전 실험과 같게 유지하세요(WORKERS = 4).")
        print("        워커 수가 바뀌면 증강 난수 흐름이 달라져 비교가 깨집니다.")
    print()


if __name__ == "__main__":
    main()
