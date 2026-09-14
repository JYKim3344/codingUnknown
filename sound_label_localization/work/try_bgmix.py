# ==============================================================================
#  배경음 섞기 실험  —  다른 학습 소리를 작게 섞어 v4와 B를 다시 학습한다
#  try_candidates.py 목록에 "bgmix"로 적거나, 이 파일을 ▶로 돌린다 (처음 약 35분)
# ==============================================================================
"""
[파일 역할]
    대회 공지: "각 오디오의 정답 대상 전경 음원은 항상 하나입니다. 배경음과 실내 잔향이
    포함될 수 있으므로 ... 양쪽 채널에 포함된 공간적 단서도 함께 학습해야 합니다."

    수식으로 만든 색 잡음(try_noise.py)은 리더보드에서 손해였다(v5_noise −0.012).
    공지의 "배경음"은 쏴아 소리가 아니라 **다른 실제 소리**일 것이라 보고, 학습 데이터의
    다른 소리를 배경으로 섞는다. 대회 데이터 안에서 해결하므로 규칙(외부 데이터 금지)에 맞다.

    섞는 법 (원본 파형 단계)
        결과 = 주인공 소리(스테레오) + 배경 소리(다른 학습 소리, 스테레오) x 작게
        - 배경 소리도 자기 방향을 가진 스테레오라서 "다른 방향에서 들리는 배경음"이 된다.
          v4는 두 소리 중 주인공의 방향을 가려내는 연습을 하게 된다.
        - 크기: 주인공보다 SNR 5~20dB 작게 (무작위). 시작 위치도 무작위로 돌린다.
        - 정답은 주인공 소리의 종류·방향 그대로.
        - 배경 소리는 주인공과 **같은 교차검증 조각 안에서만** 고른다. 그래야 5겹 채점 때
          검증용 소리가 배경으로 학습에 섞여 들어가지 않는다(누수 없음).
        - 표본마다 3벌을 미리 만들어 둔다(4.6GB). 학습 때 샘플의 절반만 복사본에서 읽는다.
          시드가 고정돼 있어 다시 만들어도 똑같고, 제출용 학습(v7_bgmix.py)도 같은 파일을 쓴다.

    이 파일이 하는 일 (measure)
        1) 배경음 복사본 만들기 (처음 한 번만, 약 5분)
        2) v4를 배경음 섞어 5겹 학습 (engine "v4+bgmix", 약 13분)
        3) B를 배경음 섞어 5겹 학습 (손 특징 없음, 약 13분)
        4) 네 조합을 로컬에서 비교

    판정은 **리더보드로** 한다. 로컬 검증은 test 조건을 반영하지 못한다는 것을 잡음 실험에서
    배웠다. 로컬은 "크게 망가지지 않았나"만 본다. 제출본은 v7_bgmix.py가 만든다.

[주요 함수/로직]
    build_bgmix_copies : 원본 + 같은 조각의 다른 소리(작게) -> 5채널 특징, 3벌 저장
    compare            : v4/B 각각 배경음 학습 여부 4조합의 로컬 점수표
    main               : 1~4 실행

[데이터 소스 / 의존성]
    ../train_audio/*.wav, engine.py, try_cascade_b.py, gunwoo.py
    출력: out/cache/{키}_train_bgmix.npy (+ _ids), out/v4_bgmix_*, out/cascadeB_nohand_bgmix_*,
          results.csv 에 "v4+bgmix", "v4+cascadeB_nohand_bgmix"

[알려진 한계]
    - 실제 test의 배경음이 어떤 소리인지, 얼마나 큰지는 모른다(test를 분석하지 않는다, 규칙).
      SNR 5~20dB는 흔히 쓰는 넓은 범위로 정했다.
    - 배경 소리가 8종류 중 하나라서, 모델이 "작은 쪽을 무시하라"를 배운다. test의 배경음이
      전혀 다른 종류의 소리라면 효과가 덜할 수 있다.
    - 잔향은 다루지 않는다.
"""

# =============================================================================
# 여기만 바꾸면 됩니다
# =============================================================================
WORKERS = 4
BG_SNR = (5.0, 20.0)     # 배경 소리를 주인공보다 몇 dB 작게 섞을지 (무작위 범위)
COPIES = 3               # 표본마다 만들어 둘 복사본 수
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
import torch  # noqa: E402

import engine  # noqa: E402
import gunwoo as T  # noqa: E402
import try_cascade_b as B  # noqa: E402

EXP = "v4+bgmix"


def log(message=""):
    B.log(message)


def _id_number(clip_id):
    return int(str(clip_id).split("_")[-1]) % (2 ** 32)


def build_bgmix_copies(frame, copies=COPIES):
    """frame의 표본마다 배경음을 섞은 5채널 특징을 copies벌 만든다. 이미 있으면 건너뛴다."""
    config = engine.resolve_config(EXP)[0]
    path, ids_path = engine.noise_cache_files(config, "bgmix")
    if path.exists() and ids_path.exists():
        ids = np.load(ids_path, allow_pickle=False)
        if set(map(str, frame["id"])).issubset(set(map(str, ids))):
            log(f"  배경음 복사본 있음: {path.name} (다시 만들지 않는다)")
            return
    frame = frame.reset_index(drop=True)
    fold_of = engine.kfold_split(frame, engine.N_SPLITS, engine.SEED)
    same_fold = {k: np.flatnonzero(fold_of == k) for k in range(engine.N_SPLITS)}
    log(f"  배경음 복사본 만들기: {len(frame)}개 x {copies}벌 "
        f"(처음 한 번만, 약 {len(frame) * copies // 120}초, {len(frame) * copies * 0.13 / 1000:.1f}GB)")
    started = time.time()
    shape = engine.input_shape_of(config)
    tmp = path.with_suffix(".tmp.npy")
    array = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16,
                                      shape=(len(frame), copies, *shape))
    for n, row in enumerate(frame.itertuples(index=False)):
        fg, rate = T.load_audio(T.train_audio / row.filename)
        fg = fg.numpy()
        rms_fg = np.sqrt((fg ** 2).mean())
        pool = same_fold[fold_of[n]]
        for j in range(copies):
            rng = np.random.default_rng([_id_number(row.id), j, 11])
            other = n
            while other == n and len(pool) > 1:
                other = int(rng.choice(pool))
            bg, _ = T.load_audio(T.train_audio / frame.at[other, "filename"])
            bg = np.roll(bg.numpy(), int(rng.integers(0, bg.shape[1])), axis=1)
            rms_bg = np.sqrt((bg ** 2).mean())
            snr = rng.uniform(*BG_SNR)
            mix = fg if rms_bg < 1e-6 else fg + bg * (rms_fg / rms_bg) / 10 ** (snr / 20)
            array[n, j] = T.extract_spatial_features(
                torch.from_numpy(mix.astype(np.float32)), rate).numpy()
        if (n + 1) % 2000 == 0:
            log(f"    {n + 1}/{len(frame)}  ({time.time() - started:.0f}초)")
    array.flush()
    del array
    os.replace(tmp, path)
    np.save(ids_path, np.asarray(frame["id"].astype(str), dtype="U32"))
    log(f"  저장: {path}")


def compare(v4_bg_tag):
    """v4 / B 각각 배경음 학습 여부 4조합. 결합은 v5와 같이 모든 샘플에서 확률 평균."""
    frame = T.train.reset_index(drop=True)
    fold_of = engine.kfold_split(frame, engine.N_SPLITS, engine.SEED)
    parts = {key: [] for key in ("tc", "ta", "v4c", "v4a", "gc", "ga", "b0", "b1")}
    for k in range(engine.N_SPLITS):
        val = frame[fold_of == k]
        v4 = np.load(engine.WORK / f"v4_fold{k}_pred.npz")
        g = np.load(engine.WORK / f"{v4_bg_tag}_fold{k}_pred.npz")
        parts["tc"].append(val["sound_class"].to_numpy())
        parts["ta"].append(val["azimuth"].to_numpy())
        parts["v4c"].append(v4["val_class"])
        parts["v4a"].append(v4["val_az"])
        parts["gc"].append(g["val_class"])
        parts["ga"].append(g["val_az"])
        parts["b0"].append(np.load(engine.WORK / f"cascadeB_nohand_fold{k}_pred.npz")["s2c"])
        parts["b1"].append(np.load(engine.WORK / f"cascadeB_nohand_bgmix_fold{k}_pred.npz")["s2c"])
    P = {key: np.concatenate(v) for key, v in parts.items()}

    def row(label, class_prob, az_prob):
        joint = engine.score(P["tc"], P["ta"], class_prob, az_prob)
        acc = (engine.CLASS_NAMES[class_prob.argmax(1)] == P["tc"]).mean() * 100
        az5 = (np.abs(engine.AZ[az_prob.argmax(1)] - P["ta"]) <= 5).mean() * 100
        log(f"  {label:<34}{joint:>9.4f}{acc:>10.2f}%{az5:>10.1f}%")
        return joint

    log("")
    log("=" * 86)
    log("  배경음 섞기 결과 — 로컬 OOF 12,000개 (조용한 검증. 판정은 리더보드로 한다)")
    log("=" * 86)
    log(f"  {'':<34}{'joint':>9}{'클래스':>11}{'방향±5°':>10}")
    base = row("v4 + B        (v5_nohand)", (P["v4c"] + P["b0"]) / 2, P["v4a"])
    row("v4 + 배경음B   (v5_bgmixB 제출본)", (P["v4c"] + P["b1"]) / 2, P["v4a"])
    row("배경음v4 + B", (P["gc"] + P["b0"]) / 2, P["ga"])
    full = row("배경음v4 + 배경음B   (v7 제출본)", (P["gc"] + P["b1"]) / 2, P["ga"])
    log("")
    log(f"  v7 vs v5_nohand (로컬): {full - base:+.4f}")
    if full - base <= -engine.NOISE_FLOOR:
        log("  -> 로컬에서 노이즈 이상 떨어졌다. 제출 전에 원인을 먼저 본다.")
    else:
        log("  -> 로컬에서 크게 망가지지 않았다. v7_bgmix.py로 제출본 두 개를 만들어 리더보드로 판정한다.")


def main():
    started = time.time()
    frame = T.train.reset_index(drop=True)
    if T.FAST_DEV_RUN:
        frame = frame.groupby(["sound_class", "azimuth"], sort=True).head(engine.N_SPLITS)
    B.configure(use_hand=False, b_data=EXP)
    log("")
    log("=" * 86)
    log(f"배경음 섞기 실험   {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"  다른 학습 소리를 SNR {BG_SNR[0]:.0f}~{BG_SNR[1]:.0f}dB로 섞은 복사본 {COPIES}벌, "
        f"학습 샘플의 50%에 사용")
    log("=" * 86)
    build_bgmix_copies(frame)

    engine.run(EXP, mode="measure")                 # 배경음 v4 (결과 이름 v4_bgmix)
    v4_bg_tag = engine.TAG
    B.main(use_hand=False, b_data=EXP)             # 배경음 B (결과 이름 cascadeB_nohand_bgmix)
    if not T.FAST_DEV_RUN:
        compare(v4_bg_tag)
    log(f"\n배경음 섞기 실험 완료. 총 소요 {engine.format_seconds(time.time() - started)}")


if __name__ == "__main__":
    main()
