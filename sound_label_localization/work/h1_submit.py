# ==============================================================================
#  h1 제출본 — 팀원 T0-1(Public 0.77036)의 종류 예측 + 우리 방향 모델(기대 적중 손실, 288에폭)
#  ▶ 버튼을 누르면 된다. 방향 모델 전량 학습 약 40분 → 제출 파일 out/h1_submission.csv
#  학습이 끝난 뒤 다시 누르면 학습은 건너뛰고 제출 파일만 다시 만든다
# ==============================================================================
"""
[파일 역할]
    T0-1과 **방향 모델 하나만** 다른 제출본을 만든다. 종류(sound_class) 열은 T0-1 파일에서 그대로 가져오고,
    방위각(azimuth) 열만 우리가 학습한 방향 모델로 바꾼다. 그래서 T0-1 대비 label 0행 차이의 방향 단독 비교가 된다.

    방향 모델 = c27/T0-1과 같은 DirectionAttnCNN(폭 0.95, mel128, 시간 어텐션 + 주파수 4칸, 29.2393 MMAC)
                같은 증강(좌우 뒤집기, 파형 잡음 50% SNR 10~30dB, 시간 밀기, 가리기), 같은 288에폭
                **손실만** soft CE(σ 1.2) − 1.0 × 기대 적중 (try_azloss.py의 s12_hit)
    근거: fold 0에서 96에폭 시드 2개(+0.0017, +0.0037)와 288에폭(+0.0031) 모두 joint 상승 (실험기록.md 8장)

    연산량 (추론 1회씩)
      T0-1 종류 쌍 : stereo_mel64 36.9328 + student_mel128 32.4160 = 69.3488 (팀원 모델, 결과 파일로 받음)
      우리 방향    : 29.2393
      합계         : 98.5881 MMAC < 100

[주요 함수/로직]
    main : 전량 12,000개로 방향 모델 학습(가중치 저장) → test 예측 → 기대 적중 디코딩 → T0-1 종류 열과 합쳐 저장

[데이터 소스 / 의존성]
    try_azloss.py(DirectionAttnCNN, 학습 루프, 손실), c8_repro.py(디코딩), wavefast.py, gunwoo.py, engine.py
    종류: out/t01_dir288.csv (팀원 applemango 브랜치 submission_t01_dir288.csv를 그대로 뽑은 것)
    출력: out/h1_direction_full_model.pt (제출 재현용으로 보관), out/h1_submission.csv, 로그 out/h1_train.log

[알려진 한계]
    - 종류 열은 팀원 모델의 결과다. 최종 제출로 고르면 재현에는 팀원 종류 가중치 2개 + 우리 방향 가중치 1개가 모두 필요하다.
    - 기대 이득 약 +0.003은 Public 1,000장 흔들림(σ 0.006)보다 작아 Public에서는 안 보일 수 있다.
"""

# =============================================================================
# 여기만 바꾸면 됩니다
# =============================================================================
VARIANT = "s12_hit"     # try_azloss.py 변형 이름. 튜닝에서 이긴 것으로 바꾸면 파일 이름도 따라 바뀐다
EPOCHS = 576            # 9/22: 소타가 t06(576에폭, Public 0.77353)으로 바뀌어 576으로 올림 (h1은 288)
TEAM_FILE = "t06_dir576.csv"   # 종류 열을 가져올 팀원 제출본. T0-1과 t06은 종류가 100% 같다
SEED = 17
WORKERS = 4
# =============================================================================

import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ["NOTEBOOK_NUM_WORKERS"] = str(WORKERS)

import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import engine  # noqa: E402
import gunwoo as T  # noqa: E402
import try_azloss as A  # noqa: E402
import wavefast as W  # noqa: E402

C = A.C
PREFIX = C.PREFIX
TAG = "h1" if (VARIANT == "s12_hit" and EPOCHS == 288) else f"h1_{VARIANT}_e{EPOCHS}"
WEIGHTS = engine.WORK / f"{PREFIX}{TAG}_direction_full_model.pt"
TEAM_T01 = engine.WORK / TEAM_FILE
OUT_CSV = engine.WORK / f"{PREFIX}{TAG}_submission.csv"
LOG_PATH = engine.WORK / f"{PREFIX}{TAG}_train.log"
T01_MMAC_CLASS = 36.9328 + 32.4160


def log(message=""):
    print(message, flush=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def main():
    started = time.time()
    A.EPOCHS = EPOCHS
    A.log = log
    mmac = engine.count_mmac(A.DirectionAttnCNN(), C.shape_of(A.CONFIG, 5))
    total = T01_MMAC_CLASS + mmac
    log("")
    log("=" * 92)
    log(f"h1 제출본   {time.strftime('%Y-%m-%d %H:%M:%S')}   장치 {T.DEVICE}")
    log(f"  종류 = T0-1 결과 그대로 ({T01_MMAC_CLASS:.4f}) / 방향 = 우리 {VARIANT} {EPOCHS}에폭 ({mmac:.4f})")
    log(f"  합계 {total:.4f} MMAC")
    log("=" * 92)
    if total >= engine.MMAC_LIMIT:
        raise SystemExit(f"규정 위반: {total:.4f} MMAC")
    if not TEAM_T01.exists():
        raise SystemExit(f"{TEAM_T01}가 없다. 팀원 브랜치에서 submission_{TEAM_FILE}을 뽑아 두어라.")

    frame = T.train.reset_index(drop=True)
    if T.FAST_DEV_RUN:
        frame = frame.groupby(["sound_class", "azimuth"], sort=True).head(2)
    if WEIGHTS.exists():
        log(f"\n--- 방향 모델: 이미 학습됨 ({WEIGHTS.name}) ---")
        model = A.DirectionAttnCNN().to(T.DEVICE)
        model.load_state_dict(torch.load(WEIGHTS, map_location=T.DEVICE, weights_only=True))
    else:
        store = W.preload_waveforms(frame, T.train_audio, "train", log)
        log(f"\n--- 방향 모델 전량 학습 ({len(frame):,}개, {EPOCHS}에폭, 시드 {SEED}) ---")
        t0 = time.time()
        model = A.train_one(VARIANT, SEED, frame, store)
        torch.save(model.state_dict(), WEIGHTS)
        log(f"  소요 {engine.format_seconds(time.time() - t0)}  가중치 {WEIGHTS.name}")

    test = T.test_run.reset_index(drop=True)
    store = W.preload_waveforms(test, T.test_audio, "test", log)
    azimuth = C.decode(A.predict(model, test, store, False)).astype(int)

    team = pd.read_csv(TEAM_T01)
    ids = test["id"].astype(str).to_numpy()
    team = team.set_index("id").loc[ids].reset_index()   # test 순서에 맞춘다 (없는 id면 여기서 멈춤)
    submission = pd.DataFrame({"id": ids, "sound_class": team["sound_class"].to_numpy(),
                               "azimuth": azimuth})

    if not T.FAST_DEV_RUN:
        sample = pd.read_csv(Path(T.DATA) / "sample_submission.csv")
        assert list(submission.columns) == list(sample.columns), "열 이름이 sample과 다르다"
        assert set(submission["id"]) == set(sample["id"]), "id가 sample과 다르다"
    assert submission["azimuth"].isin(T.AZIMUTHS).all(), "격자 밖 각도"
    assert submission["sound_class"].isin(T.SOUND_CLASSES).all(), "모르는 종류"
    submission.to_csv(OUT_CSV, index=False)

    same_label = (submission["sound_class"] == team["sound_class"]).mean() * 100
    changed = int((submission["azimuth"] != team["azimuth"]).sum())
    near = (np.abs(submission["azimuth"] - team["azimuth"]) <= 5).mean() * 100
    log(f"\n  제출 파일: {OUT_CSV}  ({len(submission)}행)")
    log(f"  {TEAM_FILE} 대비: 종류 일치 {same_label:.1f}% (100이어야 정상), 방향 바뀐 행 {changed:,}개, 5° 이내 일치 {near:.1f}%")
    log(f"\n완료. 총 소요 {engine.format_seconds(time.time() - started)}")


if __name__ == "__main__":
    main()
