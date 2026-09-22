# ==============================================================================
#  v11 — v9에서 방향 전용 모델만 "방향 단서 다양화"로 다시 학습          [불채택, 차이 없음]
#  리더보드  0.74692   (v9 0.74748 대비 −0.0006. 손해도 이득도 없음)
#  한 조각   v9 구성 0.8335 -> 0.8343 (+0.0008, 흔들림 안). 로컬로는 판정 불가한 요소다
#  연산량    v9와 같다: v4 업그레이드 36.94 + 학생 B 33.21 + 방향 전용 28.79 = 98.94 MMAC
# ==============================================================================
"""
[파일 역할]
    v11 제출본을 만든다. **▶ 버튼을 누르면 된다.** (약 6분)

    v9와 딱 한 가지만 다르다: 방향 전용 모델을 **좌우 차이를 ±20% 흔들어(cue20)** 다시 학습했다.
      소리 종류 = [v4 업그레이드] + [학생 B]        (v9 그대로, 저장된 가중치 재사용)
      방향      = [v4 업그레이드] + [방향 전용 cue20]

    왜 하나
      대회 데이터는 FSD50K 소리에 CIPIC(사람 머리로 측정한 HRTF)를 입혀 만든다. 머리가 다르면 같은 각도라도
      좌우 시간차·크기차가 조금 다르다. train과 test가 다른 머리라면 로컬이 아무리 좋아도 test에서 어긋난다.
      그래서 학습 때 좌우 차이를 일부러 흔들어(크기차 ×β, 위상차 ×α, 1±0.2) 어느 머리에서도 통하게 만든다.

    판정
      로컬로는 판정할 수 없다(3라운드에서 다섯 후보가 전부 흔들림 안이었다). 리더보드에서 v9 대비 ±0.01로 본다.

[주요 함수/로직]
    main : 방향 전용(cue20) 전량 학습(없으면) -> 저장된 v4 업그레이드·학생 B 불러오기 -> test 예측 -> 결합

[데이터 소스 / 의존성]
    try_goal3.py(단서 다양화 데이터셋·학습), try_verify.py(캐시), v8_distill.py(제출 파일 검사), engine.py, gunwoo.py
    재사용: out/v4up48_full_model.pt, out/v8_B_student_full_model.pt
    출력: out/v11_submission.csv, out/v11_direction_cue20_full_model.pt, 로그 out/v11_train.log

[알려진 한계]
    - 고음에서는 위상차가 이미 한 바퀴 접혀 있어 각도에 곱하는 것이 물리적으로 정확하지는 않다.
      크기차만 흔드는 버전(cue10_ild)도 3라운드에서 쟀고 로컬 차이는 없었다.
    - test가 실제로 다른 머리로 만들어졌는지는 확인할 수 없다(test 분석 금지). 가설을 리더보드로 시험하는 제출이다.
"""

# =============================================================================
# 여기만 바꾸면 됩니다
# =============================================================================
CUE = "cue20"      # try_goal3.py의 후보 이름 (cue05 / cue10 / cue20 / cue10_ild / cue10_ipd)
EPOCHS = 48
WORKERS = 4
# =============================================================================

import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ["NOTEBOOK_NUM_WORKERS"] = str(WORKERS)

import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

import engine  # noqa: E402
import gunwoo as T  # noqa: E402
import try_cascade_b as B  # noqa: E402
import try_goal as G  # noqa: E402
import try_goal3 as G3  # noqa: E402
import try_quick as Q  # noqa: E402
import try_verify as V  # noqa: E402
import v8_distill as V8  # noqa: E402

PREFIX = "smoke_" if T.FAST_DEV_RUN else ""
LOG_PATH = engine.WORK / f"{PREFIX}v11_train.log"


def log(message=""):
    print(message, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def load(model, name):
    path = engine.WORK / name
    if not path.exists():
        raise SystemExit(f"{name}이 없다.")
    model = model.to(T.DEVICE)
    model.load_state_dict(torch.load(path, map_location=T.DEVICE, weights_only=True))
    log(f"  {name} 사용")
    return model


def main():
    started = time.time()
    config, _ = engine.resolve_config("v4")
    B.configure(use_hand=False)
    train, test = V8.data()
    for module in (V8, V, G, G3):
        module.LOG_PATH = LOG_PATH
    B.LOG_PATH = LOG_PATH
    V.CACHE = engine.load_cache(config, "train")
    epochs = 1 if T.FAST_DEV_RUN else EPOCHS

    mmac = {"v4 업그레이드": engine.count_mmac(Q.V4Up(), (5, 64, 201)),
            "학생 B": engine.count_mmac(B.MonoTCN(0), (1, 64, 201)),
            f"방향 전용 {CUE}": engine.count_mmac(engine.SpatialCNN(5, G.channels(0.95), 1, None),
                                               (5, 64, 201))}
    total = sum(mmac.values())
    log("")
    log("=" * 86)
    log(f"v11 제출본 만들기 (v9 + 방향 단서 다양화 {CUE})   {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("  연산량: " + " + ".join(f"{k} {v:.2f}" for k, v in mmac.items()) + f" = {total:.2f} MMAC")
    log("=" * 86)
    if total >= engine.MMAC_LIMIT:
        raise SystemExit(f"규정 위반: {total:.2f} >= {engine.MMAC_LIMIT}")

    up = load(Q.V4Up(), "v4up48_full_model.pt")
    student = load(B.MonoTCN(0), "v8_B_student_full_model.pt")

    path = engine.WORK / f"{PREFIX}v11_direction_{CUE}_full_model.pt"
    if path.exists():
        direction = load(engine.SpatialCNN(5, G.channels(0.95), 1, None), path.name)
    else:
        log(f"\n--- 방향 전용 {CUE} 학습 (12,000개 전량, {epochs}에폭) ---")
        direction = G3.train_dir(CUE, train, epochs)
        torch.save(direction.state_dict(), path)
        log(f"  저장: {path.name}")

    loader = DataLoader(engine.make_dataset(test, T.test_audio, False, config, "test"),
                        shuffle=False, **engine.LOADER_OPTS)
    ids = list(test["id"].astype(str))
    row_of = {i: n for n, i in enumerate(ids)}
    hand = torch.zeros(len(ids), 0, device=T.DEVICE)
    up_c, up_a = engine.predict(up, loader, False)
    _, dir_a = engine.predict(direction, loader, False)
    class_prob = B.predict(student, loader, hand, row_of)

    log("\n--- 결합: 종류 (v4 업그레이드 + 학생 B) / 방향 (v4 업그레이드 + 방향 전용 cue) ---")
    v11 = V8.write_submission("v11", test, (up_c + class_prob) / 2, (up_a + dir_a) / 2)
    v9_path = engine.WORK / "v9_submission.csv"
    if v9_path.exists() and not T.FAST_DEV_RUN:
        v9 = pd.read_csv(v9_path)
        log(f"  v9와 비교: 소리 종류 일치 {(v9['sound_class'] == v11['sound_class']).mean() * 100:.1f}% "
            f"(같아야 정상), 방향 일치 {(v9['azimuth'] == v11['azimuth']).mean() * 100:.1f}%")
    log(f"\n완료. 총 소요 {engine.format_seconds(time.time() - started)}")


if __name__ == "__main__":
    main()
