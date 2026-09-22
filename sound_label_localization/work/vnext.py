# ==============================================================================
#  v12 ~ v15 — 이미 학습된 가중치만 조합해 제출본 4개를 한 번에 만든다
#  ▶ 버튼을 누르면 된다. 약 3분 (학습 없음)
# ==============================================================================
"""
[파일 역할]
    리더보드가 실제로 좋아했던 구조를 지키면서, 아직 안 해본 변화를 하나씩만 준 제출본 4개를 만든다.
    하루 1~2개씩 제출해 v9(0.74748)와 비교한다.

    리더보드에서 배운 원칙 (조합 286개 분석, 실험기록 5장)
      소리 종류와 방향 모두 "서로 다른 눈" 두 개씩 있을 때가 가장 좋았다(0.745~0.747).
      한쪽이라도 눈이 하나로 줄면 0.736으로 떨어졌다(v8은 방향이 하나, v10은 종류가 하나).
      **로컬 점수로 조합을 고르면 안 된다.** v9는 로컬 136위인데 리더보드 1위, v10은 로컬 3위인데 리더보드 최하위권이다.

    만드는 것 (v9 = 종류 [v4업글 + 학생B] / 방향 [v4업글 + 방향전용], 98.94)
      v12 : v4 업그레이드 -> **원래 v4**(TTA 없이 1회, 31.37). 93.37 MMAC
            로컬에서 v4는 v4 업그레이드보다 방향이 좋다(±5° 90.0 vs 89.2%)
      v13 : 방향 전용 -> **방향 전용(시간 밀기)**. 98.94 MMAC. fold 0에서 방향 +0.7%p
      v14 : 학생 B -> **증류 없는 B**(v5_nohand의 B). 98.94 MMAC. 증류가 리더보드에 준 것은 +0.0007뿐이었다
      v15 : 평균 비중만 바꿈. 종류 = v4업글 0.4 + 학생B 0.6, 방향 = v4업글 0.3 + 방향전용 0.7. 98.94 MMAC

[주요 함수/로직]
    main : 저장된 가중치 6개 불러오기 -> test 예측 한 번씩 -> 네 가지로 조합 -> 제출 파일 + v9와 일치율

[데이터 소스 / 의존성]
    v8_distill.py(제출 파일 검사), try_quick.py(V4Up), try_goal.py(폭 계산), engine.py, gunwoo.py, try_cascade_b.py
    가중치: v4_full_model.pt, v4up48_full_model.pt, v8_B_student_full_model.pt, v5_nohand_B_full_model.pt,
            v9_direction_full_model.pt, v10_dir_roll_full_model.pt
    출력: out/v12_submission.csv ~ out/v15_submission.csv, 로그 out/vnext_train.log

[알려진 한계]
    - 네 후보 모두 로컬 점수로는 v9와 구분되지 않는다(전부 흔들림 안). 리더보드로만 판정한다.
    - 하루 5개 제한이 있으니 1~2개씩 내고, 0.01 이상 차이만 믿는다.
"""

import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ["NOTEBOOK_NUM_WORKERS"] = "4"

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
import try_quick as Q  # noqa: E402
import v8_distill as V8  # noqa: E402

LOG_PATH = engine.WORK / f"{V8.PREFIX}vnext_train.log"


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
    V8.LOG_PATH = LOG_PATH
    B.LOG_PATH = LOG_PATH
    _, test = V8.data()
    log("")
    log("=" * 86)
    log(f"v12 ~ v15 제출본 만들기 (학습 없음)   {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("=" * 86)
    slim = G.channels(0.95)
    v4 = load(engine.build_model(config, 5), "v4_full_model.pt")
    up = load(Q.V4Up(), "v4up48_full_model.pt")
    student = load(B.MonoTCN(0), "v8_B_student_full_model.pt")
    plain_b = load(B.MonoTCN(0), "v5_nohand_B_full_model.pt")
    direction = load(engine.SpatialCNN(5, slim, 1, None), "v9_direction_full_model.pt")
    dir_roll = load(engine.SpatialCNN(5, slim, 1, None), "v10_dir_roll_full_model.pt")

    mm = {"v4": engine.count_mmac(v4.cpu(), (5, 64, 201)), "v4업글": 36.94, "B": 33.21, "방향": 28.79}
    v4.to(T.DEVICE)
    log(f"  연산량: v4 {mm['v4']:.2f} / v4업글 36.94 / B 33.21 / 방향 전용 28.79")

    loader = DataLoader(engine.make_dataset(test, T.test_audio, False, config, "test"),
                        shuffle=False, **engine.LOADER_OPTS)
    ids = list(test["id"].astype(str))
    row_of = {i: n for n, i in enumerate(ids)}
    hand = torch.zeros(len(ids), 0, device=T.DEVICE)
    v4_c, v4_a = engine.predict(v4, loader, False)
    up_c, up_a = engine.predict(up, loader, False)
    _, d_a = engine.predict(direction, loader, False)
    _, dr_a = engine.predict(dir_roll, loader, False)
    st_c = B.predict(student, loader, hand, row_of)
    pb_c = B.predict(plain_b, loader, hand, row_of)

    plan = [
        ("v12", "v4(TTA 없음) + 학생 B / v4 + 방향 전용", mm["v4"] + mm["B"] + mm["방향"],
         (v4_c + st_c) / 2, (v4_a + d_a) / 2),
        ("v13", "v9에서 방향 전용만 시간 밀기 버전으로", 98.94, (up_c + st_c) / 2, (up_a + dr_a) / 2),
        ("v14", "v9에서 학생 B를 증류 없는 B로", 98.94, (up_c + pb_c) / 2, (up_a + d_a) / 2),
        ("v15", "v9에서 평균 비중만 (종류 0.4:0.6, 방향 0.3:0.7)", 98.94,
         0.4 * up_c + 0.6 * st_c, 0.3 * up_a + 0.7 * d_a),
    ]
    v9_path = engine.WORK / "v9_submission.csv"
    v9 = pd.read_csv(v9_path) if v9_path.exists() and not T.FAST_DEV_RUN else None
    for name, note, cost, c, a in plan:
        log(f"\n--- {name}: {note}  ({cost:.2f} MMAC) ---")
        if cost >= engine.MMAC_LIMIT:
            raise SystemExit(f"규정 위반: {cost:.2f}")
        sub = V8.write_submission(name, test, c, a)
        if v9 is not None:
            log(f"  v9와 비교: 소리 종류 일치 {(v9['sound_class'] == sub['sound_class']).mean() * 100:.1f}%, "
                f"방향 일치 {(v9['azimuth'] == sub['azimuth']).mean() * 100:.1f}%")
    log(f"\n완료. 총 소요 {engine.format_seconds(time.time() - started)}")


if __name__ == "__main__":
    main()
