# ==============================================================================
#  v10 원인 가르기 — v10b (v9 + 시간 밀기만), v10c
#  ▶ 버튼을 누르면 된다. 약 8분 (시간 밀기 학생 B 48에폭을 처음 한 번 학습, 이후 1분)
# ==============================================================================
"""
[파일 역할]
    v10(0.73577)이 v9(0.74748)보다 떨어졌다. v10은 v9에서 두 가지를 동시에 바꿨다.
      ① 학생 B를 시간 밀기 버전으로 교체   ② v4 업그레이드를 빼고 방향 모델 2개로
    무엇이 원인인지 가르기 위해 한 가지씩만 바꾼 제출본을 만든다.

      v10b : **v9 + 시간 밀기만.** v9와 모든 것이 같고, 학생 B만 시간 밀기 증강을 넣어 다시 학습했다
             (48에폭, 선생·시드·나머지 설정은 v8·v9 학생 B와 같음). 종류 = v4 업그레이드 + 시간 밀기 학생 B,
             방향 = v4 업그레이드 + 방향 전용 (v9 그대로). 98.94 MMAC. v9와 비교하면 시간 밀기의 효과만 보인다
      v10c : 종류 = v8 학생 B(시간 밀기 없음) / 방향 = 방향 전용 + 방향 전용(시간 밀기)  (90.79)
             v10에서 학생 B만 원래대로 돌렸다 -> v10과 비교하면 ①의 효과(v4 업그레이드 없는 조건)

    결과 읽기
      v10b >= v9  : 시간 밀기는 괜찮다. v4 업그레이드를 뺀 것(②)이 문제였다
      v10b <  v9  : 시간 밀기 학생 B가 test에서 해롭다

[주요 함수/로직]
    main : 시간 밀기 학생 B(48에폭) 준비(없으면 학습) -> 저장된 가중치 불러오기 -> test 예측 -> 두 조합
           -> 제출 파일 + v9·v10과 일치율

[데이터 소스 / 의존성]
    v8_distill.py(제출 파일 검사), try_quick.py(V4Up), try_goal2.py(모델 생성), engine.py, gunwoo.py, try_cascade_b.py
    out/v4up48_full_model.pt, out/v8_B_student_full_model.pt,
    out/v9_direction_full_model.pt, out/v10_dir_roll_full_model.pt
    선생: out/v5_nohand_B_full_model.pt, out/v5_nohand_s2_B_full_model.pt, out/v8_teacher_2017_full_model.pt
    출력: out/v10b_submission.csv, out/v10c_submission.csv, out/v10b_B_full_model.pt(시간 밀기 학생 B 48에폭),
          로그 out/v10_train.log
"""

import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ["NOTEBOOK_NUM_WORKERS"] = "4"

import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

import engine  # noqa: E402
import gunwoo as T  # noqa: E402
import try_cascade_b as B  # noqa: E402
import try_goal2 as G2  # noqa: E402
import try_quick as Q  # noqa: E402
import try_verify as V  # noqa: E402
import v8_distill as V8  # noqa: E402

LOG_PATH = engine.WORK / f"{V8.PREFIX}v10_train.log"
TEACHERS = ["v5_nohand_B_full_model.pt", "v5_nohand_s2_B_full_model.pt", "v8_teacher_2017_full_model.pt"]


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


def roll_student_48(train):
    """v8·v9 학생 B와 같은 선생·시드·48에폭에 시간 밀기만 더해 12,000개로 학습한다."""
    path = engine.WORK / f"{V8.PREFIX}v10b_B_full_model.pt"
    if path.exists():
        return load(B.MonoTCN(0), path.name)
    log("\n--- 시간 밀기 학생 B (48에폭) 학습: v9의 학생 B와 시간 밀기만 다르다 ---")
    probs = [V.predict(load(B.MonoTCN(0), name), "b", train)[0] for name in TEACHERS]
    teacher = {"c": np.mean(probs, axis=0),
               "a": np.full((len(train), len(T.AZIMUTHS)), 1 / len(T.AZIMUTHS))}
    model = G2.train("b_roll", train, teacher)[0]
    torch.save(model.state_dict(), path)
    log(f"  저장: {path.name}")
    return model


def main():
    started = time.time()
    config, _ = engine.resolve_config("v4")
    B.configure(use_hand=False)
    train, test = V8.data()
    for module in (V8, V, G2):
        module.LOG_PATH = LOG_PATH
    B.LOG_PATH = LOG_PATH
    V.CACHE = engine.load_cache(config, "train")
    log("")
    log("=" * 86)
    log(f"v10 원인 가르기 (v10b, v10c)   {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("=" * 86)
    up = load(Q.V4Up(), "v4up48_full_model.pt")
    b_v8 = load(B.MonoTCN(0), "v8_B_student_full_model.pt")
    b_roll = roll_student_48(train)
    d = load(engine.SpatialCNN(5, G2.G.channels(0.95), 1, None), "v9_direction_full_model.pt")
    d_roll = load(engine.SpatialCNN(5, G2.G.channels(0.95), 1, None), "v10_dir_roll_full_model.pt")

    loader = DataLoader(engine.make_dataset(test, T.test_audio, False, config, "test"),
                        shuffle=False, **engine.LOADER_OPTS)
    ids = list(test["id"].astype(str))
    row_of = {i: n for n, i in enumerate(ids)}
    hand = torch.zeros(len(ids), 0, device=T.DEVICE)
    up_c, up_a = engine.predict(up, loader, False)
    _, d_a = engine.predict(d, loader, False)
    _, dr_a = engine.predict(d_roll, loader, False)
    c_v8 = B.predict(b_v8, loader, hand, row_of)
    c_roll = B.predict(b_roll, loader, hand, row_of)

    log("\n--- v10b (v9 + 시간 밀기만): 종류 (v4 업그레이드 + 시간 밀기 B 48에폭) / 방향 (v4 업그레이드 + 방향 전용), 98.94 MMAC ---")
    v10b = V8.write_submission("v10b", test, (up_c + c_roll) / 2, (up_a + d_a) / 2)
    log("\n--- v10c: 종류 (v8 학생 B) / 방향 (방향 전용 + 방향 전용·시간 밀기), 90.79 MMAC ---")
    v10c = V8.write_submission("v10c", test, c_v8, (d_a + dr_a) / 2)

    for name, sub in (("v10b", v10b), ("v10c", v10c)):
        for ref in ("v9", "v10"):
            path = engine.WORK / f"{ref}_submission.csv"
            if path.exists() and not T.FAST_DEV_RUN:
                other = pd.read_csv(path)
                log(f"  {name} vs {ref}: 소리 종류 일치 {(other['sound_class'] == sub['sound_class']).mean() * 100:.1f}%, "
                    f"방향 일치 {(other['azimuth'] == sub['azimuth']).mean() * 100:.1f}%")
    log(f"\n완료. 총 소요 {engine.format_seconds(time.time() - started)}")


if __name__ == "__main__":
    main()
