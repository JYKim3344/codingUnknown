# ==============================================================================
#  v10 — 시간 밀기 학생 B + 방향 모델 2개                              [불채택]
#  리더보드  0.73577   (v9 0.74748 대비 −0.0117. 로컬 +0.047이 리더보드에서는 하락. 원인은 v10_ablation.py)
#  한 조각   v9 구성 0.8335 -> 0.8804 (+0.047), 종류 86.88 -> 90.96%, 방향 ±5° 92.1 -> 93.8%
#  평가      요소 보드 1·2라운드(fold 0)로 판단. 제출 모델 3개 모두 12,000개 전량 학습
#  연산량    학생 B 33.21 + 방향 전용 28.79 + 방향 전용(시간 밀기) 28.79 = 90.79 MMAC
# ==============================================================================
"""
[파일 역할]
    v10 제출본을 만든다. **▶ 버튼을 누르면 된다.** (약 20분)

    구조 (전부 TTA 없이 1회씩)
        소리 종류 = [학생 B: 시간 밀기 + 96에폭 + 지금 방식 증류]
        방향      = [방향 전용] + [방향 전용: 시간 밀기]  확률 평균

      학생 B            : v8·v9와 같은 구조와 선생(B 3개). 여기에 시간 밀기 증강과 96에폭을 더했다.
      방향 전용          : v9의 방향 전용 모델 그대로 (out/v9_direction_full_model.pt 재사용)
      방향 전용(시간 밀기): 같은 구조를 시간 밀기 증강으로 새로 학습. 서로 다른 실수를 해서 평균하면 방향이 오른다.
      v9에서 뺀 것      : v4 업그레이드(36.94). 조합표 상위에 v4 업그레이드가 들어간 구성이 없었다.

    쓰인 기법 (공통: 좌우 뒤집기, 시간·주파수 가리기, 기본 초기화, AdamW 1.5e-3 + 코사인, 12,000개 전량)
      학생 B      : 모노 입력, 시간 26칸 + 시간 합성곱 + 어텐션, 지식 증류(정답 0.5 + 선생 답 0.5, 온도 2),
                    **시간 밀기**(특징을 시간축으로 무작위만큼 원형으로 돌림), **96에폭**
      방향 전용 ×2: 5채널 입력, 경량 CNN(폭 0.95), 방향 Soft CE만, 48에폭. 하나는 **시간 밀기** 추가

    근거 (fold 0, work/try_goal.py · try_goal2.py)
      학생 B 86.12% -> 시간 밀기 90.12% (+4.00%p) -> 96에폭 90.96% (+0.83%p)
      방향 전용 92.0% / 시간 밀기 92.7% / 둘 평균 93.8%
      조합 0.8804 (v9 구성 0.8335)

[주요 함수/로직]
    main : 선생 답 -> 학생 B 학습 -> 방향 전용(시간 밀기) 학습 -> test 예측 -> 결합 -> 제출 파일 + v9와 비교
    학습 함수는 try_goal2.train을 그대로 쓴다(요소 보드와 같은 코드).

[데이터 소스 / 의존성]
    try_goal2.py(학습), try_verify.py(선생 답·캐시), v8_distill.py(제출 파일 검사), engine.py, gunwoo.py, try_cascade_b.py
    선생: out/v5_nohand_B_full_model.pt, out/v5_nohand_s2_B_full_model.pt, out/v8_teacher_2017_full_model.pt
    재사용: out/v9_direction_full_model.pt
    출력: out/v10_submission.csv, out/v10_B_full_model.pt, out/v10_dir_roll_full_model.pt, out/v10_train.log

[알려진 한계]
    - 조합은 한 조각(fold 0)에서 여러 조합을 보고 고른 것이다. 로컬 점수(12,000개 전체 채점)는 아직 없다.
    - 소리를 바꾸는 증강(잡음·배경음)은 리더보드에서 떨어졌다. 시간 밀기는 소리 내용을 바꾸지 않지만,
      리더보드로 이어질지는 제출해 봐야 안다.
"""

# =============================================================================
# 여기만 바꾸면 됩니다
# =============================================================================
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

import engine  # noqa: E402
import gunwoo as T  # noqa: E402
import try_cascade_b as B  # noqa: E402
import try_goal2 as G2  # noqa: E402
import try_verify as V  # noqa: E402
import v8_distill as V8  # noqa: E402

PREFIX = "smoke_" if T.FAST_DEV_RUN else ""
LOG_PATH = engine.WORK / f"{PREFIX}v10_train.log"
TEACHERS = ["v5_nohand_B_full_model.pt", "v5_nohand_s2_B_full_model.pt", "v8_teacher_2017_full_model.pt"]
STUDENT = "b_roll_ep96"        # try_goal2 이름 규칙: 학생 B + 시간 밀기 + 96에폭
DIRECTION_ROLL = "dir_roll"    # 방향 전용 + 시간 밀기


def log(message=""):
    print(message, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def load_b(path):
    model = B.MonoTCN(0).to(T.DEVICE)
    model.load_state_dict(torch.load(path, map_location=T.DEVICE, weights_only=True))
    return model


def load_or_train(path, build, train_fn):
    if path.exists():
        model = build().to(T.DEVICE)
        model.load_state_dict(torch.load(path, map_location=T.DEVICE, weights_only=True))
        log(f"  {path.name} 사용")
        return model
    model = train_fn()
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

    _, s_student = G2.settings(STUDENT)
    _, s_dir = G2.settings(DIRECTION_ROLL)
    mmac = {"학생 B": engine.count_mmac(G2.build("b", s_student), (1, 64, 201)),
            "방향 전용": engine.count_mmac(engine.SpatialCNN(5, G2.G.channels(0.95), 1, None), (5, 64, 201)),
            "방향 전용(시간 밀기)": engine.count_mmac(G2.build("dir", s_dir), (5, 64, 201))}
    total = sum(mmac.values())
    log("")
    log("=" * 86)
    log(f"v10 제출본 만들기   {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("  연산량: " + " + ".join(f"{k} {v:.2f}" for k, v in mmac.items()) + f" = {total:.2f} MMAC")
    log("=" * 86)
    if total >= engine.MMAC_LIMIT:
        raise SystemExit(f"규정 위반: {total:.2f} >= {engine.MMAC_LIMIT}")

    log("\n--- 학생 B: 시간 밀기 + 96에폭 + 지금 방식 증류 (없으면 학습) ---")

    def train_student():
        probs = []
        for name in TEACHERS:
            path = engine.WORK / name          # 읽기만 한다 (동작 확인 때도 진짜 선생 사용)
            if not path.exists():
                raise SystemExit(f"선생 {path.name}이 없다. v8_distill.py를 먼저 돌려라.")
            probs.append(V.predict(load_b(path), "b", train)[0])
            log(f"  선생 {name}: 학습 데이터 {len(train):,}개에 답 달기")
        teacher = {"c": np.mean(probs, axis=0),
                   "a": np.full((len(train), len(T.AZIMUTHS)), 1 / len(T.AZIMUTHS))}
        agree = (teacher["c"].argmax(1) == np.array([V.CLASS_INDEX[c] for c in train["sound_class"]])).mean()
        log(f"  선생 답과 정답 일치 {agree * 100:.1f}%")
        return G2.train(STUDENT, train, teacher)[0]

    student = load_or_train(engine.WORK / f"{PREFIX}v10_B_full_model.pt", lambda: B.MonoTCN(0), train_student)

    log("\n--- 방향 전용: v9 모델 재사용 ---")
    dir_path = engine.WORK / "v9_direction_full_model.pt"     # 읽기만 한다
    if not dir_path.exists():
        raise SystemExit(f"{dir_path.name}이 없다. v9_direction.py를 먼저 돌려라.")
    direction = engine.SpatialCNN(5, G2.G.channels(0.95), 1, None).to(T.DEVICE)
    direction.load_state_dict(torch.load(dir_path, map_location=T.DEVICE, weights_only=True))
    log(f"  {dir_path.name} 사용")

    log("\n--- 방향 전용(시간 밀기) (없으면 학습) ---")
    direction_roll = load_or_train(engine.WORK / f"{PREFIX}v10_dir_roll_full_model.pt",
                                   lambda: G2.build("dir", s_dir),
                                   lambda: G2.train(DIRECTION_ROLL, train, None)[0])

    test_loader = DataLoader(engine.make_dataset(test, T.test_audio, False, config, "test"),
                             shuffle=False, **engine.LOADER_OPTS)
    ids = list(test["id"].astype(str))
    row_of = {i: n for n, i in enumerate(ids)}
    hand = torch.zeros(len(ids), 0, device=T.DEVICE)
    class_prob = B.predict(student, test_loader, hand, row_of)
    _, a1 = engine.predict(direction, test_loader, False)
    _, a2 = engine.predict(direction_roll, test_loader, False)

    log("\n--- 결합: 종류 = 학생 B, 방향 = 방향 전용 + 방향 전용(시간 밀기) ---")
    v10 = V8.write_submission("v10", test, class_prob, (a1 + a2) / 2)
    v9_path = engine.WORK / "v9_submission.csv"
    if v9_path.exists() and not T.FAST_DEV_RUN:
        v9 = pd.read_csv(v9_path)
        log(f"  v9와 비교: 소리 종류 일치 {(v9['sound_class'] == v10['sound_class']).mean() * 100:.1f}%, "
            f"방향 일치 {(v9['azimuth'] == v10['azimuth']).mean() * 100:.1f}%")
    log(f"\n완료. 총 소요 {engine.format_seconds(time.time() - started)}")


if __name__ == "__main__":
    main()
