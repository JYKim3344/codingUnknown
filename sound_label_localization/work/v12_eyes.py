# ==============================================================================
#  v12 — 연산량 재배치: 싼 방향 모델 + 세 번째 종류 모델 ("종류 눈 3개")        [불채택]
#  리더보드  0.74392   (v9 0.74748 대비 −0.0036. 종류 이득은 사라지고 방향 손해만 남음)
#  한 조각   v9 구성 0.8335 -> 0.8413 (+0.008), 종류 86.88 -> 87.92%, 방향 ±5° 92.1 -> 91.8%
#  연산량    v4 업그레이드 36.94 + 학생 B 33.21 + tcn_early 15.47 + early 방향 12.76 = 98.38 MMAC
# ==============================================================================
"""
[파일 역할]
    v12 제출본을 만든다. **▶ 버튼을 누르면 된다.** (약 12분)

    구조 (전부 TTA 없이 1회씩, 산술 평균)
        소리 종류 = [v4 업그레이드] + [학생 B] + [tcn_early]      ← 눈 3개
        방향      = [v4 업그레이드] + [early 방향 모델]           ← 눈 2개

      v4 업그레이드 · 학생 B : v9 그대로 (저장된 가중치 재사용)
      tcn_early              : 학생 B와 같은 구조·선생·증류·48에폭. 다운샘플 위치만 앞당겨 15.47 MMAC (−53%)
      early 방향 모델        : 방향 전용과 같은 학습. 다운샘플을 앞당긴 몸통, 12.76 MMAC (−56%)

    왜 하나
      - 층별 연산량을 재보니 앞쪽 고해상도 층이 60%를 썼다. 다운샘플을 한 단계 앞당기면 연산량이 절반 넘게 줄고
        정확도는 1%p 미만만 내려간다(종류 −0.42, 방향 시드 3개 평균 −0.69).
      - 리더보드는 "서로 다르게 보는 눈"이 많을 때 좋았다(v9). 아낀 연산량으로 종류 눈을 하나 더 넣는다.
      - 팀원 측정에서도 두 번째 종류 모델은 OOF +0.005였다(그때는 132 MMAC로 초과라 못 넣었다).

    v9와 다른 점 (두 가지가 한 묶음이다. 방향 모델을 싸게 바꿔야 종류 모델 자리가 난다)
      ① 방향 전용 모델 → early 방향 모델   ② tcn_early 추가

[주요 함수/로직]
    main : early 방향·tcn_early 전량 학습(없으면) -> 저장된 v4 업그레이드·학생 B 불러오기 -> test 예측 -> 결합

[데이터 소스 / 의존성]
    try_backbone.py(early 방향 몸통·학습), try_backbone2.py(EarlyTCN·학습), try_verify.py(선생 답·캐시),
    v8_distill.py(제출 파일 검사), try_quick.py(V4Up), engine.py, gunwoo.py, try_cascade_b.py
    재사용: out/v4up48_full_model.pt, out/v8_B_student_full_model.pt
    선생: out/v5_nohand_B_full_model.pt, out/v5_nohand_s2_B_full_model.pt, out/v8_teacher_2017_full_model.pt
    출력: out/v12_submission.csv, out/v12_tcn_early_full_model.pt, out/v12_dir_early_full_model.pt, 로그 out/v12_train.log

[알려진 한계]
    - 로컬 점수(fold 0)는 리더보드와 순위가 뒤집힌 전적이 있다. 리더보드로 판정한다.
    - 팀원 c2의 결합 규칙(기하 평균·기대 적중 디코딩·가중치)과 학생 B 잡음 증강은 넣지 않았다. v9와 깨끗하게 비교하기 위해서다.
      효과가 확인되면 c2 방식과 합친다.
"""

# =============================================================================
# 여기만 바꾸면 됩니다
# =============================================================================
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

import engine  # noqa: E402
import gunwoo as T  # noqa: E402
import try_backbone as BB  # noqa: E402
import try_backbone2 as BB2  # noqa: E402
import try_cascade_b as B  # noqa: E402
import try_goal as G  # noqa: E402
import try_quick as Q  # noqa: E402
import try_verify as V  # noqa: E402
import v8_distill as V8  # noqa: E402

PREFIX = "smoke_" if T.FAST_DEV_RUN else ""
LOG_PATH = engine.WORK / f"{PREFIX}v12_train.log"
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


def predict_test(model, loader, mode):
    """mode: 'cls_mono'(모노 입력 종류 모델) / 'dir'(5채널, 방향 확률)"""
    model.eval()
    out = []
    with torch.inference_mode():
        for batch in loader:
            x = batch["features"].to(T.DEVICE)
            if mode == "cls_mono":
                out.append(torch.softmax(model(B.to_mono(x)), -1).cpu().numpy())
            else:
                out.append(torch.softmax(model(x)[1], -1).cpu().numpy())
    return np.concatenate(out)


def main():
    started = time.time()
    config, _ = engine.resolve_config("v4")
    B.configure(use_hand=False)
    train, test = V8.data()
    for module in (V8, V, G, BB, BB2):
        module.LOG_PATH = LOG_PATH
    B.LOG_PATH = LOG_PATH
    V.CACHE = engine.load_cache(config, "train")
    epochs = 1 if T.FAST_DEV_RUN else EPOCHS

    mmac = {"v4 업그레이드": engine.count_mmac(Q.V4Up(), (5, 64, 201)),
            "학생 B": engine.count_mmac(B.MonoTCN(0), (1, 64, 201)),
            "tcn_early": engine.count_mmac(BB2.EarlyTCN(1.0), (1, 64, 201)),
            "early 방향": BB.mmac_of("early", "dir")}
    total = sum(mmac.values())
    log("")
    log("=" * 86)
    log(f"v12 제출본 만들기 (종류 눈 3개)   {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("  연산량: " + " + ".join(f"{k} {v:.2f}" for k, v in mmac.items()) + f" = {total:.2f} MMAC")
    log("=" * 86)
    if total >= engine.MMAC_LIMIT:
        raise SystemExit(f"규정 위반: {total:.2f} >= {engine.MMAC_LIMIT}")

    up = load(Q.V4Up(), "v4up48_full_model.pt")
    student = load(B.MonoTCN(0), "v8_B_student_full_model.pt")

    tcn_path = engine.WORK / f"{PREFIX}v12_tcn_early_full_model.pt"
    if tcn_path.exists():
        tcn = load(BB2.EarlyTCN(1.0), tcn_path.name)
    else:
        log(f"\n--- tcn_early 학습 (12,000개 전량, {epochs}에폭, 선생 B 3개 증류) ---")
        probs = [V.predict(load(B.MonoTCN(0), name), "b", train)[0] for name in TEACHERS]
        teacher = {"c": np.mean(probs, axis=0),
                   "a": np.full((len(train), len(T.AZIMUTHS)), 1 / len(T.AZIMUTHS))}
        tcn = BB2.train_cls("tcn_early", train, epochs, teacher)
        torch.save(tcn.state_dict(), tcn_path)
        log(f"  저장: {tcn_path.name}")

    dir_path = engine.WORK / f"{PREFIX}v12_dir_early_full_model.pt"
    if dir_path.exists():
        direction = load(BB.build("early", "dir"), dir_path.name)
    else:
        log(f"\n--- early 방향 모델 학습 (12,000개 전량, {epochs}에폭) ---")
        BB.SEED = engine.SEED
        direction = BB.train_one("early", "dir", train, epochs, None)
        torch.save(direction.state_dict(), dir_path)
        log(f"  저장: {dir_path.name}")

    loader = DataLoader(engine.make_dataset(test, T.test_audio, False, config, "test"),
                        shuffle=False, **engine.LOADER_OPTS)
    ids = list(test["id"].astype(str))
    row_of = {i: n for n, i in enumerate(ids)}
    hand = torch.zeros(len(ids), 0, device=T.DEVICE)
    up_c, up_a = engine.predict(up, loader, False)
    st_c = B.predict(student, loader, hand, row_of)
    tcn_c = predict_test(tcn, loader, "cls_mono")
    dir_a = predict_test(direction, loader, "dir")

    log("\n--- 결합: 종류 (v4 업그레이드 + 학생 B + tcn_early) / 방향 (v4 업그레이드 + early 방향) ---")
    v12 = V8.write_submission("v12", test, (up_c + st_c + tcn_c) / 3, (up_a + dir_a) / 2)
    v9_path = engine.WORK / "v9_submission.csv"
    if v9_path.exists() and not T.FAST_DEV_RUN:
        v9 = pd.read_csv(v9_path)
        log(f"  v9와 비교: 소리 종류 일치 {(v9['sound_class'] == v12['sound_class']).mean() * 100:.1f}%, "
            f"방향 일치 {(v9['azimuth'] == v12['azimuth']).mean() * 100:.1f}%")
    log(f"\n완료. 총 소요 {engine.format_seconds(time.time() - started)}")


if __name__ == "__main__":
    main()
