# ==============================================================================
#  v9 — 방향 전용 모델을 넣는다                                         [현재 최고]
#  리더보드  0.74748   (v8 0.73651 대비 +0.0110, 흔들림 기준 0.01을 넘은 진짜 개선)
#  한 조각   v8 방식 0.8238 -> v9 0.8328 (+0.009), 방향 ±5° 88.9% -> 92.2%
#  5-fold    0.8347 (v8 0.8280 대비 +0.0067), 방향 ±5° 90.0% -> 92.8%
#  평가      5-fold 없음. 한 조각(fold 0)으로만 판단. 제출 모델 3개 모두 12,000개 전량 학습
#  연산량    36.94 (v4 업그레이드) + 33.21 (학생 B) + 28.79 (방향 전용) = 98.94 MMAC
# ==============================================================================
"""
[파일 역할]
    v9 제출본을 만든다. **▶ 버튼을 누르면 된다.** (약 12분)

    구조 (전부 TTA 없이 1회씩)
        소리 종류 = [v4 업그레이드 48에폭] + [학생 B 48에폭]  확률 평균
        방향      = [v4 업그레이드 48에폭] + [방향 전용 모델]  확률 평균

      v4 업그레이드 : v4(스테레오 5채널)에 시간 26칸 + 시간 합성곱 + 어텐션. 종류·방향 둘 다 낸다.
      학생 B       : v8과 같은 모델 (out/v8_B_student_full_model.pt 재사용)
      방향 전용 모델: v4 구조를 폭 0.95배로 줄이고(28.79 MMAC) **방향만** 배운다(종류 손실 0). 48에폭.

    쓰인 기법 (공통: 시간·주파수 가리기, 좌우 뒤집기, 기본 초기화, AdamW 1.5e-3 + 코사인, 48에폭, 12,000개 전량)
      v4 업그레이드 : 5채널 입력, 경량 CNN + 시간 26칸 + 시간 합성곱 3층 + 어텐션 풀링, 종류 CE + 방향 Soft CE
      학생 B       : 모노 입력, 같은 시간 모듈, 지식 증류(정답 0.5 + 선생 B 3개 평균 답 0.5, 온도 2)
      방향 전용 모델: 5채널 입력, 경량 CNN(폭 0.95배), 방향 Soft CE만
      뺀 것        : Mirror TTA (v3~v8에서 사용)

    왜 방향 전용인가 (한 조각 빠른 선별, work/try_quick.py)
      한 몸통으로 종류와 방향을 같이 배우면 방향이 손해를 본다. 같은 v4를 같은 조건으로 비교하면
      방향만 배우게 했을 때 ±5°가 +1.9%p 오른다(90.0% -> 91.9%).
      같은 레시피 둘을 평균해서는 이만큼 안 오르니, 모델 수가 아니라 "방향 전용"이 핵심이다.
      v8에서 v4(TTA 2회, 62.74)를 v4 업그레이드(1회, 36.94)로 바꿔 연산량을 비우고 그 자리에 넣었다.

[주요 함수/로직]
    train_direction : 방향 전용 모델 전량 학습 (방향 Soft CE만)
    main            : 모델 준비(있으면 불러옴) -> test 예측 -> 결합 -> 제출 파일 + v8과 비교

[데이터 소스 / 의존성]
    v8_distill.py(학생 B·v4 업그레이드 학습, 제출 파일 검사), try_quick.py(V4Up), engine.py, gunwoo.py
    out/v8_B_student_full_model.pt (v8_distill.py가 만든 것, 필수)
    출력: out/v9_submission.csv, out/v4up48_full_model.pt(없으면 학습), out/v9_direction_full_model.pt

[알려진 한계]
    - 한 조각에서 +0.009로 판정 기준(+0.010)에 살짝 못 미쳤다. 방향 개선(±5° +3.3%p)은 뚜렷하다.
    - 연산량 여유가 1.06 MMAC로 빠듯하다. 계산법은 주최측과 같다(v4 62.74 일치).
    - 소리 종류는 v8보다 약간 낮다(한 조각 87.1% -> 86.8%).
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
import try_cascade_b as B  # noqa: E402
import try_quick as Q  # noqa: E402
import v8_distill as V8  # noqa: E402

SLIM = tuple(int(round(c * 0.95)) for c in T.DEFAULT_CHANNELS)
SEED = engine.SEED


def log(message=""):
    V8.log(message)


def direction_model():
    return engine.SpatialCNN(5, SLIM, 1, None)


def train_direction(config, train, epochs):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = direction_model().to(T.DEVICE)
    generator = torch.Generator()
    loader = DataLoader(engine.make_dataset(train, T.train_audio, True, config, "train"),
                        shuffle=True, generator=generator, **engine.LOADER_OPTS)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    az_loss = T.SoftAzimuthCELoss(azimuths=T.AZIMUTHS, sigma=1.2)
    for epoch in range(1, epochs + 1):
        generator.manual_seed(SEED * 1000 + epoch)
        model.train()
        total, count = 0.0, 0
        for batch in loader:
            x = batch["features"].to(T.DEVICE, non_blocking=True)
            _, a = model(x)
            loss = az_loss(a, batch["azimuth_idx"].to(T.DEVICE))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach()) * len(x)
            count += len(x)
        scheduler.step()
        if epoch % 6 == 0 or epoch == epochs:
            log(f"  [방향 전용] epoch {epoch:02d}/{epochs}  loss={total / count:.4f}")
    return model


def load_or_train(path, build, train_fn):
    if path.exists():
        model = build().to(T.DEVICE)
        model.load_state_dict(torch.load(path, map_location=T.DEVICE, weights_only=True))
        log(f"  {path.name} 사용")
        return model
    model = train_fn()
    torch.save(model.state_dict(), path)
    return model


def main():
    started = time.time()
    config, _ = engine.resolve_config("v4")
    B.configure(use_hand=False)
    B.LOG_PATH = V8.LOG_PATH
    train, test = V8.data()
    epochs = 1 if T.FAST_DEV_RUN else EPOCHS
    prefix = V8.PREFIX

    mmac = {"v4 업그레이드": engine.count_mmac(Q.V4Up(), (5, 64, 201)),
            "학생 B": engine.count_mmac(B.MonoTCN(0), (1, 64, 201)),
            "방향 전용": engine.count_mmac(direction_model(), (5, 64, 201))}
    total = sum(mmac.values())
    log("")
    log("=" * 86)
    log(f"v9 제출본 만들기   {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log("  연산량: " + " + ".join(f"{k} {v:.2f}" for k, v in mmac.items()) + f" = {total:.2f} MMAC")
    log("=" * 86)
    if total >= engine.MMAC_LIMIT:
        raise SystemExit(f"규정 위반: {total:.2f} >= {engine.MMAC_LIMIT}")

    student_path = engine.WORK / f"{prefix}v8_B_student_full_model.pt"
    if not student_path.exists():
        raise SystemExit(f"{student_path.name}이 없다. v8_distill.py를 먼저 돌려라.")
    student = B.MonoTCN(0).to(T.DEVICE)
    student.load_state_dict(torch.load(student_path, map_location=T.DEVICE, weights_only=True))
    log(f"\n--- 학생 B: {student_path.name} 사용 ---")

    log("\n--- v4 업그레이드 (48에폭, 없으면 학습) ---")
    up = load_or_train(engine.WORK / f"{prefix}v4up48_full_model.pt", Q.V4Up,
                       lambda: V8.train_v4up(config, train, epochs))
    log("\n--- 방향 전용 모델 (48에폭, 없으면 학습) ---")
    direction = load_or_train(engine.WORK / f"{prefix}v9_direction_full_model.pt", direction_model,
                              lambda: train_direction(config, train, epochs))

    test_loader = DataLoader(engine.make_dataset(test, T.test_audio, False, config, "test"),
                             shuffle=False, **engine.LOADER_OPTS)
    ids = list(test["id"].astype(str))
    row_of = {i: n for n, i in enumerate(ids)}
    hand = torch.zeros(len(ids), 0, device=T.DEVICE)
    upc, upa = engine.predict(up, test_loader, False)
    _, dira = engine.predict(direction, test_loader, False)
    stc = B.predict(student, test_loader, hand, row_of)

    log("\n--- 결합: 종류 (v4 업그레이드 + 학생 B), 방향 (v4 업그레이드 + 방향 전용) ---")
    v9 = V8.write_submission("v9", test, (upc + stc) / 2, (upa + dira) / 2)
    v8_path = engine.WORK / "v8_submission.csv"
    if v8_path.exists() and not T.FAST_DEV_RUN:
        v8 = pd.read_csv(v8_path)
        log(f"  v8과 비교: 소리 종류 일치 {(v8['sound_class'] == v9['sound_class']).mean() * 100:.1f}%, "
            f"방향 일치 {(v8['azimuth'] == v9['azimuth']).mean() * 100:.1f}%")
    log(f"\n완료. 총 소요 {engine.format_seconds(time.time() - started)}")


if __name__ == "__main__":
    main()
