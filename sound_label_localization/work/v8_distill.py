# ==============================================================================
#  v8 — v5_nohand의 B를 "지식 증류 학생 B(48에폭)"로 바꾼다        [채택, 학생 B는 v9가 재사용]
#  리더보드  0.73651   (v5_nohand 0.73580 대비 +0.0007, 흔들림 안). 현재 최고는 v9 0.74748
#  한 조각   대조 v4 + 기존 B 0.8023 -> v4 + 학생 B 48에폭 0.8208 (+0.019)
#  5-fold    0.8280 (v5_nohand 0.8123 대비 +0.0157) — 로컬은 올랐지만 리더보드는 그대로
#  평가      여기서부터 5-fold 없음. 한 조각(fold 0)으로만 판단. 제출 모델은 12,000개 전량 학습
#  연산량    v8 95.95 MMAC (v4 TTA 2회 + B 1회) / v8b 70.15 MMAC (v4 업그레이드 1회 + B 1회)
# ==============================================================================
"""
[파일 역할]
    v8 제출본(과 선택적으로 v8b)을 만든다. **▶ 버튼을 누르면 된다.** (v8만 약 12분, v8b까지 약 20분)

        v5_nohand = [v4, TTA] + [B]
        v8        = [v4, TTA] + [학생 B, 48에폭]           <- B만 바꿨다 (한 가지 변경)
        v8b       = [v4 업그레이드, TTA 없음, 48에폭] + [같은 학생 B]

    학생 B (지식 증류)
      - 선생 = B 3개(시드 17, 1017, 2017)의 평균. 셋 다 12,000개 전부로 24에폭 학습한 B다.
        시드 17 = v5_nohand의 B, 1017 = v5_nohand_s2의 B(둘 다 이미 있음), 2017만 새로 학습한다.
      - 선생 셋이 학습 데이터 12,000개에 낸 확률의 평균을 "선생 답"으로 쓴다.
      - 학생(새 B, 시드 17)은 정답 0.5 + 선생 답 0.5(온도 2)를 같이 배운다. 48에폭.
      - **학습 데이터로만** 한다. test에 선생 답을 달아 가르치는 것은 규칙 위반이라 하지 않는다.

    근거 (한 조각 빠른 선별, work/try_quick.py)
      대조 v4 + 기존 B            0.8023
      대조 v4 + 학생 B 24에폭      0.8124
      대조 v4 + 학생 B 48에폭      0.8208   <- v8
      v4up(TTA 없음) 48 + 학생 48  0.8205   <- v8b (점수 같음, 연산량 70)

[주요 함수/로직]
    teachers        : 선생 B 3개 준비 (있으면 불러오고, 없으면 전량 학습 후 저장)
    train_student   : 정답 + 선생 답으로 학생 B 학습
    train_v4up      : (v8b) v4 업그레이드를 전량 48에폭 학습
    write_submission: 확률 평균 -> 제출 파일 + 형식 검사

[데이터 소스 / 의존성]
    engine.py, try_cascade_b.py(B 모델·학습·예측), try_quick.py(V4Up), gunwoo.py
    out/v4_full_model.pt, out/v5_nohand_B_full_model.pt, out/v5_nohand_s2_B_full_model.pt
    출력: out/v8_submission.csv, out/v8_B_student_full_model.pt, out/v8_teacher_2017_full_model.pt,
          (v8b) out/v8b_submission.csv, out/v4up48_full_model.pt, 로그 out/v8_train.log

[알려진 한계]
    - 한 조각(2,400개) 결과로 고른 설정이다. 로컬 점수가 리더보드로 얼마나 이어질지는 제출해봐야 안다.
    - 학생 B는 마지막 에폭 가중치를 쓴다(검증셋이 없으므로).
"""

# =============================================================================
# 여기만 바꾸면 됩니다
# =============================================================================
MAKE_V8B = False   # True면 v8b(v4 업그레이드 + 같은 학생 B)도 만든다 (+약 8분)
STUDENT_EPOCHS = 48
DISTILL_T = 2.0
DISTILL_WEIGHT = 0.5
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
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

import engine  # noqa: E402
import gunwoo as T  # noqa: E402
import try_cascade_b as B  # noqa: E402
import try_quick as Q  # noqa: E402

PREFIX = "smoke_" if T.FAST_DEV_RUN else ""
LOG_PATH = engine.WORK / f"{PREFIX}v8_train.log"
SEED = engine.SEED


def log(message=""):
    print(message, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def data():
    train = T.train.reset_index(drop=True)
    if T.FAST_DEV_RUN:
        train = train.groupby(["sound_class", "azimuth"], sort=True).head(2).reset_index(drop=True)
    test = T.test_run.reset_index(drop=True)
    return train, test


def teachers(config, train, hand, row_of, epochs):
    """선생 B 3개. 이미 있는 전량 B 2개를 쓰고, 시드 2017만 새로 학습해 저장한다."""
    plan = [("v5_nohand_B_full_model.pt", SEED), ("v5_nohand_s2_B_full_model.pt", SEED + 1000),
            ("v8_teacher_2017_full_model.pt", SEED + 2000)]
    models = []
    for filename, seed in plan:
        path = engine.WORK / f"{PREFIX}{filename}"
        if path.exists():
            model = B.MonoTCN(0).to(T.DEVICE)
            model.load_state_dict(torch.load(path, map_location=T.DEVICE, weights_only=True))
            log(f"  선생 시드 {seed}: {path.name} 사용")
        else:
            log(f"  선생 시드 {seed}: 없어서 새로 학습 ({len(train)}개, {epochs}에폭)")
            model = B.train_fold(f"선생 {seed}", seed, config, train, None, hand, row_of, epochs)[0]
            torch.save(model.state_dict(), path)
        models.append(model)
    return models


def train_student(config, train, teacher_prob, epochs):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    student = B.MonoTCN(0).to(T.DEVICE)
    generator = torch.Generator()
    loader = DataLoader(engine.make_dataset(train, T.train_audio, True, config, "train"),
                        shuffle=True, generator=generator, **engine.LOADER_OPTS)
    optimizer = torch.optim.AdamW(student.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    row = {str(i): n for n, i in enumerate(train["id"])}
    teacher_t = torch.from_numpy(teacher_prob).float().to(T.DEVICE)
    for epoch in range(1, epochs + 1):
        generator.manual_seed(SEED * 1000 + epoch)
        student.train()
        total, count = 0.0, 0
        for batch in loader:
            x = B.to_mono(batch["features"].to(T.DEVICE, non_blocking=True))
            y = batch["class_idx"].to(T.DEVICE, non_blocking=True)
            idx = torch.as_tensor([row[str(i)] for i in batch["id"]], device=T.DEVICE)
            logits = student(x)
            soft = F.softmax(torch.log(teacher_t[idx] + 1e-8) / DISTILL_T, dim=-1)
            kd = F.kl_div(F.log_softmax(logits / DISTILL_T, dim=-1), soft,
                          reduction="batchmean") * DISTILL_T ** 2
            loss = (1 - DISTILL_WEIGHT) * F.cross_entropy(logits, y) + DISTILL_WEIGHT * kd
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach()) * len(x)
            count += len(x)
        scheduler.step()
        if epoch % 6 == 0 or epoch == epochs:
            log(f"  [학생] epoch {epoch:02d}/{epochs}  loss={total / count:.4f}")
    return student


def train_v4up(config, train, epochs):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = Q.V4Up().to(T.DEVICE)
    generator = torch.Generator()
    loader = DataLoader(engine.make_dataset(train, T.train_audio, True, config, "train"),
                        shuffle=True, generator=generator, **engine.LOADER_OPTS)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    ce, az = nn.CrossEntropyLoss(), T.SoftAzimuthCELoss(azimuths=T.AZIMUTHS, sigma=1.2)
    for epoch in range(1, epochs + 1):
        generator.manual_seed(SEED * 1000 + epoch)
        model.train()
        total, count = 0.0, 0
        for batch in loader:
            x = batch["features"].to(T.DEVICE, non_blocking=True)
            c, a = model(x)
            loss = ce(c, batch["class_idx"].to(T.DEVICE)) + az(a, batch["azimuth_idx"].to(T.DEVICE))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach()) * len(x)
            count += len(x)
        scheduler.step()
        if epoch % 6 == 0 or epoch == epochs:
            log(f"  [v4 업그레이드] epoch {epoch:02d}/{epochs}  loss={total / count:.4f}")
    return model


def write_submission(name, test, class_prob, az_prob):
    submission = pd.DataFrame({
        "id": test["id"].astype(str).tolist(),
        "sound_class": engine.CLASS_NAMES[class_prob.argmax(1)],
        "azimuth": engine.AZ[az_prob.argmax(1)].astype(int)})
    reference = T.sample.set_index(T.sample["id"].astype(str)).loc[submission["id"]].reset_index(drop=True)
    assert submission.columns.tolist() == ["id", "sound_class", "azimuth"]
    assert submission["id"].tolist() == reference["id"].astype(str).tolist()
    assert submission["id"].is_unique and not submission.isna().any().any()
    assert set(submission["sound_class"]).issubset(set(T.SOUND_CLASSES))
    assert set(submission["azimuth"].tolist()).issubset(set(int(a) for a in engine.AZ))
    out = engine.WORK / f"{PREFIX}{name}_submission.csv"
    submission.to_csv(out, index=False)
    log(f"  제출 파일: {out}  ({len(submission)}행)")
    return submission


def main():
    started = time.time()
    config, _ = engine.resolve_config("v4")
    B.configure(use_hand=False)
    B.LOG_PATH = LOG_PATH
    train, test = data()
    epochs_teacher = 1 if T.FAST_DEV_RUN else B.EPOCHS
    epochs_student = 1 if T.FAST_DEV_RUN else STUDENT_EPOCHS
    log("")
    log("=" * 86)
    log(f"v8 제출본 만들기   {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"  학생 B: 선생 3개 평균(온도 {DISTILL_T}, 비중 {DISTILL_WEIGHT}) + 정답, {epochs_student}에폭")
    log(f"  연산량: v8 {2 * 31.37 + 33.21:.2f} MMAC" + (f" / v8b {36.94 + 33.21:.2f} MMAC" if MAKE_V8B else ""))
    log("=" * 86)

    ids = list(train["id"].astype(str)) + list(test["id"].astype(str))
    row_of = {i: n for n, i in enumerate(ids)}
    hand = torch.zeros(len(ids), 0, device=T.DEVICE)
    train_plain = DataLoader(engine.make_dataset(train, T.train_audio, False, config, "train"),
                             shuffle=False, **engine.LOADER_OPTS)
    test_loader = DataLoader(engine.make_dataset(test, T.test_audio, False, config, "test"),
                             shuffle=False, **engine.LOADER_OPTS)

    # 1) 선생 답
    log("\n--- 1) 선생 B 3개 ---")
    teacher_models = teachers(config, train, hand, row_of, epochs_teacher)
    teacher_prob = np.mean([B.predict(m, train_plain, hand, row_of) for m in teacher_models], axis=0)
    agree = (teacher_prob.argmax(1) == np.array([list(T.SOUND_CLASSES).index(c)
                                                 for c in train["sound_class"]])).mean()
    log(f"  선생 답이 학습 데이터 정답과 일치: {agree * 100:.1f}%")

    # 2) 학생
    student_path = engine.WORK / f"{PREFIX}v8_B_student_full_model.pt"
    if student_path.exists():
        student = B.MonoTCN(0).to(T.DEVICE)
        student.load_state_dict(torch.load(student_path, map_location=T.DEVICE, weights_only=True))
        log(f"\n--- 2) 학생 B: {student_path.name} 사용 ---")
    else:
        log(f"\n--- 2) 학생 B 학습 ({len(train)}개, {epochs_student}에폭) ---")
        student = train_student(config, train, teacher_prob, epochs_student)
        torch.save(student.state_dict(), student_path)
    student_test = B.predict(student, test_loader, hand, row_of)

    # 3) v8 = 원래 v4(TTA) + 학생 B
    log("\n--- 3) v8: 원래 v4(TTA) + 학생 B ---")
    v4 = engine.build_model(config, 5).to(T.DEVICE)
    v4.load_state_dict(torch.load(engine.WORK / "v4_full_model.pt", map_location=T.DEVICE,
                                  weights_only=True))
    v4c, v4a = engine.predict(v4, test_loader, True)
    old = engine.WORK / "v4_submission.csv"
    if old.exists() and not T.FAST_DEV_RUN:
        same = (pd.read_csv(old)["sound_class"].to_numpy() == engine.CLASS_NAMES[v4c.argmax(1)]).mean()
        log(f"  v4 대조: v4_submission.csv와 소리 종류 일치율 {same * 100:.2f}%")
    v8 = write_submission("v8", test, (v4c + student_test) / 2, v4a)
    nohand = engine.WORK / "v5_nohand_submission.csv"
    if nohand.exists() and not T.FAST_DEV_RUN:
        prev = pd.read_csv(nohand)
        log(f"  v5_nohand와 비교: 소리 종류 일치 {(prev['sound_class'] == v8['sound_class']).mean() * 100:.1f}%,"
            f" 방향 일치 {(prev['azimuth'] == v8['azimuth']).mean() * 100:.1f}% (B만 바꿨으니 방향은 100%)")

    # 4) v8b = v4 업그레이드(TTA 없음, 48에폭) + 같은 학생 B
    if MAKE_V8B:
        log("\n--- 4) v8b: v4 업그레이드(TTA 없음) + 같은 학생 B ---")
        up_path = engine.WORK / f"{PREFIX}v4up48_full_model.pt"
        if up_path.exists():
            up = Q.V4Up().to(T.DEVICE)
            up.load_state_dict(torch.load(up_path, map_location=T.DEVICE, weights_only=True))
        else:
            up = train_v4up(config, train, epochs_student)
            torch.save(up.state_dict(), up_path)
        upc, upa = engine.predict(up, test_loader, False)
        write_submission("v8b", test, (upc + student_test) / 2, upa)
    log(f"\n완료. 총 소요 {engine.format_seconds(time.time() - started)}")


if __name__ == "__main__":
    main()
