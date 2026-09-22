# ==============================================================================
#  방향 손실 다듬기 — "각도 부분 점수(Soft CE)"를 지금 디코딩 규칙에 맞게 다시 고른다
#  ▶ 버튼을 누르면 된다. 지금 설정: 288에폭 튜닝, fold 0, 새 변형 3개 × 시드 1개 (약 90분, 끝난 2개는 건너뜀)
#  중간에 끊어도 끝난 회차는 저장돼 있어 다시 누르면 이어서 돈다
# ==============================================================================
"""
[파일 역할]
    c27 방향 모델(시간 어텐션 + 주파수 4칸, 폭 0.95, mel128, 잡음 + 시간 밀기, 96에폭)에서
    **손실 함수만** 바꿔 방향 성능을 비교한다. 종류 예측은 c8 재현본 fold 0 결과로 고정한다.

    왜 다시 재나
      - 각도 부분 점수의 폭 σ 1.2(= 6°)는 v4 때 **확률 최대 각도(argmax) 디코딩** 기준으로 고른 값이다.
        지금은 c1부터 **기대 적중 디코딩**(±5·10·20° 안에 들 확률 합이 최대인 각도)을 쓴다.
        디코더가 이미 "옆 각도도 정답"을 반영하므로, 학습 쪽 번짐은 이중으로 번지는 셈일 수 있다.
      - 번짐이 각도(°) 단위라 격자 간격이 다른 곳마다 세기가 다르다.
        정답 0°(간격 5°)는 정답 칸에 33%만 주고 67%를 이웃에 나눠준다. 정답 80°(간격 15°)는 96%를 정답 칸에 준다.

    변형
      s12      : σ 1.2 (지금 설정, 대조군)
      s06      : σ 0.6 (번짐 절반)
      hard     : 번짐 없음 (일반 CE)
      s12_hit  : σ 1.2 + 채점식 기대 적중 손실 (−Σ P(a)·적중(a, 정답)/3)을 1:1로 더함
      s12_hit05 / s12_hit2 : σ 1.2 + 기대 적중 비중 0.5 / 2.0 (4차 튜닝)
      s09_hit  : σ 0.9 + 기대 적중 비중 1.0 (4차 튜닝. 0.6은 ±20°를 잃었으니 그 사이)
      s06_hit  : σ 0.6 + 기대 적중 손실 (2차, 9/21 추가). s06은 ±5°·외곽을 올렸지만 ±20°를 잃었고,
                 기대 적중 손실은 ±20°를 지켰다. 둘을 합치면 양쪽 이득이 같이 남는지 본다

[주요 함수/로직]
    DirectionAttnCNN : 팀원 c27의 방향 모델 구조를 그대로 옮김 (improve_experiments.py)
    make_loss        : 변형별 방향 손실
    train_one        : c8_repro의 방향 학습 루프와 같음 (증강·학습률·에폭 동일), 손실과 시드만 바뀜
    evaluate         : ±5°/±10°/오차 평균/외곽 6각도, 그리고 c8 재현 종류 예측과 합친 joint

[데이터 소스 / 의존성]
    c8_repro.py(데이터 분할·디코딩·결합), wavefast.py, gunwoo.py, engine.py
    종류 고정값: out/c8/stereo_fold0_pred.npz, out/c8/student_fold0_pred.npz (c8_repro.py oof 결과)
    출력: out/azloss/{변형}_s{시드}.npz, out/azloss/results.csv, 로그 out/azloss_train.log

[알려진 한계]
    - fold 0 2,400개 기준이라 ±5° 한 칸 차이의 흔들림이 약 0.4%p, 시드 흔들림은 방향 모델에서 최대 1.2%p까지 봤다.
      그래서 시드 2개 평균으로 보고, 두 시드가 **같은 방향**으로 움직일 때만 믿는다.
    - 로컬 방향 개선은 Public으로 전달된 적이 있지만(c8, c27) 크기는 보장되지 않는다.
"""

# =============================================================================
# 여기만 바꾸면 됩니다
# =============================================================================
# 3차 검증 (9/22): 실제 제출은 288에폭 이상이다. 96에폭에서 본 이득이 긴 학습에서도 남는지 fold 0에서 본다.
# 1·2차(96에폭, 변형 5개 × 시드 2개) 결과는 파일 이름이 달라 그대로 남아 있다.
# 4차 튜닝 (9/22 밤): 기대 적중 손실의 비중 λ와 번짐 σ를 288에폭에서 고른다. s12·s12_hit(288)는 3차에서 끝나 건너뛴다.
VARIANTS = ["s12", "s12_hit", "s12_hit05", "s12_hit2", "s09_hit"]
SEEDS = [17]
EPOCHS = 288
FOLDS = [0]
WORKERS = 4
# =============================================================================

import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ["NOTEBOOK_NUM_WORKERS"] = str(WORKERS)

import random  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

import c8_repro as C  # noqa: E402
import engine  # noqa: E402
import gunwoo as T  # noqa: E402
import wavefast as W  # noqa: E402

OUT = engine.WORK / f"{C.PREFIX}azloss"
LOG_PATH = engine.WORK / f"{C.PREFIX}azloss_train.log"
CONFIG = "v4+mel128"
CLASS_WEIGHT = 0.55          # c8 재현 교차적합으로 고른 값 (종류는 모든 변형에서 같다)
SIGMA = {"s12": 1.2, "s06": 0.6, "hard": None, "s12_hit": 1.2, "s06_hit": 0.6,
         "s12_hit05": 1.2, "s12_hit2": 1.2, "s09_hit": 0.9}
HIT_WEIGHT = {"s12_hit": 1.0, "s06_hit": 1.0, "s12_hit05": 0.5, "s12_hit2": 2.0, "s09_hit": 1.0}
OUTER = np.isin(C.AZ, [-80, -65, -55, 55, 65, 80])


def log(message=""):
    print(message, flush=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as handle:
        handle.write(message + "\n")


class DirectionAttnCNN(torch.nn.Module):
    """팀원 c27 방향 모델. 몸통은 SpatialCNN 그대로, 끝단만 시간 어텐션 + 주파수 4칸 보존."""

    def __init__(self, input_channels=5, channels=C.SLIM95, freq_keep=4, dropout=0.15):
        super().__init__()
        self.stem = T.ConvNormActivation(input_channels, channels[0], 3, (2, 2))
        self.blocks = torch.nn.Sequential(*[
            T.DepthwiseSeparableBlock(i, o, st)
            for i, o, st in zip(channels[:-1], channels[1:], T.DEFAULT_STRIDES)])
        self.attention = torch.nn.Conv2d(channels[-1], 1, 1)
        self.freq_pool = torch.nn.AdaptiveAvgPool2d((freq_keep, 1))
        self.dropout = torch.nn.Dropout(dropout)
        embed = channels[-1] * freq_keep
        self.sound_head = torch.nn.Linear(embed, len(T.SOUND_CLASSES))
        self.azimuth_head = torch.nn.Linear(embed, len(T.AZIMUTHS))

    def forward(self, inputs):
        h = self.blocks(self.stem(inputs))
        weights = torch.softmax(self.attention(h).mean(2, keepdim=True), dim=-1)
        h = (h * weights).sum(-1, keepdim=True)
        embedding = self.dropout(self.freq_pool(h).flatten(1))
        return self.sound_head(embedding), self.azimuth_head(embedding)


def make_loss(variant):
    sigma = SIGMA[variant]
    soft = T.SoftAzimuthCELoss(azimuths=T.AZIMUTHS, sigma=sigma) if sigma else None
    hit = torch.as_tensor(C.TOLERANCE / 3.0, dtype=torch.float32, device=T.DEVICE)
    lam = HIT_WEIGHT.get(variant, 0.0)

    def loss(logits, target):
        value = soft(logits, target) if soft else F.cross_entropy(logits, target)
        if lam:
            value = value - lam * (torch.softmax(logits, -1) * hit[target]).sum(-1).mean()
        return value
    return loss


def train_one(variant, seed, frame, store, epochs=None, lr=1.5e-3):
    epochs = 1 if T.FAST_DEV_RUN else (epochs or EPOCHS)
    config, _ = engine.resolve_config(CONFIG)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = DirectionAttnCNN().to(T.DEVICE)
    generator = torch.Generator()
    loader = DataLoader(W.WaveDataset(frame, store), shuffle=True, generator=generator,
                        **engine.LOADER_OPTS)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = make_loss(variant)
    mirror = torch.as_tensor(T.MIRROR_IDX, device=T.DEVICE)
    for epoch in range(1, epochs + 1):
        generator.manual_seed(seed * 1000 + epoch)
        model.train()
        total, count = 0.0, 0
        for batch in loader:
            waves = batch["wave"].to(T.DEVICE, non_blocking=True).float() / 32768.0
            az = batch["azimuth_idx"].to(T.DEVICE)
            swap = torch.rand(len(waves), device=T.DEVICE) < 0.5
            waves = W.mirror_waveform(waves, swap)
            az = torch.where(swap, mirror[az], az)
            waves = W.colored_noise(waves, C.NOISE["snr_range"], C.NOISE["prob"])
            features = W.batch_features(waves, config)
            features = W.roll_time(features)
            features = W.time_mask_and_freq_mask(features)
            loss = criterion(model(features)[1], az)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach()) * len(waves)
            count += len(waves)
        scheduler.step()
        if epoch % 24 == 0 or epoch == epochs:
            log(f"  [{variant} s{seed}] epoch {epoch:03d}/{epochs}  loss={total / count:.4f}")
    return model


def predict(model, frame, store, tta):
    config, _ = engine.resolve_config(CONFIG)
    mirror = torch.as_tensor(T.MIRROR_IDX, device=T.DEVICE)
    loader = DataLoader(W.WaveDataset(frame, store, has_targets=False), shuffle=False,
                        **engine.LOADER_OPTS)
    model.eval()
    out = []
    with torch.inference_mode():
        for batch in loader:
            features = W.batch_features(batch["wave"].to(T.DEVICE).float() / 32768.0, config)
            prob = torch.softmax(model(features)[1], -1)
            if tta:
                flipped = torch.softmax(model(T.mirror_features(features))[1], -1)
                prob = (prob + flipped[:, mirror]) / 2
            out.append(prob.cpu().numpy())
    return np.concatenate(out)


def evaluate(prob, val, class_names):
    true = val["azimuth"].astype(int).to_numpy()
    pred = C.decode(prob)
    error = np.abs(pred - true)
    outer = np.isin(true, C.AZ[OUTER])
    return {
        "joint": T.joint_macro_f1(val["sound_class"].astype(str).to_numpy(), true, class_names, pred),
        "az5": (error <= 5).mean() * 100,
        "az10": (error <= 10).mean() * 100,
        "mae": error.mean(),
        "outer5": (error[outer] <= 5).mean() * 100,
    }


def pred_path(variant, seed, fold):
    """1차(96에폭·fold 0) 파일 이름은 그대로 두고, 그 밖의 조건만 이름에 붙인다."""
    suffix = "" if (EPOCHS == 96 and fold == 0) else f"_e{EPOCHS}_f{fold}"
    return OUT / f"{variant}_s{seed}{suffix}.npz"


def main():
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    frame, fold_of = C.fold_frames()
    store = W.preload_waveforms(frame, T.train_audio, "train", log)
    mmac = engine.count_mmac(DirectionAttnCNN(), C.shape_of(CONFIG, 5))

    log("")
    log("=" * 92)
    log(f"방향 손실 다듬기   {time.strftime('%Y-%m-%d %H:%M:%S')}   장치 {T.DEVICE}")
    log(f"  방향 모델: c27 시간 어텐션 + 주파수 4칸, {mmac:.2f} MMAC (1회), {EPOCHS}에폭, fold {FOLDS}")
    log(f"  변형 {VARIANTS} × 시드 {SEEDS}")
    log("=" * 92)

    vals, names = {}, {}
    for fold in FOLDS:
        vals[fold] = frame[fold_of == fold].reset_index(drop=True)
        stereo = np.load(C.OUT / f"stereo_fold{fold}_pred.npz")["prob"]
        student = np.load(C.OUT / f"student_fold{fold}_pred.npz")["prob"]
        names[fold] = engine.CLASS_NAMES[C.fuse(stereo, student, CLASS_WEIGHT).argmax(1)]
        fit = frame[fold_of != fold].reset_index(drop=True)
        for variant in VARIANTS:
            for seed in SEEDS:
                path = pred_path(variant, seed, fold)
                if path.exists():
                    log(f"\n--- fold {fold} {variant} 시드 {seed}: 이미 끝남 ---")
                    continue
                log(f"\n--- fold {fold} {variant} 시드 {seed}: 학습 {len(fit):,} / 채점 {len(vals[fold]):,} ---")
                t0 = time.time()
                model = train_one(variant, seed, fit, store)
                np.savez(path, prob=predict(model, vals[fold], store, False),
                         prob_tta=predict(model, vals[fold], store, True))
                log(f"  소요 {engine.format_seconds(time.time() - t0)}")

    # fold들을 이어 붙여(OOF처럼) 채점한다
    val = pd.concat([vals[f] for f in FOLDS], ignore_index=True)
    class_names = np.concatenate([names[f] for f in FOLDS])
    rows = []
    for variant in VARIANTS:
        for seed in SEEDS:
            paths = [pred_path(variant, seed, f) for f in FOLDS]
            if not all(p.exists() for p in paths):
                continue
            for tta in (False, True):
                prob = np.concatenate([np.load(p)["prob_tta" if tta else "prob"] for p in paths])
                rows.append({"variant": variant, "seed": seed, "tta": tta,
                             **evaluate(prob, val, class_names)})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / f"results_e{EPOCHS}_f{''.join(map(str, FOLDS))}.csv", index=False)

    log("")
    log("=" * 92)
    log(f"  결과 ({EPOCHS}에폭, fold {FOLDS} {len(val):,}개, 종류는 c8 재현 예측으로 고정)")
    log("=" * 92)
    for tta in (False, True):
        base = table[(table.variant == "s12") & (table.tta == tta)]
        log(f"\n  {'TTA 2회 (연산량 2배, 참고용)' if tta else '1회 추론 (제출 가능한 조건)'}")
        log(f"    {'변형':<10}{'joint':>9}{'±5°':>8}{'±10°':>8}{'오차°':>8}{'외곽6 ±5°':>11}"
            f"{'시드별 joint':>22}{'대조군 대비':>12}")
        for variant in VARIANTS:
            part = table[(table.variant == variant) & (table.tta == tta)]
            if part.empty:
                continue
            mean = part.mean(numeric_only=True)
            seeds = " / ".join(f"{v:.4f}" for v in part["joint"])
            delta = mean["joint"] - base["joint"].mean() if not base.empty else float("nan")
            log(f"    {variant:<10}{mean['joint']:>9.4f}{mean['az5']:>7.1f}%{mean['az10']:>7.1f}%"
                f"{mean['mae']:>8.2f}{mean['outer5']:>10.1f}%{seeds:>22}{delta:>+12.4f}")
    log("\n  판정: 96에폭 fold 0에서 본 +0.0027이 이 조건에서도 +쪽으로 남으면 팀원 제출용으로 확정.")
    log(f"\n완료. 총 소요 {engine.format_seconds(time.time() - started)}")


if __name__ == "__main__":
    main()
