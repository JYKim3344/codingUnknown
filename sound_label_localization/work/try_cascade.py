# ==============================================================================
#  2단계 판정 실험 (캐스케이드)  —  결과가 좋으면 v5로 승격한다
#  1단계 v4가 애매해하는 것만 2단계 "집중 판정기"가 다시 본다
# ==============================================================================
"""
[파일 역할]
    v4 위에 2단계 판정기를 얹어 점수가 오르는지 잰다. **▶ 버튼을 누르면 된다.**
    v4를 새로 학습하지 않는다. 이미 저장된 v4 폴드 모델 5개를 그대로 쓴다.

    구조 (A안: 몸통 공유)
        소리 -> [v4 몸통] -> 요약본(160 x 4 x 13) --+--> [v4 머리] -> 1단계 답 + 확신도
                                                  |
                                                  +--> [집중 판정기] -> 2단계 답
                확신도가 기준 미만이면 2단계 답을 쓰고, 아니면 1단계 답을 그대로 쓴다.

    집중 판정기가 v4 머리와 다른 점
        ① 시간 순서를 본다. v4 머리는 13칸의 시간축을 평균내서 버린다.
           판정기는 시간축을 살린 채 합성곱(커널 3칸, 간격 1·2칸)으로 흐름을 읽고,
           중요한 순간에 가중치를 주는 어텐션으로 합친다.
        ② 손으로 만든 특징 6개를 받는다 (feature_test.py에서 짝을 가르는 힘을 잰 것).
           음정 선명도(경보 vs 엔진 AUC 0.83), 무게중심 주파수(엔진 vs 물소리 0.86),
           스펙트럼 평탄도(발소리 vs 노크 0.68), 평균 음량, 초당 타격 수, 박동 세기.
           원본 파형에서 뽑는 전처리라 모델 연산량에 들어가지 않는다(로그멜과 같은 취급).

    공정한 채점
        - 폴드 k의 판정기는 폴드 k를 본 적 없는 v4 폴드 모델 위에서, 폴드 k 밖의
          데이터로만 학습한다. 채점은 폴드 k로 한다. v4 OOF와 같은 조건이다.
        - 확신도 기준을 OOF 점수가 제일 좋은 값으로 고르면 그 자체가 과적합이다.
          그래서 "나머지 4폴드에서 고른 기준을 남은 1폴드에 적용"하는 방식으로 한 번 더
          채점한다. 판정은 이 공정 점수로 한다.

    연산량
        v4 1회 31.37 + 판정기 약 1.5 = 약 32.9 MMAC, Mirror TTA로 2회 = 약 65.8 MMAC.
        2단계를 매번 돌린다고 가정하고 센다(확신도와 무관하게 최악의 경우).

[주요 함수/로직]
    hand_features : 손 특징 6개를 id별로 계산해 out/handfeat_train.npz에 저장한다.
                    처음 한 번만 약 2분 걸리고, 이후에는 저장본을 읽는다.
    FocusHead     : 집중 판정기. 주파수 압축 -> 시간 합성곱 2층 -> 어텐션 풀링
                    -> 손 특징과 이어붙여 8개 클래스 판정.
    train_head    : v4 몸통을 얼린 채 판정기만 학습한다. v4와 같은 증강(좌우반전,
                    시간/주파수 마스킹)을 걸어 몸통 출력이 매번 조금씩 달라지게 한다.
    predict_fold  : 검증 폴드에 1단계 확률(v4, TTA)과 2단계 확률(판정기, TTA)을 낸다.
                    v4 확률은 저장본(out/v4_fold{k}_pred.npz)과 같은지 대조한다.
    report        : 기준(60~95%, 전부)과 방식(교체/평균)별 점수표, 공정 점수, 판정.

[데이터 소스 / 의존성]
    out/v4_fold{0..4}_best.pt, out/v4_fold{0..4}_pred.npz (v4 measure 결과)
    out/cache/ (특징 캐시), ../train_audio/*.wav (손 특징용)
    engine.py, gunwoo.py, feature_test.py, torch, numpy, pandas
    출력: out/cascade_fold{k}_pred.npz, out/cascade_fold{k}_head.pt,
          out/cascade_train.log, out/results.csv 에 "v4+cascade" 한 줄

[알려진 한계]
    - 판정기는 v4 몸통이 "학습 때 본" 데이터로 학습한다. 그 데이터에서는 몸통 출력이
      실제보다 깨끗해서, 판정기가 새 데이터에서 기대만큼 못할 수 있다. 제출 때도 조건이
      같으므로(전량 학습 몸통 + 같은 데이터로 판정기) 이 채점은 제출 상황을 그대로 재현한다.
    - 1단계가 90% 넘게 확신하며 틀린 오답(전체 오답의 약 14%)은 2단계로 가지 않아 못 고친다.
    - 방위각은 1단계(v4) 답을 그대로 쓴다. 클래스만 다시 판정한다.
    - 어텐션 풀링의 가중합(약 0.001 MMAC)은 Conv/Linear가 아니라 주최측 계산법에 안 잡힌다.
      무시할 크기지만 기록해 둔다.
    - 제출(submit) 모드는 아직 없다. 점수가 노이즈를 넘으면 v5로 승격하면서 만든다.
"""

# =============================================================================
# 여기만 바꾸면 됩니다
# =============================================================================
WORKERS = 4        # v4와 같게 둔다
EPOCHS = 15        # 판정기 학습 에폭 (몸통은 얼려 두므로 v4보다 훨씬 빠르다)
# =============================================================================

import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("NOTEBOOK_NUM_WORKERS", str(WORKERS))

import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

import engine  # noqa: E402
import gunwoo as T  # noqa: E402

STAGE1 = "v4"
EXP_NAME = "v4+cascade"
TAG = ("smoke_" if T.FAST_DEV_RUN else "") + "cascade"
LOG_PATH = engine.WORK / f"{TAG}_train.log"
HAND_NAMES = ("평균 음량", "② 초당 타격 수", "③ 음정 선명도", "③ 스펙트럼 평탄도",
              "④ 무게중심 주파수", "④ 박동 세기")
LOG_SCALE = {"② 초당 타격 수", "④ 무게중심 주파수"}   # 한쪽으로 긴 분포라 로그를 씌운다
THRESHOLDS = (0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.01)   # 1.01 = 전부 2단계로
MODES = ("교체", "평균")


def log(message=""):
    print(message, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as handle:
        handle.write(message + "\n")


# -----------------------------------------------------------------------------
# 손 특징 (원본 파형에서 뽑는 전처리)
# -----------------------------------------------------------------------------
def hand_features(frame, split="train"):
    """frame 순서대로 (N, 6) 배열을 돌려준다. 계산한 값은 id별로 저장해 재사용한다."""
    import feature_test as F

    path = engine.WORK / f"handfeat_{split}.npz"
    known = {}
    if path.exists():
        data = np.load(path, allow_pickle=False)
        known = {str(i): row for i, row in zip(data["ids"], data["values"])}
    missing = [r for r in frame.itertuples(index=False) if str(r.id) not in known]
    if missing:
        log(f"  손 특징 계산: {len(missing)}개 (처음 한 번만, 약 {len(missing) // 100}초)")
        audio_dir = T.train_audio if split == "train" else T.test_audio
        started = time.time()
        for i, row in enumerate(missing):
            values = F.features(audio_dir / row.filename)
            known[str(row.id)] = np.array([values[n] for n in HAND_NAMES], dtype=np.float32)
            if (i + 1) % 2000 == 0:
                log(f"    {i + 1}/{len(missing)}  ({time.time() - started:.0f}초)")
        ids = np.array(list(known), dtype="U32")
        np.savez(path, ids=ids, values=np.stack([known[i] for i in ids]))
    return np.stack([known[str(i)] for i in frame["id"]])


def normalize(values, fit_rows):
    """학습 폴드의 평균/표준편차로만 맞춘다. 검증 폴드 값이 기준에 섞이지 않게."""
    x = values.astype(np.float64).copy()
    for j, name in enumerate(HAND_NAMES):
        if name in LOG_SCALE:
            x[:, j] = np.log1p(np.maximum(x[:, j], 0))
    mean = np.nanmean(x[fit_rows], axis=0)
    std = np.nanstd(x[fit_rows], axis=0) + 1e-6
    x = (x - mean) / std
    return np.nan_to_num(x, nan=0.0).astype(np.float32)   # 무음 등으로 못 잰 값은 평균으로


# -----------------------------------------------------------------------------
# 모델
# -----------------------------------------------------------------------------
def trunk(stage1, x):
    """v4 몸통. 풀링 직전의 요약본 (B, 160, 4, 13)을 돌려준다."""
    return stage1.blocks(stage1.stem(x))


class FocusHead(nn.Module):
    """집중 판정기. 시간 순서를 살려 읽고 손 특징을 함께 본다."""

    def __init__(self, in_channels, freq_bins, hand_dim, width=96, n_classes=8):
        super().__init__()
        # 주파수 4칸을 평균 대신 학습된 가중치로 압축한다 (저음/고음 정보를 살린다).
        self.squeeze = nn.Sequential(
            nn.Conv2d(in_channels, width, (freq_bins, 1), bias=False),
            nn.BatchNorm2d(width), nn.SiLU())
        # 시간축 합성곱. 간격 1칸(약 0.15초), 2칸(약 0.3초)으로 짧고 긴 흐름을 본다.
        self.temporal = nn.ModuleList([
            nn.Sequential(nn.Conv2d(width, width, (1, 3), padding=(0, d), dilation=(1, d),
                                    bias=False),
                          nn.BatchNorm2d(width), nn.SiLU())
            for d in (1, 2)])
        self.attention = nn.Conv2d(width, 1, 1)
        self.dropout = nn.Dropout(0.2)
        self.classify = nn.Linear(width + hand_dim, n_classes)

    def forward(self, z, hand):
        h = self.squeeze(z)                                   # (B, W, 1, 13)
        for layer in self.temporal:
            h = h + layer(h)
        weights = torch.softmax(self.attention(h), dim=-1)    # 시간칸별 중요도
        pooled = (h * weights).sum(dim=-1).flatten(1)         # (B, W)
        return self.classify(self.dropout(torch.cat([pooled, hand], dim=1)))


class CascadeForCount(nn.Module):
    """연산량을 재기 위한 묶음. 2단계를 매번 돌린다고 가정한다(최악의 경우)."""

    def __init__(self, stage1, head, hand_dim):
        super().__init__()
        self.stage1, self.head, self.hand_dim = stage1, head, hand_dim

    def forward(self, x):
        z = trunk(self.stage1, x)
        embedding = self.stage1.pool(z).flatten(1)
        hand = torch.zeros(x.shape[0], self.hand_dim, device=x.device)
        return (self.stage1.sound_head(embedding), self.stage1.azimuth_head(embedding),
                self.head(z, hand))


def load_stage1(config, k):
    model = engine.build_model(config, engine.input_shape_of(config)[0]).to(T.DEVICE)
    state = torch.load(engine.WORK / f"{STAGE1}_fold{k}_best.pt", map_location=T.DEVICE,
                       weights_only=True)
    model.load_state_dict(state)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def make_head(config, stage1):
    shape = engine.input_shape_of(config)
    with torch.inference_mode():
        z = trunk(stage1, torch.zeros(1, *shape, device=T.DEVICE))
    return FocusHead(z.shape[1], z.shape[2], len(HAND_NAMES)).to(T.DEVICE)


# -----------------------------------------------------------------------------
# 학습과 예측
# -----------------------------------------------------------------------------
def hand_batch(hand, row_of, ids):
    return hand[torch.as_tensor([row_of[str(i)] for i in ids], device=T.DEVICE)]


def train_head(k, config, stage1, fit_df, hand, row_of, epochs):
    head = make_head(config, stage1)
    optimizer = torch.optim.AdamW(head.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs,
                                                           eta_min=1e-5)
    criterion = nn.CrossEntropyLoss()
    fit_ds = engine.make_dataset(fit_df, T.train_audio, True, config, "train")
    generator = torch.Generator()
    loader = DataLoader(fit_ds, shuffle=True, generator=generator, **engine.LOADER_OPTS)
    torch.manual_seed(engine.SEED + k)

    for epoch in range(1, epochs + 1):
        generator.manual_seed((engine.SEED + k) * 1000 + epoch)
        head.train()
        stage1.eval()                     # 몸통의 BatchNorm 통계는 v4 그대로 둔다
        loss_sum, correct, count = 0.0, 0, 0
        for batch in loader:
            x = batch["features"].to(T.DEVICE, non_blocking=True)
            target = batch["class_idx"].to(T.DEVICE, non_blocking=True)
            with torch.no_grad():
                z = trunk(stage1, x)
            logits = head(z, hand_batch(hand, row_of, batch["id"]))
            loss = criterion(logits, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(x)
            correct += int((logits.argmax(1) == target).sum())
            count += len(x)
        scheduler.step()
        log(f"  [fold {k}] epoch {epoch:02d}/{epochs}  loss={loss_sum / count:.4f}  "
            f"학습 정확도={correct / count * 100:.1f}%")
    return head


def predict_fold(config, stage1, head, val_df, hand, row_of):
    """1단계(v4)와 2단계(판정기) 확률을 둘 다 Mirror TTA로 낸다."""
    loader = DataLoader(engine.make_dataset(val_df, T.train_audio, False, config, "train"),
                        shuffle=False, **engine.LOADER_OPTS)
    head.eval()
    s1c, s1a, s2c = [], [], []
    with torch.inference_mode():
        for batch in loader:
            x = batch["features"].to(T.DEVICE)
            h = hand_batch(hand, row_of, batch["id"])
            z1, z2 = trunk(stage1, x), trunk(stage1, engine.mirror_features(x))
            e1, e2 = stage1.pool(z1).flatten(1), stage1.pool(z2).flatten(1)
            c = (torch.softmax(stage1.sound_head(e1), -1)
                 + torch.softmax(stage1.sound_head(e2), -1)) / 2
            a = (torch.softmax(stage1.azimuth_head(e1), -1)
                 + torch.softmax(stage1.azimuth_head(e2), -1)[:, T.MIRROR_IDX]) / 2
            # 손 특징은 좌우 평균(모노)에서 뽑아 좌우반전에 변하지 않는다.
            s2 = (torch.softmax(head(z1, h), -1) + torch.softmax(head(z2, h), -1)) / 2
            s1c.append(c.cpu().numpy())
            s1a.append(a.cpu().numpy())
            s2c.append(s2.cpu().numpy())
    return np.concatenate(s1c), np.concatenate(s1a), np.concatenate(s2c)


# -----------------------------------------------------------------------------
# 채점
# -----------------------------------------------------------------------------
def combine(s1, s2, threshold, mode):
    out = s1.copy()
    gate = s1.max(1) < threshold
    out[gate] = s2[gate] if mode == "교체" else (s1[gate] + s2[gate]) / 2
    return out


def report(true_class, true_az, fold_idx, S1c, S1a, S2c, mmac_total, parameters):
    names = engine.CLASS_NAMES
    true_class = np.asarray(true_class)
    base = engine.score(true_class, true_az, S1c, S1a)
    base_ok = names[S1c.argmax(1)] == true_class

    log("")
    log("=" * 86)
    log(f"  2단계 판정 결과 — 로컬 OOF {len(true_class)}개")
    log("=" * 86)
    log(f"  1단계 v4 그대로          : joint {base:.4f}   클래스 정확도 {base_ok.mean() * 100:.2f}%")
    alone = names[S2c.argmax(1)] == true_class
    log(f"  판정기 혼자 (참고)       : joint "
        f"{engine.score(true_class, true_az, S2c, S1a):.4f}   클래스 정확도 {alone.mean() * 100:.2f}%")
    log("")
    log(f"  {'확신도 기준':<12}{'방식':<6}{'2단계로':>8}{'고친 수':>8}{'망친 수':>8}"
        f"{'클래스 정확도':>14}{'joint':>9}{'v4 대비':>10}")
    table = {}
    for mode in MODES:
        for t in THRESHOLDS:
            final = combine(S1c, S2c, t, mode)
            ok = names[final.argmax(1)] == true_class
            joint = engine.score(true_class, true_az, final, S1a)
            table[(mode, t)] = joint
            label = "전부" if t > 1 else f"{t:.0%} 미만"
            log(f"  {label:<12}{mode:<6}{int((S1c.max(1) < t).sum()):>8}"
                f"{int((ok & ~base_ok).sum()):>8}{int((~ok & base_ok).sum()):>8}"
                f"{ok.mean() * 100:>13.2f}%{joint:>9.4f}{joint - base:>+10.4f}")
        log("")

    # 공정 점수: 기준을 나머지 4폴드에서 골라 남은 1폴드에 적용한다.
    honest = S1c.copy()
    picks = []
    for k in np.unique(fold_idx):
        other, mine = fold_idx != k, fold_idx == k
        best = max(table, key=lambda o: engine.score(
            true_class[other], true_az[other], combine(S1c[other], S2c[other], *o[::-1]),
            S1a[other]))
        honest[mine] = combine(S1c[mine], S2c[mine], best[1], best[0])
        picks.append(f"fold{k}={'전부' if best[1] > 1 else f'{best[1]:.0%}'}/{best[0]}")
    fair = engine.score(true_class, true_az, honest, S1a)
    fold_fair = [engine.score(true_class[fold_idx == k], true_az[fold_idx == k],
                              honest[fold_idx == k], S1a[fold_idx == k])
                 for k in np.unique(fold_idx)]
    delta = fair - base
    verdict = ("판별 불가 (노이즈 안)" if abs(delta) < engine.NOISE_FLOOR
               else "개선" if delta > 0 else "악화")
    best_key = max(table, key=table.get)

    log(f"  OOF 최고 칸      : {'전부' if best_key[1] > 1 else f'{best_key[1]:.0%} 미만'} / "
        f"{best_key[0]}  -> {table[best_key]:.4f}  (이 칸을 고른 것 자체가 낙관적이다)")
    log(f"  공정 점수        : {fair:.4f}   ({', '.join(picks)})")
    log(f"  v4 대비          : {delta:+.4f}   (노이즈 바닥 {engine.NOISE_FLOOR})")
    log(f"  판정             : {verdict}")
    log(f"  연산량           : {mmac_total:.2f} MMAC (Mirror TTA 포함, 2단계 매번 실행 가정)")
    log("")
    log("  -> " + ("v5로 승격할 만하다. 제출 모드를 붙여 v5 파일로 만든다." if verdict == "개선"
                   else "v5로 승격하지 않는다. 판정기 구조나 입력을 바꿔 다시 시도한다."))

    if not T.FAST_DEV_RUN:
        final = combine(S1c, S2c, best_key[1], best_key[0])
        row = {"exp": EXP_NAME,
               "설명": "v4 몸통 공유 + 시간 합성곱 판정기 + 손 특징 6개, 애매한 것만 재판정",
               "oof": round(fair, 4), "기준": STAGE1, "기준대비": round(delta, 4),
               "판정": verdict,
               "클래스정확도": round(100 * float((names[final.argmax(1)] == true_class).mean()), 2),
               "단일MMAC": round(mmac_total / 2, 2), "총MMAC": round(mmac_total, 2),
               "순전파": 2, "에폭": EPOCHS, "추가채널": "-", "파라미터": parameters,
               "폴드편차": round(max(fold_fair) - min(fold_fair), 4),
               "시각": time.strftime("%Y-%m-%d %H:%M")}
        results = pd.DataFrame([row])
        if engine.RESULTS_PATH.exists():
            previous = pd.read_csv(engine.RESULTS_PATH)
            results = pd.concat([previous[previous["exp"] != EXP_NAME], results],
                                ignore_index=True)
        results.to_csv(engine.RESULTS_PATH, index=False)
        log(f"  results.csv에 '{EXP_NAME}' 기록 (oof 칸 = 공정 점수)")


# -----------------------------------------------------------------------------
def main():
    started = time.time()
    config, _ = engine.resolve_config(STAGE1)
    frame = T.train.reset_index(drop=True)
    if T.FAST_DEV_RUN:
        frame = frame.groupby(["sound_class", "azimuth"], sort=True).head(engine.N_SPLITS)
    fold_of = engine.kfold_split(frame, engine.N_SPLITS, engine.SEED)
    epochs = 1 if T.FAST_DEV_RUN else EPOCHS

    log("")
    log("=" * 86)
    log(f"2단계 판정 실험 [{EXP_NAME}]   {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"  1단계 {STAGE1} 폴드 모델 5개를 얼려서 쓰고, 판정기만 {epochs}에폭 학습한다.")
    log(f"  워커 {engine.LOADER_OPTS.get('num_workers', 0)} / 장치 {T.DEVICE}")
    log("=" * 86)

    # 연산량부터 잰다 (규칙 4)
    probe_stage1 = engine.build_model(config, engine.input_shape_of(config)[0]).to(T.DEVICE)
    probe = CascadeForCount(probe_stage1, make_head(config, probe_stage1),
                            len(HAND_NAMES)).to(T.DEVICE)
    shape = engine.input_shape_of(config)
    single = engine.count_mmac(probe.cpu(), shape)
    mmac_total = single * 2
    log(f"  연산량: 1회 {single:.2f} MMAC x Mirror TTA 2회 = {mmac_total:.2f} MMAC")
    if mmac_total >= engine.MMAC_LIMIT:
        raise SystemExit(f"규정 위반: {mmac_total:.2f} >= {engine.MMAC_LIMIT}")
    parameters = sum(p.numel() for p in probe.parameters())
    del probe, probe_stage1

    raw_hand = hand_features(frame)
    row_of = {str(i): n for n, i in enumerate(frame["id"])}

    true_class, true_az, fold_idx, S1c, S1a, S2c = [], [], [], [], [], []
    for k in range(engine.N_SPLITS):
        val_df = frame[fold_of == k].reset_index(drop=True)
        fit_df = frame[fold_of != k].reset_index(drop=True)
        pred_path = engine.WORK / f"{TAG}_fold{k}_pred.npz"
        if pred_path.exists():
            data = np.load(pred_path, allow_pickle=False)
            s1c, s1a, s2c = data["s1c"], data["s1a"], data["s2c"]
            log(f"\n--- fold {k}: 이미 완료됨, 건너뜀 ---")
        else:
            log(f"\n--- fold {k}: 판정기 학습 {len(fit_df)} / 검증 {len(val_df)} ---")
            hand = torch.from_numpy(normalize(raw_hand, fold_of != k)).to(T.DEVICE)
            stage1 = load_stage1(config, k)
            head = train_head(k, config, stage1, fit_df, hand, row_of, epochs)
            s1c, s1a, s2c = predict_fold(config, stage1, head, val_df, hand, row_of)
            np.savez(pred_path, s1c=s1c, s1a=s1a, s2c=s2c)
            torch.save(head.state_dict(), engine.WORK / f"{TAG}_fold{k}_head.pt")

        if not T.FAST_DEV_RUN:
            # 몸통을 제대로 불러왔는지 확인: 다시 낸 v4 확률이 저장본과 같아야 한다.
            saved = np.load(engine.WORK / f"{STAGE1}_fold{k}_pred.npz", allow_pickle=False)
            gap = float(np.abs(saved["val_class"] - s1c).max())
            log(f"  v4 확률 대조: 저장본과 최대 차이 {gap:.1e}"
                + ("" if gap < 1e-3 else "   [경고] 몸통을 잘못 불러왔을 수 있다"))
        ok1 = (engine.CLASS_NAMES[s1c.argmax(1)] == val_df["sound_class"].to_numpy()).mean()
        ok2 = (engine.CLASS_NAMES[s2c.argmax(1)] == val_df["sound_class"].to_numpy()).mean()
        log(f"  -> fold {k}: 클래스 정확도  v4 {ok1 * 100:.2f}%  /  판정기 혼자 {ok2 * 100:.2f}%")

        true_class += val_df["sound_class"].astype(str).tolist()
        true_az.append(val_df["azimuth"].astype(int).to_numpy())
        fold_idx.append(np.full(len(val_df), k))
        S1c.append(s1c)
        S1a.append(s1a)
        S2c.append(s2c)

    report(true_class, np.concatenate(true_az), np.concatenate(fold_idx),
           np.concatenate(S1c), np.concatenate(S1a), np.concatenate(S2c), mmac_total, parameters)
    log(f"\n완료. 총 소요 {engine.format_seconds(time.time() - started)}")


if __name__ == "__main__":
    main()
