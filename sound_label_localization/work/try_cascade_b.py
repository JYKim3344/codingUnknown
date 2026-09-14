# ==============================================================================
#  2단계 판정 실험 B안  —  v4와 "다른 눈"을 가진 모델을 따로 학습한다
#  로컬 공정 점수 0.8154 (v4 +0.0408, 노이즈의 3배) -> v5로 승격. 실행은 v5_ensemble.py
# ==============================================================================
"""
[파일 역할]
    B안 실험. **▶ 버튼을 누르면 된다.** (5겹 학습이라 약 15분)

    A안(try_cascade.py)이 실패한 이유는 판정기가 v4의 몸통을 빌려 써서, v4 오답의
    78%를 똑같이 틀렸기 때문이다. 같은 눈으로 다시 보면 같은 실수를 한다.
    B안은 v4와 입력도 구조도 다른 모델을 처음부터 따로 학습한다.

    구조
        소리 -> [v4] ------------------------------> 방향 + 1단계 답 + 확신도
             -> [B: 모노 입력 + 시간 모듈 모델] ----> 2단계 답 (소리 종류만)
        확신도가 기준 미만이면 2단계 답을 쓴다(교체) 또는 둘을 평균한다(평균).
        방향은 언제나 v4 답을 쓴다.

    B 모델이 v4와 다른 점
        ① 입력이 모노 1장이다. 좌우 스펙트로그램의 평균만 본다.
           소리 종류는 방향과 무관하므로 방향 채널(좌우 크기차·시간차)을 뺐다.
           좌우를 뒤집어도 입력이 똑같아서 TTA가 필요 없다 -> 순전파 1회.
        ② 시간 해상도가 2배다. 몸통 마지막 다운샘플을 주파수만 줄이도록 바꿔
           시간축이 13칸(약 0.15초 간격) -> 26칸(약 0.08초 간격)으로 남는다.
        ③ 시간 모듈(TCN): 커널 3칸짜리 시간 합성곱 3층, 간격 1·2·4칸.
           한 번에 약 1.2초 범위의 흐름(박자, 음정 변화)을 본다.
        ④ 어텐션 풀링: 시간 26칸을 똑같이 평균내지 않고 중요한 순간에 가중치를 준다.
           발소리 "탁" 한 번이 평균에 묻히지 않게 한다.
        ⑤ 손 특징 6개를 마지막 판정에 함께 넣는다(연산량 0, 전처리).

    연산량 (주최측 계산법)
        v4 31.37 x 2회(TTA) = 62.74  +  B 1회 약 33  =  약 96 MMAC  (제한 100 미만)
        2단계를 매번 돌린다고 가정하고 센다(최악의 경우).

    공정한 채점
        - 폴드 k의 B는 폴드 k를 본 적 없이 학습하고, 폴드 k로 채점한다.
        - B는 마지막 에폭 가중치를 쓴다(제출 때와 같게). 검증 점수로 에폭을 고르지 않는다.
        - 확신도 기준은 "나머지 4폴드에서 고른 값을 남은 1폴드에 적용"해서 채점한다.
        - 제일 먼저 볼 숫자: v4 오답 중 B도 똑같이 틀린 비율. A안은 78%였다.
          이게 확 낮아야 둘을 합칠 가치가 있다.

[주요 함수/로직]
    to_mono      : 5채널 특징에서 좌우 로그멜(채널 0, 1)을 평균내 1채널로 만든다.
    MonoTCN      : B 모델. v4와 같은 블록의 몸통(시간 2배) -> 주파수 압축
                   -> TCN 3층 -> 어텐션 풀링 -> 손 특징과 합쳐 8개 클래스.
    train_fold   : v4와 같은 증강(시간/주파수 마스킹), AdamW + 코사인, 24에폭.
                   매 에폭 검증 정확도를 찍지만 가중치 선택에는 쓰지 않는다.
    report       : v4 대비 점수표, 같은 오답 비율, 공정 점수, 판정, results.csv 기록.
    run_submit   : v5 제출본. v4 전량 모델(저장본)의 방향 + [v4 확률, B 확률]의 평균으로
                   소리 종류. B는 12,000개 전량으로 새로 학습한다.

[데이터 소스 / 의존성]
    out/cache/ (특징 캐시), out/v4_fold{0..4}_pred.npz (v4 OOF 예측),
    out/handfeat_train.npz, out/handfeat_test.npz (손 특징, 없으면 새로 계산)
    out/v4_full_model.pt (제출용 v4 전량 모델)
    engine.py, gunwoo.py, try_cascade.py(손 특징·결합 함수), torch, numpy, pandas
    출력: out/cascadeB_fold{k}_pred.npz, out/cascadeB_fold{k}_model.pt,
          out/cascadeB_train.log, out/results.csv 에 "v4+cascadeB" 한 줄
          제출: out/v5_submission.csv, out/v5_B_full_model.pt

[알려진 한계]
    - 모노는 좌우 로그멜(로그 스케일)의 평균이다. 파형을 먼저 합친 모노와 완전히 같지는
      않다(캐시를 새로 만들지 않기 위해서). 좌우반전에 변하지 않는 성질은 똑같다.
    - 한쪽에만 크게 들린 작은 소리는 평균에서 묻힐 수 있다.
    - 연산량 여유가 약 4 MMAC뿐이다. B를 더 키우려면 v4 쪽을 줄여야 한다.
    - 어텐션 가중합(약 0.003 MMAC)은 Conv/Linear가 아니라 주최측 계산법에 안 잡힌다.
    - 무엇이 이득을 냈는지는 분리되지 않았다. B는 v4와 다섯 가지(모노, 시간 2배, TCN,
      어텐션, 손 특징)가 한꺼번에 다르다. 채택에는 문제없지만, B를 더 고치려면 하나씩 빼봐야 안다.
    - 5겹 결과에서 확신도 게이트는 거의 의미가 없었다(95% 미만 평균 0.8157, 전부 평균 0.8155).
      그래서 제출은 게이트 없이 모든 샘플에서 평균한다. 사실상 "소리 종류만 두 모델 앙상블"이다.
"""

# =============================================================================
# 여기만 바꾸면 됩니다
# =============================================================================
WORKERS = 4        # v4와 같게 둔다
EPOCHS = 24        # v4와 같다
# =============================================================================

import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("NOTEBOOK_NUM_WORKERS", str(WORKERS))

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
from try_cascade import HAND_NAMES, combine, hand_features, normalize  # noqa: E402

STAGE1 = "v4"
# 아래 넷은 configure()가 정한다. 손 특징을 빼고 재는 실험("cascadeB_nohand")을 위해서다.
USE_HAND = True
HAND_DIM = len(HAND_NAMES)
SEED_OFFSET = 0
B_DATA = STAGE1          # B 학습 데이터 설정 (configure가 정한다)
EXP_NAME = "v4+cascadeB"
TAG = ("smoke_" if T.FAST_DEV_RUN else "") + "cascadeB"
LOG_PATH = engine.WORK / f"{TAG}_train.log"


def configure(use_hand=True, seed_shift=0, b_data=STAGE1):
    """B의 변형을 정한다. 변형마다 이름이 달라 결과 파일이 따로 저장된다.

    use_hand   : False면 손 특징을 뺀다 (이름에 _nohand). 손 특징은 절대값이라 녹음 환경에
                 약하고, 리더보드에서 빼는 쪽이 높았다 (0.72087 -> 0.73580).
    seed_shift : 0이 아니면 학습 시드를 1000 x seed_shift 만큼 옮긴다 (이름에 _s2, _s3 ...).
                 같은 설정으로 다시 학습했을 때 점수가 얼마나 흔들리는지 재는 용도 (try_seed.py).
    b_data     : B의 학습 데이터 설정 이름. "v4"(기본) 또는 "v4+bgmix"(배경음 섞은 복사본을
                 절반 섞어 학습, 이름에 _bgmix). 추론 구조는 같다.
    """
    global USE_HAND, HAND_DIM, EXP_NAME, TAG, LOG_PATH, SEED_OFFSET, B_DATA
    USE_HAND = bool(use_hand)
    HAND_DIM = len(HAND_NAMES) if USE_HAND else 0
    B_DATA = b_data
    suffix = ("" if USE_HAND else "_nohand") + (f"_s{seed_shift + 1}" if seed_shift else "")         + ("_" + b_data.split("+", 1)[1].replace("+", "_") if "+" in b_data else "")
    SEED_OFFSET = 1000 * seed_shift          # 재학습 흔들림 재기용 (try_seed.py)
    EXP_NAME = "v4+cascadeB" + suffix
    TAG = ("smoke_" if T.FAST_DEV_RUN else "") + "cascadeB" + suffix
    LOG_PATH = engine.WORK / f"{TAG}_train.log"


THRESHOLDS = (0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.01)   # 1.01 = 전부 2단계로
MODES = ("교체", "평균")
INPUT_SHAPE = (1, 64, 201)                                    # 모노 1채널


def log(message=""):
    print(message, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def to_mono(features):
    """(B, 5, 64, 201) -> (B, 1, 64, 201). 좌우 로그멜의 평균. 좌우반전에 변하지 않는다."""
    return features[:, :2].mean(dim=1, keepdim=True)


# -----------------------------------------------------------------------------
# B 모델
# -----------------------------------------------------------------------------
class MonoTCN(nn.Module):
    def __init__(self, hand_dim, channels=T.DEFAULT_CHANNELS, width=96,
                 dilations=(1, 2, 4), dropout=0.2):
        super().__init__()
        # v4와 같은 블록. 단 마지막 다운샘플(2,2)을 (2,1)로 바꿔 시간축을 2배로 남긴다.
        strides = tuple(T.DEFAULT_STRIDES[:6]) + ((2, 1), (1, 1))
        self.stem = T.ConvNormActivation(INPUT_SHAPE[0], channels[0], 3, (2, 2))
        self.blocks = nn.Sequential(*[
            T.DepthwiseSeparableBlock(i, o, s)
            for i, o, s in zip(channels[:-1], channels[1:], strides)])
        with torch.no_grad():
            freq_bins = self.blocks(self.stem(torch.zeros(1, *INPUT_SHAPE))).shape[2]
        self.squeeze = nn.Sequential(
            nn.Conv2d(channels[-1], width, (freq_bins, 1), bias=False),
            nn.BatchNorm2d(width), nn.SiLU())
        self.temporal = nn.ModuleList([
            nn.Sequential(nn.Conv2d(width, width, (1, 3), padding=(0, d), dilation=(1, d),
                                    bias=False),
                          nn.BatchNorm2d(width), nn.SiLU())
            for d in dilations])
        self.attention = nn.Conv2d(width, 1, 1)
        self.dropout = nn.Dropout(dropout)
        self.classify = nn.Linear(width + hand_dim, len(T.SOUND_CLASSES))
        self.hand_dim = hand_dim

    def forward(self, x, hand=None):
        if hand is None:                       # 연산량 측정용
            hand = torch.zeros(x.shape[0], self.hand_dim, device=x.device)
        h = self.squeeze(self.blocks(self.stem(x)))           # (B, W, 1, 26)
        for layer in self.temporal:
            h = h + layer(h)
        weights = torch.softmax(self.attention(h), dim=-1)    # 시간칸별 중요도
        pooled = (h * weights).sum(dim=-1).flatten(1)
        return self.classify(self.dropout(torch.cat([pooled, hand], dim=1)))


# -----------------------------------------------------------------------------
# 학습과 예측
# -----------------------------------------------------------------------------
def hand_batch(hand, row_of, ids):
    return hand[torch.as_tensor([row_of[str(i)] for i in ids], device=T.DEVICE)]


def predict(model, loader, hand, row_of):
    model.eval()
    probs = []
    with torch.inference_mode():
        for batch in loader:
            x = to_mono(batch["features"].to(T.DEVICE))
            probs.append(torch.softmax(model(x, hand_batch(hand, row_of, batch["id"])),
                                       -1).cpu().numpy())
    return np.concatenate(probs)


def train_fold(label, seed, config, fit_df, val_df, hand, row_of, epochs, augment=None):
    """val_df가 None이면 검증 없이 학습만 한다(제출용 전량 학습).

    augment가 있으면 학습 때만 모노 입력에 적용한다(try_noise.py의 잡음 증강).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MonoTCN(HAND_DIM).to(T.DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs,
                                                           eta_min=1e-5)
    criterion = nn.CrossEntropyLoss()
    generator = torch.Generator()
    fit_loader = DataLoader(engine.make_dataset(fit_df, T.train_audio, True, config, "train"),
                            shuffle=True, generator=generator, **engine.LOADER_OPTS)
    val_loader = None
    if val_df is not None:
        val_loader = DataLoader(
            engine.make_dataset(val_df, T.train_audio, False, config, "train"),
            shuffle=False, **engine.LOADER_OPTS)
        val_target = np.array([list(T.SOUND_CLASSES).index(c) for c in val_df["sound_class"]])

    for epoch in range(1, epochs + 1):
        generator.manual_seed(seed * 1000 + epoch)
        model.train()
        loss_sum, count = 0.0, 0
        for batch in fit_loader:
            x = to_mono(batch["features"].to(T.DEVICE, non_blocking=True))
            if augment is not None:
                x = augment(x)
            target = batch["class_idx"].to(T.DEVICE, non_blocking=True)
            logits = model(x, hand_batch(hand, row_of, batch["id"]))
            loss = criterion(logits, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(x)
            count += len(x)
        scheduler.step()
        line = f"  [{label}] epoch {epoch:02d}/{epochs}  loss={loss_sum / count:.4f}"
        if val_loader is not None:
            val_acc = (predict(model, val_loader, hand, row_of).argmax(1) == val_target).mean()
            line += f"  검증 정확도={val_acc * 100:.2f}%"
        log(line)
    if val_loader is None:
        return model, None
    return model, predict(model, val_loader, hand, row_of)


# -----------------------------------------------------------------------------
# 채점
# -----------------------------------------------------------------------------
def report(true_class, true_az, fold_idx, S1c, S1a, S2c, mmac_b, mmac_total, parameters):
    names = engine.CLASS_NAMES
    true_class = np.asarray(true_class)
    base = engine.score(true_class, true_az, S1c, S1a)
    p1, p2 = names[S1c.argmax(1)], names[S2c.argmax(1)]
    ok1, ok2 = p1 == true_class, p2 == true_class

    log("")
    log("=" * 86)
    log(f"  B안 결과 — 로컬 OOF {len(true_class)}개")
    log("=" * 86)
    log(f"  1단계 v4 그대로   : joint {base:.4f}   클래스 정확도 {ok1.mean() * 100:.2f}%")
    log(f"  B 혼자 (참고)     : joint {engine.score(true_class, true_az, S2c, S1a):.4f}"
        f"   클래스 정확도 {ok2.mean() * 100:.2f}%  (방향은 v4 답)")
    log("")
    same = int(((p1 == p2) & ~ok1).sum())
    log("  [가장 중요] v4와 다른 눈인가")
    log(f"    v4 오답 {int((~ok1).sum())}개 중 B도 똑같이 틀린 것: {same}개 "
        f"({same / max(int((~ok1).sum()), 1) * 100:.1f}%)   <- A안은 78.4%")
    log(f"    둘 중 하나라도 맞힌 비율(합칠 때의 천장): {(ok1 | ok2).mean() * 100:.2f}%"
        f"   <- A안은 83.76%")
    log("")
    log("  클래스별 정답률  v4 -> B")
    for name in names:
        m = true_class == name
        log(f"    {name:<14} {ok1[m].mean() * 100:5.1f}% -> {ok2[m].mean() * 100:5.1f}%"
            f"  ({(ok2[m].mean() - ok1[m].mean()) * 100:+.1f})")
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
                f"{int((ok & ~ok1).sum()):>8}{int((~ok & ok1).sum()):>8}"
                f"{ok.mean() * 100:>13.2f}%{joint:>9.4f}{joint - base:>+10.4f}")
        log("")

    honest = S1c.copy()
    picks = []
    for k in np.unique(fold_idx):
        other, mine = fold_idx != k, fold_idx == k
        best = max(table, key=lambda o: engine.score(
            true_class[other], true_az[other], combine(S1c[other], S2c[other], o[1], o[0]),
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
    log(f"  연산량           : v4 TTA 2회 + B 1회 = {mmac_total:.2f} MMAC "
        f"(제한 {engine.MMAC_LIMIT} 미만, 여유 {engine.MMAC_LIMIT - mmac_total:.2f})")
    log("")
    log("  -> " + ("v5로 승격할 만하다. 제출 모드를 붙여 v5 파일로 만든다." if verdict == "개선"
                   else "v5로 승격하지 않는다."))

    if not T.FAST_DEV_RUN:
        final = combine(S1c, S2c, best_key[1], best_key[0])
        row = {"exp": EXP_NAME,
               "설명": "v4 + 모노 입력 TCN 모델(따로 학습)로 애매한 것만 재판정"
                       + ("" if USE_HAND else " (손 특징 없음)"),
               "oof": round(fair, 4), "기준": STAGE1, "기준대비": round(delta, 4),
               "판정": verdict,
               "클래스정확도": round(100 * float((names[final.argmax(1)] == true_class).mean()), 2),
               "단일MMAC": round(mmac_b, 2), "총MMAC": round(mmac_total, 2),
               "순전파": 3, "에폭": EPOCHS, "추가채널": "-", "파라미터": parameters,
               "폴드편차": round(max(fold_fair) - min(fold_fair), 4),
               "시각": time.strftime("%Y-%m-%d %H:%M")}
        results = pd.DataFrame([row])
        if engine.RESULTS_PATH.exists():
            previous = pd.read_csv(engine.RESULTS_PATH)
            results = pd.concat([previous[previous["exp"] != EXP_NAME], results],
                                ignore_index=True)
        results.to_csv(engine.RESULTS_PATH, index=False)
        log(f"  results.csv에 '{EXP_NAME}' 기록 (oof 칸 = 공정 점수, 단일MMAC 칸 = B만)")


# -----------------------------------------------------------------------------
def main(use_hand=True, seed_shift=0, b_data=STAGE1):
    configure(use_hand, seed_shift, b_data)
    started = time.time()
    config, _ = engine.resolve_config(B_DATA)       # B 학습 데이터 (1단계 v4 예측은 저장본을 읽는다)
    frame = T.train.reset_index(drop=True)
    if T.FAST_DEV_RUN:
        frame = frame.groupby(["sound_class", "azimuth"], sort=True).head(engine.N_SPLITS)
    fold_of = engine.kfold_split(frame, engine.N_SPLITS, engine.SEED)
    epochs = 1 if T.FAST_DEV_RUN else EPOCHS

    log("")
    log("=" * 86)
    log(f"B안 실험 [{EXP_NAME}]   {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"  모노 입력 + TCN 모델을 5겹으로 {epochs}에폭씩 학습한다. v4는 저장된 예측을 쓴다.")
    log(f"  워커 {engine.LOADER_OPTS.get('num_workers', 0)} / 장치 {T.DEVICE}")
    log("=" * 86)

    probe = MonoTCN(HAND_DIM)
    mmac_b = engine.count_mmac(probe, INPUT_SHAPE)
    mmac_v4 = 2 * engine.count_mmac(engine.build_model(config, 5), engine.input_shape_of(config))
    parameters = sum(p.numel() for p in probe.parameters())
    log(f"  연산량: v4 {mmac_v4:.2f} (TTA 2회) + B {mmac_b:.2f} (1회) = "
        f"{mmac_v4 + mmac_b:.2f} MMAC   B 파라미터 {parameters:,}")
    if mmac_v4 + mmac_b >= engine.MMAC_LIMIT:
        raise SystemExit(f"규정 위반: {mmac_v4 + mmac_b:.2f} >= {engine.MMAC_LIMIT}")
    del probe

    raw_hand = hand_features(frame)
    row_of = {str(i): n for n, i in enumerate(frame["id"])}

    true_class, true_az, fold_idx, S1c, S1a, S2c = [], [], [], [], [], []
    for k in range(engine.N_SPLITS):
        val_df = frame[fold_of == k].reset_index(drop=True)
        fit_df = frame[fold_of != k].reset_index(drop=True)
        pred_path = engine.WORK / f"{TAG}_fold{k}_pred.npz"
        if pred_path.exists():
            s2c = np.load(pred_path, allow_pickle=False)["s2c"]
            log(f"\n--- fold {k}: 이미 완료됨, 건너뜀 ---")
        else:
            log(f"\n--- fold {k}: 학습 {len(fit_df)} / 검증 {len(val_df)} ---")
            hand = torch.from_numpy(normalize(raw_hand, fold_of != k)[:, :HAND_DIM]).to(T.DEVICE)
            model, s2c = train_fold(f"fold {k}", engine.SEED + k + SEED_OFFSET, config, fit_df, val_df,
                                    hand, row_of, epochs)
            np.savez(pred_path, s2c=s2c)
            torch.save(model.state_dict(), engine.WORK / f"{TAG}_fold{k}_model.pt")

        if T.FAST_DEV_RUN:
            # 동작 확인용: v4 예측 저장본은 전체 폴드 기준이라 짝이 안 맞는다. 균등 확률로 대신한다.
            s1c = np.full_like(s2c, 1 / s2c.shape[1])
            s1a = np.full((len(val_df), len(T.AZIMUTHS)), 1 / len(T.AZIMUTHS))
        else:
            saved = np.load(engine.WORK / f"{STAGE1}_fold{k}_pred.npz", allow_pickle=False)
            s1c, s1a = saved["val_class"], saved["val_az"]
        truth = val_df["sound_class"].to_numpy()
        log(f"  -> fold {k}: 클래스 정확도  v4 "
            f"{(engine.CLASS_NAMES[s1c.argmax(1)] == truth).mean() * 100:.2f}%  /  B "
            f"{(engine.CLASS_NAMES[s2c.argmax(1)] == truth).mean() * 100:.2f}%")

        true_class += val_df["sound_class"].astype(str).tolist()
        true_az.append(val_df["azimuth"].astype(int).to_numpy())
        fold_idx.append(np.full(len(val_df), k))
        S1c.append(s1c)
        S1a.append(s1a)
        S2c.append(s2c)

    report(true_class, np.concatenate(true_az), np.concatenate(fold_idx),
           np.concatenate(S1c), np.concatenate(S1a), np.concatenate(S2c), mmac_b, mmac_v4 + mmac_b, parameters)
    log(f"\n완료. 총 소요 {engine.format_seconds(time.time() - started)}")


# -----------------------------------------------------------------------------
# 제출 (v5)
# -----------------------------------------------------------------------------
# 5겹 결과에서 "95% 미만/평균"(0.8157)과 "전부/평균"(0.8155)은 차이가 없었다.
# 더 단순한 쪽을 쓴다: 확신도와 상관없이 모든 샘플에서 두 모델의 확률을 평균한다.
SUBMIT_THRESHOLD = 1.01
SUBMIT_MODE = "평균"


def run_submit(name="v5", use_hand=True, augment=None, stage1=STAGE1, reuse_b=None,
               seed=None, b_data=STAGE1):
    """1단계 전량 모델(저장본) + B 전량 학습 -> 테스트 5,000개 제출본.

    augment : B 학습 때 적용할 증강 (try_noise.FeatureNoise = 잡음 증강).
    stage1  : 1단계 모델의 실험 이름. "v4" 또는 "v4+noise"(잡음 증강 v4).
              out/{이름}_full_model.pt 를 읽는다 (engine의 submit 모드가 만든 것).
    reuse_b : B 가중치 파일 경로. 있으면 B를 새로 학습하지 않고 그대로 쓴다.
              두 제출본이 1단계만 다르게 하려고 쓴다.
    """
    configure(use_hand, b_data=b_data)
    started = time.time()
    config, _ = engine.resolve_config(stage1)       # 1단계 모델용
    b_config, _ = engine.resolve_config(b_data)     # B 학습 데이터 설정 ("v4" 또는 "v4+bgmix")
    stage1_tag = stage1.replace("+", "_")
    prefix = ("smoke_" if T.FAST_DEV_RUN else "") + name
    train = T.train.reset_index(drop=True)
    if T.FAST_DEV_RUN:
        train = train.groupby(["sound_class", "azimuth"], sort=True).head(2)
    test = T.test_run.reset_index(drop=True)
    epochs = 1 if T.FAST_DEV_RUN else EPOCHS

    log("")
    log("=" * 86)
    log(f"{name} 제출본 만들기   {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"  방향       : {stage1} 전량 모델 (Mirror TTA)")
    log(f"  소리 종류  : v4 확률과 B 확률의 평균 (모든 샘플)")
    if reuse_b is not None and Path(reuse_b).exists():
        log(f"  B          : 저장된 {Path(reuse_b).name} 재사용 (새로 학습 안 함)")
    else:
        log(f"  B 학습     : {len(train)}개 전량, {epochs}에폭, 마지막 가중치, "
            f"손 특징 {'사용' if USE_HAND else '안 씀'}, "
            f"잡음 증강 {'사용' if augment is not None else '안 씀'}, 학습 데이터 {b_data}")
    log("=" * 86)

    # 1) 1단계: 이미 학습된 v4 전량 모델로 테스트 확률을 낸다.
    v4_path = engine.WORK / f"{stage1_tag}_full_model.pt"
    smoke_path = engine.WORK / f"smoke_{stage1_tag}_full_model.pt"
    if T.FAST_DEV_RUN and smoke_path.exists():       # 동작 확인용으로 만든 모델
        v4_path = smoke_path
    if not v4_path.exists():
        raise SystemExit(f"{v4_path.name}이 없다. engine.run('{stage1}', mode='submit')을 먼저 돌려라.")
    stage1 = engine.build_model(config, engine.input_shape_of(config)[0]).to(T.DEVICE)
    stage1.load_state_dict(torch.load(v4_path, map_location=T.DEVICE, weights_only=True))
    test_loader = DataLoader(engine.make_dataset(test, T.test_audio, False, config, "test"),
                             shuffle=False, **engine.LOADER_OPTS)
    s1c, s1a = engine.predict(stage1, test_loader, True)
    old = engine.WORK / f"{('smoke_' if T.FAST_DEV_RUN else '')}{stage1_tag}_submission.csv"
    if old.exists():
        # 모델을 제대로 불러왔는지 확인: 같은 모델로 만든 1단계 제출본과 답이 같아야 한다.
        previous = pd.read_csv(old)
        same = (previous["sound_class"].to_numpy() == engine.CLASS_NAMES[s1c.argmax(1)]).mean()
        log(f"  1단계 대조: {old.name}과 소리 종류 일치율 {same * 100:.2f}%"
            + ("" if same > 0.999 else "   [경고] v4 모델을 잘못 불러왔을 수 있다"))

    # 2) 손 특징: 기준(평균/표준편차)은 학습 데이터로만 잡는다.
    raw_train, raw_test = hand_features(train, "train"), hand_features(test, "test")
    both = normalize(np.vstack([raw_train, raw_test]),
                     np.r_[np.ones(len(train), bool), np.zeros(len(test), bool)])[:, :HAND_DIM]
    hand_train = torch.from_numpy(both[:len(train)]).to(T.DEVICE)
    hand_test = torch.from_numpy(both[len(train):]).to(T.DEVICE)
    train_rows = {str(i): n for n, i in enumerate(train["id"])}
    test_rows = {str(i): n for n, i in enumerate(test["id"])}

    # 3) 2단계: B를 전량으로 학습하고 테스트 확률을 낸다 (저장된 B가 있으면 재사용).
    if reuse_b is not None and Path(reuse_b).exists():
        model = MonoTCN(HAND_DIM).to(T.DEVICE)
        model.load_state_dict(torch.load(reuse_b, map_location=T.DEVICE, weights_only=True))
        log(f"  B          : 저장된 {Path(reuse_b).name} 재사용 (새로 학습 안 함)")
    else:
        model, _ = train_fold("전량", engine.SEED if seed is None else seed, b_config, train,
                              None, hand_train,
                              train_rows, epochs, augment=augment)
    torch.save(model.state_dict(), engine.WORK / f"{prefix}_B_full_model.pt")
    s2c = predict(model, test_loader, hand_test, test_rows)

    # 4) 합치기
    final = combine(s1c, s2c, SUBMIT_THRESHOLD, SUBMIT_MODE)
    submission = pd.DataFrame({
        "id": test["id"].astype(str).tolist(),
        "sound_class": engine.CLASS_NAMES[final.argmax(1)],
        "azimuth": engine.AZ[s1a.argmax(1)].astype(int)})
    reference = T.sample.set_index(T.sample["id"].astype(str)).loc[
        submission["id"]].reset_index(drop=True)
    assert submission.columns.tolist() == ["id", "sound_class", "azimuth"]
    assert submission["id"].tolist() == reference["id"].astype(str).tolist()
    assert submission["id"].is_unique and not submission.isna().any().any()
    assert set(submission["sound_class"]).issubset(set(T.SOUND_CLASSES))
    assert set(submission["azimuth"].tolist()).issubset(set(int(a) for a in engine.AZ))

    out = engine.WORK / f"{prefix}_submission.csv"
    submission.to_csv(out, index=False)
    changed = (engine.CLASS_NAMES[s1c.argmax(1)] != submission["sound_class"].to_numpy()).mean()
    log("")
    log(f"  v4 답에서 소리 종류가 바뀐 비율: {changed * 100:.1f}%  "
        f"(5겹 검증에서는 13.2%였다)")
    log(f"  제출 파일 : {out}  ({len(submission)}행)")
    log(f"완료. 총 소요 {engine.format_seconds(time.time() - started)}")


if __name__ == "__main__":
    main()
