# ==============================================================================
#  요소 유효성 검증 — ① 교차검증 방식 지식증류   ② GCC-PHAT 방향 채널
#  ▶ 버튼을 누르면 된다. 전부 약 1시간 (fold 0 한 조각: 학습 9,600 / 채점 2,400)
#  oof_v8_v9.py와 동시에 돌리지 말 것 (GPU를 나눠 써서 둘 다 느려진다)
#  결과 (9/15)  둘 다 탈락. 대조 v9 0.8335 / GCC 0.8330 / 교차검증 증류 0.8027 (선생이 학생보다 약함)
# ==============================================================================
"""
[파일 역할]
    다음 두 요소가 v9 구성에서 점수를 올리는지 한 조각(fold 0)으로 확인한다.
    비교는 전부 이 파일 안에서 같은 시드·같은 데이터 순서로 학습한 것끼리 한다(바뀐 것은 한 가지뿐).

    ① 교차검증 방식 지식증류 (OOF KD)
       지금 v8·v9의 증류는 선생이 "이미 본" 학습 데이터에 답을 달아서, 선생 답이 정답과 100% 같았다.
       여기서는 선생이 "처음 보는" 데이터에 단 답(OOF)으로 학생을 가르친다.
       - 채점 조각(fold 0)이 새지 않게, 학습용 9,600개 안에서 다시 4조각으로 나눠 선생을 만든다.
         선생은 fold 0을 한 번도 보지 않는다.
       - 선생 = v9 구성과 같은 모델들(24에폭): 소리 종류 = B + v4 업그레이드 평균, 방향 = v4 업그레이드 + 방향 전용 평균
       - 학생 = v9의 세 모델(48에폭). 손실 = 정답 0.5 + 선생 답 0.5 (온도 2). 방향도 선생 답을 배운다.
         좌우 뒤집기 증강 때는 선생의 방향 답도 좌우를 뒤집어 맞춘다.

    ② GCC-PHAT 방향 채널
       좌우 소리의 도착시간 차를 프레임마다 직접 계산한 그림(지연 -31~+31 샘플, 시간 201칸)을
       5채널 입력 뒤에 6번째 채널로 붙인다. 방향 전용 모델에만 넣는다(연산량 여유 때문).
       좌우 뒤집기 때는 지연 축을 뒤집는다(도착시간 차의 부호가 바뀜).

    실험 이름 (EXPERIMENTS에 적힌 순서대로. 끝난 것은 저장된 결과를 쓴다)
      dir5        대조: 방향 전용(폭 0.95, 5채널), 48에폭
      dir_gcc     ② 방향 전용 + GCC-PHAT 채널
      dir_kd      ① 방향 전용 + OOF 선생의 방향 답
      dir_gcc_kd  ①+② 둘 다
      b_inkd      대조: 학생 B, 지금 방식 증류 (선생 B 3개가 이미 본 데이터에 단 답)
      b_oofkd     ① 학생 B, OOF 선생 답
      up          대조: v4 업그레이드, 48에폭
      up_kd       ① v4 업그레이드 + OOF 선생 답 (종류·방향 둘 다)

    판정 (한 조각이라 흔들림이 크다): v9 구성 점수가 대조보다 +0.010 이상이면 유망.

[주요 함수/로직]
    build_gcc_cache : 학습 음원에서 GCC-PHAT 채널을 계산해 캐시로 저장 (처음 한 번, 약 2분)
    VerifyDataset   : engine.AudioDataset과 같은 증강(같은 난수 순서) + GCC 채널 + 선생 답
    train_model     : 공통 학습 (B / 방향 전용 / v4 업그레이드, 증류 선택)
    oof_teachers    : 학습용 9,600개를 4조각으로 나눠 선생 OOF 답을 만든다 (fold 0은 안 봄)
    report          : 요소별 점수와 v9 구성 점수 비교 -> 로그 + out/verify_results.csv

[데이터 소스 / 의존성]
    engine.py(캐시·폴드·채점), gunwoo.py(음원·특징·손실), try_quick.py(V4Up), try_cascade_b.py(MonoTCN)
    out/cache/ (5채널 특징 캐시), out/cascadeB_nohand_fold0_model.pt, out/quick_teacher_1017.pt,
    out/quick_teacher_2017.pt (지금 방식 증류의 선생 B 3개)
    출력: out/verify_{이름}_pred.npz, out/verify_teacher_oof.npz, out/cache/gcc_train.npy,
          out/verify_train.log, out/verify_results.csv

[알려진 한계]
    - 한 조각(2,400개) 결과라 흔들림이 크다. 유망하면 5-fold나 리더보드로 다시 확인한다.
    - 선생은 7,200개로 24에폭 학습한 것이라, 12,000개로 만들 실제 제출용 선생보다 약하다.
      효과가 있다면 실제로는 조금 더 클 수 있다.
    - GCC-PHAT은 소리가 없는 프레임에서 값이 불안정하다(무의미한 지연). 모델이 무시하길 기대한다.
    - 시간·주파수 가리기가 GCC 채널에도 같이 적용된다(주파수 가리기 = 지연 칸 가리기).
"""

# =============================================================================
# 여기만 바꾸면 됩니다
# =============================================================================
EXPERIMENTS = ["dir5", "dir_gcc", "b_inkd", "up", "b_oofkd", "dir_kd", "up_kd", "dir_gcc_kd"]
WORKERS = 4
EPOCHS = 48              # 학생·대조 모델 (v9와 같다)
TEACHER_EPOCHS = 24      # OOF 선생
INNER_FOLDS = 4          # 학습용 9,600개를 몇 조각으로 나눠 선생을 만들지
DISTILL_T = 2.0
DISTILL_WEIGHT = 0.5
GCC_LAGS = 31            # 지연 -31 ~ +31 샘플 (사람 머리 크기의 도착시간 차는 약 ±11 샘플)
# =============================================================================

import os

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ["NOTEBOOK_NUM_WORKERS"] = str(WORKERS)

import random  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

import engine  # noqa: E402
import gunwoo as T  # noqa: E402
import try_cascade_b as B  # noqa: E402
import try_quick as Q  # noqa: E402

PREFIX = "smoke_" if T.FAST_DEV_RUN else ""
LOG_PATH = engine.WORK / f"{PREFIX}verify_train.log"
SEED = engine.SEED                      # fold 0 = 시드 17 (빠른 선별과 같은 관례)
SLIM = tuple(int(round(c * 0.95)) for c in T.DEFAULT_CHANNELS)
CLASS_INDEX = {name: i for i, name in enumerate(T.SOUND_CLASSES)}
AZ_INDEX = {a: i for i, a in enumerate(T.AZIMUTHS)}
MIRROR = torch.as_tensor(T.MIRROR_IDX)
GCC_ROWS = 2 * GCC_LAGS + 1             # 63칸 + 빈칸 1 = 64 (로그멜 64칸과 크기를 맞춘다)
KINDS = {"dir5": "dir", "dir_gcc": "dir", "dir_kd": "dir", "dir_gcc_kd": "dir",
         "b_inkd": "b", "b_oofkd": "b", "up": "up", "up_kd": "up"}


def log(message=""):
    print(message, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as handle:
        handle.write(message + "\n")


# -----------------------------------------------------------------------------
# ② GCC-PHAT 채널
# -----------------------------------------------------------------------------
def gcc_phat(waveform):
    """(2, 32000) 파형 -> (64, 201). 행 r = 지연 r-31 샘플, 마지막 행은 0."""
    cfg = T.DEFAULT_FEATURE_CONFIG
    window = torch.hann_window(int(cfg["win_length"]))
    spectra = torch.stft(waveform, n_fft=int(cfg["n_fft"]), hop_length=int(cfg["hop_length"]),
                         win_length=int(cfg["win_length"]), window=window, center=True,
                         pad_mode="reflect", return_complex=True)
    cross = spectra[0] * spectra[1].conj()
    phat = cross / cross.abs().clamp_min(1e-8)
    gcc = torch.fft.irfft(phat, n=int(cfg["n_fft"]), dim=0)          # (512 지연, 201)
    lags = torch.cat([gcc[-GCC_LAGS:], gcc[:GCC_LAGS + 1]], dim=0)    # -31..+31
    return torch.cat([lags, torch.zeros(1, lags.shape[1])], dim=0).float()


def mirror_gcc(g):
    """좌우를 바꾸면 도착시간 차의 부호가 바뀐다 -> 지연 축(앞 63칸)을 뒤집는다."""
    out = g.clone()
    out[:GCC_ROWS] = g[:GCC_ROWS].flip(0)
    return out


def gcc_files():
    return (engine.CACHE_DIR / f"{PREFIX}gcc_train.npy",
            engine.CACHE_DIR / f"{PREFIX}gcc_train_ids.npy")


def build_gcc_cache(frame):
    array_path, ids_path = gcc_files()
    if array_path.exists() and ids_path.exists():
        return
    log(f"\n--- GCC-PHAT 채널 계산: 학습 음원 {len(frame):,}개 (처음 한 번) ---")
    started = time.time()
    cfg = T.DEFAULT_FEATURE_CONFIG
    samples = int(round(int(cfg["sample_rate"]) * float(cfg["clip_seconds"])))
    tmp = array_path.with_suffix(".tmp.npy")
    array = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16,
                                      shape=(len(frame), 64, samples // int(cfg["hop_length"]) + 1))
    for n, row in enumerate(frame.itertuples(index=False)):
        waveform, rate = T.load_audio(T.train_audio / str(row.filename))
        waveform = T.prepare_waveform(waveform, rate, int(cfg["sample_rate"]), samples)
        array[n] = gcc_phat(waveform).numpy().astype(np.float16)
        if (n + 1) % 3000 == 0:
            log(f"    {n + 1:,}/{len(frame):,}  ({time.time() - started:.0f}초)")
    array.flush()
    del array
    os.replace(tmp, array_path)
    np.save(ids_path, frame["id"].astype(str).to_numpy(dtype="U32"))
    log(f"  완료 ({time.time() - started:.0f}초)")


def load_gcc():
    array_path, ids_path = gcc_files()
    ids = np.load(ids_path, allow_pickle=False)
    return {"path": str(array_path), "row_of": {str(v): i for i, v in enumerate(ids)}}


# -----------------------------------------------------------------------------
# 데이터셋 — engine.AudioDataset(캐시 사용 경로)과 같은 증강, 같은 난수 순서
# -----------------------------------------------------------------------------
class VerifyDataset(Dataset):
    def __init__(self, frame, augment, cache, gcc=None, teacher=None):
        self.ids = frame["id"].astype(str).tolist()
        self.cls = [CLASS_INDEX[c] for c in frame["sound_class"].astype(str)]
        self.az = frame["azimuth"].astype(int).tolist()
        self.augment = bool(augment)
        self.cache, self.gcc, self.teacher = cache, gcc, teacher
        self._array = None
        self._gcc = None

    def __len__(self):
        return len(self.ids)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_array"] = None
        state["_gcc"] = None
        return state

    def __getitem__(self, index):
        clip = self.ids[index]
        swap = self.augment and random.random() < 0.5
        if self._array is None:
            self._array = np.load(self.cache["path"], mmap_mode="r")
        x = torch.from_numpy(np.array(self._array[self.cache["row_of"][clip]], dtype=np.float32))
        if swap:
            x = engine.mirror_one(x)
        if self.gcc is not None:
            if self._gcc is None:
                self._gcc = np.load(self.gcc["path"], mmap_mode="r")
            g = torch.from_numpy(np.array(self._gcc[self.gcc["row_of"][clip]], dtype=np.float32))
            x = torch.cat([x, (mirror_gcc(g) if swap else g)[None]], dim=0)
        azimuth = -self.az[index] if swap else self.az[index]
        if self.augment:
            x = T.apply_time_frequency_mask(x)
        item = {"features": x, "class_idx": self.cls[index],
                "azimuth_idx": AZ_INDEX[azimuth], "id": clip}
        if self.teacher is not None:
            t_az = torch.from_numpy(self.teacher["a"][index]).float()
            item["t_class"] = torch.from_numpy(self.teacher["c"][index]).float()
            item["t_az"] = t_az[MIRROR] if swap else t_az
        return item


def config_v4():
    return engine.resolve_config("v4")[0]


# -----------------------------------------------------------------------------
# 모델과 학습
# -----------------------------------------------------------------------------
def build(kind, gcc=False):
    if kind == "b":
        return B.MonoTCN(0)
    if kind == "up":
        return Q.V4Up()
    return engine.SpatialCNN(6 if gcc else 5, SLIM, 1, None)


def kd_loss(logits, teacher_prob):
    soft = F.softmax(torch.log(teacher_prob + 1e-8) / DISTILL_T, dim=-1)
    return F.kl_div(F.log_softmax(logits / DISTILL_T, dim=-1), soft,
                    reduction="batchmean") * DISTILL_T ** 2


def blend(hard, logits, teacher_prob, use_kd):
    if not use_kd:
        return hard
    return (1 - DISTILL_WEIGHT) * hard + DISTILL_WEIGHT * kd_loss(logits, teacher_prob)


def train_model(label, kind, fit_df, epochs, seed, gcc=None, teacher=None):
    """teacher가 있으면 증류한다. b는 종류만, dir은 방향만, up은 둘 다 선생 답을 배운다."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = build(kind, gcc is not None).to(T.DEVICE)
    generator = torch.Generator()
    loader = DataLoader(VerifyDataset(fit_df, True, CACHE, gcc, teacher), shuffle=True,
                        generator=generator, **engine.LOADER_OPTS)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    ce = nn.CrossEntropyLoss()
    az_loss = T.SoftAzimuthCELoss(azimuths=T.AZIMUTHS, sigma=1.2)
    use_kd = teacher is not None
    for epoch in range(1, epochs + 1):
        generator.manual_seed(seed * 1000 + epoch)
        model.train()
        total, count = 0.0, 0
        for batch in loader:
            x = batch["features"].to(T.DEVICE, non_blocking=True)
            yc = batch["class_idx"].to(T.DEVICE, non_blocking=True)
            ya = batch["azimuth_idx"].to(T.DEVICE, non_blocking=True)
            tc = batch["t_class"].to(T.DEVICE) if use_kd else None
            ta = batch["t_az"].to(T.DEVICE) if use_kd else None
            if kind == "b":
                c = model(B.to_mono(x))
                loss = blend(ce(c, yc), c, tc, use_kd)
            elif kind == "dir":
                _, a = model(x)
                loss = blend(az_loss(a, ya), a, ta, use_kd)
            else:
                c, a = model(x)
                loss = blend(ce(c, yc), c, tc, use_kd) + blend(az_loss(a, ya), a, ta, use_kd)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach()) * len(x)
            count += len(x)
        scheduler.step()
        if epoch % 12 == 0 or epoch == epochs:
            log(f"  [{label}] epoch {epoch:02d}/{epochs}  loss={total / count:.4f}")
    return model


def predict(model, kind, frame, gcc=None):
    """(종류 확률 또는 None, 방향 확률 또는 None). 증강·TTA 없음."""
    loader = DataLoader(VerifyDataset(frame, False, CACHE, gcc), shuffle=False, **engine.LOADER_OPTS)
    model.eval()
    cs, azs = [], []
    with torch.inference_mode():
        for batch in loader:
            x = batch["features"].to(T.DEVICE)
            if kind == "b":
                cs.append(torch.softmax(model(B.to_mono(x)), -1).cpu().numpy())
            else:
                c, a = model(x)
                cs.append(torch.softmax(c, -1).cpu().numpy())
                azs.append(torch.softmax(a, -1).cpu().numpy())
    return (np.concatenate(cs) if kind != "dir" else None,
            np.concatenate(azs) if kind != "b" else None)


# -----------------------------------------------------------------------------
# 선생 답
# -----------------------------------------------------------------------------
def insample_teacher(fit_df):
    """지금 v8·v9 방식: 선생 B 3개(이미 이 9,600개로 학습)의 평균 답. 빠른 선별 때 저장한 모델."""
    names = ["cascadeB_nohand_fold0_model.pt", "quick_teacher_1017.pt", "quick_teacher_2017.pt"]
    probs = []
    for name in names:
        path = engine.WORK / name
        if T.FAST_DEV_RUN or not path.exists():
            model = train_model(f"선생 {name}", "b", fit_df, 1 if T.FAST_DEV_RUN else TEACHER_EPOCHS,
                                SEED + len(probs))
        else:
            model = B.MonoTCN(0).to(T.DEVICE)
            model.load_state_dict(torch.load(path, map_location=T.DEVICE, weights_only=True))
        probs.append(predict(model, "b", fit_df)[0])
    c = np.mean(probs, axis=0)
    return {"c": c, "a": np.full((len(fit_df), len(T.AZIMUTHS)), 1 / len(T.AZIMUTHS))}


def oof_teachers(fit_df):
    """fit_df를 INNER_FOLDS조각으로 나눠, 조각마다 나머지로 학습한 선생이 답을 단다 (fold 0은 안 봄)."""
    path = engine.WORK / f"{PREFIX}verify_teacher_oof.npz"
    if path.exists():
        data = np.load(path, allow_pickle=False)
        if list(data["ids"]) == fit_df["id"].astype(str).tolist():
            log("\n--- OOF 선생 답: 저장본 사용 ---")
            return {"c": data["c"], "a": data["a"]}
    epochs = 1 if T.FAST_DEV_RUN else TEACHER_EPOCHS
    inner = engine.kfold_split(fit_df, INNER_FOLDS, SEED)
    c = np.zeros((len(fit_df), len(T.SOUND_CLASSES)), dtype=np.float32)
    a = np.zeros((len(fit_df), len(T.AZIMUTHS)), dtype=np.float32)
    for j in range(INNER_FOLDS):
        started = time.time()
        tr = fit_df[inner != j].reset_index(drop=True)
        va = fit_df[inner == j].reset_index(drop=True)
        log(f"\n--- OOF 선생 {j + 1}/{INNER_FOLDS}: 학습 {len(tr):,} / 답 달기 {len(va):,} ---")
        b = train_model(f"선생 B {j}", "b", tr, epochs, SEED + 100 + j)
        up = train_model(f"선생 v4 업그레이드 {j}", "up", tr, epochs, SEED + 200 + j)
        d = train_model(f"선생 방향 전용 {j}", "dir", tr, epochs, SEED + 300 + j)
        bc, _ = predict(b, "b", va)
        upc, upa = predict(up, "up", va)
        _, da = predict(d, "dir", va)
        c[inner == j] = (bc + upc) / 2
        a[inner == j] = (upa + da) / 2
        log(f"  선생 {j + 1} 소요 {engine.format_seconds(time.time() - started)}")
    np.savez(path, c=c, a=a, ids=fit_df["id"].astype(str).to_numpy(dtype="U32"))
    return {"c": c, "a": a}


# -----------------------------------------------------------------------------
# 채점과 보고
# -----------------------------------------------------------------------------
def measures(val_df, c, a):
    tc = val_df["sound_class"].astype(str).to_numpy()
    ta = val_df["azimuth"].astype(int).to_numpy()
    err = np.abs(engine.AZ[a.argmax(1)] - ta)
    return {"joint": engine.score(tc, ta, c, a),
            "acc": (engine.CLASS_NAMES[c.argmax(1)] == tc).mean() * 100,
            "az5": (err <= 5).mean() * 100, "az10": (err <= 10).mean() * 100}


def report(fit_df, val_df, results, teacher_oof):
    rows = []
    log("")
    log("=" * 96)
    log(f"  요소 유효성 검증 — fold 0 (학습 {len(fit_df):,} / 채점 {len(val_df):,}), 전부 TTA 없음")
    log("=" * 96)
    if teacher_oof is not None:
        m = measures(fit_df, teacher_oof["c"], teacher_oof["a"])
        log(f"  OOF 선생 답의 정확도 (학습 {len(fit_df):,}개, 선생이 처음 본 상태): 종류 {m['acc']:.2f}%, "
            f"방향 ±5° {m['az5']:.1f}%   (지금 방식 선생은 정답과 약 100% 일치)")

    def line(label, c, a, base=None):
        m = measures(val_df, c, a)
        delta = "" if base is None else f"{m['joint'] - base:+.4f}"
        log(f"  {label:<46}{m['joint']:>8.4f}{m['acc']:>8.2f}%{m['az5']:>8.1f}%{m['az10']:>8.1f}%{delta:>10}")
        rows.append({"구성": label, "joint": round(m["joint"], 4), "종류": round(m["acc"], 2),
                     "방향5": round(m["az5"], 1), "방향10": round(m["az10"], 1), "대조대비": delta})
        return m["joint"]

    log("")
    log(f"  {'구성':<46}{'joint':>8}{'종류':>9}{'±5°':>9}{'±10°':>9}{'대조 대비':>10}")
    r = results
    have = lambda *names: all(n in r for n in names)  # noqa: E731
    if have("up", "b_inkd", "dir5"):
        up_c, up_a = r["up"]["c"], r["up"]["a"]
        base = line("대조 v9: (up + 학생B 지금방식) / (up + 방향5)", (up_c + r["b_inkd"]["c"]) / 2,
                    (up_a + r["dir5"]["a"]) / 2)
        log("  ② GCC-PHAT")
        if have("dir_gcc"):
            line("  방향 전용만 GCC 모델로", (up_c + r["b_inkd"]["c"]) / 2,
                 (up_a + r["dir_gcc"]["a"]) / 2, base)
        log("  ① OOF 지식증류")
        if have("b_oofkd"):
            line("  학생 B만 OOF 증류로", (up_c + r["b_oofkd"]["c"]) / 2, (up_a + r["dir5"]["a"]) / 2, base)
        if have("dir_kd"):
            line("  방향 전용만 OOF 증류로", (up_c + r["b_inkd"]["c"]) / 2, (up_a + r["dir_kd"]["a"]) / 2, base)
        if have("up_kd"):
            line("  v4 업그레이드만 OOF 증류로", (r["up_kd"]["c"] + r["b_inkd"]["c"]) / 2,
                 (r["up_kd"]["a"] + r["dir5"]["a"]) / 2, base)
        if have("up_kd", "b_oofkd", "dir_kd"):
            line("  세 모델 모두 OOF 증류", (r["up_kd"]["c"] + r["b_oofkd"]["c"]) / 2,
                 (r["up_kd"]["a"] + r["dir_kd"]["a"]) / 2, base)
        if have("up_kd", "b_oofkd", "dir_gcc_kd"):
            log("  ①+②")
            line("  세 모델 OOF 증류 + 방향 전용 GCC", (r["up_kd"]["c"] + r["b_oofkd"]["c"]) / 2,
                 (r["up_kd"]["a"] + r["dir_gcc_kd"]["a"]) / 2, base)
    log("")
    log("  모델 혼자 (방향 모델은 방향만, B는 종류만 의미 있음)")
    for name in EXPERIMENTS:
        if name not in r:
            continue
        c = r[name].get("c")
        a = r[name].get("a")
        m = measures(val_df, c if c is not None else np.eye(len(T.SOUND_CLASSES))[
            [CLASS_INDEX[x] for x in val_df["sound_class"].astype(str)]],
            a if a is not None else np.eye(len(T.AZIMUTHS))[
            [AZ_INDEX[int(x)] for x in val_df["azimuth"]]])
        shown = (f"종류 {m['acc']:.2f}%" if c is not None else "") + \
                (f"  방향 ±5° {m['az5']:.1f}% ±10° {m['az10']:.1f}%" if a is not None else "")
        log(f"    {name:<12} {shown}")
    log("    (대조와 비교: dir5 vs dir_gcc·dir_kd·dir_gcc_kd / b_inkd vs b_oofkd / up vs up_kd)")
    log(f"    판정: v9 구성 점수가 대조보다 +0.010 이상이면 유망. 빠른 선별 때 v9 구성은 0.8328이었다(다른 학습 순서).")
    mmac = engine.count_mmac(build("dir", True), (6, 64, 201))
    log(f"  연산량: GCC 방향 전용 {mmac:.2f} MMAC -> v9 합계 {36.94 + 33.21 + mmac:.2f} (한도 100)")
    if not T.FAST_DEV_RUN:
        pd.DataFrame(rows).to_csv(engine.WORK / "verify_results.csv", index=False)


# -----------------------------------------------------------------------------
def main():
    global CACHE
    started = time.time()
    Q.FOLD = 0
    fit_df, val_df = Q.split()
    CACHE = engine.load_cache(config_v4(), "train")
    if CACHE is None:
        raise SystemExit("5채널 특징 캐시가 없다. build_cache.py를 먼저 돌려라.")
    epochs = 1 if T.FAST_DEV_RUN else EPOCHS
    log("")
    log("=" * 96)
    log(f"요소 유효성 검증   {time.strftime('%Y-%m-%d %H:%M:%S')}   {EXPERIMENTS}")
    log(f"  fold 0: 학습 {len(fit_df):,} / 채점 {len(val_df):,}, {epochs}에폭, 장치 {T.DEVICE}")
    log("=" * 96)

    needs_gcc = any("gcc" in n for n in EXPERIMENTS)
    if needs_gcc:
        build_gcc_cache(pd.concat([fit_df, val_df], ignore_index=True))
    gcc = load_gcc() if needs_gcc else None
    teacher_oof = oof_teachers(fit_df) if any(n.endswith("kd") and n != "b_inkd"
                                              for n in EXPERIMENTS) else None

    results = {}
    for name in EXPERIMENTS:
        path = engine.WORK / f"{PREFIX}verify_{name}_pred.npz"
        if path.exists():
            results[name] = {k: v for k, v in np.load(path, allow_pickle=False).items()}
            log(f"\n--- {name}: 이미 끝남, 저장된 결과 사용 ---")
            continue
        kind = KINDS[name]
        use_gcc = gcc if "gcc" in name else None
        teacher = insample_teacher(fit_df) if name == "b_inkd" else \
            teacher_oof if name.endswith("kd") else None
        log(f"\n--- {name}: {kind}, GCC {'있음' if use_gcc else '없음'}, "
            f"증류 {'지금 방식' if name == 'b_inkd' else 'OOF' if teacher is not None else '없음'} ---")
        t0 = time.time()
        model = train_model(name, kind, fit_df, epochs, SEED, use_gcc, teacher)
        c, a = predict(model, kind, val_df, use_gcc)
        results[name] = {k: v for k, v in (("c", c), ("a", a)) if v is not None}
        np.savez(path, **results[name])
        log(f"  {name} 소요 {engine.format_seconds(time.time() - t0)}")
    report(fit_df, val_df, results, teacher_oof)
    log(f"\n완료. 총 소요 {engine.format_seconds(time.time() - started)}")


CACHE = None

if __name__ == "__main__":
    main()
