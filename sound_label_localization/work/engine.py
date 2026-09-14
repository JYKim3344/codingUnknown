"""
[파일 역할]
    실험 엔진. 버전 파일들(v1_fulldata.py, v2_swap.py 등)이 이 파일의 run()을 부른다.
    직접 실행하지 않고 버전 파일을 실행하는 것이 정상 사용법이다.

    **v0(공식 베이스라인)에서 출발해** 전처리·모델·학습 항목을 하나씩 바꿔가며
    무엇이 실제로 점수를 올리는지 재는 실험 도구다.

    버전 이름 규칙:
      v0        주최측 원본 노트북. 9,600개 학습 + 단일 분할. 리더보드 0.60937.
                이 저장소에서 직접 돌리지는 않는다(참고용 숫자로만 쓴다).
      v1        v0의 모델/학습 설정 그대로. 달라진 것은 두 가지다.
                  평가: 단일 분할 -> 5겹 교차검증 OOF 12,000개
                  제출: 9,600개 학습 -> 12,000개 전량 학습
                모든 비교의 기준선이 된다.
      delta 등  실험 후보의 이름. 아직 채택 전이다.
      v2        v1 + 좌우반전 증강 + 코사인 스케줄. 리더보드 0.67714.
      v3        v2 + Mirror TTA. 로컬 OOF 0.7483, 리더보드 0.70209.
      v4        v3 + kaiming 초기화 제거 + 에폭 24 + Soft CE. 로컬 OOF 0.7745.
      v5, v6..  실험에서 노이즈를 넘은 것이 채택되면 승격시킨 이름.
      gunwoo    팀원(건우) 버전. 우리 실험선과는 별개의 참고용이다.

    주의: v1의 로컬 OOF 점수는 v0의 리더보드 0.60937과 직접 비교할 수 없다.
          로컬과 리더보드는 스케일이 다르다(실측 격차 약 0.075).

    왜 베이스라인에서 시작하는가:
      팀원(건우) 버전은 베이스라인에서 8가지를 한꺼번에 바꿔 +0.082를 얻었다. 그런데 그중
      무엇이 일한 것인지는 Mirror TTA(+0.0230) 하나만 측정됐고 나머지는 모른다.
      쓸모없는 것이 섞여 있으면 연산량과 학습 시간을 낭비하는 셈이다.
      베이스라인에서 하나씩 얹으면 각 재료의 값어치가 따로 나온다.

    조합 실험:
      실험 이름에 "+"로 이어 붙이면 여러 설정을 합칠 수 있다. 예: "v2+delta"
      이때 각 설정이 건드리는 항목이 겹치면 오류를 낸다(뭐가 이겼는지 모호해지므로).

      다만 조합을 전부 시도하면 안 된다. 후보가 N개일 때 2^N번을 돌리면,
      측정 노이즈(0.0130)가 있는 상태에서 가장 좋아 보이는 것을 고르게 되고
      그건 실력이 아니라 운이다. 구 v3가 검증셋에서 당한 것과 같은 함정이다.
      대신 하나씩 재서 노이즈를 넘은 것만 남기고, 그 위에 다시 하나씩 얹는다.

    모드가 둘이다.
      measure : 5겹 교차검증으로 로컬 OOF 12,000개 점수를 낸다. 모델 5개를 쓰지만
                점수를 재기 위한 것이고 제출하지 않는다.
      submit  : 12,000개 전부로 모델 1개를 학습해 제출본을 만든다.

    왜 나누는가: 대회 연산량 제한이 **추론 때 일어나는 모든 순전파의 합**이기 때문이다.
    모델 5개를 앙상블해 제출하면 순전파 10회로 제한(100 MMAC 미만)을 넘는다.
    그래서 앙상블은 측정에만 쓰고 제출은 반드시 단일 모델로 한다.

    지금까지의 실패에서 나온 규칙들:
      규칙 1  로컬 OOF 12,000개로만 판단한다. 2,400개 단일 검증셋은 구 v3에서
              거짓말을 했다(검증 0.7988 -> 리더보드 하락). 그리고 로컬 점수와
              리더보드 점수는 스케일이 다르므로(격차 약 0.075) 섞어 비교하지 않는다.
      규칙 2  한 번에 하나만 바꾼다. 두 개 이상 바뀌면 경고를 찍는다.
      규칙 3  노이즈(0.0130)보다 작은 차이는 판별 불가로 처리한다.
      규칙 4  학습 전에 MMAC부터 잰다. 넘으면 학습하지 않고 즉시 멈춘다.
      규칙 5  클래스 분류가 병목이다. 클래스 정확도를 따로 보고한다.

[주요 함수/로직]
    BASE / CONFIGS : BASE는 공식 베이스라인 그대로다. 나머지 설정은 BASE에서
                     딱 한 항목만 바꾼다. resolve_config가 "+" 조합을 처리한다.
    count_mmac     : 주최측 계산법과 동일. Conv2d와 Linear만 세고 batch 1 기준.
                     TTA를 켜면 순전파가 2회이므로 총량이 2배가 된다.
    AudioDataset   : 베이스라인의 증강(랜덤크롭 + 시간/주파수 마스킹)을 기본으로 하고,
                     좌우반전 증강만 설정으로 켠다. "noise" 설정이 켜지면 학습 샘플의 일부를
                     잡음 복사본(noise_cache_files, try_noise.py가 만듦)에서 읽는다.
    ExtraChannelDataset : delta(시간 변화량), hpss(지속음/타격음)를 각 2채널씩 덧붙인다.
                     여러 개를 쌓을 수 있다. 모두 원본 5채널에서만 계산한다.
    SpatialCNN     : 베이스라인과 동일하되 pooling의 주파수 보존 칸수와 가중치
                     초기화 여부를 설정으로 받는다.
    reference_score: results.csv에서 v1의 점수를 읽어 비교 기준으로 쓴다.
                     v1을 아직 안 돌렸으면 절대값만 보고한다.

[데이터 소스 / 의존성]
    gunwoo.py (건우 버전 재현본. 오디오 읽기·특징 추출·블록·손실·채점 함수를 도구로만 쓴다.
                 학습 설정은 이 파일에서 전부 새로 정한다.)
    torch, numpy, pandas

    환경변수
      EXP_MODE    measure | submit              (기본 measure)
      EXP_NAME    실험 이름. "+"로 조합 가능       (기본 v1)
      V3_FOLDS    폴드 수                        (기본 5)
      V3_EPOCHS   에폭 수 덮어쓰기                (기본은 설정값)
      NOTEBOOK_NUM_WORKERS  워커 수              (기본 4. 0이면 2.5배 느리다)
      FAST_DEV_RUN 1이면 데이터/에폭을 줄여 동작만 확인

    출력 (work/out/)
      {실험명}_fold{k}_state.pt   이어하기용 (완료 시 삭제)
      {실험명}_fold{k}_pred.npz   폴드별 검증 예측
      {실험명}_progress.txt       진행 상황 (매 에폭 갱신)
      {실험명}_train.log          전체 로그
      {실험명}_submission.csv     제출본 (submit 모드에서만)
      results.csv                 실험별 점수 누적 기록

[알려진 한계]
    - submit 모드는 검증셋이 없다(12,000개를 전부 학습에 쓰므로). 성능은 measure
      모드의 OOF로 추정할 뿐 직접 재지 못하고, 마지막 에폭 가중치를 쓴다.
    - OOF는 폴드 모델 하나하나를 잰 값이라 앙상블 효과는 잡히지 않는다.
      어차피 앙상블은 제출할 수 없으므로 문제되지 않는다.
    - 이어하기 상태 파일은 난수 상태를 담고 있어 weights_only=False로 읽는다.
      우리가 만든 파일만 읽어야 한다.
    - 이어받아도 cuDNN 커널 선택이 비결정적이라 완전히 같은 결과는 아니다.
      그 차이는 폴드 간 편차보다 훨씬 작다.
    - HPSS는 중앙값 필터라 전처리가 무겁다. CPU가 이미 병목이므로 학습이 느려진다.
"""

import copy
import hashlib
import math
import os
import re
import random
import time
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
HERE = Path(__file__).resolve().parent
os.environ.setdefault("KAGGLE_DATA_DIR", str(HERE.parent))
os.environ.setdefault("KAGGLE_WORK_DIR", str(HERE / "out"))
os.environ.setdefault("NOTEBOOK_NUM_WORKERS", "4")

import sys  # noqa: E402

sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

import gunwoo as T  # noqa: E402

NOISE_FLOOR = 0.0130          # 같은 구조를 다른 조건으로 돌렸을 때의 실측 편차

# 현재 채택된 버전. 새 실험은 이 점수와 비교한다.
# 실험이 노이즈를 넘어 채택되면 그 이름을 CONFIGS에 v3, v4... 로 넣고 여기를 바꾼다.
# 이걸 안 올리면 이미 채택된 개선분까지 더해져 새 실험이 실제보다 좋아 보인다.
REFERENCE_EXP = "v4"
MMAC_LIMIT = 100.0            # 추론 전체 순전파 합계가 이 값 미만이어야 한다

# 참고용. 로컬 점수와 스케일이 다르므로 직접 비교하지 말 것 (격차 약 0.075).
LEADERBOARD = {"v0 공식 베이스라인": 0.60937, "건우 버전": 0.69131,
               "폐기된 확대 시도": 0.68761}

AZ = np.asarray(T.AZIMUTHS)
CLASS_NAMES = np.asarray(T.SOUND_CLASSES)

# =============================================================================
# BASE = 공식 베이스라인 그대로. 나머지는 여기서 딱 한 항목만 바꾼다.
# =============================================================================
BASE = {
    # --- 특징 ---
    "feature": {},              # gunwoo.py의 특징 설정을 덮어쓸 항목
    "extra": (),                # ("delta",) ("hpss",) ("delta","hpss") — 각 2채널씩 추가
    # --- 모델 ---
    "channels": T.DEFAULT_CHANNELS,
    "freq_keep": 1,             # 1 = 주파수축을 전부 평균 (베이스라인)
    "init": "kaiming",          # 베이스라인에는 있고 건우 버전에는 없다
    # --- 증강 ---
    "lr_swap": False,           # 좌우반전 증강 (건우 버전이 추가한 것)
    "noise": 0.0,               # 잡음 복사본으로 학습할 확률. 0이면 끔 (try_noise.py가 복사본을 만든다)
    "bgmix": 0.0,               # 배경음 섞은 복사본으로 학습할 확률. 0이면 끔 (try_bgmix.py가 만든다)
    # --- 손실 ---
    "soft_azimuth": None,       # None = 일반 CE, 숫자면 Soft CE의 sigma
    "label_smoothing": 0.0,
    "azimuth_weight": 1.0,
    # --- 최적화 ---
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "cosine": False,            # False = 학습률 고정 (베이스라인)
    "epochs": 16,
    # --- 추론 ---
    "tta": False,               # Mirror TTA. 켜면 순전파가 2회가 된다
    "ema": None,                # None이면 끔. 숫자면 가중치 이동평균의 감쇠율(예: 0.999)
}

DESCRIPTIONS = {"v1": "v0 레시피 그대로 + 5겹 교차검증 평가 + 제출은 12,000개 전량 학습"}


def variant(name, 설명, **overrides):
    DESCRIPTIONS[name] = 설명
    return {**BASE, **overrides}


CONFIGS = {
    # v1 = v0(주최측 원본)의 모델/학습 설정 그대로.
    #      달라진 것은 평가 방법(5겹 교차검증)과 제출 방법(12,000개 전량 학습)이다.
    #      여기서 하나씩 얹어 v2, v3... 로 올라간다.
    "v1": dict(BASE),

    # --- 전처리 (입력 격자가 안 커져 연산량이 거의 안 늚) ---
    "delta": variant("delta", "로그멜 시간 변화량 2채널 추가. 순간적으로 튀는 소리 구분용",
                     extra=("delta",)),
    "hpss": variant("hpss", "지속음/타격음 분리 2채널 추가. 8개 클래스가 이 축으로 갈림",
                    extra=("hpss",)),
    # mel 64 x 시간 201 = 12,864  ==  mel 96 x 시간 134 = 12,864 (연산량 동일)
    "mel96": variant("mel96", "mel 96칸 + 간격 15ms. 주파수를 1.5배 세밀하게, 시간은 성기게",
                     feature={"n_mels": 96, "hop_length": 240}),
    "mel128": variant("mel128", "mel 128칸 + 간격 20ms. 더 극단적인 맞바꿈",
                      feature={"n_mels": 128, "hop_length": 320}),

    # v2 = v1 + 좌우반전 증강 + 코사인 스케줄.
    #      좌우반전이 실험 대상이고, 코사인은 "몇 에폭에서 끊을까" 문제를 없애는 장치다.
    #      (학습률이 끝에서 1e-5까지 내려가 마지막 에폭이 자연스럽게 최고점이 된다)
    "v2": variant("v2", "v1 + 좌우반전 증강 + 코사인 스케줄",
                  lr_swap=True, cosine=True, lr=1.5e-3),

    # v3 = v2 + Mirror TTA. 추론 때 원본과 좌우반전본을 둘 다 넣고 확률을 평균한다.
    #      순전파가 2회가 되어 연산량이 62.74 MMAC로 늘지만 제한(100) 안쪽이다.
    #      실측 +0.0185 (v2 대비), 클래스 정확도 77.10% -> 78.43%.
    "v3": variant("v3", "v2 + Mirror TTA",
                  lr_swap=True, cosine=True, lr=1.5e-3, tta=True),

    # v4 = v3 + kaiming 초기화 제거 + 에폭 24 + Soft CE.
    #      세 후보의 조합 8칸을 전부 재서 고른 것이다(2^3 요인 실험).
    #      v3 대비 +0.0262 (노이즈의 2배), 클래스 정확도 78.43% -> 81.38%.
    #
    #      noinit : 마지막 Linear 두 개는 뒤에 BatchNorm이 없어서 std=0.01 초기화가
    #               그대로 살아 있었다. 학습 첫 스텝에서 몸통으로 가는 기울기가
    #               기본값보다 9.6배 작아 초반 학습이 늦었다.
    #      ep24   : 학습을 1.5배 길게. noinit과 겹칠 줄 알았으나 거의 그대로 더해졌다.
    #               noinit은 초반을, ep24는 끝을 고치는 것으로 본다.
    #      softce : 각도 손실에서 인접 각도에 부분 점수를 준다.
    #
    #      둘씩 넣으면 효과가 거의 그대로 더해지지만, 셋째를 넣을 때는 추가 이득이 작다
    #      (+0.0007~+0.0017). 이 레시피로는 천장에 가까워졌다는 신호다.
    "v4": variant("v4", "v3 + kaiming 초기화 제거 + 에폭 24 + Soft CE",
                  lr_swap=True, cosine=True, lr=1.5e-3, tta=True,
                  init=None, epochs=24, soft_azimuth=1.2),

    # --- 건우 버전이 더한 것들. 하나씩 값어치를 확인한다 ---
    "swap": variant("swap", "좌우반전 증강. 건우 버전의 핵심으로 추정되는 것",
                    lr_swap=True),
    "tta": variant("tta", "Mirror TTA. 순전파가 2회가 된다", tta=True),
    "softce": variant("softce", "각도 손실을 Soft CE로. 인접 각도에 부분 점수",
                      soft_azimuth=1.2),
    "smooth": variant("smooth", "클래스 손실에 label smoothing 0.05",
                      label_smoothing=0.05),
    "azw12": variant("azw12", "각도 손실 가중치 1.0 -> 1.2", azimuth_weight=1.2),
    "cosine": variant("cosine", "학습률 고정 -> 1.5e-3에서 코사인 감소",
                      cosine=True, lr=1.5e-3),
    "wd": variant("wd", "weight decay 1e-4 -> 1e-3", weight_decay=1e-3),
    "ep24": variant("ep24", "에폭 16 -> 24", epochs=24),
    "noinit": variant("noinit", "kaiming 초기화 제거. 건우 버전에는 없는 부분",
                      init=None),

    # --- 공짜 후보 2차 (연산량 0) ---
    "ema": variant("ema", "가중치 이동평균(EMA)으로 추론. 학습 흔들림을 평균으로 누른다",
                   ema=0.999),
    "azw08": variant("azw08", "각도 손실 가중치 1.0 -> 0.8. 병목인 클래스에 더 집중",
                     azimuth_weight=0.8),
    "ep32": variant("ep32", "에폭 32. 덜 배운 상태이고 ep24가 이득이었으므로", epochs=32),

    # --- 잡음 증강 (공지: "배경음과 실내 잔향이 포함될 수 있다") ---
    # 원본 파형에 색 잡음을 섞고 5채널 특징을 다시 뽑은 복사본을 미리 만들어 두고,
    # 학습 샘플의 절반은 그 복사본에서 읽는다. 좌우 차이 채널(방향)까지 잡음을 반영하려면
    # 파형 단계에서 섞어야 해서 이렇게 한다. 복사본은 try_noise.py가 만든다.
    "noise": variant("noise", "잡음 섞은 복사본으로 학습 (샘플의 50%, SNR 5~25dB)",
                     noise=0.5),
    # 배경음 섞기: 학습 데이터의 다른 소리(자기 방향을 가진 스테레오)를 작게 섞은 복사본.
    # 수식 잡음(noise)은 리더보드에서 손해였다. 공지의 "배경음"은 실제 소리일 것이라 본다.
    "bgmix": variant("bgmix", "다른 학습 소리를 작게 섞은 복사본으로 학습 (샘플의 50%, SNR 5~20dB)",
                     bgmix=0.5),

    # --- 모델 ---
    "freqkeep4": variant("freqkeep4", "pooling에서 주파수 4대역 보존. 연산량 거의 안 듦",
                         freq_keep=4),
    "freqkeep2": variant("freqkeep2", "주파수 2대역 보존", freq_keep=2),
    "wide15": variant("wide15", "채널 폭 x1.5. TTA가 없으면 예산에 여유가 있다",
                      channels=tuple(int(round(c * 1.5)) for c in T.DEFAULT_CHANNELS)),

    # --- 참고: 건우 버전 재현 (LB 0.69131). 우리 실험선과는 별개다 ---
    "gunwoo": variant("gunwoo", "건우 버전 재현. 한 번에 8개를 바꾼 것이라 원인 분리는 안 된다",
                  lr_swap=True, tta=True, soft_azimuth=1.2, label_smoothing=0.05,
                  azimuth_weight=1.2, cosine=True, lr=1.5e-3, weight_decay=1e-3,
                  epochs=24, init=None),
}


def resolve_config(name):
    """'delta+hpss' 처럼 "+"로 이은 이름을 하나의 설정으로 합친다.

    각 설정이 건드리는 항목이 겹치면 오류를 낸다. 겹친 채로 합치면 나중 것이
    앞의 것을 덮어써서, 무엇을 재고 있는지 알 수 없게 되기 때문이다.
    """
    parts = [p.strip() for p in name.split("+") if p.strip()]
    unknown = [p for p in parts if p not in CONFIGS]
    if unknown:
        raise SystemExit(f"모르는 실험 이름: {unknown}\n가능한 값: {list(CONFIGS)}")

    # 첫 조각이 버전(v1, v2, ...)이면 그것을 바탕으로 삼고, 뒤 조각이 그 위를
    # 덮어쓸 수 있다. 예: v4는 에폭 24인데 "v4+ep32"는 32로 바꾼다는 뜻이다.
    # 뒤 조각들끼리 같은 항목을 건드리면 여전히 오류를 낸다.
    merged, owner = dict(BASE), {}
    notes = []
    rest = parts
    if re.fullmatch(r"v\d+", parts[0]):
        merged = dict(CONFIGS[parts[0]])
        notes.append(f"{parts[0]}({DESCRIPTIONS.get(parts[0], '')})")
        rest = parts[1:]
    for part in rest:
        config = CONFIGS[part]
        for key in BASE:
            if config[key] == BASE[key]:
                continue
            if key == "extra":
                # 추가 채널은 서로 자리를 다투지 않고 쌓인다.
                merged["extra"] = tuple(merged["extra"]) + tuple(config["extra"])
                continue
            if key in owner:
                raise SystemExit(
                    f"'{owner[key]}'와 '{part}'가 둘 다 '{key}'를 건드린다. "
                    f"합치면 무엇을 재는지 알 수 없다.")
            owner[key] = part
            merged[key] = config[key]
        notes.append(f"{part}({DESCRIPTIONS.get(part, '')})")
    if len(set(merged["extra"])) != len(merged["extra"]):
        raise SystemExit(f"추가 채널이 중복됐다: {merged['extra']}")
    return merged, " + ".join(notes) if len(parts) > 1 else DESCRIPTIONS.get(
        parts[0], "")


MODE = os.environ.get("EXP_MODE", "measure")
EXP = os.environ.get("EXP_NAME", "v1")
N_SPLITS = int(os.environ.get("EXP_FOLDS", "5"))
SEED = 17
TAG = EXP.replace("+", "_")
WORK = T.WORK
WORK.mkdir(parents=True, exist_ok=True)
LOG_PATH = WORK / f"{TAG}_train.log"
PROGRESS_PATH = WORK / f"{TAG}_progress.txt"
RESULTS_PATH = WORK / "results.csv"

LOADER_OPTS = dict(T.loader_options)
if LOADER_OPTS.get("num_workers", 0) > 0:
    LOADER_OPTS["persistent_workers"] = True


def log(message=""):
    print(message, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def format_seconds(seconds):
    seconds = int(max(seconds, 0))
    if seconds < 60:
        return f"{seconds}초"
    if seconds < 3600:
        return f"{seconds // 60}분 {seconds % 60}초"
    return f"{seconds // 3600}시간 {(seconds % 3600) // 60}분"


# -----------------------------------------------------------------------------
# 데이터
# -----------------------------------------------------------------------------
CACHE_DIR = WORK / "cache"


def cache_key(config):
    """특징 설정이 같으면 같은 캐시를 쓴다. 설정이 바뀌면 키가 바뀌어 새로 만든다."""
    cfg = dict(T.DEFAULT_FEATURE_CONFIG)
    cfg.update(config["feature"])
    fields = ("sample_rate", "clip_seconds", "n_fft", "win_length", "hop_length",
              "n_mels", "f_min", "f_max", "dynamic_range_db", "ild_clip_db", "eps")
    signature = repr(tuple(cfg[k] for k in fields))
    return hashlib.md5(signature.encode()).hexdigest()[:10]


def cache_files(config, split):
    key = cache_key(config)
    return (CACHE_DIR / f"{key}_{split}.npy", CACHE_DIR / f"{key}_{split}_ids.npy")


def load_cache(config, split):
    """캐시의 '위치'만 돌려준다. 배열 자체는 열지 않는다.

    윈도우에서 DataLoader 워커를 띄울 때 데이터셋 객체를 통째로 직렬화해서 넘기는데,
    3GB짜리 memmap이 그 안에 들어 있으면 직렬화가 터진다(OSError 22).
    그래서 경로와 id->행번호 표만 넘기고, 배열은 각 워커가 알아서 연다.
    """
    array_path, ids_path = cache_files(config, split)
    if not (array_path.exists() and ids_path.exists()):
        return None
    ids = np.load(ids_path, allow_pickle=False)
    return {"path": str(array_path), "row_of": {str(v): i for i, v in enumerate(ids)}}


COPY_KINDS = ("noise", "bgmix")   # 학습용 복사본 종류. 설정 이름과 파일 이름이 같다


def noise_cache_files(config, kind="noise"):
    """학습용 복사본 (N, 복사본 수, 5, 64, 201) float16 과 그 id 목록.
    kind: "noise"(수식 잡음, try_noise.py) 또는 "bgmix"(배경음 섞기, try_bgmix.py)."""
    prefix = "smoke_" if T.FAST_DEV_RUN else ""
    key = cache_key(config)
    return (CACHE_DIR / f"{prefix}{key}_train_{kind}.npy",
            CACHE_DIR / f"{prefix}{key}_train_{kind}_ids.npy")


def mirror_one(features):
    """좌우 반전을 표본 하나(채널, 주파수, 시간)에 적용한다.

    파형을 뒤집고 특징을 뽑는 것과 결과가 같다. 로그멜 정규화가 좌우 공통 기준을
    쓰기 때문에 대칭이 유지된다. build_cache.py가 이 동치를 실제로 검증한다.
    """
    flipped = features.clone()
    flipped[0] = features[1]
    flipped[1] = features[0]
    flipped[2] = -features[2]
    flipped[4] = -features[4]
    return flipped


class AudioDataset(Dataset):
    """베이스라인의 증강을 기본으로 하고, 좌우반전 증강만 설정으로 켠다.

    베이스라인 증강 : 랜덤 크롭 + 시간 마스킹(최대 20칸) + 주파수 마스킹(최대 8칸)
    좌우반전(선택)  : 파형 L<->R을 뒤집고 방위각 부호를 반대로. 50% 확률.
                      방위각 격자가 0도 대칭이라 성립한다.
    """

    def __init__(self, manifest, audio_dir, augment, config, cache=None, noise=None):
        self.manifest = manifest.reset_index(drop=True).copy()
        self.audio_dir = Path(audio_dir)
        self.augment = bool(augment)
        self.lr_swap = bool(config["lr_swap"])
        self.cache = cache
        self._array = None      # memmap 손잡이. 워커마다 따로 연다
        self.noise = noise      # {"path", "ids_path", "prob"} 또는 None (학습 때만)
        self._noise_array = None
        self._noise_row = None
        self.feature_config = dict(T.DEFAULT_FEATURE_CONFIG)
        self.feature_config.update(config["feature"])
        self.class_to_index = {name: i for i, name in enumerate(T.SOUND_CLASSES)}
        self.azimuth_to_index = {a: i for i, a in enumerate(T.AZIMUTHS)}
        self.has_targets = {"sound_class", "azimuth"}.issubset(self.manifest.columns)

    def __len__(self):
        return len(self.manifest)

    def __getstate__(self):
        """워커로 넘길 때 memmap 손잡이는 빼고 보낸다. 3GB를 직렬화하면 터진다."""
        state = self.__dict__.copy()
        state["_array"] = None
        state["_noise_array"] = None
        return state

    def _noisy_features(self, clip_id):
        """잡음 복사본 중 하나를 무작위로 읽는다."""
        if getattr(self, "_noise_array", None) is None:
            self._noise_array = np.load(self.noise["path"], mmap_mode="r")
            ids = np.load(self.noise["ids_path"], allow_pickle=False)
            self._noise_row = {str(v): i for i, v in enumerate(ids)}
        copy = random.randrange(self._noise_array.shape[1])
        return torch.from_numpy(np.asarray(
            self._noise_array[self._noise_row[clip_id], copy], dtype=np.float32))

    def _cached_array(self):
        if self._array is None:
            self._array = np.load(self.cache["path"], mmap_mode="r")
        return self._array

    def __getitem__(self, index):
        row = self.manifest.iloc[index]
        azimuth_value = int(row["azimuth"]) if self.has_targets else 0
        swap = self.augment and self.lr_swap and random.random() < 0.5

        cache = getattr(self, "cache", None)   # 옛 객체가 넘어와도 죽지 않게
        if cache is not None:
            # 미리 계산해 둔 특징을 읽는다. 좌우반전은 특징 단계에서 적용한다
            # (파형에서 뒤집는 것과 결과가 같음을 build_cache.py가 검증한다).
            noise = getattr(self, "noise", None)
            if noise is not None and random.random() < noise["prob"]:
                # 좌우 마이크에 서로 다른 잡음이 들어간 복사본. 좌우반전을 해도
                # 잡음이 좌우로 바뀔 뿐 여전히 올바른 잡음 섞인 소리다.
                features = self._noisy_features(str(row["id"]))
            else:
                features = torch.from_numpy(
                    np.array(self._cached_array()[cache["row_of"][str(row["id"])]]))
            if swap:
                features = mirror_one(features)
        else:
            waveform, sample_rate = T.load_audio(self.audio_dir / str(row["filename"]))
            target_rate = int(self.feature_config["sample_rate"])
            target_samples = int(round(target_rate
                                       * float(self.feature_config["clip_seconds"])))
            waveform = T.prepare_waveform(waveform, sample_rate, target_rate,
                                          target_samples, random_crop=self.augment)
            if swap:
                waveform = torch.flip(waveform, dims=[0])
            features = T.extract_spatial_features(waveform, target_rate,
                                                  self.feature_config)
        if swap:
            azimuth_value = -azimuth_value

        if self.augment:
            features = T.apply_time_frequency_mask(features)

        item = {"features": features, "id": str(row["id"])}
        if self.has_targets:
            item["class_idx"] = self.class_to_index[str(row["sound_class"])]
            item["azimuth_idx"] = self.azimuth_to_index[azimuth_value]
        return item


def _median_filter(plane, size, dim):
    """plane(주파수 x 시간)에 1차원 중앙값 필터. 가장자리는 값을 복제해 채운다."""
    pad = size // 2
    if dim == -1:
        padded = torch.nn.functional.pad(plane[None], (pad, pad), mode="replicate")[0]
        return padded.unfold(-1, size, 1).median(dim=-1).values
    padded = torch.nn.functional.pad(plane[None, None], (0, 0, pad, pad),
                                     mode="replicate")[0, 0]
    return padded.unfold(0, size, 1).median(dim=-1).values


class ExtraChannelDataset(Dataset):
    """추가 2채널을 덧붙인다. 5채널 -> 7채널.

    delta : L, R 로그멜의 시간 변화량. 순간적으로 튀는 소리(노크/타이핑)와
            꾸준히 이어지는 소리(엔진/물소리)를 가르는 단서다.
            좌우가 구분되는 채널이라 좌우반전 때 서로 바꿔야 한다.
    hpss  : L과 R의 평균(모노)에 중앙값 필터를 걸어 지속음/타격음으로 나눈다.
            스펙트로그램에서 가로줄이면 지속음, 세로줄이면 타격음이다.
            모노에서 뽑으므로 좌우반전에 불변이고, 반전 때 손대지 않는다.
    """

    HPSS_KERNEL = 17

    def __init__(self, inner, kinds):
        self.inner = inner
        self.kinds = tuple(kinds)

    def __len__(self):
        return len(self.inner)

    def _make(self, kind, features):
        if kind == "delta":
            logmel = features[:2]
            extra = torch.zeros_like(logmel)
            extra[:, :, 1:] = logmel[:, :, 1:] - logmel[:, :, :-1]
            return extra
        if kind == "hpss":
            mono = (features[0] + features[1]) / 2.0
            return torch.stack([_median_filter(mono, self.HPSS_KERNEL, -1),
                                _median_filter(mono, self.HPSS_KERNEL, 0)], dim=0)
        raise ValueError(f"모르는 extra: {kind}")

    def __getitem__(self, index):
        item = self.inner[index]
        features = item["features"]
        # 원본 5채널에서만 뽑는다. 앞서 붙인 추가 채널의 영향을 받지 않게 하기 위해서다.
        pieces = [features] + [self._make(kind, features) for kind in self.kinds]
        item["features"] = torch.cat(pieces, dim=0)
        return item


def make_dataset(frame, audio_dir, augment, config, split=None):
    """split이 주어지고 캐시가 있으면 미리 계산해 둔 특징을 쓴다."""
    cache = load_cache(config, split) if split else None
    noise = None
    kinds = [k for k in COPY_KINDS if config.get(k, 0) > 0]
    if augment and kinds:
        if len(kinds) > 1:
            raise SystemExit(f"복사본 증강은 하나만 켤 수 있다: {kinds}")
        kind = kinds[0]
        noise_path, noise_ids = noise_cache_files(config, kind)
        if cache is None or not (noise_path.exists() and noise_ids.exists()):
            raise SystemExit(f"'{kind}' 복사본이 없다. noise는 try_noise.py, bgmix는 try_bgmix.py가 "
                             "먼저 만든다 (try_candidates.py 목록에 'noise_v4' 또는 'bgmix').")
        noise = {"path": str(noise_path), "ids_path": str(noise_ids),
                 "prob": float(config[kind])}
    inner = AudioDataset(frame, audio_dir, augment, config, cache=cache, noise=noise)
    return ExtraChannelDataset(inner, config["extra"]) if config["extra"] else inner


def input_shape_of(config):
    """설정에 맞는 입력 크기 (채널, 주파수칸, 시간칸)."""
    cfg = dict(T.DEFAULT_FEATURE_CONFIG)
    cfg.update(config["feature"])
    samples = int(round(int(cfg["sample_rate"]) * float(cfg["clip_seconds"])))
    frames = samples // int(cfg["hop_length"]) + 1      # center=True 기준
    return 5 + 2 * len(config["extra"]), int(cfg["n_mels"]), frames


# -----------------------------------------------------------------------------
# 모델
# -----------------------------------------------------------------------------
class SpatialCNN(nn.Module):
    """베이스라인과 동일하되 pooling의 주파수 보존 칸수와 초기화를 설정으로 받는다."""

    def __init__(self, input_channels, channels, freq_keep=1, init="kaiming",
                 dropout=0.15):
        super().__init__()
        self.stem = T.ConvNormActivation(input_channels, channels[0], 3, (2, 2))
        self.blocks = nn.Sequential(*[
            T.DepthwiseSeparableBlock(in_ch, out_ch, stride)
            for in_ch, out_ch, stride in zip(channels[:-1], channels[1:],
                                             T.DEFAULT_STRIDES)])
        self.pool = nn.AdaptiveAvgPool2d((freq_keep, 1))
        self.dropout = nn.Dropout(dropout)
        embed = channels[-1] * freq_keep
        self.sound_head = nn.Linear(embed, len(T.SOUND_CLASSES))
        self.azimuth_head = nn.Linear(embed, len(T.AZIMUTHS))
        if init == "kaiming":
            self._initialize_weights()

    def _initialize_weights(self):
        """공식 베이스라인의 초기화. 건우 버전에는 이 부분이 없다."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out",
                                        nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                nn.init.zeros_(module.bias)

    def forward(self, inputs):
        embedding = self.dropout(self.pool(self.blocks(self.stem(inputs))).flatten(1))
        return self.sound_head(embedding), self.azimuth_head(embedding)


def build_model(config, input_channels):
    return SpatialCNN(input_channels, config["channels"],
                      config["freq_keep"], config["init"])


def count_mmac(model, input_shape):
    """주최측 계산법과 동일. Conv2d와 Linear만, batch 1 기준."""
    total = 0

    def conv_hook(module, _inputs, output):
        nonlocal total
        out_h, out_w = output.shape[-2:]
        kernel = module.kernel_size[0] * module.kernel_size[1]
        total += out_h * out_w * module.out_channels \
            * (module.in_channels // module.groups) * kernel

    def linear_hook(module, _inputs, _output):
        nonlocal total
        total += module.in_features * module.out_features

    handles = [module.register_forward_hook(
        conv_hook if isinstance(module, nn.Conv2d) else linear_hook)
        for module in model.modules() if isinstance(module, (nn.Conv2d, nn.Linear))]
    model.eval()
    with torch.inference_mode():
        model(torch.zeros(1, *input_shape))
    for handle in handles:
        handle.remove()
    return total / 1e6


# -----------------------------------------------------------------------------
# 추론
# -----------------------------------------------------------------------------
EXTRA_KINDS = ()       # main에서 채운다. mirror_features가 참조한다.


def mirror_features(features):
    """좌우 반전. L/R을 바꾸고 ILD와 sin(IPD)의 부호를 뒤집는다.

    채널: 0=L로그멜 1=R로그멜 2=ILD 3=cos(IPD) 4=sin(IPD) [5,6=추가]
    cos(IPD)는 짝함수라 그대로 둔다.
    delta는 L/R에서 각각 뽑았으므로 서로 바꾸고, hpss는 모노 기반이라 그대로 둔다.
    """
    flipped = features.clone()
    flipped[:, 0] = features[:, 1]
    flipped[:, 1] = features[:, 0]
    flipped[:, 2] = -features[:, 2]
    flipped[:, 4] = -features[:, 4]
    for slot, kind in enumerate(EXTRA_KINDS):
        base = 5 + 2 * slot
        if kind == "delta":            # L/R에서 각각 뽑은 것이라 서로 바꾼다
            flipped[:, base] = features[:, base + 1]
            flipped[:, base + 1] = features[:, base]
        # hpss는 모노 기반이라 좌우반전에 불변이므로 손대지 않는다
    return flipped


def predict(model, loader, use_tta):
    model.eval()
    class_probs, az_probs = [], []
    with torch.inference_mode():
        for batch in loader:
            features = batch["features"].to(T.DEVICE)
            c1, a1 = model(features)
            class_prob = torch.softmax(c1, -1)
            az_prob = torch.softmax(a1, -1)
            if use_tta:
                c2, a2 = model(mirror_features(features))
                class_prob = (class_prob + torch.softmax(c2, -1)) / 2
                az_prob = (az_prob + torch.softmax(a2, -1)[:, T.MIRROR_IDX]) / 2
            class_probs.append(class_prob.cpu().numpy())
            az_probs.append(az_prob.cpu().numpy())
    return np.concatenate(class_probs), np.concatenate(az_probs)


def score(true_class, true_az, class_prob, az_prob):
    """T.joint_macro_f1은 클래스 '이름'과 각도 '도수'를 받는다. 인덱스를 넘기면 안 된다."""
    return T.joint_macro_f1(true_class, true_az,
                            CLASS_NAMES[class_prob.argmax(1)], AZ[az_prob.argmax(1)])


def kfold_split(frame, n_splits, seed):
    """(클래스, 방위각) 조합마다 섞어 폴드에 고르게 배분한다."""
    rng = np.random.default_rng(seed)
    fold_of = np.empty(len(frame), dtype=np.int64)
    positions = {index: i for i, index in enumerate(frame.index)}
    for _, indices in frame.groupby(["sound_class", "azimuth"], sort=True).groups.items():
        indices = np.asarray(list(indices), dtype=np.int64)
        rng.shuffle(indices)
        for offset, index in enumerate(indices):
            fold_of[positions[index]] = offset % n_splits
    return fold_of


# -----------------------------------------------------------------------------
# 학습 (중단 복구 가능)
# -----------------------------------------------------------------------------
def save_atomic(path, payload):
    """저장 도중 중단돼도 기존 파일이 깨지지 않도록 임시 파일 경유로 바꿔친다."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def build_losses(config):
    criterion_class = nn.CrossEntropyLoss(label_smoothing=config["label_smoothing"])
    criterion_azimuth = (nn.CrossEntropyLoss() if config["soft_azimuth"] is None
                         else T.SoftAzimuthCELoss(azimuths=T.AZIMUTHS,
                                                  sigma=config["soft_azimuth"]))
    return criterion_class, criterion_azimuth


def train_one(tag, seed, config, fit_ds, val_ds, val_truth, epochs, on_epoch):
    """val_ds가 None이면 검증 없이 마지막 에폭 가중치를 쓴다(submit 모드)."""
    state_path = WORK / f"{tag}_state.pt"
    best_path = WORK / f"{tag}_best.pt"

    model = build_model(config, input_shape_of(config)[0]).to(T.DEVICE)
    # EMA: 학습 중 가중치의 이동평균을 따로 들고 있다가 평가와 제출에는 그걸 쓴다.
    # 추론 때 모델은 여전히 하나라 연산량이 늘지 않는다.
    ema = None
    if config.get("ema"):
        ema = copy.deepcopy(model)
        for parameter in ema.parameters():
            parameter.requires_grad_(False)
    criterion_class, criterion_azimuth = build_losses(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"],
                                  weight_decay=config["weight_decay"])
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs,
                                                            eta_min=1e-5)
                 if config["cosine"] else None)

    if state_path.exists():
        state = torch.load(state_path, map_location=T.DEVICE, weights_only=False)
        model.load_state_dict(state["model"])
        if ema is not None and state.get("ema"):
            ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        if scheduler is not None and state.get("scheduler"):
            scheduler.load_state_dict(state["scheduler"])
        random.setstate(state["rng"]["python"])
        np.random.set_state(state["rng"]["numpy"])
        # torch.load(map_location=cuda)가 체크포인트의 모든 텐서를 GPU로 옮기는데,
        # 난수 상태는 CPU ByteTensor여야 한다. 그래서 되돌려 놓고 복원한다.
        torch.set_rng_state(state["rng"]["torch"].cpu().to(torch.uint8))
        if state["rng"].get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(
                [t.cpu().to(torch.uint8) for t in state["rng"]["cuda"]])
        start_epoch, best = state["epoch"] + 1, state["best"]
        log(f"  [이어하기] {tag}: {state['epoch']}에폭까지 완료 -> {start_epoch}부터 재개")
    else:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        start_epoch, best = 1, -1.0

    generator = torch.Generator()
    fit_loader = DataLoader(fit_ds, shuffle=True, generator=generator, **LOADER_OPTS)
    val_loader = DataLoader(val_ds, shuffle=False, **LOADER_OPTS) if val_ds else None

    for epoch in range(start_epoch, epochs + 1):
        # 어디서 이어받아도 이 에폭의 데이터 순서가 같도록 시드를 다시 심는다.
        generator.manual_seed(seed * 1000 + epoch)
        model.train()
        loss_sum, count = 0.0, 0
        for batch in fit_loader:
            features = batch["features"].to(T.DEVICE, non_blocking=True)
            class_target = batch["class_idx"].to(T.DEVICE, non_blocking=True)
            azimuth_target = batch["azimuth_idx"].to(T.DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            class_logits, azimuth_logits = model(features)
            loss = criterion_class(class_logits, class_target) \
                + config["azimuth_weight"] * criterion_azimuth(azimuth_logits,
                                                               azimuth_target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            if ema is not None:
                decay = float(config["ema"])
                with torch.no_grad():
                    for p_ema, p_model in zip(ema.parameters(), model.parameters()):
                        p_ema.mul_(decay).add_(p_model.detach(), alpha=1.0 - decay)
                    # BatchNorm 통계는 평균내지 않고 그대로 복사한다.
                    for b_ema, b_model in zip(ema.buffers(), model.buffers()):
                        b_ema.copy_(b_model)
            loss_sum += float(loss.detach()) * len(features)
            count += len(features)
        if scheduler is not None:
            scheduler.step()

        judged = ema if ema is not None else model   # 평가와 저장에 쓸 모델
        if val_loader is not None:
            current = score(*val_truth, *predict(judged, val_loader, config["tta"]))
            if current > best:
                best = current
                save_atomic(best_path, judged.state_dict())
            log(f"  [{tag}] epoch {epoch:02d}/{epochs}  loss={loss_sum / count:.4f}  "
                f"joint={current:.4f}  (최고 {best:.4f})")
        else:
            log(f"  [{tag}] epoch {epoch:02d}/{epochs}  loss={loss_sum / count:.4f}")

        save_atomic(state_path, {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "ema": ema.state_dict() if ema is not None else None,
            "scheduler": scheduler.state_dict() if scheduler else None,
            "epoch": epoch, "best": best,
            "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all()
                    if torch.cuda.is_available() else None}})
        on_epoch(epoch)

    final = ema if ema is not None else model
    if val_loader is not None:
        final.load_state_dict(torch.load(best_path, map_location=T.DEVICE,
                                         weights_only=True))
    state_path.unlink(missing_ok=True)
    return final


# -----------------------------------------------------------------------------
def reference_score():
    """results.csv에서 현재 채택된 버전(REFERENCE_EXP)의 점수를 읽어 기준으로 쓴다."""
    if not RESULTS_PATH.exists():
        return None
    rows = pd.read_csv(RESULTS_PATH)
    rows = rows[rows["exp"] == REFERENCE_EXP]
    return float(rows.iloc[-1]["oof"]) if len(rows) else None


def print_header(config, 설명, epochs):
    log("")
    log("=" * 74)
    log(f"실험 [{EXP}]  /  {MODE} 모드   {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"  {설명}")
    log("")
    log("  v0(공식 베이스라인) 대비 바뀐 항목:")
    changed = [k for k in BASE if config[k] != BASE[k]]
    for key in changed:
        log(f"    {key}: {BASE[key]} -> {config[key]}")
    if not changed:
        log("    (없음 — v0의 모델/학습 설정 그대로)")
    if len(changed) > 1:
        log(f"    [경고] {len(changed)}개를 동시에 바꿨다. 원인 분리가 안 된다 (규칙 2)")
    log(f"  에폭 {epochs} / 폴드 {N_SPLITS} / 워커 {LOADER_OPTS.get('num_workers', 0)}"
        f" / 장치 {T.DEVICE}")
    log("=" * 74)


def check_mmac(config):
    """규칙 4. 학습 전에 재고 넘으면 멈춘다."""
    shape = input_shape_of(config)
    passes = 2 if config["tta"] else 1
    probe = build_model(config, shape[0])
    single = count_mmac(probe, shape)
    total = single * passes
    parameters = sum(p.numel() for p in probe.parameters())

    log("")
    log("연산량 (주최측 계산법: Conv2d + Linear만, batch 1)")
    log(f"  입력          : {shape}  (채널, 주파수칸, 시간칸)")
    log(f"  격자 크기     : {shape[1]} x {shape[2]} = {shape[1] * shape[2]:,}"
        f"   (베이스라인 64 x 201 = 12,864)")
    log(f"  파라미터      : {parameters:,}")
    log(f"  1회 순전파    : {single:.4f} MMAC")
    log(f"  순전파 {passes}회     : {total:.4f} MMAC   "
        f"({'Mirror TTA 포함' if passes == 2 else 'TTA 없음'})")
    if total >= MMAC_LIMIT:
        raise SystemExit(f"\n규정 위반: {total:.2f} >= {MMAC_LIMIT} MMAC. 학습하지 않는다.")
    log(f"  판정          : 통과 (제한 {MMAC_LIMIT} 미만, 여유 {MMAC_LIMIT - total:.2f})")
    return single, total, parameters


def write_progress(text):
    PROGRESS_PATH.write_text(text, encoding="utf-8")


def run_measure(config, 설명, epochs, single, total, parameters):
    started = time.time()
    frame = T.train.reset_index(drop=True)
    if T.FAST_DEV_RUN:
        frame = frame.groupby(["sound_class", "azimuth"], sort=True).head(N_SPLITS)
    fold_of = kfold_split(frame, N_SPLITS, SEED)

    total_epochs = N_SPLITS * epochs
    fold_scores = {}
    oof_class, oof_az, oof_true_class, oof_true_az = [], [], [], []

    for k in range(N_SPLITS):
        val_df = frame[fold_of == k].reset_index(drop=True)
        true_class = val_df["sound_class"].astype(str).tolist()
        true_az = val_df["azimuth"].astype(int).to_numpy()
        pred_path = WORK / f"{TAG}_fold{k}_pred.npz"

        if pred_path.exists():
            data = np.load(pred_path, allow_pickle=False)
            val_class, val_az = data["val_class"], data["val_az"]
            log(f"\n--- fold {k}: 이미 완료됨, 건너뜀 ---")
        else:
            fit_df = frame[fold_of != k].reset_index(drop=True)
            log(f"\n--- fold {k}: 학습 {len(fit_df)} / 검증 {len(val_df)} ---")
            fit_ds = make_dataset(fit_df, T.train_audio, True, config, "train")
            val_ds = make_dataset(val_df, T.train_audio, False, config, "train")

            def on_epoch(epoch, _k=k):
                done = _k * epochs + epoch
                elapsed = time.time() - started
                write_progress(
                    f"=== v3 [{EXP}] measure ===\n"
                    f"갱신      : {time.strftime('%H:%M:%S')}\n"
                    f"현재      : fold {_k + 1}/{N_SPLITS}, epoch {epoch}/{epochs}\n"
                    f"전체      : {done}/{total_epochs} "
                    f"({100 * done / total_epochs:.1f}%)\n"
                    f"경과      : {format_seconds(elapsed)}\n"
                    f"남은 시간 : 약 "
                    f"{format_seconds(elapsed / done * (total_epochs - done))}\n\n"
                    "완료된 폴드:\n"
                    + ("".join(f"  fold {i} : {s:.4f}\n"
                               for i, s in sorted(fold_scores.items()))
                       or "  (아직 없음)\n")
                    + "\n중단해도 됩니다. 다시 실행하면 이어서 갑니다.\n")

            model = train_one(f"{TAG}_fold{k}", SEED + k, config, fit_ds, val_ds,
                              (true_class, true_az), epochs, on_epoch)
            val_loader = DataLoader(val_ds, shuffle=False, **LOADER_OPTS)
            val_class, val_az = predict(model, val_loader, config["tta"])
            np.savez(pred_path, val_class=val_class, val_az=val_az)

        fold_scores[k] = score(true_class, true_az, val_class, val_az)
        oof_class.append(val_class)
        oof_az.append(val_az)
        oof_true_class += true_class
        oof_true_az.append(true_az)
        log(f"  -> fold {k}: {fold_scores[k]:.4f}")

    OC, OA = np.concatenate(oof_class), np.concatenate(oof_az)
    TA = np.concatenate(oof_true_az)
    scores = np.array([fold_scores[k] for k in sorted(fold_scores)])
    oof = score(oof_true_class, TA, OC, OA)
    class_accuracy = float((CLASS_NAMES[OC.argmax(1)]
                            == np.asarray(oof_true_class)).mean())

    log("")
    log("=== 폴드별 ===")
    for k in sorted(fold_scores):
        log(f"  fold {k} : {fold_scores[k]:.4f}")
    log(f"  평균 {scores.mean():.4f} / 최대-최소 {scores.max() - scores.min():.4f}")
    log("")
    log(f"=== 로컬 OOF {len(TA)}개 ===")
    log(f"  이번 실험     : {oof:.4f}")
    log(f"  클래스 정확도 : {100 * class_accuracy:.2f}%")

    reference = reference_score()
    delta = float("nan")
    if EXP == REFERENCE_EXP:
        verdict = "기준선"
        log("\n  이 값이 앞으로 모든 실험의 비교 기준이 된다.")
    elif reference is None:
        verdict = "기준 없음"
        log("\n  [주의] base를 아직 안 돌려서 비교 기준이 없다.")
        log(f"         {REFERENCE_EXP}를 먼저 돌려야 이 숫자의 의미가 생긴다.")
    else:
        delta = oof - reference
        verdict = ("판별 불가 (노이즈 안)" if abs(delta) < NOISE_FLOOR
                   else "개선" if delta > 0 else "악화")
        log(f"  {REFERENCE_EXP} 기준선     : {reference:.4f}   <- 비교 기준")
        log(f"  차이          : {delta:+.4f}   (노이즈 바닥 {NOISE_FLOOR})")
        log(f"  판정          : {verdict}")
        log("")
        log("  -> " + (f"개선 확인. 해당 버전 파일에서 MODE를 \"submit\"으로 바꿔 다시 실행하라"
                       if verdict == "개선" else "제출하지 않는다. 다음 설정을 시도한다."))

    log("")
    log("  참고 (리더보드 점수. 로컬과 스케일이 달라 직접 비교 금지, 격차 약 0.075):")
    log(f"    {LEADERBOARD}")

    row = {"exp": EXP, "설명": 설명, "oof": round(oof, 4),
           "기준": REFERENCE_EXP,
           "기준대비": None if math.isnan(delta) else round(delta, 4),
           "판정": verdict, "클래스정확도": round(100 * class_accuracy, 2),
           "단일MMAC": round(single, 2), "총MMAC": round(total, 2),
           "순전파": 2 if config["tta"] else 1, "에폭": epochs,
           "추가채널": "+".join(config["extra"]) or "-",
           "파라미터": parameters,
           "폴드편차": round(scores.max() - scores.min(), 4),
           "시각": time.strftime("%Y-%m-%d %H:%M")}
    if T.FAST_DEV_RUN:
        # 동작 확인용 실행은 점수가 무의미하므로 누적 기록에 남기지 않는다.
        log("")
        log("  (FAST_DEV_RUN이라 results.csv에 기록하지 않는다)")
    else:
        results = pd.DataFrame([row])
        if RESULTS_PATH.exists():
            previous = pd.read_csv(RESULTS_PATH)
            # 같은 실험을 다시 돌리면 예전 행을 지우고 최신 것만 남긴다.
            previous = previous[previous["exp"] != EXP]
            results = pd.concat([previous, results], ignore_index=True)
        results.to_csv(RESULTS_PATH, index=False)
        log("")
        log(f"누적 결과 ({RESULTS_PATH}):")
        log(results.to_string(index=False))
    write_progress(f"=== v3 [{EXP}] measure 완료 ===\nOOF {oof:.4f} — {verdict}\n"
                   f"총 소요 {format_seconds(time.time() - started)}\n")
    log(f"\n완료. 총 소요 {format_seconds(time.time() - started)}")


def run_submit(config, epochs):
    started = time.time()
    frame = T.train.reset_index(drop=True)
    if T.FAST_DEV_RUN:
        frame = frame.groupby(["sound_class", "azimuth"], sort=True).head(2)
    log(f"\n--- 학습 {len(frame)}개 (검증셋 없음) ---")
    log("  검증셋이 없으므로 마지막 에폭 가중치를 쓴다. 성능은 measure 모드의 OOF로 추정한다.")

    def on_epoch(epoch):
        elapsed = time.time() - started
        write_progress(
            f"=== v3 [{EXP}] submit ===\n"
            f"갱신      : {time.strftime('%H:%M:%S')}\n"
            f"진행      : {epoch}/{epochs} 에폭 ({100 * epoch / epochs:.0f}%)\n"
            f"경과      : {format_seconds(elapsed)}\n"
            f"남은 시간 : 약 {format_seconds(elapsed / epoch * (epochs - epoch))}\n\n"
            "중단해도 됩니다. 다시 실행하면 이어서 갑니다.\n")

    model = train_one(f"{TAG}_full", SEED, config,
                      make_dataset(frame, T.train_audio, True, config, "train"),
                      None, None, epochs, on_epoch)

    test_loader = DataLoader(make_dataset(T.test_run, T.test_audio, False, config, "test"),
                             shuffle=False, **LOADER_OPTS)
    class_prob, az_prob = predict(model, test_loader, config["tta"])

    submission = pd.DataFrame({
        "id": T.test_run["id"].astype(str).tolist(),
        "sound_class": CLASS_NAMES[class_prob.argmax(1)],
        "azimuth": AZ[az_prob.argmax(1)].astype(int)})
    reference = T.sample.set_index(T.sample["id"].astype(str)).loc[
        submission["id"]].reset_index(drop=True)
    assert submission.columns.tolist() == ["id", "sound_class", "azimuth"]
    assert submission["id"].tolist() == reference["id"].astype(str).tolist()
    assert submission["id"].is_unique and not submission.isna().any().any()
    assert set(submission["sound_class"]).issubset(set(T.SOUND_CLASSES))
    assert set(submission["azimuth"].tolist()).issubset(set(int(a) for a in AZ))

    out = WORK / f"{TAG}_submission.csv"
    submission.to_csv(out, index=False)
    save_atomic(WORK / f"{TAG}_full_model.pt", model.state_dict())
    log("")
    log(f"제출 파일 : {out}  ({len(submission)}행)")
    write_progress(f"=== v3 [{EXP}] submit 완료 ===\n{out.name}\n"
                   f"총 소요 {format_seconds(time.time() - started)}\n")
    log(f"완료. 총 소요 {format_seconds(time.time() - started)}")


def run(name, mode="measure", folds=5, epochs=None):
    """실험 하나를 실행한다. 버전 파일들(v1_*.py, v2_*.py)이 이 함수를 부른다.

    name   : CONFIGS의 키. "v2+delta" 처럼 "+"로 조합할 수 있다.
    mode   : "measure" = 5겹 교차검증으로 점수 재기 (약 20분)
             "submit"  = 12,000개 전량 학습해 제출본 만들기 (약 4분)
    folds  : 폴드 수 (measure 모드에서만 의미 있음)
    epochs : None이면 설정에 적힌 값을 쓴다
    """
    global EXP, MODE, N_SPLITS, TAG, LOG_PATH, PROGRESS_PATH, EXTRA_KINDS
    if mode not in ("measure", "submit"):
        raise SystemExit(f"모르는 모드: {mode}. measure 또는 submit")

    EXP, MODE, N_SPLITS = name, mode, folds
    # 동작 확인용(FAST_DEV_RUN) 실행이 진짜 결과 파일을 덮어쓰지 않도록 이름을 분리한다.
    # 예전에 스모크 테스트가 남긴 400개짜리 예측을 "완료된 폴드"로 착각할 뻔했다.
    TAG = ("smoke_" if T.FAST_DEV_RUN else "") + name.replace("+", "_")
    LOG_PATH = WORK / f"{TAG}_train.log"
    PROGRESS_PATH = WORK / f"{TAG}_progress.txt"

    config, 설명 = resolve_config(name)
    EXTRA_KINDS = tuple(config["extra"])
    if epochs is None:
        epochs = config["epochs"]
    if T.FAST_DEV_RUN:
        epochs = 1

    print_header(config, 설명, epochs)
    single, total, parameters = check_mmac(config)

    if mode == "measure":
        run_measure(config, 설명, epochs, single, total, parameters)
    else:
        run_submit(config, epochs)


def main():
    """환경변수로 돌릴 때의 진입점. 평소에는 버전 파일을 쓰는 편이 낫다."""
    run(EXP, MODE, N_SPLITS,
        int(os.environ["EXP_EPOCHS"]) if "EXP_EPOCHS" in os.environ else None)


if __name__ == "__main__":
    main()
