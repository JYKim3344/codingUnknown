#!/usr/bin/env python3
"""방향 하이퍼파라미터 배선이 기존 학습과 동일한지, 각 손잡이가 실제로 먹는지 검사한다.

두 가지를 본다.

1. **중립성**: 새 인자를 기본값으로 두면 패치 전 코드와 학습 결과가 정확히 같아야 한다.
   같지 않으면 스윕의 모든 차이가 배선 부작용과 섞여 해석 불가가 된다.
   패치 전 원본은 스크래치패드 사본을 별도 모듈로 불러 비교한다.
2. **유효성**: lr·weight_decay·eta_min·clip_norm·soft_sigma·dropout·batch_size를
   바꾸면 학습 결과가 **달라져야** 한다. 조용히 무시되는 인자가 없는지 확인한다.

CPU·worker 0·24개 표본·2 epoch로 돌린다. test 오디오는 읽지 않는다.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

os.environ.setdefault("V9_WORKERS", "0")

import torch

import improve_experiments as X

# 패치 전 원본 보관본. 모듈이 PROJECT_ROOT를 __file__에서 계산하므로 실행 시에만
# 프로젝트 폴더로 임시 복사해 불러오고, 끝나면 지운다.
ARCHIVE = Path(__file__).resolve().parent / "smoke_fixtures/improve_experiments.prepatch.py"
BACKUP = Path(__file__).resolve().parent / "_improve_prepatch.py"
ROWS, EPOCHS = 24, 2
LOADER = {"batch_size": 4, "num_workers": 0, "pin_memory": False}


def load_old():
    spec = importlib.util.spec_from_file_location("improve_old", BACKUP)
    module = importlib.util.module_from_spec(spec)
    sys.modules["improve_old"] = module
    spec.loader.exec_module(module)
    return module


def frame():
    return X.T.train.reset_index(drop=True).head(ROWS)


def train(module, **kwargs):
    module.engine.LOADER_OPTS = dict(LOADER)
    base = X.EXPERIMENTS[X.DIRECTION_HP_BASE]
    torch.manual_seed(0)
    model = module.train_direction(
        frame(), 17, EPOCHS, lambda *a, **k: None, "smoke", base["channels"],
        config_name=base["config_name"], arch=base["arch"],
        freq_keep=base["freq_keep"], **kwargs, **base["aug"])
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def same(a, b):
    if set(a) != set(b):
        return False
    return all(torch.equal(a[k], b[k]) for k in a)


def main():
    if not ARCHIVE.exists():
        raise SystemExit(f"패치 전 원본 보관본이 없다: {ARCHIVE}")
    import shutil
    shutil.copyfile(ARCHIVE, BACKUP)
    try:
        old = load_old()
    finally:
        BACKUP.unlink(missing_ok=True)

    reference = train(old)
    neutral = train(X)
    assert same(reference, neutral), "기본값 배선이 패치 전과 다르다"
    print(f"중립성 PASS — 텐서 {len(reference)}개 전부 일치")

    explicit = train(X, lr=1.5e-3, weight_decay=1e-4, eta_min=1e-5,
                     clip_norm=5.0, soft_sigma=1.2, dropout=0.15, batch_size=None)
    assert same(reference, explicit), "기본값을 명시했더니 결과가 달라졌다"
    print("기본값 명시 PASS")

    knobs = {"lr": 1.0e-3, "weight_decay": 1e-3, "eta_min": 0.0, "clip_norm": 0.01,
             "soft_sigma": 0.9, "dropout": 0.5, "batch_size": 8}
    for key, value in knobs.items():
        changed = train(X, **{key: value})
        assert not same(reference, changed), f"{key}={value}가 학습에 반영되지 않는다"
        print(f"  {key:13s} -> {value!r:8} 반영 확인")

    ema = train(X, ema=0.9999)
    assert not same(reference, ema), "ema가 반영되지 않는다"
    print("  ema           -> 0.9999   반영 확인")

    hit = train(X, azimuth_loss="soft_hit", hit_weight=1.0)
    assert not same(reference, hit), "soft_hit 손실이 반영되지 않는다"
    print("  azimuth_loss  -> soft_hit 반영 확인")

    # 팀원 h1(try_azloss.make_loss)과 같은 식인지 무작위 logit으로 대조한다.
    import numpy as np
    import torch.nn.functional as F
    az = np.asarray(X.T.AZIMUTHS, dtype=float)
    tolerance = sum((np.abs(az[:, None] - az[None, :]) <= d).astype(float) for d in (5, 10, 20))
    generator = torch.Generator().manual_seed(3)
    logits = torch.randn(64, len(az), generator=generator)
    target = torch.randint(0, len(az), (64,), generator=generator)
    soft = X.T.SoftAzimuthCELoss(azimuths=X.T.AZIMUTHS, sigma=1.2)
    team = soft(logits, target) - 1.0 * (torch.softmax(logits, -1)
                                          * torch.as_tensor(tolerance / 3.0, dtype=torch.float32)[target]).sum(-1).mean()
    ours = X.SoftExpectedHitLoss(X.T.AZIMUTHS, 1.2, 1.0)(logits, target)
    assert torch.allclose(team, ours, atol=1e-6), (float(team), float(ours))
    print(f"  soft_hit 식 == 팀원 s12_hit (차이 {abs(float(team - ours)):.1e})")
    print("\n모든 검사 PASS")


if __name__ == "__main__":
    main()
