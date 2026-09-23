"""로컬 방향 학습의 epoch 경계 상태를 원자적으로 저장한다.

다중 persistent worker의 프로세스 내부 난수는 저장하지 않는다. 재개 시 모델·
optimizer·scheduler·주 프로세스 난수를 복원하지만 증강열의 비트 단위 일치는
보장하지 않는다. 중간 파일은 이 코드가 로컬에서 만든 것만 읽는다.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch


def source_hashes(paths):
    return {str(Path(path).resolve()): hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for path in paths}


def contract_for(frame, settings):
    ids = json.dumps(frame.id.astype(str).tolist(), separators=(",", ":"))
    return {
        "version": 1,
        "fit_ids_sha256": hashlib.sha256(ids.encode()).hexdigest(),
        "settings": json.loads(json.dumps(settings)),
    }


def save_checkpoint(path, contract, model, optimizer, scheduler, epoch,
                    generator, averager=None, step=0):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "contract": contract, "epoch": epoch, "step": step,
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "ema": averager.module.state_dict() if averager is not None else None,
        "random": random.getstate(), "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(), "generator": generator.get_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "worker_rng_restored": False,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def restore_checkpoint(path, contract, model, optimizer, scheduler, generator,
                       averager=None):
    # 외부 checkpoint를 받는 API가 아니다. 자체 생성한 로컬 상태만 복원한다.
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["contract"] != contract:
        raise ValueError(f"Checkpoint contract mismatch: {path}")
    if (state["ema"] is None) != (averager is None):
        raise ValueError("Checkpoint EMA configuration mismatch")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if averager is not None:
        averager.module.load_state_dict(state["ema"])
    random.setstate(state["random"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    generator.set_state(state["generator"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])
    return int(state["epoch"]), int(state["step"])
