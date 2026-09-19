#!/usr/bin/env python3
"""후보 c28: 클래스 스테레오 2개 + 방향 2개 앙상블.

c27(Public 0.76890)이 방향 모델 교체만으로 c8 대비 +0.00444를 냈다. 방향이 이
프로젝트에서 유일하게 Public으로 전달되는 축이므로 방향에 예산을 더 쓴다.

바뀐 것 두 가지다.
1. 클래스 분기에서 모노 MonoTCN(32.42 MMAC)을 빼고 스테레오 mel128을 65% 폭으로
   넣는다. 69.35 -> 54.13 MMAC인데 클래스 정확도는 89.65% -> 89.67%로 같다.
2. 남은 예산으로 **두 번째 방향 모델**(GCC-PHAT 입력, 절반 폭)을 넣어 방향을
   앙상블한다. 단독으로는 ±5° 93.66%로 약하지만 입력이 달라 결합에서 이긴다.

fold 0~3 기준 joint 0.87540(c27) -> 0.87757. 총 93.887 MMAC.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import candidates
import fusion
import improve_experiments as improve

engine, T = improve.engine, improve.T
PROJECT_ROOT = Path(__file__).resolve().parent
IMPROVE = PROJECT_ROOT / "output" / "improve"

CLASS_WEIGHT = 0.55          # stereo_mel64 비중
DIRECTION_WEIGHT = 0.70      # direction_attn 비중
MMAC = {"stereo_mel64": 36.9328, "stereo_mel128_slim": 17.1973,
        "direction_attn": 29.2393, "direction_gcc_half": 10.5176}


def loader(frame, config_name, gcc_phat=False):
    config, _ = engine.resolve_config(config_name)
    if gcc_phat:
        dataset = improve.WaveAugmentDataset(frame, T.test_audio, False, config,
                                             gcc_phat=True)
    else:
        dataset = engine.make_dataset(frame, T.test_audio, False, config, "test")
    return DataLoader(dataset, shuffle=False, **engine.LOADER_OPTS)


def predict(model, data_loader, head):
    model.eval()
    out = []
    with torch.inference_mode():
        for batch in data_loader:
            features = batch["features"].to(T.DEVICE)
            logits = model(features)
            if head == "azimuth":
                logits = logits[1]
            out.append(torch.softmax(logits, -1).cpu().numpy())
    return np.concatenate(out)


def main():
    test = T.test_run.reset_index(drop=True)
    ids = test["id"].astype(str).tolist()
    total = sum(MMAC.values())
    assert total < 100.0, total
    print(f"추론 연산량 {total:.4f} MMAC")

    shape64 = engine.input_shape_of(engine.resolve_config("v4")[0])
    shape128 = engine.input_shape_of(engine.resolve_config("v4+mel128")[0])
    slim95 = tuple(int(round(c * 0.95)) for c in T.DEFAULT_CHANNELS)
    slim50 = tuple(int(round(c * 0.50)) for c in T.DEFAULT_CHANNELS)

    members = [
        ("stereo_mel64", improve.build_class_model("tcn", (5,) + shape64[1:]),
         loader(test, "v4"), "class"),
        ("stereo_mel128_slim", improve.build_class_model("tcn", (5,) + shape128[1:], width=65),
         loader(test, "v4+mel128"), "class"),
        ("direction_attn", improve.build_direction_model(slim95, "attn", 4, 5),
         loader(test, "v4+mel128"), "azimuth"),
        ("direction_gcc_half", improve.build_direction_model(slim50, "attn", 4, 6),
         loader(test, "v4+mel128", gcc_phat=True), "azimuth"),
    ]
    probs = {}
    for name, model, data_loader, head in members:
        path = IMPROVE / name / "full_model.pt"
        if not path.exists():
            raise FileNotFoundError(f"전량 가중치가 없다: {path}")
        model = model.to(T.DEVICE)
        model.load_state_dict(torch.load(path, map_location=T.DEVICE, weights_only=True))
        probs[name] = predict(model, data_loader, head)
        print(f"  {name}: {probs[name].shape}")

    class_prob = fusion.geometric_blend(probs["stereo_mel64"],
                                        probs["stereo_mel128_slim"], CLASS_WEIGHT)
    azimuth_prob = (DIRECTION_WEIGHT * probs["direction_attn"]
                    + (1.0 - DIRECTION_WEIGHT) * probs["direction_gcc_half"])
    azimuth_prob /= azimuth_prob.sum(1, keepdims=True)
    names = np.asarray(T.SOUND_CLASSES)
    submission = pd.DataFrame({
        "id": ids,
        "sound_class": names[class_prob.argmax(1)],
        "azimuth": fusion.decode_azimuth(azimuth_prob, "expected").astype(int),
    })
    out = PROJECT_ROOT / "output" / "candidates" / "c28"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "submission_c28.csv"
    submission.to_csv(path, index=False)
    checks = fusion.check_submission(submission, T.sample, names)
    print("형식 검사:", checks)
    if not all(checks.values()):
        raise RuntimeError(checks)
    print("SHA-256:", hashlib.sha256(path.read_bytes()).hexdigest())
    for other, label in [("submission_c27.csv", "c27"), ("submission_c8.csv", "c8")]:
        previous = pd.read_csv(PROJECT_ROOT / other).sort_values("id").reset_index(drop=True)
        current = submission.sort_values("id").reset_index(drop=True)
        print(f"{label} 대비 label {int((previous.sound_class != current.sound_class).sum())} "
              f"/ azimuth {int((previous.azimuth != current.azimuth).sum())}")


if __name__ == "__main__":
    main()
