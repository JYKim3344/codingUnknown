#!/usr/bin/env python3
"""임의의 구성원 조합으로 제출 파일을 만든다 — 클래스 N개 + 방향 M개, TTA 선택.

`build_c28.py`가 c28 구성에 고정돼 있어 매번 새 스크립트를 쓰게 되므로 일반화했다.
구성은 명령줄로 준다.

  python build_candidate.py --name c29 \
      --class-member stereo_mel64 --class-member stereo_mel128_slim --class-weight 0.55 \
      --direction direction_attn_w80 --direction-tta \
      --compare submission_c27.csv

연산량은 실측해서 찍고 100 MMAC를 넘으면 멈춘다. TTA는 순전파 2회로 센다.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import fusion
import improve_experiments as X

engine, T = X.engine, X.T
PROJECT_ROOT = Path(__file__).resolve().parent
MIRROR = [list(T.AZIMUTHS).index(-a) for a in T.AZIMUTHS]


def member_model(name: str):
    """실험 이름으로 모델·특징설정·mono 여부·연산량을 만든다."""
    spec = X.EXPERIMENTS[name]
    config = spec.get("config_name", "v4")
    shape = engine.input_shape_of(engine.resolve_config(config)[0])
    if spec["kind"] == "direction":
        model = X.build_direction_model(
            spec["channels"], spec.get("arch", "gap"), spec.get("freq_keep", 1),
            X.direction_in_channels(spec), spec.get("time_stride", 16),
            spec.get("dropout", 0.15))
        head, mono = "azimuth", False
        shape = (X.direction_in_channels(spec),) + shape[1:]
    else:
        mono = spec.get("mono", False) or spec["kind"] in ("student", "student_mt")
        if mono:
            import try_cascade_b as B
            B.configure(use_hand=False)
            with X.mono_input_shape((1,) + shape[1:]):
                factory = X.MonoClassAttentionTCN if spec.get("class_attention") else B.MonoTCN
                model = factory(0)
            shape = (1,) + shape[1:]
        else:
            model = X.build_class_model(spec.get("arch", "tcn"), (5,) + shape[1:],
                                        se=spec.get("se", False), width=spec.get("width"),
                                        time_stride=spec.get("time_stride", 8),
                                        dilations=spec.get("dilations", (1, 2, 4)))
            shape = (5,) + shape[1:]
        head = "class"
    mmac = engine.count_mmac(model, shape)
    path = X.IMPROVE_ROOT / name / "full_model.pt"
    if not path.exists():
        raise SystemExit(f"전량 가중치가 없다: {path}")
    model.load_state_dict(torch.load(path, map_location=T.DEVICE, weights_only=True))
    return (model.to(T.DEVICE).eval(), config, head, mono, mmac,
            spec.get("feature_variant"))


def predict(model, loader, head, mono, tta, mono_mode="logmean"):
    out = []
    with torch.inference_mode():
        for batch in loader:
            features = batch["features"].to(T.DEVICE)
            x = X.student_features(features, mono_mode) if mono else features
            logits = model(x)
            if head == "azimuth":
                logits = logits[1]
            probability = torch.softmax(logits, -1)
            if tta:
                mirrored = T.mirror_features(features)
                logits2 = model(X.student_features(mirrored, mono_mode) if mono else mirrored)
                if head == "azimuth":
                    logits2 = logits2[1]
                second = torch.softmax(logits2, -1)
                if head == "azimuth":
                    second = second[:, MIRROR]
                probability = (probability + second) / 2.0
            out.append(probability.cpu().numpy())
    return np.concatenate(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--class-member", action="append", required=True)
    parser.add_argument("--class-weight", type=float, default=0.55,
                        help="첫 구성원의 비중(기하평균 결합). 3개면 앞 둘을 0.5로 섞고 이 값으로 셋째를 섞는다")
    parser.add_argument("--class-tta", action="store_true")
    parser.add_argument("--direction", action="append", required=True)
    parser.add_argument("--direction-weight", type=float, default=0.70)
    parser.add_argument("--direction-tta", action="store_true")
    parser.add_argument("--compare", action="append", default=[])
    args = parser.parse_args()

    test = T.test_run.reset_index(drop=True)
    ids = test["id"].astype(str).tolist()
    names = np.asarray(T.SOUND_CLASSES)

    loaders = {}

    def loader_for(config, feature_variant=None):
        # D1 변종은 캐시 키에 안 들어가므로 test 캐시를 쓰면 안 된다(§4.2).
        # 같은 config라도 변종이 다르면 다른 loader다.
        key = (config, feature_variant)
        if key not in loaders:
            if feature_variant:
                loaders[key] = X.plain_loader(test, T.test_audio, None, config,
                                              feature_variant=feature_variant)
            else:
                loaders[key] = DataLoader(
                    engine.make_dataset(test, T.test_audio, False,
                                        engine.resolve_config(config)[0], "test"),
                    shuffle=False, **engine.LOADER_OPTS)
        return loaders[key]

    total = 0.0
    class_probs, direction_probs = [], []
    for name in args.class_member:
        model, config, head, mono, mmac, variant = member_model(name)
        passes = 2 if args.class_tta else 1
        total += mmac * passes
        print(f"  클래스 {name:24s} {mmac:7.4f} x{passes} MMAC")
        class_probs.append(predict(model, loader_for(config, variant), head, mono,
                                   args.class_tta, X.EXPERIMENTS[name].get("mono_mode", "logmean")))
    for name in args.direction:
        model, config, head, mono, mmac, variant = member_model(name)
        passes = 2 if args.direction_tta else 1
        total += mmac * passes
        label = f"{name} [{variant}]" if variant else name
        print(f"  방향   {label:24s} {mmac:7.4f} x{passes} MMAC")
        direction_probs.append(predict(model, loader_for(config, variant), head, mono,
                                       args.direction_tta))
    print(f"추론 연산량 합계 {total:.4f} MMAC")
    if total >= 100.0:
        raise SystemExit(f"규정 위반: {total:.4f} >= 100 MMAC")

    class_prob = class_probs[0]
    if len(class_probs) == 2:
        class_prob = fusion.geometric_blend(class_probs[0], class_probs[1], args.class_weight)
    elif len(class_probs) == 3:
        pair = fusion.geometric_blend(class_probs[0], class_probs[1], 0.5)
        class_prob = fusion.geometric_blend(pair, class_probs[2], args.class_weight)
    azimuth_prob = direction_probs[0]
    if len(direction_probs) == 2:
        azimuth_prob = (args.direction_weight * direction_probs[0]
                        + (1 - args.direction_weight) * direction_probs[1])
        azimuth_prob /= azimuth_prob.sum(1, keepdims=True)

    submission = pd.DataFrame({
        "id": ids,
        "sound_class": names[class_prob.argmax(1)],
        "azimuth": fusion.decode_azimuth(azimuth_prob, "expected").astype(int),
    })
    path = PROJECT_ROOT / f"submission_{args.name}.csv"
    submission.to_csv(path, index=False)
    checks = fusion.check_submission(submission, T.sample, names)
    print("형식 검사:", checks)
    if not all(checks.values()):
        raise SystemExit(checks)
    print("SHA-256:", hashlib.sha256(path.read_bytes()).hexdigest())
    for other in args.compare:
        previous = pd.read_csv(PROJECT_ROOT / other).sort_values("id").reset_index(drop=True)
        current = submission.sort_values("id").reset_index(drop=True)
        print(f"{other} 대비 label {int((previous.sound_class != current.sound_class).sum())} "
              f"/ azimuth {int((previous.azimuth != current.azimuth).sum())}")
    print(f"저장 {path}")


if __name__ == "__main__":
    main()
