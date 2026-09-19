#!/usr/bin/env python3
"""여러 구성을 같은 5-fold OOF에서 나란히 잰다. 승격 판정용 표를 만든다."""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

import candidates
import fusion

NAMES = fusion.class_names()


def measure(student, direction, up):
    """설정을 바깥 fold에서만 고르고, 그 설정으로 전체 OOF와 fold별 점수를 낸다."""
    parts = candidates.load_oof_parts(student, direction, up)
    picks, crossfit = fusion.crossfit_rules(parts, NAMES)
    unanimous = len(set(picks)) == 1
    setting = picks[0]
    fixed = fusion.evaluate(parts, NAMES, *setting)
    per_fold = [fusion.evaluate([p], NAMES, *setting)["joint"] for p in parts]
    return {"parts": parts, "picks": picks, "crossfit": crossfit, "unanimous": unanimous,
            "setting": setting, "fixed": fixed, "per_fold": per_fold}


COMBOS = {
    "v9 기준선(argmax·산술)": ("v9", "v9", "v9", 0.5, 0.5),
    "v9+roll(argmax·산술)": ("v9", "roll", "v9", None, None),
    "c1": ("v9", "roll", "v9", None, None),
    "c1+student_noise": ("student_noise", "roll", "v9", None, None),
    "c1+direction_roll_eq": ("v9", "direction_roll_eq", "v9", None, None),
    "c1+v4up_eq": ("v9", "roll", "v4up_eq", None, None),
    "student_noise+dir_eq": ("student_noise", "direction_roll_eq", "v9", None, None),
    "student_noise+v4up_eq": ("student_noise", "roll", "v4up_eq", None, None),
    "셋 다": ("student_noise", "direction_roll_eq", "v4up_eq", None, None),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--members", nargs=3, action="append", default=None,
                        metavar=("STUDENT", "DIRECTION", "UP"),
                        help="임의 구성원 3개를 직접 지정한다. 여러 번 줄 수 있다.")
    parser.add_argument("--labels", nargs="*", default=None)
    args = parser.parse_args()
    combos = dict(COMBOS)
    if args.members:
        labels = args.labels or [f"{m[0]}|{m[1]}|{m[2]}" for m in args.members]
        combos = {label: (m[0], m[1], m[2], None, None)
                  for label, m in zip(labels, args.members)}
    rows, crossfits = [], {}
    for name, (student, direction, up, aw, cw) in combos.items():
        if args.only and name not in args.only:
            continue
        if name == "v9+roll(argmax·산술)":
            parts = candidates.load_oof_parts(student, direction, up)
            fixed = fusion.evaluate(parts, NAMES, 0.5, 0.5, "arithmetic", "argmax")
            per_fold = [fusion.evaluate([p], NAMES, 0.5, 0.5, "arithmetic", "argmax")["joint"]
                        for p in parts]
            weights = (0.5, 0.5)
        elif aw is not None:
            parts = candidates.load_oof_parts(student, direction, up)
            fixed = fusion.evaluate(parts, NAMES, aw, cw, "arithmetic", "argmax")
            per_fold = [fusion.evaluate([p], NAMES, aw, cw, "arithmetic", "argmax")["joint"]
                        for p in parts]
            weights = (aw, cw)
        else:
            try:
                result = measure(student, direction, up)
            except FileNotFoundError as error:
                print(f"건너뜀 {name}: {error}")
                continue
            fixed, per_fold = result["fixed"], result["per_fold"]
            weights = result["setting"][:2]
            if not result["unanimous"]:
                print(f"주의 {name}: fold마다 다른 설정 {result['picks']}")
            crossfits[name] = result["crossfit"]["joint"]
        rows.append({"구성": name, "az_w": weights[0], "cls_w": weights[1],
                     "joint": fixed["joint"], "class%": fixed["class_accuracy"],
                     "±5°": fixed["azimuth_5"], "±10°": fixed["azimuth_10"],
                     "최소fold": min(per_fold), "fold편차": max(per_fold) - min(per_fold),
                     "교차적합": crossfits.get(name, float("nan"))})
    table = pd.DataFrame(rows)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.6f}"))


if __name__ == "__main__":
    main()
