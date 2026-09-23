#!/usr/bin/env python3
"""고정 r84 모델의 클래스 기하결합 비중을 R0 선택, R1 확인으로 검사한다."""

import json
from pathlib import Path

import evaluate_oof as E


ROOT = Path(__file__).resolve().parent / "output/fusion_weight_study"
PAIR = ["stereo_mel64", "r84_dual_stats"]
DIRECTION = "direction_attn_576ep"
BASE = 0.55
GRID = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    contract = {"pair": PAIR, "direction": DIRECTION, "baseline_weight": BASE,
                "grid": GRID, "selection_fold": 0, "confirmation_fold": 1,
                "r0_min_delta": 0.002, "r1_min_delta": 0,
                "combined_ci95_low_must_be_positive": True,
                "test_used": False}
    path = ROOT / "contract.json"
    if path.exists():
        assert json.loads(path.read_text()) == contract
    else:
        save(path, contract)
    reference0 = E.assemble(PAIR, DIRECTION, [0], BASE)
    base0 = E.metrics(reference0)["joint"]
    rows = []
    for weight in GRID:
        part = E.assemble(PAIR, DIRECTION, [0], weight)
        score = E.metrics(part)["joint"]
        rows.append({"weight": weight, "r0_joint": score, "r0_delta": score - base0})
    best = max(rows, key=lambda row: row["r0_joint"])
    report = {"r0": rows, "selected": best, "passed": False}
    if best["weight"] != BASE and best["r0_delta"] >= contract["r0_min_delta"]:
        weight = best["weight"]
        candidate1 = E.assemble(PAIR, DIRECTION, [1], weight)
        reference1 = E.assemble(PAIR, DIRECTION, [1], BASE)
        candidate = E.assemble(PAIR, DIRECTION, [0, 1], weight)
        reference = E.assemble(PAIR, DIRECTION, [0, 1], BASE)
        delta1 = E.metrics(candidate1)["joint"] - E.metrics(reference1)["joint"]
        comparison = E.paired_bootstrap(candidate, reference)
        report["r1_delta"] = delta1
        report["combined"] = comparison
        report["passed"] = bool(delta1 >= 0 and comparison["ci95_low"] > 0)
    save(ROOT / "report.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
