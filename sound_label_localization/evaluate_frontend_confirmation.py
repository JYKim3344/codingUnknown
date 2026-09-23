"""분류 입력 후보를 고정 결합으로 확인하고, 음색 군집 단위 불확실성도 기록한다."""

import argparse
import json
from pathlib import Path

import numpy as np

import evaluate_oof as E


def group_bootstrap(candidate, baseline, iterations=2000):
    frame, _ = E.X.folds()
    groups = np.load(E.PROJECT_ROOT / "output/source_groups/groups_75.npy")
    lookup = dict(zip(frame.id.astype(str), groups))
    group_ids = np.array([lookup[str(value)] for value in candidate["ids"]])
    true_c, true_a = candidate["true_class"], candidate["true_az"]
    rng = np.random.default_rng(8103)
    class_groups = []
    for label in E.T.SOUND_CLASSES:
        selected = np.unique(group_ids[true_c == label])
        class_groups.append([np.flatnonzero(group_ids == group) for group in selected])
    differences = []
    for _ in range(iterations):
        index = np.concatenate([group_list[j] for group_list in class_groups
                                for j in rng.integers(0, len(group_list), len(group_list))])
        args = (true_c[index], true_a[index])
        candidate_score = E.joint_of(*args, candidate["pred_class"][index],
                                     candidate["pred_az"][index], E.T.SOUND_CLASSES)
        baseline_score = E.joint_of(*args, baseline["pred_class"][index],
                                    baseline["pred_az"][index], E.T.SOUND_CLASSES)
        differences.append(candidate_score-baseline_score)
    return {"ci95_low": float(np.percentile(differences, 2.5)),
            "ci95_high": float(np.percentile(differences, 97.5)),
            "prob_positive": float((np.asarray(differences) > 0).mean()),
            "iterations": iterations, "groups": len(np.unique(group_ids)),
            "unit": "train-only acoustic similarity clusters, not known source/environment IDs"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate")
    parser.add_argument("--folds", default="0,1")
    parser.add_argument("--direction", default="direction_attn_576ep")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    folds = [int(value) for value in args.folds.split(",")]
    baseline = E.assemble(["stereo_mel64", "student_mel128"], args.direction, folds, .55)
    candidate = E.assemble(["stereo_mel64", args.candidate], args.direction, folds, .55)
    report = {"candidate_name": args.candidate, "direction": args.direction,
              "class_weight": .55, "folds": folds, "baseline": E.metrics(baseline),
              "candidate": E.metrics(candidate),
              "paired_bootstrap": E.paired_bootstrap(candidate, baseline),
              "acoustic_group_bootstrap": group_bootstrap(candidate, baseline)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({key: report[key] for key in
                     ["candidate_name", "paired_bootstrap", "acoustic_group_bootstrap"]}), flush=True)


if __name__ == "__main__":
    main()
