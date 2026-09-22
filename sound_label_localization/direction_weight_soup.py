#!/usr/bin/env python3
"""같은 초기화에서 학습한 288/576 epoch 방향 모델의 가중치를 평균한다.

확률 앙상블과 달리 최종 추론 모델은 하나이다. 혼합 비중은 1/2로 고정한다.
부모 체크포인트를 각각 독립 복사해 state_dict의 in-place 별칭을 차단한다.
"""

from __future__ import annotations

import argparse
import copy
import json

import numpy as np
import torch

import direction_bn_refresh as R

X, E = R.X, R.E
PARENTS = ("direction_attn_288ep", "direction_attn_576ep")


def average_states(states):
    """부동소수 tensor만 평균하고 정수 batch counter는 큰 값을 보존한다."""
    keys = list(states[0])
    assert all(list(state) == keys for state in states)
    result = {}
    for key in keys:
        values = [state[key].detach().cpu().clone() for state in states]
        assert all(value.shape == values[0].shape for value in values)
        result[key] = (torch.stack(values).mean(0) if values[0].is_floating_point()
                       else torch.stack(values).max(0).values)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    split = "full" if args.full else f"fold{args.fold}"
    output = X.PROJECT_ROOT / "output" / "weight_soup" / "direction_288_576"
    output.mkdir(parents=True, exist_ok=True)
    parents = [X.IMPROVE_ROOT / name / f"{split}_model.pt" for name in PARENTS]
    states = [torch.load(path, map_location="cpu", weights_only=True) for path in parents]
    before = [R.digest(path) for path in parents]
    averaged = average_states(states)
    model, _, spec = R.make_model(PARENTS[-1], split)
    model.load_state_dict(averaged)
    path = output / f"{split}_model.pt"
    torch.save(averaged, path)
    report = {"split": split, "parents": [str(p) for p in parents],
              "parent_sha256": before, "weights": [.5, .5], "checkpoint_sha256": R.digest(path),
              "mmac": X.engine.count_mmac(copy.deepcopy(model).cpu(), (5, 128, 101)),
              "batch_norm": "Average of parent buffers; no recalibration",
              "source_epochs": [288, 576], "inference_passes": 1}
    if not args.full:
        frame, folds = X.folds()
        val = frame[folds == args.fold].reset_index(drop=True)
        outputs = []
        with torch.inference_mode():
            for batch in R.loader(val, spec):
                outputs.append(model(batch["features"].to(X.T.DEVICE))[1].softmax(-1).cpu().numpy())
        probability = np.concatenate(outputs)
        np.savez(output / f"{split}_pred.npz", az_prob=probability, ids=val.id.to_numpy(dtype=str))
        baseline = E.assemble(["stereo_mel64", "student_mel128"], PARENTS[-1], [args.fold], .55)
        candidate = dict(baseline)
        candidate["pred_az"] = E.fusion.decode_azimuth(probability)
        report["baseline"] = E.metrics(baseline)
        report["candidate"] = E.metrics(candidate)
        report["fit_ids"] = frame[folds != args.fold].id.tolist()
        report["val_ids"] = val.id.tolist()
        report["comparison"] = E.paired_bootstrap(candidate, baseline, iterations=2000)
        print(json.dumps({key: report[key] for key in ["baseline", "candidate", "comparison"]}), flush=True)
    assert before == [R.digest(path) for path in parents], "부모 체크포인트가 변경됐다"
    (output / f"{split}_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"saved {path}", flush=True)


if __name__ == "__main__":
    main()
