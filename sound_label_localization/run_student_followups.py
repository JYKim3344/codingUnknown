#!/usr/bin/env python3
"""학생 후보를 확인 평가·전량 학습·CSV 생성까지 진행한다. Kaggle 제출은 하지 않는다."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("V9_WORKERS", "10")


def run(*arguments):
    subprocess.run([sys.executable, "-u", *arguments], check=True, cwd=ROOT)


def wait_for_direction():
    prediction = ROOT / "output/improve/direction_attn_576ep/fold1_pred.npz"
    r0 = ROOT / "output/gpu1152_confirmation/r0.json"
    deadline = time.monotonic() + 8 * 3600
    while not prediction.exists():
        if r0.exists():
            decision = json.loads(r0.read_text())
            if decision["comparison"]["observed_delta"] <= 0:
                # 1152 파이프라인은 이 조건에서 R0 뒤 종료하므로 중복 학습하지 않는다.
                print("1152 R0 rejected; training the 576 fold1 control for student confirmation.", flush=True)
                run("improve_experiments.py", "direction_attn_576ep", "--folds", "1")
                break
        if time.monotonic() > deadline:
            raise TimeoutError("기준 방향 fold1 대기가 8시간을 넘었다")
        print("Waiting for direction_attn_576ep fold1; no test inference or submission.", flush=True)
        time.sleep(30)
    # np.savez가 완료되기 직전 파일을 발견할 수 있으므로 실제 읽기까지 확인한다.
    import numpy as np
    for attempt in range(5):
        try:
            with np.load(prediction, allow_pickle=False) as data:
                assert data["az_prob"].shape == (2400, 25)
            return
        except (OSError, ValueError):
            if attempt == 4:
                raise
            time.sleep(1)


def main():
    if not (ROOT / "output/class_attention_study/r0.json").exists():
        run("run_power_mean_study.py", "--study", "class_attention")
    eligible = []
    for study, directory in [("power", "power_mean_study"),
                             ("class_attention", "class_attention_study")]:
        report_dir = ROOT / "output" / directory
        decision = json.loads((report_dir / "r0.json").read_text())
        if not decision["passed"]:
            continue
        eligible.append(study)
        if not (report_dir / "fold1_provenance.json").exists():
            run("run_power_mean_study.py", "--study", study, "--stage", "fit1")
    if not eligible:
        print("No student passed R0.", flush=True)
        return
    wait_for_direction()
    for study in eligible:
        run("run_power_mean_study.py", "--study", study, "--stage", "confirm")


if __name__ == "__main__":
    main()
