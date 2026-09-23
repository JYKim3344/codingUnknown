#!/usr/bin/env python3
"""클래스 모델을 고정하고 지정한 방향 가중치로 제출·재현 명세를 저장한다."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

os.environ.setdefault("V9_WORKERS", "0")

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import build_candidate as B

X, E, T = B.X, B.engine, B.T


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--source", default="direction_attn_576ep")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--recipe", type=Path, help="추가 학습·변환의 실제 학습 명세")
    parser.add_argument("--class-member", action="append", help="고정 비중 0.55/0.45의 클래스 모델 2개")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not args.name.replace("_", "").isalnum():
        raise ValueError("name에는 영문자·숫자·밑줄만 허용한다")
    torch.set_num_threads(args.threads)
    class_members = args.class_member or ["stereo_mel64", "student_mel128"]
    if len(class_members) != 2:
        raise ValueError("클래스 모델은 정확히 2개 필요하다")
    release = X.PROJECT_ROOT / "output" / "releases" / args.name
    csv_path = X.PROJECT_ROOT / f"submission_{args.name}.csv"
    if csv_path.exists() or release.exists():
        raise FileExistsError("기존 제출·release를 덮어쓰지 않도록 새 name을 지정하세요")
    models = []
    total_mmac = 0.
    manifest = {"name": args.name, "class_weight": .55, "decode": "expected",
                "tta": False, "members": [], "public_score": None,
                "environment": {"python": platform.python_version(),
                                "torch": torch.__version__, "device": str(T.DEVICE)},
                "git_head": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=X.PROJECT_ROOT, text=True).strip()}
    if args.recipe is not None:
        manifest["posttraining_recipe"] = json.loads(args.recipe.read_text())
        manifest["posttraining_recipe_sha256"] = sha256(args.recipe)
    for name in [*class_members, args.source]:
        path = X.IMPROVE_ROOT / name / "full_model.pt"
        if name == args.source and args.checkpoint is not None:
            spec = X.EXPERIMENTS[name]
            if spec["kind"] != "direction":
                raise ValueError("checkpoint override는 방향 모델에만 허용한다")
            path = args.checkpoint.resolve()
            config = spec.get("config_name", "v4")
            shape = E.input_shape_of(E.resolve_config(config)[0])
            shape = (X.direction_in_channels(spec),) + shape[1:]
            model = X.build_direction_model(
                spec["channels"], spec.get("arch", "gap"), spec.get("freq_keep", 1),
                X.direction_in_channels(spec), spec.get("time_stride", 16),
                spec.get("dropout", 0.15))
            mmac = E.count_mmac(model, shape)
            model = model.to(T.DEVICE).eval()
            model.load_state_dict(torch.load(path, map_location=T.DEVICE, weights_only=True))
            head, mono, variant = "azimuth", False, spec.get("feature_variant")
        else:
            model, config, head, mono, mmac, variant = B.member_model(name)
        total_mmac += mmac
        models.append((model, config, head, mono, variant))
        manifest["members"].append({"source": name, "checkpoint": str(path),
                                     "sha256": sha256(path), "mmac": mmac,
                                     "spec": X.EXPERIMENTS[name]})
    if total_mmac >= 100:
        raise ValueError(f"MMAC budget exceeded: {total_mmac}")
    manifest["total_mmac_conv2d_linear"] = total_mmac
    manifest["accounting"] = {
        "included": "All Conv2d and Linear operations, three full models, one pass per model",
        "excluded": "STFT/mel features, mono input transforms, normalization, activation, pooling, attention reduction, decoding",
        "class_input_modes": [X.EXPERIMENTS[name].get(
            "mono_mode", "logmean" if X.EXPERIMENTS[name]["kind"] == "student" else "native")
                              for name in class_members]}
    # 후보·가중치·연산량이 고정된 뒤 test는 예측 목적으로만 읽는다.
    frame = T.test_run.reset_index(drop=True)
    probabilities = []
    for (model, config, head, mono, variant), info in zip(models, manifest["members"]):
        if variant:
            raise ValueError("이 exporter는 기존 spatial 특징만 지원한다")
        dataset = E.make_dataset(frame, T.test_audio, False, E.resolve_config(config)[0], "test")
        loader = DataLoader(dataset, batch_size=64, num_workers=0, shuffle=False)
        probabilities.append(B.predict(model, loader, head, mono, False,
                                        info["spec"].get("mono_mode", "logmean")))
        print(f"predicted {info['source']} rows={len(probabilities[-1])}", flush=True)
    names = np.asarray(T.SOUND_CLASSES)
    cp = B.fusion.geometric_blend(probabilities[0], probabilities[1], .55)
    submission = pd.DataFrame({"id": frame.id.astype(str),
                               "sound_class": names[cp.argmax(1)],
                               "azimuth": B.fusion.decode_azimuth(probabilities[2]).astype(int)})
    checks = B.fusion.check_submission(submission, T.sample, names)
    checks["finite_angles"] = bool(np.isfinite(submission.azimuth.to_numpy()).all())
    if not all(checks.values()):
        raise ValueError(checks)
    for prob in probabilities:
        assert np.isfinite(prob).all() and (prob >= 0).all()
        assert np.allclose(prob.sum(1), 1., atol=2e-6)
    previous = pd.read_csv(X.PROJECT_ROOT / "submission_t06_dir576.csv")
    assert submission.id.equals(previous.id)
    if class_members == ["stereo_mel64", "student_mel128"]:
        assert submission.sound_class.equals(previous.sound_class), "고정 클래스 예측이 달라졌다"
    manifest["checks"] = checks
    manifest["rows"] = len(submission)
    manifest["label_changes_vs_t06"] = int((submission.sound_class != previous.sound_class).sum())
    manifest["azimuth_changes_vs_t06"] = int((submission.azimuth != previous.azimuth).sum())
    release.mkdir(parents=True)
    submission.to_csv(csv_path, index=False)
    manifest["submission"] = str(csv_path)
    manifest["submission_sha256"] = sha256(csv_path)
    manifest["code_hashes"] = {name: sha256(X.PROJECT_ROOT / name) for name in [
        "export_direction_candidate.py", "direction_head_refit.py", "improve_experiments.py",
        "build_candidate.py", "fusion.py", "training_checkpoint.py",
        "run_public080_gpu.py", "public080_gpu.ipynb",
        "output/v9_reproduction/oof/runtime/engine.py",
        "output/v9_reproduction/oof/runtime/gunwoo.py",
        "output/v9_reproduction/oof/runtime/try_cascade_b.py",
        "output/v9_reproduction/oof/runtime/try_quick.py"]}
    # 파일 해시만 남기면 후속 수정 후 같은 소스를 복원할 수 없으므로 함께 보관한다.
    for name in manifest["code_hashes"]:
        destination = release / "source" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((X.PROJECT_ROOT / name).read_bytes())
    manifest["data_hashes"] = {name: sha256(X.PROJECT_ROOT / "data" / name)
                                for name in ["train.csv", "class_map.csv", "sample_submission.csv"]}
    np.savez(release / "test_predictions.npz", ids=frame.id.to_numpy(dtype=str),
             stereo_prob=probabilities[0], student_prob=probabilities[1], az_prob=probabilities[2])
    (release / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"csv": str(csv_path), "mmac": total_mmac, "checks": checks,
                      "sha256": manifest["submission_sha256"]}), flush=True)


if __name__ == "__main__":
    main()
