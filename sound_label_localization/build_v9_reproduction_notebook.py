#!/usr/bin/env python3
"""고정된 SON v9 소스를 내장한 재현 notebook을 생성한다."""

from __future__ import annotations

import hashlib
import json
import subprocess
import textwrap
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REPOSITORY = ROOT.parent
SOURCE_COMMIT = "b3dcedf"
DESTINATION = ROOT / "v9_reproduction.ipynb"
MODULE_PATHS = {
    "gunwoo.py": "sound_label_localization/work/gunwoo.py",
    "engine.py": "sound_label_localization/work/engine.py",
    "feature_test.py": "sound_label_localization/work/feature_test.py",
    "try_cascade.py": "sound_label_localization/work/try_cascade.py",
    "try_cascade_b.py": "sound_label_localization/work/try_cascade_b.py",
    "try_quick.py": "sound_label_localization/work/try_quick.py",
    "v8_distill.py": "sound_label_localization/work/v8_distill.py",
    "v9_direction.py": "sound_label_localization/work/v9_direction.py",
    "oof_v8_v9.py": "sound_label_localization/work/oof_v8_v9.py",
}


def git_source(path: str) -> str:
    result = subprocess.run(
        ["git", "show", f"{SOURCE_COMMIT}:{path}"],
        cwd=REPOSITORY,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def markdown(source: str) -> dict[str, object]:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source: str) -> dict[str, object]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def main() -> None:
    sources = {name: git_source(path) for name, path in MODULE_PATHS.items()}
    hashes = {name: hashlib.sha256(value.encode()).hexdigest() for name, value in sources.items()}
    cells: list[dict[str, object]] = [
        markdown(textwrap.dedent(f"""
            # SON v9 완전 재현

            이 notebook은 `origin/SON`의 `{SOURCE_COMMIT}` 커밋에서 Public **0.74748**을 만든
            v9 학습·검증·제출 코드를 현재 프로젝트 실행 방식으로 고정한 재현본이다.

            - 목표 OOF: Joint `0.8347`, label accuracy `86.48%`, azimuth ±5° `92.8%`
            - 추론: V4Up `36.94` + MonoTCN 학생 B `33.21` + 방향 전용 `28.79` = `98.94 MMAC`
            - 외부 데이터·pretrained weight를 사용하지 않는다.
            - OOF 모드에서는 test audio를 추론하지 않는다.
            - Full 모드에서만 전체 train 학습 후 test 추론 및 CSV 생성을 수행한다.

            실행 모드는 환경변수 `V9_RUN_MODE`로 고른다.

            - `smoke`: 축소 데이터·1 epoch로 OOF와 제출 경로 전체 점검
            - `oof`: 5-fold 전체 재현
            - `full`: 전체 train 재학습 후 `submission_v9_reproduced.csv` 생성

            원본 모듈은 아래 cell에 문자열로 내장되어 있으므로 SON 브랜치 checkout이 필요 없다.
            실행 산출물은 `output/v9_reproduction/<mode>/`에 격리된다.
        """).strip() + "\n"),
        code(textwrap.dedent("""
            from pathlib import Path
            import hashlib
            import importlib
            import json
            import os
            import shutil
            import sys

            PROJECT_ROOT = Path.cwd().resolve()
            if not (PROJECT_ROOT / "data" / "train.csv").is_file():
                candidates = [p for base in (Path.cwd(), *Path.cwd().parents)
                              for p in (base, base / "sound_label_localization")]
                PROJECT_ROOT = next(
                    (p.resolve() for p in candidates if (p / "data" / "train.csv").is_file()),
                    None,
                )
            if PROJECT_ROOT is None:
                raise FileNotFoundError("data/train.csv가 있는 프로젝트 경로를 찾지 못했습니다.")

            RUN_MODE = os.environ.get("V9_RUN_MODE", "smoke").strip().lower()
            if RUN_MODE not in {"smoke", "oof", "full"}:
                raise ValueError("V9_RUN_MODE는 smoke, oof, full 중 하나여야 합니다.")
            OUTPUT_ROOT = PROJECT_ROOT / "output" / "v9_reproduction" / RUN_MODE
            RUNTIME_DIR = OUTPUT_ROOT / "runtime"
            OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
            RUNTIME_DIR.mkdir(parents=True, exist_ok=True)

            os.environ["KAGGLE_DATA_DIR"] = str(PROJECT_ROOT / "data")
            os.environ["KAGGLE_WORK_DIR"] = str(OUTPUT_ROOT)
            os.environ["NOTEBOOK_NUM_WORKERS"] = os.environ.get("V9_WORKERS", "4")
            os.environ["FAST_DEV_RUN"] = "1" if RUN_MODE == "smoke" else "0"
            os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

            print("project:", PROJECT_ROOT)
            print("mode:", RUN_MODE)
            print("output:", OUTPUT_ROOT)
        """).strip() + "\n"),
        markdown("## 고정 소스 스냅샷\n\n각 cell은 원본 모듈 전체를 runtime 디렉터리에 복원하고 SHA-256을 검증한다.\n"),
    ]

    for name, source in sources.items():
        cells.append(code(textwrap.dedent(f"""
            _source = {source!r}
            _path = RUNTIME_DIR / {name!r}
            _path.write_text(_source, encoding="utf-8")
            _actual = hashlib.sha256(_path.read_bytes()).hexdigest()
            _expected = {hashes[name]!r}
            if _actual != _expected:
                raise RuntimeError(f"source hash mismatch: {{_path.name}}")
            print(_path.name, _actual)
        """).strip() + "\n"))

    cells.extend([
        code(textwrap.dedent("""
            if str(RUNTIME_DIR) not in sys.path:
                sys.path.insert(0, str(RUNTIME_DIR))

            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("v9 재현은 CUDA 환경이 필요합니다.")

            import gunwoo as T
            import engine
            import try_cascade_b as B
            import try_quick as Q
            import v8_distill as V8
            import v9_direction as V9
            import oof_v8_v9 as OOF

            print("device:", T.DEVICE)
            print("train/test:", len(T.train), len(T.test_run))
        """).strip() + "\n"),
        markdown("## 구조 및 연산량 검증\n\n제출 시 실제 실행되는 세 순전파를 모두 합산한다.\n"),
        code(textwrap.dedent("""
            B.configure(use_hand=False)
            models = {
                "v4_upgraded": Q.V4Up(),
                "student_b": B.MonoTCN(0),
                "direction_only": V9.direction_model(),
            }
            shapes = {
                "v4_upgraded": (5, 64, 201),
                "student_b": (1, 64, 201),
                "direction_only": (5, 64, 201),
            }
            mmac = {name: engine.count_mmac(model, shapes[name]) for name, model in models.items()}
            parameters = {name: sum(p.numel() for p in model.parameters()) for name, model in models.items()}
            total_mmac = sum(mmac.values())
            print("MMAC:", mmac, "total:", total_mmac)
            print("parameters:", parameters, "total:", sum(parameters.values()))
            if not total_mmac < 100.0:
                raise RuntimeError(f"MMAC 규정 위반: {total_mmac:.6f}")
        """).strip() + "\n"),
        markdown("## 재현 실행\n\n완료된 fold와 checkpoint는 자동으로 재사용한다. Smoke는 별도 디렉터리를 사용한다.\n"),
        code(textwrap.dedent("""
            def run_oof_pipeline():
                engine.run("v4", mode="measure", folds=5)
                B.main(use_hand=False)
                OOF.main()

            def run_full_pipeline():
                engine.run("v4", mode="submit")
                # SON v8_distill.py는 FAST_DEV_RUN에서도 v4 가중치만 고정 이름으로 읽는다.
                # 원본 코드는 건드리지 않고 smoke 산출물에 호환 별칭을 만든다.
                if T.FAST_DEV_RUN:
                    shutil.copyfile(OUTPUT_ROOT / "smoke_v4_full_model.pt",
                                    OUTPUT_ROOT / "v4_full_model.pt")
                B.run_submit("v5_nohand", use_hand=False, seed=engine.SEED)
                B.run_submit("v5_nohand_s2", use_hand=False, seed=engine.SEED + 1000)
                V8.MAKE_V8B = False
                V8.main()
                V9.main()
                source = OUTPUT_ROOT / (("smoke_" if T.FAST_DEV_RUN else "") + "v9_submission.csv")
                destination = OUTPUT_ROOT / "submission_v9_reproduced.csv"
                shutil.copyfile(source, destination)
                return destination

            if RUN_MODE == "smoke":
                run_oof_pipeline()
                submission_path = run_full_pipeline()
            elif RUN_MODE == "oof":
                run_oof_pipeline()
                submission_path = None
            else:
                submission_path = run_full_pipeline()
        """).strip() + "\n"),
        markdown("## 결과 검증\n\nOOF는 SON 기록과 허용오차를 비교하고, full/smoke 제출 파일은 공식 형식을 검사한다.\n"),
        code(textwrap.dedent("""
            import numpy as np
            import pandas as pd

            report = {"mode": RUN_MODE, "source_commit": "b3dcedf", "mmac": mmac,
                      "total_mmac": total_mmac, "parameters": parameters}
            if RUN_MODE == "oof":
                table = pd.read_csv(OUTPUT_ROOT / "oof_v8_v9.csv")
                row = table.loc[table["exp"] == "v9"].iloc[-1]
                true_azimuth = []
                v9_azimuth_prob = []
                for fold in range(engine.N_SPLITS):
                    _, validation = OOF.use_fold(fold)
                    prediction = np.load(OUTPUT_ROOT / f"oof_v89_fold{fold}_pred.npz")
                    true_azimuth.append(validation["azimuth"].astype(int).to_numpy())
                    v9_azimuth_prob.append((prediction["up_a"] + prediction["dir_a"]) / 2)
                true_azimuth = np.concatenate(true_azimuth)
                v9_azimuth_prob = np.concatenate(v9_azimuth_prob)
                azimuth_error = np.abs(engine.AZ[v9_azimuth_prob.argmax(1)] - true_azimuth)
                azimuth_within_5 = float((azimuth_error <= 5).mean() * 100)
                report["oof"] = {key: row[key].item() if hasattr(row[key], "item") else row[key]
                                 for key in table.columns}
                report["oof"]["azimuth_within_5"] = azimuth_within_5
                report["acceptance"] = {
                    "joint_within_0.005": abs(float(row["oof"]) - 0.8347) <= 0.005,
                    "label_accuracy_within_0.5pp": abs(float(row["클래스정확도"]) - 86.48) <= 0.5,
                    "azimuth_within_5_within_0.5pp": abs(azimuth_within_5 - 92.8) <= 0.5,
                    "mmac_under_100": total_mmac < 100,
                }
                print(json.dumps(report["acceptance"], ensure_ascii=False, indent=2))
            if submission_path is not None:
                submission = pd.read_csv(submission_path, dtype={"id": str})
                sample = pd.read_csv(PROJECT_ROOT / "data" / "sample_submission.csv", dtype={"id": str})
                if T.FAST_DEV_RUN:
                    sample = sample.iloc[:len(submission)].reset_index(drop=True)
                allowed_class = set(T.SOUND_CLASSES)
                allowed_azimuth = set(int(v) for v in T.AZIMUTHS)
                checks = {
                    "columns": list(submission.columns) == ["id", "sound_class", "azimuth"],
                    "rows": len(submission) == len(sample),
                    "id_order": submission.id.equals(sample.id),
                    "id_unique": submission.id.is_unique,
                    "no_nulls": not submission.isna().any().any(),
                    "class_values": set(submission.sound_class).issubset(allowed_class),
                    "azimuth_values": set(submission.azimuth.astype(int)).issubset(allowed_azimuth),
                }
                if not all(checks.values()):
                    raise RuntimeError(f"제출 검증 실패: {checks}")
                report["submission"] = {
                    "path": str(submission_path),
                    "checks": checks,
                    "sha256": hashlib.sha256(submission_path.read_bytes()).hexdigest(),
                }
                print(json.dumps(report["submission"], ensure_ascii=False, indent=2))

            (OUTPUT_ROOT / "reproduction_report.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        """).strip() + "\n"),
        markdown(textwrap.dedent("""
            ## 해석 원칙

            - Public `0.74748`은 이 notebook만으로 로컬에서 재측정할 수 없다.
            - OOF 재현 통과 후 생성한 CSV를 사용자가 제출해야 Public 재현 여부를 최종 확인할 수 있다.
            - test audio는 full/smoke 모드의 제출 추론에만 사용하며 분포 분석이나 튜닝에 사용하지 않는다.
            - 후속 실험은 `V9_FOLLOWUP_PLAN.md`의 우선순위와 중단 기준을 따른다.
        """).strip() + "\n"),
    ])

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3"},
            "v9_reproduction": {
                "source_commit": SOURCE_COMMIT,
                "module_sha256": hashes,
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    DESTINATION.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Created {DESTINATION}")
    print(json.dumps(hashes, indent=2))


if __name__ == "__main__":
    main()
