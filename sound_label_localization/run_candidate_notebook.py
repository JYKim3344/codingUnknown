#!/usr/bin/env python3
"""nbformat 의존성 없이 c1/c2/c3 notebook의 코드 cell을 순서대로 실행한다."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("notebook")
    parser.add_argument("--mode", choices=["oof", "full"], default="oof")
    args = parser.parse_args()
    os.environ["CANDIDATE_RUN_MODE"] = args.mode
    path = Path(args.notebook)
    if not path.is_absolute():
        path = ROOT / path
    notebook = json.loads(path.read_text(encoding="utf-8"))
    namespace = {"__name__": "__candidate_notebook__"}
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        print(f"\n=== {path.name} cell {index} ===", flush=True)
        exec(compile(source, f"{path.name}:cell_{index}", "exec"), namespace)


if __name__ == "__main__":
    main()
