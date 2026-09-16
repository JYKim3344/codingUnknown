#!/usr/bin/env python3
"""nbformat 의존성 없이 v9_reproduction.ipynb 코드 cell을 순서대로 실행한다."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "oof", "full"], default="smoke")
    parser.add_argument("--notebook", default=str(ROOT / "v9_reproduction.ipynb"))
    args = parser.parse_args()
    os.environ["V9_RUN_MODE"] = args.mode
    notebook = json.loads(Path(args.notebook).read_text(encoding="utf-8"))
    namespace = {"__name__": "__v9_notebook__"}
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        print(f"\n=== notebook code cell {index} ===", flush=True)
        exec(compile(source, f"{args.notebook}:cell_{index}", "exec"), namespace)


if __name__ == "__main__":
    main()
