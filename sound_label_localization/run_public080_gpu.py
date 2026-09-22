#!/usr/bin/env python3
"""kaggle 환경에서 GPU 실험 노트북을 실행하고 출력까지 보존한다.

표준 JSON만 사용하므로 학습 커널에 nbformat 설치가 필요하지 않다.
실행한 셀은 매번 별도 노트북에 저장하고, 실패 시 traceback도 기록한다.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import traceback
from pathlib import Path


ROOT = Path(__file__).resolve().parent


class Tee(io.TextIOBase):
    def __init__(self, terminal, captured):
        self.terminal = terminal
        self.captured = captured

    def write(self, text):
        self.terminal.write(text)
        self.terminal.flush()
        self.captured.write(text)
        return len(text)

    def flush(self):
        self.terminal.flush()


def main():
    source = ROOT / "public080_gpu.ipynb"
    notebook = json.loads(source.read_text(encoding="utf-8"))
    output_dir = ROOT / "output" / "gpu1152_confirmation"
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / "public080_gpu.executed.ipynb"
    namespace = {"__name__": "__public080_gpu__"}
    execution_count = 0
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        execution_count += 1
        captured = io.StringIO()
        failure = None
        print(f"notebook cell={index} execution={execution_count}", flush=True)
        try:
            with contextlib.redirect_stdout(Tee(sys.stdout, captured)), \
                    contextlib.redirect_stderr(Tee(sys.stderr, captured)):
                exec(compile("".join(cell["source"]), f"{source}:cell{index}", "exec"), namespace)
        except BaseException as error:
            failure = error
            cell["outputs"] = [{"output_type": "error", "ename": type(error).__name__,
                                "evalue": str(error), "traceback": traceback.format_exc().splitlines()}]
        else:
            cell["outputs"] = []
        cell["execution_count"] = execution_count
        if captured.getvalue():
            cell["outputs"].insert(0, {"output_type": "stream", "name": "stdout",
                                       "text": captured.getvalue().splitlines(keepends=True)})
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n",
                             encoding="utf-8")
        temporary.replace(destination)
        if failure is not None:
            raise failure
    print(f"saved {destination}", flush=True)


if __name__ == "__main__":
    main()
