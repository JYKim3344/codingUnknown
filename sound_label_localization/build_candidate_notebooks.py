#!/usr/bin/env python3
"""후보 구성 notebook(c1, c2, c3)을 생성한다.

각 notebook은 이전 후보에서 한 묶음씩만 바꾸고, 같은 5-fold 분할로 OOF를 다시 잰다.
공통 코드는 fusion.py · candidates.py · improve_experiments.py에 있고 notebook은 그것을 부른다.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {},
            "source": source.strip("\n").splitlines(keepends=True)}


def code(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": textwrap.dedent(source).strip("\n").splitlines(keepends=True)}


def notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


BOOTSTRAP = """
    # 프로젝트 경로를 찾고 공통 모듈을 불러온다. 학습 코드는 여기서 실행하지 않는다.
    import os, sys, json
    from pathlib import Path

    PROJECT_ROOT = Path.cwd().resolve()
    if not (PROJECT_ROOT / "data" / "train.csv").is_file():
        candidates_ = [p for base in (Path.cwd(), *Path.cwd().parents)
                       for p in (base, base / "sound_label_localization")]
        PROJECT_ROOT = next((p.resolve() for p in candidates_
                             if (p / "data" / "train.csv").is_file()), None)
    if PROJECT_ROOT is None:
        raise FileNotFoundError("data/train.csv가 있는 프로젝트 경로를 찾지 못했습니다.")
    sys.path.insert(0, str(PROJECT_ROOT))
    os.chdir(PROJECT_ROOT)

    RUN_MODE = os.environ.get("CANDIDATE_RUN_MODE", "oof").strip().lower()
    if RUN_MODE not in {"oof", "full"}:
        raise ValueError("CANDIDATE_RUN_MODE는 oof 또는 full 이어야 합니다.")

    import numpy as np
    import pandas as pd
    import fusion
    import candidates

    NAMES = fusion.class_names(PROJECT_ROOT / "data")
    print("project:", PROJECT_ROOT)
    print("mode:", RUN_MODE, "  (oof=검증만, full=test 추론과 제출 CSV까지)")
    print("classes:", NAMES.tolist())
"""

DECODE_EXPLAIN = """
    # 채점식에서 그대로 유도한 디코딩 가중. validation에 맞춰 고른 값이 아니다.
    grid = fusion.AZIMUTHS.astype(int)
    frame = pd.DataFrame(fusion.TOLERANCE_WEIGHT.astype(int), index=grid, columns=grid)
    print("후보 각도별 '허용오차 안에 들어오는 격자 각도 수' (δ=5,10,20 합산)")
    print(frame.sum(axis=1).to_string())
    print()
    print("간격이 5°인 중앙부와 10~15°인 바깥쪽에서 기대 적중 폭이 다르다.")
    print("확률 최대 각도와 기대 적중 최대 각도가 달라지는 지점이 여기서 생긴다.")
"""

MMAC_CELL = """
    # 추론 경로는 세 모델의 1회 순전파뿐이다. 결합·디코딩은 순전파를 늘리지 않는다.
    for name, value in candidates.MMAC.items():
        print(f"  {name:<10}{value:>12.6f} MMAC")
    print(f"  {'합계':<10}{candidates.total_mmac():>12.6f} MMAC  (제한 {candidates.MMAC_LIMIT})")
    assert candidates.total_mmac() < candidates.MMAC_LIMIT
"""


def evaluation_cells(student: str, direction: str, title: str) -> list[dict]:
    return [
        code(f"""
            # 같은 5-fold 분할로 기준선(v9)과 이번 후보를 나란히 잰다.
            BASE_PARTS = candidates.load_oof_parts("v9", "v9")
            PARTS = candidates.load_oof_parts({student!r}, {direction!r})

            BASELINE = fusion.evaluate(BASE_PARTS, NAMES, 0.5, 0.5, "arithmetic", "argmax")
            SAME_MODELS = fusion.evaluate(PARTS, NAMES, 0.5, 0.5, "arithmetic", "argmax")
            print("v9 기준선      :", json.dumps(BASELINE, indent=None, default=float))
            print()
            print("같은 모델 + v9 결합규칙(0.5 산술, argmax):",
                  json.dumps(SAME_MODELS, indent=None, default=float))
            print("→ 아래 fold 표의 base 열은 이 줄과 같은 조건이다. 결합규칙 효과만 분리해서 본다.")
        """),
        code("""
            # 가중치뿐 아니라 결합 방식(기하/산술)과 디코딩 규칙(expected/argmax)까지
            # fold k를 제외한 4개 fold에서만 고른다. 전체 OOF를 보고 규칙을 손으로 고르면
            # 그 OOF로 채점할 때 편향이 남기 때문이다.
            PICKS, CROSSFIT = fusion.crossfit_rules(PARTS, NAMES)
            print("fold별 선택:")
            for k, (a, c, rule, decode, dirc) in enumerate(PICKS):
                print(f"  fold {k}: azimuth={a:.2f} class={c:.2f} rule={rule} "
                      f"decode={decode} dir_class={dirc:.2f}")
            print()
            print("교차적합 OOF   :", json.dumps(CROSSFIT, indent=None, default=float))
        """),
        code(f"""
            # fold 전체에서 같은 설정이 뽑히면 그대로 쓰고, 가중치만 갈리면 중앙값을 쓴다.
            # 결합 방식·디코딩 규칙까지 갈리면 고정값을 쓸 근거가 없다고 보고 멈춘다.
            RULES = {{(p[2], p[3]) for p in PICKS}}
            if len(RULES) > 1:
                raise RuntimeError(f"fold마다 다른 규칙이 뽑혔다: {{RULES}}. 고정값을 쓸 근거가 없다.")
            CLASS_RULE, DECODE = PICKS[0][2], PICKS[0][3]
            AZIMUTH_WEIGHT = float(np.median([p[0] for p in PICKS]))
            CLASS_WEIGHT = float(np.median([p[1] for p in PICKS]))
            DIR_CLASS_WEIGHT = float(np.median([p[4] for p in PICKS]))
            if len(set(PICKS)) > 1:
                print("fold마다 가중치가 갈려 중앙값을 쓴다. 교차적합 OOF가 정직한 추정값이다.")
            FIXED = fusion.evaluate(PARTS, NAMES, AZIMUTH_WEIGHT, CLASS_WEIGHT, CLASS_RULE,
                                    DECODE, DIR_CLASS_WEIGHT)
            print(f"고정 설정 azimuth={{AZIMUTH_WEIGHT:.2f}} class={{CLASS_WEIGHT:.2f}} "
                  f"rule={{CLASS_RULE}} decode={{DECODE}} dir_class={{DIR_CLASS_WEIGHT:.2f}}")
            print("고정 OOF       :", json.dumps(FIXED, indent=None, default=float))
            print()
            print(f"{title} - v9 기준선  joint {{FIXED['joint'] - BASELINE['joint']:+.6f}}"
                  f"  클래스 {{FIXED['class_accuracy'] - BASELINE['class_accuracy']:+.3f}}%p"
                  f"  ±5° {{FIXED['azimuth_5'] - BASELINE['azimuth_5']:+.3f}}%p")
        """),
        code("""
            # fold별로도 좋아졌는지 본다. 전체 OOF 한 줄로는 한두 fold의 운을 못 걸러낸다.
            TABLE = fusion.fold_table(PARTS, NAMES, AZIMUTH_WEIGHT, CLASS_WEIGHT,
                                      CLASS_RULE, DECODE, DIR_CLASS_WEIGHT)
            print(TABLE.to_string(index=False, float_format=lambda v: f"{v:9.6f}"))
            print()
            improved = int((TABLE["joint_delta"] > 0).sum())
            print(f"joint 개선 fold: {improved}/{len(TABLE)}   "
                  f"평균 {TABLE['joint_delta'].mean():+.6f}   최소 {TABLE['joint_delta'].min():+.6f}")
        """),
    ]


def submission_cells(name: str, student: str, direction: str) -> list[dict]:
    return [
        code(f"""
            # full 모드에서만 test를 추론한다. test는 제출 예측 생성에만 쓰고 설정 탐색에는 쓰지 않는다.
            if RUN_MODE == "full":
                TEST = candidates.test_predictions({student!r}, {direction!r})
                OUT = PROJECT_ROOT / "output" / "candidates" / "{name}"
                SUBMISSION, CHECKS, DIGEST = candidates.write_submission(
                    TEST, OUT / "submission_{name}.csv", AZIMUTH_WEIGHT, CLASS_WEIGHT,
                    CLASS_RULE, DECODE, DIR_CLASS_WEIGHT)
                print(SUBMISSION.head().to_string(index=False))
                print()
                print("형식 검사:", json.dumps(CHECKS, indent=None))
                print("SHA-256:", DIGEST)
                report = {{
                    "candidate": "{name}",
                    "student_source": {student!r},
                    "direction_source": {direction!r},
                    "azimuth_weight": float(AZIMUTH_WEIGHT),
                    "class_weight": float(CLASS_WEIGHT),
                    "class_rule": CLASS_RULE,
                    "decode": DECODE,
                    "direction_class_weight": float(DIR_CLASS_WEIGHT),
                    "mmac": {{**candidates.MMAC, "total": candidates.total_mmac()}},
                    "oof": {{"baseline_v9": BASELINE, "crossfit": CROSSFIT, "fixed": FIXED}},
                    "submission": {{"sha256": DIGEST, "checks": CHECKS}},
                }}
                (OUT / "report.json").write_text(
                    json.dumps(report, ensure_ascii=False, indent=2, default=float),
                    encoding="utf-8")
                print("기록:", OUT / "report.json")
            else:
                print("oof 모드라 test 추론을 건너뛴다. 제출 CSV가 필요하면 "
                      "CANDIDATE_RUN_MODE=full 로 다시 실행한다.")
        """),
    ]


PREREQ_MD = """
## 전제

`output/v9_reproduction/`(oof·full)와 `output/v9_direction_roll/run/`이 있어야 한다.
없으면 `v9_reproduction.ipynb`를 `oof`와 `full` 모드로, 그다음
`v9_direction_roll_experiment.py --mode run`을 먼저 실행한다.

## 실행 모드

- `CANDIDATE_RUN_MODE=oof` (기본): 5-fold OOF 채점만 한다. test를 열지 않는다.
- `CANDIDATE_RUN_MODE=full`: 전량 학습 가중치로 test를 추론해 제출 CSV까지 만든다.
"""


def build(name: str, intro: str, student: str, direction: str, outro: str,
          extra_prereq: str = "") -> None:
    cells = [
        markdown(intro.strip() + "\n" + extra_prereq + PREREQ_MD),
        code(BOOTSTRAP),
        markdown("## 추론 연산량\n\n모델 구조가 바뀌지 않으므로 v9과 같아야 한다."),
        code(MMAC_CELL),
        markdown("## 디코딩 규칙이 왜 달라지는가"),
        code(DECODE_EXPLAIN),
        markdown("## 5-fold OOF 채점"),
        *evaluation_cells(student, direction, name),
        markdown(f"""
## 제출

`full` 모드에서만 실행된다. 전량 학습 가중치 세 개로 test 5,000개를 추론하고
{name} 결합 규칙을 적용한다. test는 예측 생성에만 쓰고 설정 탐색에는 쓰지 않는다.
        """),
        *submission_cells(name, student, direction),
        markdown(outro.strip()),
    ]
    (ROOT / f"{name}.ipynb").write_text(
        json.dumps(notebook(cells), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {name}.ipynb")


C1_INTRO = """
# c1 — 결합·디코딩 규칙 교체 (연산량 증가 없음)

기준선은 SON v9(Public `0.74748`)와 그 위의 direction-roll 방향 모델이다.
c1은 **학습된 가중치를 하나도 바꾸지 않고** 세 가지 규칙만 교체한다.

1. **방위각 디코딩**: 확률 최대 각도(argmax) 대신 채점식의 기대 적중
   `Σ_δ P(|a − 참값| ≤ δ)`를 최대화하는 각도를 고른다.
   방위각 격자가 5~15°로 불균등해서 두 값이 달라지는 구간이 있다.
2. **방위각 결합 비중**: `V4Up`의 방향 출력과 방향 전용 모델을 0.5:0.5가 아니라
   교차적합으로 고른 비중으로 섞는다.
3. **클래스 결합 방식**: 산술 평균 대신 로그 확률의 가중 평균(기하 평균)으로 섞는다.
   한 모델이 확신을 갖고 틀렸을 때의 영향이 작아진다.

세 가지 모두 순전파 횟수를 바꾸지 않으므로 추론 연산량은 `98.937428 MMAC` 그대로다.
"""

C1_OUTRO = """
## 정리

- 학습 가중치와 구조는 v9 그대로다. 바뀐 것은 디코딩·결합 규칙뿐이다.
- 연산량은 `98.937428 MMAC`로 동일하다.
- 가중치는 교차적합으로 골랐으므로 같은 OOF에서 값을 고르고 그 OOF로 채점하는 편향은 없다.
- 로컬 개선이 Public으로 전달된다는 보장은 없다. v10b·spectral descriptor처럼
  로컬만 좋아진 사례가 이 프로젝트에 이미 있다.
"""


C2_INTRO = """
# c2 — c1 + 클래스 모델 잡음 강건성

c1은 학습을 바꾸지 않았다. c2는 **클래스 분기 하나만** 다시 학습한다.

- 바뀌는 것: 증류 학생 B(모노 입력 MonoTCN)의 학습 입력에 파형 단계 색 잡음을 넣는다.
  적용 확률 0.5, SNR 10~30 dB, 공통 성분과 좌우 독립 성분을 섞는다.
- 그대로인 것: 선생 3개(v9이 쓴 저장본 그대로), 증류 온도·비중, 48 epoch, seed,
  V4Up, 방향 전용 모델, 모델 구조, 추론 연산량.
- 선생 예측은 깨끗한 입력에서 뽑고 학생만 잡음 입력을 본다. 잡음이 섞여도 깨끗한 답을
  내도록 강제하는 구성이다.

근거는 이 저장소의 별도 계열 기록이다. 같은 잡음·mask 증강을 label 모델에 넣었을 때
로컬 Macro-F1 `+0.024`, Kaggle Public `0.67009 → 0.70182`였다. 반면 SON 계열에서
v4 다중작업 모델 전체에 잡음을 섞은 v5_noise·v6·v7은 Public이 내려갔다. 그래서 c2는
**방향 단서를 쓰지 않는 모노 클래스 모델에만** 잡음을 넣는다.

재현: `python improve_experiments.py student_noise` (5-fold),
`python improve_experiments.py student_noise --full` (전량 학습).
"""

C2_OUTRO = """
## 정리

- 구조·연산량은 v9과 같다. 학습 입력 증강 한 가지만 바뀌었다.
- 클래스가 joint의 주된 병목이다. 현재 구성에서 방위각을 전부 맞춰도 joint 상한은
  약 `0.876`이지만, 클래스를 전부 맞추면 `0.97`을 넘는다. 그래서 클래스 분기를 먼저 손봤다.
- 잡음 증강은 test 분포를 본 것이 아니라 train만으로 만든 합성 손상이다. 미학습
  배경 녹음에 대한 강건성 가설을 검증한 것이지 실제 test 잡음을 맞춘 것이 아니다.
"""

C3_INTRO = """
# c3 — c2 + 방향 전용 모델 학습 길이 2배

c2까지 클래스 분기를 손봤다. c3은 **방향 분기 하나만** 바꾼다.

- 바뀌는 것: 방향 전용 모델의 학습을 48 → 96 epoch로 늘린다.
  코사인 스케줄도 96 epoch에 맞춰 다시 잡는다.
- 그대로인 것: 채널 폭 0.95, time-roll 증강, soft azimuth 손실(sigma 1.2), seed,
  V4Up, 학생 B, 결합 규칙, 모델 구조, 추론 연산량.

학습을 길게 하는 것은 추론 비용을 전혀 늘리지 않는다. v8이 학생 B를 24 → 48 epoch로
늘려 이득을 본 선례가 있고, 방향 모델은 48 epoch 마지막에도 손실이 계속 내려가고 있었다.

재현: `python improve_experiments.py direction_roll_96ep` (5-fold),
`python improve_experiments.py direction_roll_96ep --full` (전량 학습).

## 이번 라운드에서 기각한 후보

같은 예산 안에서 아래를 모두 시험했고 OOF 기준을 넘지 못해 채택하지 않았다.
상세 수치는 `EXPERIMENTS.md`에 있다.

| 후보 | 내용 | 결과 |
|---|---|---|
| `v4up_eq` | V4Up에 좌우 공통 EQ 증강 | 5-fold `-0.0019`, fold 설정 불일치 |
| `direction_roll_eq` | 방향 모델에 EQ 증강 | fold 0 `-0.0008` |
| `student_noise_eq` | 학생 B에 잡음 + EQ | fold 0 `-0.0005` |
| `student_noise_hetero` | 증류 선생에 V4Up 추가 | fold 0~3 평균 `-0.0003` |
| `student_noise_born` | 학생을 다시 선생으로 | fold 0 `-0.0027` |
| `student_noise_mixup` | 학생에 mixup | fold 0~1 `-0.0056 / -0.0037` |
| `student_noise_teachers` | 선생 3개도 잡음으로 재학습 | fold 0 `-0.0068` |
| `direction_aux02` / `05` | 방향 모델에 보조 클래스 손실 | 방향 ±5° `-1.2 ~ -2.5%p` |
"""

C3_OUTRO = """
## 정리

- c1~c3의 추론 경로는 모두 같은 3개 모델·1회 순전파이고 총 연산량은 `98.937428 MMAC`이다.
- 승격은 fold별 일관성까지 보고 판단했다. 전체 OOF 한 줄만으로는 한두 fold의 운을 거르지 못한다.
- 로컬 개선이 Public으로 전달된다는 보장은 없다. 제출 슬롯은 하루 5회이므로
  c1·c2·c3을 각각 올려 어느 단계가 실제로 전달되는지 분리해서 확인하는 것을 권한다.
"""


C2_PREREQ = """
## 추가 전제

`python improve_experiments.py student_noise` (5-fold)와
`python improve_experiments.py student_noise --full` (전량 학습)이 먼저 끝나 있어야 한다.
"""

C3_PREREQ = """
## 추가 전제

c2의 전제에 더해 `python improve_experiments.py direction_roll_96ep`와
`python improve_experiments.py direction_roll_96ep --full`이 먼저 끝나 있어야 한다.
"""

if __name__ == "__main__":
    build("c1", C1_INTRO, "v9", "roll", C1_OUTRO)
    build("c2", C2_INTRO, "student_noise", "roll", C2_OUTRO, C2_PREREQ)
    build("c3", C3_INTRO, "student_noise", "direction_roll_96ep", C3_OUTRO, C3_PREREQ)
