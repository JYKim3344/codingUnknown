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

    MMAC_PARTS = dict(candidates.MMAC)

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
    for name, value in MMAC_PARTS.items():
        print(f"  {name:<22}{value:>12.6f} MMAC")
    total = sum(MMAC_PARTS.values())
    print(f"  {'합계':<22}{total:>12.6f} MMAC  (제한 {candidates.MMAC_LIMIT})")
    assert total < candidates.MMAC_LIMIT
"""


def evaluation_cells(student: str, direction: str, title: str, up: str = "v9") -> list[dict]:
    return [
        code(f"""
            # 같은 5-fold 분할로 기준선(v9)과 이번 후보를 나란히 잰다.
            BASE_PARTS = candidates.load_oof_parts("v9", "v9")
            PARTS = candidates.load_oof_parts({student!r}, {direction!r}, {up!r})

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


def submission_cells(name: str, student: str, direction: str, up: str = "v9") -> list[dict]:
    return [
        code(f"""
            # full 모드에서만 test를 추론한다. test는 제출 예측 생성에만 쓰고 설정 탐색에는 쓰지 않는다.
            if RUN_MODE == "full":
                TEST = candidates.test_predictions({student!r}, {direction!r}, {up!r})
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
                    "up_source": {up!r},
                    "azimuth_weight": float(AZIMUTH_WEIGHT),
                    "class_weight": float(CLASS_WEIGHT),
                    "class_rule": CLASS_RULE,
                    "decode": DECODE,
                    "direction_class_weight": float(DIR_CLASS_WEIGHT),
                    "mmac": {{**MMAC_PARTS, "total": sum(MMAC_PARTS.values())}},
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
          extra_prereq: str = "", up: str = "v9", mmac_parts: dict | None = None) -> None:
    cells = [
        markdown(intro.strip() + "\n" + extra_prereq + PREREQ_MD),
        code(BOOTSTRAP + ("" if mmac_parts is None else
             f"\n    MMAC_PARTS = {mmac_parts!r}\n")),
        markdown("## 추론 연산량\n\n모델 구조가 바뀌지 않으므로 v9과 같아야 한다."),
        code(MMAC_CELL),
        markdown("## 디코딩 규칙이 왜 달라지는가"),
        code(DECODE_EXPLAIN),
        markdown("## 5-fold OOF 채점"),
        *evaluation_cells(student, direction, name, up),
        markdown(f"""
## 제출

`full` 모드에서만 실행된다. 전량 학습 가중치 세 개로 test 5,000개를 추론하고
{name} 결합 규칙을 적용한다. test는 예측 생성에만 쓰고 설정 탐색에는 쓰지 않는다.
        """),
        *submission_cells(name, student, direction, up),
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

C4_INTRO = """
# c4 — c3 + 클래스 모델 합성 잔향 증강

클래스 분기 하나만 다시 학습한다. c2의 색 잡음 증강 위에 **합성 잔향 하나만** 더한다.

- 지수 감쇠 가우시안 잡음으로 RIR을 직접 만든다. rt60 `0.15~0.6 s`, DRR `0~15 dB`,
  적용 확률 `0.5`. 외부 RIR 파일은 규정상 쓸 수 없으므로 수식으로만 생성한다.
- FFT 합성곱 후 원래 길이로 자르고 출력 RMS를 입력 RMS에 맞춘다.
- 선생 3개·증류 설정·48 epoch·seed·V4Up·방향 모델·결합 규칙은 그대로다.

## 왜 통하는가 — 강건성이 아니라 다양성

잔향 학생은 **혼자서는 거의 안 세졌다**(fold 0 단독 `87.46% → 87.83%`). 그런데 결합하면
클래스 정확도가 `+0.58~0.63%p` 오른다. V4Up과의 예측 일치율이 `84.4% → 83.8%`로
떨어진 것이 이유다. 더 강해진 것이 아니라 **더 달라져서** 앙상블 상보성이 좋아졌다.

## 주의 — 이 증강은 클래스 모델 전용이다

좌우에 같은 RIR을 걸어도 IPD 채널은 보존되지 않는다. 실측 잔차(고에너지 구간 rms,
값 범위 `[-1, 1]`)는 ILD `0.06~0.11`, cos/sin(IPD) `0.26~0.44`다. 400 샘플 분석창보다
잔향 꼬리가 훨씬 길기 때문이다. 학생 B는 모노 로그멜만 쓰므로 무관하지만,
방향 전용 모델이나 V4Up에 그대로 쓰면 안 된다.

재현: `python improve_experiments.py student_noise_reverb` (5-fold),
`python improve_experiments.py student_noise_reverb --full` (전량 학습).
"""

C4_OUTRO = """
## 정리

- 구조·연산량은 v9과 같다(`98.937428 MMAC`). 학습 입력 증강 한 가지만 추가됐다.
- 5/5 fold에서 개선됐고 fold별 Δ는 `+0.0054 / +0.0062 / +0.0048 / +0.0091 / +0.0106`이다.
- 교차적합 설정이 fold마다 갈렸으므로(방위 `0.25~0.35`, 클래스 `0.25~0.35`)
  정직한 추정값은 교차적합 OOF 쪽으로 본다.
- 클래스 분기 변경의 Public 전달률은 c2에서 `24%`로 관측됐다. 로컬 `+0.0059`가
  그대로 전달되리라 보지 않는다.
"""

C4_PREREQ = """
## 추가 전제

c3의 전제에 더해 `python improve_experiments.py student_noise_reverb`와
`--full`이 먼저 끝나 있어야 한다.
"""

C5_INTRO = """
# c5 — c4 + 방향 전용 모델 잡음 증강 (강건성 후보)

방향 분기 하나만 다시 학습한다. c3의 96 epoch·time-roll 위에 **색 잡음 증강 하나만** 더한다.
적용 확률 `0.5`, SNR `10~30 dB`로 c2의 클래스 쪽 설정과 같다.

## 왜 하는가 — stress test가 찾아낸 취약점

로컬 clean OOF의 방향 ±5°는 `94~95%`로 천장에 붙어 있어 방향 후보를 가르지 못한다.
그래서 `azimuth_stress_test.py`로 train만으로 만든 합성 손상 조건에서 다시 쟀다.

| 조건 | 기존 방향 모델 ±5° | clean 대비 |
|---|---:|---:|
| clean | 93.92% | — |
| 잔향 rt60 0.3 s | 93.92% | 0.00%p |
| 잔향 rt60 0.6 s | 93.92% | 0.00%p |
| 잡음 SNR 20 dB | 82.08% | **-11.84%p** |
| 잡음 SNR 10 dB | 66.00% | **-27.92%p** |

**잔향에는 무해하고 잡음에만 무너진다.** 그런데 방향 전용 모델은 v9 이래 한 번도
잡음 증강으로 학습된 적이 없다. 클래스 쪽만 c2에서 잡음을 받았다.

## 결과

| 조건 | 기존(96ep) | 잡음 학습 | 차이 |
|---|---:|---:|---:|
| clean | 93.92% | 94.17% | +0.25%p |
| 잔향 rt60 0.3 s | 93.92% | 94.08% | +0.16%p |
| 잔향 rt60 0.6 s | 93.92% | 94.33% | +0.41%p |
| 잡음 SNR 20 dB | 82.08% | **93.17%** | **+11.09%p** |
| 잡음 SNR 10 dB | 66.00% | **89.58%** | **+23.58%p** |
| 잔향+잡음 | 76.00% | **92.67%** | **+16.67%p** |

모든 조건에서 우세하다. 다만 **clean OOF에서는 `-0.00055`로 사실상 동률**이라
기존 승격 기준(joint 개선)만으로는 채택 근거가 없다.

## 이 후보의 성격

c1~c4는 로컬 joint가 올라서 채택한 것이고, **c5는 로컬이 동률인데 강건성을 보고 고른 것**이다.
로컬 지표가 포화한 분기에서 후보를 고르려면 다른 잣대가 필요하다는 판단이다.

한계도 분명하다. stress 잡음은 **학습에 쓴 잡음과 같은 종류**라 자기가 본 손상에 강한 것은
당연하다. 실제 미학습 배경 녹음에 대한 이득은 이보다 작을 것이다. clean·잔향에서도
손해가 없다는 점이 채택 근거이고, 잡음 구간의 수치 자체를 기대값으로 보지는 않는다.

재현: `python improve_experiments.py direction_roll_noise` (5-fold), `--full` (전량 학습),
`python azimuth_stress_test.py --sources direction_roll_96ep direction_roll_noise --folds 0,1`.
"""

C5_OUTRO = """
## 정리

- 구조·연산량은 v9과 같다(`98.937428 MMAC`).
- clean OOF는 c4와 동률이므로 **로컬 점수로는 c4와 c5를 가를 수 없다.**
  Public·Private에 배경 잡음이 있는 만큼만 c5가 유리하다.
- 방향 분기 변경의 Public 전달률은 c2→c3에서 `128%`로 관측됐지만 표본이 하나뿐이다.
- c4와 c5는 label이 완전히 같고 azimuth만 다르다. 둘을 함께 제출하면
  방향 잡음 증강의 효과만 분리해서 확인할 수 있다.
"""

C5_PREREQ = """
## 추가 전제

c4의 전제에 더해 `python improve_experiments.py direction_roll_noise`와
`--full`이 먼저 끝나 있어야 한다.
"""

C6_INTRO = """
# c6 — c3 + V4Up 잡음 증강

**기준은 c4가 아니라 c3다.** c4의 클래스 잔향 모델이 Public에서 `-0.00319`로 실패했으므로
Public 최고 구성인 c3(`0.75579`) 위에서 다시 시작한다.

바꾸는 것은 **V4Up 하나**다. 학습 입력의 50%에 파형 단계 색 잡음(SNR `10~30 dB`)을 넣는다.
c2의 클래스 모델, c5 후보의 방향 모델과 같은 설정이다. 학생 B·방향 전용 모델·결합 규칙·
48 epoch·seed는 그대로다.

## 왜 V4Up인가

세 모델 중 **V4Up만 잡음 증강을 한 번도 받지 않았다.** c2에서 학생 B가, c5 후보에서
방향 전용 모델이 받았고 V4Up만 남아 있었다.

미뤄 둔 이유는 V4Up이 다중작업이라 잡음이 방향 머리를 상하게 할 위험 때문이었다.
SON의 `v5_noise`가 v4 다중작업 모델 전체에 잡음을 넣었다가 Public이 내려간 전례가 있다.

**그 우려는 근거가 없었다.** 두 머리 모두 좋아졌다(clean, 5-fold 전체).

| | 기존 V4Up | 잡음 학습 | 차이 |
|---|---:|---:|---:|
| 클래스 | 82.342% | **83.517%** | **+1.175%p** |
| 방향 ±5° | 89.167% | **90.017%** | **+0.850%p** |
| 방향 MAE | 3.696° | **3.339°** | **-0.357°** |

stress 조건에서도 전 구간 우세하다(fold 0~1, `v4up_eq` 대비).

| 조건 | 방향 ±5° | 클래스 |
|---|---|---|
| clean | 89.00 → 88.50 | 82.75 → **83.50** |
| 잡음 SNR 20 dB | 83.83 → **87.42** | 80.58 → **83.83** |
| 잡음 SNR 10 dB | 72.33 → **84.83** | 71.92 → **82.58** |
| 잔향+잡음 | 80.67 → **86.75** | 78.25 → **82.58** |

## 이 후보의 성격 — 두 기준이 충돌한다

**결합 joint는 교차적합 `0.859715`로 c3 `0.859016` 대비 `+0.000699`, fold 개선 1/5**다
(fold 0 `+0.0138`, fold 1~4 모두 `-0.002 ~ -0.004`). 로컬 joint 기준으로는 승격 근거가 없다.

세 모델이 모두 잡음 학습을 받으면서 서로 비슷해져 앙상블 다양성이 줄어든 것으로 본다.

그런데 c4 실패 이후 세운 기준은 다르다. c4는 **단독 성능이 거의 안 올랐는데**(`+0.375%p`)
V4Up과 덜 겹친 덕에 로컬 5/5 fold가 올랐고, Public에서 뒤집혔다. 그래서
"클래스 후보는 단독 성능 개선이 동반될 때만 승격 후보로 본다"고 정했다.
c6은 그 기준을 통과하고 로컬 joint 기준은 통과하지 못한다. **두 기준이 처음 충돌한 사례다.**

제출해 확인하는 쪽을 택한 근거는 (1) 이득이 단독 성능이라는 실체가 있고,
(2) 방향 분기 변경의 Public 전달률이 c3에서 `+103%`였으며, (3) 로컬이 동률이라
잃을 것이 없다는 점이다.

재현: `python improve_experiments.py v4up_noise`, `--full`,
`python azimuth_stress_test.py --sources v4up_eq v4up_noise --folds 0,1`.
"""

C6_OUTRO = """
## 정리

- 구조·연산량은 v9과 같다(`98.937428 MMAC`).
- 로컬 joint는 c3과 동률이므로 **로컬만으로는 c3과 c6을 가를 수 없다.**
- c3과 c6은 label·azimuth가 모두 달라진다. V4Up이 두 머리 모두에 기여하기 때문이다.
  따라서 이 제출은 "V4Up 잡음 증강" 전체의 효과를 재는 것이지 분기별로 나누지 못한다.
- 다중작업 모델에 잡음을 넣어도 방향 머리가 상하지 않는다는 것이 이 실험의 부수적 소득이다.
  SON `v5_noise`의 실패 원인은 잡음 자체가 아니라 다른 데 있었다고 본다.
"""

C6_PREREQ = """
## 추가 전제

c3의 전제에 더해 `python improve_experiments.py v4up_noise`와 `--full`이
먼저 끝나 있어야 한다.
"""

C7_INTRO = """
# c7 — 입력 해상도 교체와 V4Up 대체

c4~c6이 전부 Public에서 제자리였고, 그 차이들이 **표본 잡음 범위 안**이라는 것을 확인한 뒤
축을 바꿨다. 증강·학습설정 대신 **입력 표현과 모델 구성**을 손봤다.

기준은 c3(Public `0.75579`, 교차적합 OOF `0.859016`)이다. 세 가지가 바뀐다.

| 단계 | 바꾼 것 | 교차적합 OOF | Δ | fold 개선 |
|---|---|---:|---:|---:|
| c3 | 기준 | 0.859016 | — | — |
| ① | 방향 모델 `64×201 → 128×101` | 0.861880 | +0.002864 | 5/5 |
| ② | 학생 B `64×201 → 128×101` | 0.864282 | +0.002402 | 4/5 |
| ③ | **V4Up → StereoTCN 교체** | **0.872640** | **+0.008358** | **5/5** |

**v9 대비 `+0.032858`.** 로컬 σ `0.0016` 기준 약 8.5σ, Private σ `0.0029` 기준 4.7σ다.

## ①② 입력 해상도

격자 크기를 유지한 채 주파수/시간 해상도만 교환한다(`64 mel × 201 프레임` →
`128 mel × 101 프레임`, 둘 다 약 12,900칸). 연산량은 거의 그대로다.

근거는 오차 분포다. 외곽 6개 각도(`±55/65/80`, 격자 간격 10~15°)의 ±5°가 `87.53%`로
중앙 19개 `96.69%`보다 훨씬 낮았다. ITD가 포화하는 측면 방향이라 스펙트럼 단서로
갈라야 하는데 64 mel로는 분해가 어렵다는 가설이었고, **맞았다**.

| 방향 모델 입력 | ±5° 전체 | 외곽 6개 | 중앙 19개 | MAE |
|---|---:|---:|---:|---:|
| 64×201 | 94.49% | 87.53% | 96.69% | 2.395° |
| **128×101** | **95.10%** | **88.75%** | **97.11%** | **2.295°** |

`win_length`가 400 샘플(25 ms)이라 실제 주파수 분해능이 약 40 Hz이고 128 mel의 최저
대역폭이 이미 31 Hz다. **mel128이 현재 창 길이의 한계**다.

## ③ V4Up → StereoTCN

V4Up은 `36.9352 MMAC`로 예산의 37%를 쓰면서 한계 기여가 가장 낮았다. 기여를 쪼개면
클래스 머리 `+0.013091`, 방향 머리 `+0.002687`이다. **클래스 머리가 다중작업의 부산물이라
단독 정확도가 `82.342%`에 그친 것**이 문제였다.

StereoTCN은 학생 B(MonoTCN)와 같은 구조에 입력만 5채널 spatial feature를 받는
**클래스 전용** 모델이다. 증류 설정도 학생 B와 같다(선생 3개는 mel64 MonoTCN 그대로).

| | V4Up 클래스 머리 | **StereoTCN** |
|---|---:|---:|
| 단독 클래스 정확도 | 82.342% | **87.882%** |
| 연산량 | 36.9352 | 36.9328 |

**단독 성능이 `+5.5%p`다.** 같은 연산량으로 클래스만 배우게 한 효과다.
결합 클래스 정확도는 `88.333% → 89.558%`가 된다.

대가는 V4Up의 방향 머리를 잃는 것이다(±5° `95.63% → 95.10%`, `-0.53%p`).
클래스 이득이 훨씬 크다. **방위각은 이제 방향 전용 모델 하나로만 정한다.**

## c4 실패에서 얻은 기준을 통과한다

c4는 단독 성능이 `+0.375%p`뿐인데 V4Up과 덜 겹친 덕에 로컬 5/5가 올랐고
Public에서 `-0.00319`로 뒤집혔다. 그 뒤 **"단독 성능 개선이 동반될 때만 승격"**으로
기준을 바꿨다. c7의 세 단계는 모두 단독 성능이 함께 올랐다.

- 방향 모델 단독 ±5° `94.49% → 95.10%`
- 학생 B 단독 정확도 `86.817% → 87.075%`
- V4Up 클래스 머리 `82.342%` → StereoTCN `87.882%`

재현: `python improve_experiments.py direction_mel128`, `student_mel128`,
`stereo_mel64` (각각 5-fold와 `--full`).
"""

C7_OUTRO = """
## 정리

- 추론 경로는 여전히 세 모델 1회 순전파이고 총 `98.564500 MMAC`다.
- 방위각 결합 가중치가 사라졌다. V4Up이 방향을 내지 않으므로 튜닝할 자유 파라미터가
  하나 줄었다. 클래스 결합 가중치만 교차적합으로 고른다.
- Public 1회 제출의 σ는 약 `0.006`이므로 이 제출 하나로 개선을 확정하지 못한다.
  로컬 `+0.0136`은 Private σ `0.0029` 기준 4.7σ라 **Private에서는 구분될 크기**다.
"""

C7_PREREQ = """
## 추가 전제

`python improve_experiments.py direction_mel128`, `student_mel128`, `stereo_mel64`를
각각 5-fold와 `--full`로 실행해 둬야 한다.
"""

C8_INTRO = """
# c8 — 방향 모델 잡음 증강 (test 조건 진단에 따른 수정)

c7에서 **방향 전용 모델 하나만** 바꾼다. 학습 입력의 50%에 파형 단계 색 잡음
(SNR `10~30 dB`)을 더한다. 구조·해상도·epoch·seed·다른 두 모델은 그대로다.

## 왜 — 로컬과 Public의 격차가 방위각 모양이다

c7의 로컬 clean OOF는 `0.8726`인데 Kaggle Public은 `0.75324`로 격차가 `0.119`다.
그 격차가 어떤 조건에서 재현되는지 합성 손상으로 훑었다(fold 0, 600개, c7 전체 앙상블).

| 조건 | joint | 클래스 | ±5° | clean 대비 |
|---|---:|---:|---:|---:|
| clean | 0.8783 | 90.67% | 94.83% | — |
| 잔향 rt60 0.4 s | 0.8712 | 90.33% | 94.50% | -0.007 |
| 잡음 SNR 20 dB | 0.7972 | 89.67% | 82.83% | -0.081 |
| **잡음 SNR 15 dB** | **0.7603** | **89.83%** | **78.50%** | **-0.118** |
| 잡음 SNR 10 dB | 0.6961 | 89.50% | 67.50% | -0.182 |

`SNR 15 dB`가 실측 격차 `0.119`와 거의 일치한다. **SNR 값 자체는 격차에 맞춰 고른 것이라
순환논리지만, 격차의 모양은 맞춘 것이 아니다.** 클래스는 `-0.84%p`뿐인데
방위각 ±5°가 `-16.3%p`다. 잡음이든 미학습 HRTF든 **무너지는 쪽은 방위각**이다.

## 그런데 방향 모델만 잡음 증강을 받지 못했다

클래스 쪽은 c2 이래 계속 잡음 증강을 받았다(학생 B, StereoTCN 모두). 정작 무너지는
방향 전용 모델은 time-roll만 받고 있었다. c5 후보에서 mel64 방향 모델에 잡음을 넣어
효과를 확인했으면서도 최종 구성에 반영하지 않았다.

## 결과 (fold 0, 600개, 방향 모델 단독 ±5°)

| 조건 | c7 방향 | **c8 방향** | 차이 |
|---|---:|---:|---:|
| clean | 94.83% | **95.67%** | **+0.84%p** |
| SNR 30 dB | 88.67% | **94.50%** | +5.83%p |
| SNR 20 dB | 82.83% | **93.33%** | +10.50%p |
| SNR 15 dB | 78.50% | **92.00%** | **+13.50%p** |
| SNR 10 dB | 67.50% | **90.17%** | +22.67%p |
| 잔향+SNR 20 | 83.00% | **94.33%** | +11.33%p |

**모든 조건에서 이기고 clean도 올랐다.** mel64에서 시험했을 때(c5 후보)는 clean이
`-0.00055` 손해였는데 mel128에서는 손해가 없다.

강한 설정(p `0.7`, SNR `5~25`)도 함께 시험했으나 clean이 `-2.00%p`였고 우리가 겨냥하는
`SNR 15~20` 구간에서는 이득이 없어(`+0.00 ~ +0.33%p`) 폐기했다.

## 기대와 한계

진단이 맞다면 `SNR 15 dB` 조건의 방위각이 `78.50% → 92.00%`가 되므로 joint는
`+0.04 ~ +0.05` 정도 오른다. **다만 test 열화가 실제로 잡음성이고 우리 합성 잡음과
비슷하다는 가정이 깔려 있다.** 그 가정이 틀려도 clean에서 손해가 없다는 것이
이 후보의 하방 방어다.

재현: `python improve_experiments.py direction_mel128_noise` (5-fold와 `--full`).
"""

C8_OUTRO = """
## 정리

- 추론 경로와 연산량은 c7과 같다(`98.564500 MMAC`). 학습 입력 증강 한 가지만 바뀌었다.
- c7과 **label은 완전히 같고 azimuth만 다르다.** 방향 분기 단독 효과가 분리된다.
- 로컬 clean OOF만으로는 이 변경을 승격시키기 어렵다. 판단 근거는 stress 조건 성능과
  "격차가 방위각 모양"이라는 진단이다.
"""

C8_PREREQ = """
## 추가 전제

c7의 전제에 더해 `python improve_experiments.py direction_mel128_noise`를
5-fold와 `--full`로 실행해 둬야 한다.
"""

C9_INTRO = """
# c9 — HRTF 교란 증강 (가설 검증용 제출)

c8에서 방향 전용 모델 하나만 바꾼다. 잡음 증강 위에 **HRTF 교란**을 더한다.

**이 후보는 사전 승격 기준을 통과하지 못했다.** 채택이 아니라 **가설 검증을 위해**
제출한다. 그 사정을 아래에 적어 둔다.

## 왜 HRTF인가

c8이 Public을 `0.75324 → 0.76446`(`+0.01122`)으로 올렸지만, 예측했던 `+0.04~0.05`의
약 25%에 그쳤다. **잡음 가설이 맞았다면 그만큼 나왔어야 한다.** 남은 격차가 `0.108`이고,
그 중 잡음으로 설명 안 되는 부분이 무엇인지가 다음 방향을 정한다.

대회 공지는 Private를 "미학습 HRTF·배경 녹음·실내 조건"이라고 명시한다. 잔향은
stress에서 영향이 없었고(`-0.007`), 잡음은 c8이 일부 회수했다. **남은 후보는 HRTF다.**

## 교란 방식 — 라벨을 깨지 않는 것이 핵심

외부 HRTF 파일은 규정상 쓸 수 없으므로 수식으로만 만든다.

- **ITD**: Woodworth 근사로 방위각의 공칭 ITD를 구하고(`0°` 0 ms, `80°` 0.607 ms)
  그것을 `±10%` 흔든다. 머리 크기 개인차에 해당한다.
- **ILD**: 매끄러운 임의 곡선을 좌우에 **반대 부호로** 더한다(`3 dB` 깊이, 고역일수록 크게).
  귀 모양 차이에 해당한다. c4에서 폐기한 "좌우 공통 EQ"와 정반대로, 여기서는
  공간 단서 자체를 흔드는 것이 목적이다.

두 교란 모두 크기를 공칭 ITD와 `|sin θ|`에 비례시킨다. **정면(`0°`)에서 교란이 정확히 0**이므로
라벨과 모순되지 않는다. 실측으로 확인했다(`0°` 변화량 `0.0`).

측면 표본에서 IPD가 rms `0.12~0.22` 흔들리는 반면 log-mel은 `0.004~0.014`만 변한다.
**공간 단서만 흔들고 클래스 단서는 거의 건드리지 않는다.**

## 결과 — 트레이드지 우세가 아니다

방향 모델 단독 ±5° (fold 0, 600개):

| 조건 | c8 | **c9** | 차이 |
|---|---:|---:|---:|
| clean | **95.67%** | 94.17% | -1.50%p |
| SNR 20 dB | **93.33%** | 93.17% | -0.16%p |
| SNR 15 dB | 92.00% | **92.17%** | +0.17%p |
| HRTF 약 (±8%, 2 dB) | 92.33% | **93.33%** | +1.00%p |
| HRTF 중 (±15%, 5 dB) | 88.83% | **90.67%** | +1.84%p |
| **HRTF 강 (±25%, 9 dB)** | 81.67% | **86.50%** | **+4.83%p** |
| HRTF중+SNR20 | 86.50% | **89.67%** | +3.17%p |
| 잔향+HRTF중 | 88.33% | **90.83%** | +2.50%p |

`HRTF 강`은 **학습 범위 밖 강도**다. 자기가 본 손상에 강한 것은 당연하므로
그보다 센 조건에서도 버티는지를 일반화의 근거로 본다.

clean 손해는 4,800개(fold 0~1)에서 `-0.562%p`로 재확인했다(600개에서는 `-1.50%p`로 보였다).
`MAE`도 `2.124° → 2.283°`로 나빠진다.

## 사전 기준 대비

| 기준 | 판정 |
|---|---|
| clean 하방 방어(joint `±0.002` 이내) | 통과 (환산 약 `-0.0017`) |
| **stress 전 구간 우세** | **탈락** — clean·잡음에서 지고 HRTF에서만 이긴다 |

c8은 6/6 전 구간 우세였다. **c9는 아는 이득(잡음·clean)을 내주고 모르는 이득(HRTF)을 사는 거래다.**

## 그래도 제출하는 이유

채택 판단과 **가설 검증**은 다른 결정이다. 이 제출의 결과가 다음 방향을 정한다.

- **떨어지면**: test는 HRTF 불일치가 아니다. 증강 축은 소진. 다른 축을 찾아야 한다.
- **오르면**: 남은 격차 `0.108`의 상당 부분이 HRTF다. 이 축을 더 판다.

부수적으로 확인된 사실 하나: **잡음 축과 HRTF 축은 직교한다.** c7과 c8이 HRTF 조건에서
거의 같다(`92.67/89.33/81.33` 대 `92.33/88.83/81.67`). 잡음 증강은 HRTF 강건성을
전혀 올리지 못했다. 따라서 c8의 Public 이득은 HRTF와 무관한 성분에서 온 것이다.

재현: `python improve_experiments.py direction_hrtf` (5-fold와 `--full`).
"""

C9_OUTRO = """
## 정리

- 연산량은 c8과 같다(`98.564500 MMAC`). 학습 입력 증강 한 가지만 바뀌었다.
- c8과 **label은 완전히 같고 azimuth만 다르다.** HRTF 교란의 효과만 분리된다.
- **사전 기준을 통과하지 못한 후보다.** 결과가 좋아도 "기준을 고쳐서" 채택하지 않는다.
  채택하려면 기준 자체를 왜 바꾸는지 먼저 적어야 한다.
"""

C9_PREREQ = """
## 추가 전제

c8의 전제에 더해 `python improve_experiments.py direction_hrtf`를
5-fold와 `--full`로 실행해 둬야 한다.
"""

if __name__ == "__main__":
    build("c1", C1_INTRO, "v9", "roll", C1_OUTRO)
    build("c2", C2_INTRO, "student_noise", "roll", C2_OUTRO, C2_PREREQ)
    build("c3", C3_INTRO, "student_noise", "direction_roll_96ep", C3_OUTRO, C3_PREREQ)
    build("c4", C4_INTRO, "student_noise_reverb", "direction_roll_96ep", C4_OUTRO, C4_PREREQ)
    build("c5", C5_INTRO, "student_noise_reverb", "direction_roll_noise", C5_OUTRO, C5_PREREQ)
    build("c6", C6_INTRO, "student_noise", "direction_roll_96ep", C6_OUTRO, C6_PREREQ,
          up="v4up_noise")
    build("c9", C9_INTRO, "student_mel128", "direction_hrtf", C9_OUTRO, C9_PREREQ,
          up="stereo_mel64", mmac_parts={
              "StereoTCN mel64 (클래스)": 36.9328,
              "MonoTCN 학생 mel128 (클래스)": 32.4160,
              "방향 전용 mel128 (잡음+HRTF 교란)": 29.2157})
    build("c8", C8_INTRO, "student_mel128", "direction_mel128_noise", C8_OUTRO, C8_PREREQ,
          up="stereo_mel64", mmac_parts={
              "StereoTCN mel64 (클래스)": 36.9328,
              "MonoTCN 학생 mel128 (클래스)": 32.4160,
              "방향 전용 mel128 (잡음 증강)": 29.2157})
    build("c7", C7_INTRO, "student_mel128", "direction_mel128", C7_OUTRO, C7_PREREQ,
          up="stereo_mel64", mmac_parts={
              "StereoTCN mel64 (클래스)": 36.9328,
              "MonoTCN 학생 mel128 (클래스)": 32.4160,
              "방향 전용 mel128": 29.2157})
