#!/usr/bin/env python3
"""동일한 KD·증강·확인 절차로 분석창만 바꾼 분류 후보를 실행한다."""

import multires_frontend as M
import run_class_frontend_study as S


def configure():
    # 공통 trainer에 입력 구현만 등록한다. 선생 확률과 fit 전용 기준은 공유한다.
    S.C = M
    S.OUT = S.X.PROJECT_ROOT / "output" / "multires_study"
    S.SPECS = {
        "r82_dual_window": {"mode": "dual", "epochs": 48},
        "r82_long_window": {"mode": "long", "epochs": 48},
    }


if __name__ == "__main__":
    configure()
    S.main()
