#!/usr/bin/env python3
"""시간 변화량을 보존하는 pooling을 동일한 KD·증강·R0/R1 계약으로 검사한다."""

import statistics_frontend as F
import run_class_frontend_study as S


def configure():
    S.C = F
    S.OUT = S.X.PROJECT_ROOT / "output" / "statistics_study"
    S.SPECS = {
        "r84_dual_stats": {"mode": "dual", "epochs": 48},
        "r84_short_stats": {"mode": "short", "epochs": 48},
    }


if __name__ == "__main__":
    configure()
    S.main()
