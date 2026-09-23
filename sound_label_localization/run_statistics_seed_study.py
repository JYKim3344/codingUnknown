#!/usr/bin/env python3
"""시간 통계 후보의 다른 학습 시드 재현성을 같은 확인 절차로 검사한다."""

import statistics_frontend as F
import run_class_frontend_study as S


def configure():
    S.C = F
    S.OUT = S.X.PROJECT_ROOT / "output" / "statistics_seed_study"
    S.SPECS = {
        "r85_dual_stats_seed117": {"mode": "dual", "epochs": 48, "seed_shift": 100},
    }


if __name__ == "__main__":
    configure()
    S.main()
