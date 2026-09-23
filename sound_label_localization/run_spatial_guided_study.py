#!/usr/bin/env python3
"""분류에 방향 조건을 전달하는 후보를 동일한 R0/R1 계약으로 평가한다."""

import spatial_guided_frontend as G
import run_class_frontend_study as S


def configure():
    S.C = G
    S.OUT = S.X.PROJECT_ROOT / "output" / "spatial_guided_study"
    S.SPECS = {"r83_spatial_guided": {"mode": "dual", "epochs": 48}}
    original_train = S.train

    def train(name, fold):
        G.prepare(fold)
        return original_train(name, fold)

    S.train = train


if __name__ == "__main__":
    configure()
    S.main()
