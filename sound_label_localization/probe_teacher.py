#!/usr/bin/env python3
"""큰 선생의 단독 클래스 정확도를 잰다 — 증류에 남은 여지가 있는지 확인.

배경: 지금 쓰는 선생 3개(MonoTCN mel64, 24 epoch, 무증강)는 자기 학습셋을 100%
암기해 soft label이 사실상 one-hot이었다. 그래서 "증류"가 label smoothing과
다르지 않았다. 선생을 키우면 가르칠 것이 생기는지부터 확인한다.

판정: fold 0 검증 정확도가 학생(87.5~88.0%)보다 뚜렷이 높아야 온라인 증류에 의미가 있다.
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import improve_experiments as X
import fusion

CFG = "v4+mel128"
AUG = dict(noise_prob=0.5, snr_range=(10.0, 30.0))
SPEED = dict(noise_prob=0.5, snr_range=(10.0, 30.0), speed_prob=0.5, speed_range=(0.88, 1.14))
# (width_mult, width, epochs, seed_shift, 증강) — 다양성 축은 시드·폭·증강이다.
# 온라인 증류가 fold 0에서 87.083%로 대조군 87.167%와 동률이라 증류 축을 접었다.
# 선생 앙상블 확장은 실행하지 않는다(저장본 1개만 다시 읽고 끝낸다).
SETTINGS = [(2.0, 256, 48, 0, AUG)]


def main():
    out = X.BIGTEACHER_DIR
    out.mkdir(parents=True, exist_ok=True)
    log = X.make_logger(out / "probe.log")
    frame, fold_of = X.folds()
    fold_of = np.asarray(fold_of)
    fit = frame[fold_of != 0].reset_index(drop=True)
    val = frame[fold_of == 0].reset_index(drop=True)
    names = fusion.class_names()
    true = val["sound_class"].astype(str).to_numpy()
    collected = []

    for mult, width, epochs, shift, aug in SETTINGS:
        seed = X.SEED + shift
        path = out / f"probe_m{mult}_w{width}_e{epochs}_s{shift}_fold0.pt"
        model = X.build_big_teacher(CFG, mult, width).to(X.T.DEVICE)
        if path.exists():
            model.load_state_dict(torch.load(path, map_location=X.T.DEVICE, weights_only=True))
            log(f"저장본 사용 {path.name}")
        else:
            started = time.time()
            model = X.train_big_teacher(fit, seed, epochs, log,
                                        f"probe-m{mult}-w{width}-s{shift}", CFG, mult, width, **aug)
            torch.save(model.state_dict(), path)
            log(f"학습 {X.engine.format_seconds(time.time() - started)}")
        model.eval()
        probs = X._predict_probs(model, X.plain_loader(val, X.T.train_audio, "train", CFG))
        acc = float((names[probs.argmax(1)] == true).mean() * 100)
        # 자기 학습셋에서의 확신도 — 암기 정도
        fit_probs = X._predict_probs(model, X.plain_loader(fit.iloc[:2000], X.T.train_audio, "train", CFG))
        log(f"width_mult {mult} width {width} {epochs}ep: 검증 정확도 {acc:.3f}% "
            f"| fit 정확도 {float((names[fit_probs.argmax(1)] == fit['sound_class'][:2000].to_numpy()).mean()*100):.2f}% "
            f"평균 max prob {fit_probs.max(1).mean():.4f}")
        np.savez(out / f"probe_m{mult}_w{width}_s{shift}_fold0_val.npz", class_prob=probs)
        collected.append(probs)
    ensemble = np.mean(collected, axis=0)
    log(f"선생 {len(collected)}개 앙상블 정확도 "
        f"{float((names[ensemble.argmax(1)] == true).mean() * 100):.3f}%")
    np.savez(out / "teacher_ensemble_fold0_val.npz", class_prob=ensemble)


if __name__ == "__main__":
    main()
