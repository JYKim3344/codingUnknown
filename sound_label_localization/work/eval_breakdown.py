"""
[파일 역할]
    학습된 베이스라인 체크포인트를 validation split에 돌려 Joint Macro-F1을
    구성요소별로 분해한다. 단일 점수(0.6842)만으로는 클래스 분류가 문제인지
    azimuth 회귀가 문제인지 알 수 없으므로, 개선 지점을 특정하는 것이 목적이다.

[주요 함수/로직]
    baseline_lib에서 동일한 split/모델/로더를 재현 -> best_model.pt 로드
    -> 예측 수집 후 아래를 계산:
      1) 클래스 정확도 / 클래스별 F1  (Macro-F1을 끌어내리는 클래스 특정)
      2) azimuth tolerance별 정확도  (0/5/10/20도)
      3) 두 head를 각각 정답으로 치환한 가상 점수 -> 어느 head가 병목인가
      4) 클래스 혼동 상위 쌍, azimuth 오차 분포

[데이터 소스 / 의존성]
    work/out/best_model.pt, ../train.csv + train_audio (validation split)
    baseline_lib.py (노트북 정의 셀 발췌본), torch, numpy, pandas

[알려진 한계]
    - baseline_lib import 시 CSV 로드와 split이 부작용으로 실행된다.
    - validation split은 학습 중 체크포인트 선택에 쓰였으므로 낙관적으로
      편향되어 있다. 리더보드 점수와 정확히 같지는 않다.
"""

import os
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
HERE = Path(__file__).resolve().parent
os.environ.setdefault("KAGGLE_DATA_DIR", str(HERE.parent))
os.environ.setdefault("KAGGLE_WORK_DIR", str(HERE / "out"))
os.environ.setdefault("NOTEBOOK_NUM_WORKERS", "0")
os.environ.setdefault("FAST_DEV_RUN", "0")

import sys  # noqa: E402

sys.path.insert(0, str(HERE))

import torch  # noqa: E402
import numpy as np  # noqa: E402

import baseline_lib as B  # noqa: E402


def collect(model, loader):
    true_c, true_a, pred_c, pred_a = [], [], [], []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            cl, al = model(batch["features"].to(B.DEVICE))
            true_c.extend(batch["class_idx"].tolist())
            true_a.extend(batch["azimuth_idx"].tolist())
            pred_c.extend(cl.argmax(1).cpu().tolist())
            pred_a.extend(al.argmax(1).cpu().tolist())
    return (np.array(true_c), np.array(true_a),
            np.array(pred_c), np.array(pred_a))


def joint_f1(tc, ta_deg, pc, pa_deg):
    """대회 지표 그대로: tolerance 5/10/20도 각각의 macro-F1을 평균."""
    scores = []
    for tol in (5.0, 10.0, 20.0):
        matched = (tc == pc) & (np.abs(ta_deg - pa_deg) <= tol)
        per_class = []
        for k in range(len(B.SOUND_CLASSES)):
            tp = int(np.sum(matched & (tc == k)))
            fn = int(np.sum(tc == k)) - tp
            fp = int(np.sum(pc == k)) - tp
            den = 2 * tp + fp + fn
            per_class.append(2 * tp / den if den else 0.0)
        scores.append(float(np.mean(per_class)))
    return float(np.mean(scores)), scores


def main():
    model = B.SpatialBaselineCNN(
        num_classes=len(B.SOUND_CLASSES), num_azimuths=len(B.AZIMUTHS)
    ).to(B.DEVICE)
    ckpt = Path(os.environ["KAGGLE_WORK_DIR"]) / "best_model.pt"
    model.load_state_dict(torch.load(ckpt, map_location=B.DEVICE, weights_only=True))

    tc, ta, pc, pa = collect(model, B.validation_loader)
    az = np.array(B.AZIMUTHS)
    ta_deg, pa_deg = az[ta], az[pa]
    n = len(tc)
    print(f"validation n = {n}\n")

    total, per_tol = joint_f1(tc, ta_deg, pc, pa_deg)
    print("=== 대회 지표 ===")
    print(f"  Joint Macro-F1 = {total:.4f}   "
          f"(tol 5도 {per_tol[0]:.4f} / 10도 {per_tol[1]:.4f} / 20도 {per_tol[2]:.4f})\n")

    print("=== 어느 head가 병목인가 (한쪽을 정답으로 치환한 가상 점수) ===")
    print(f"  현재 그대로                : {total:.4f}")
    print(f"  azimuth를 정답으로 치환    : {joint_f1(tc, ta_deg, pc, ta_deg)[0]:.4f}")
    print(f"  클래스를 정답으로 치환     : {joint_f1(tc, ta_deg, tc, pa_deg)[0]:.4f}")
    print("  (1.0에 가까울수록 그 head는 이미 해결됨 = 병목이 아님)\n")

    print("=== 클래스 분류 ===")
    print(f"  정확도 = {(tc == pc).mean() * 100:.2f}%")
    print(f"  {'class':<14} {'F1':>7} {'recall':>8} {'precision':>10}")
    f1s = []
    for k, name in enumerate(B.SOUND_CLASSES):
        tp = int(np.sum((tc == k) & (pc == k)))
        fn = int(np.sum(tc == k)) - tp
        fp = int(np.sum(pc == k)) - tp
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        f1s.append(f1)
        rec = tp / max(int(np.sum(tc == k)), 1)
        pre = tp / max(int(np.sum(pc == k)), 1)
        print(f"  {name:<14} {f1:>7.3f} {rec:>8.3f} {pre:>10.3f}")
    print(f"  {'macro-F1':<14} {np.mean(f1s):>7.3f}\n")

    print("=== 클래스 혼동 상위 8쌍 ===")
    conf = np.zeros((len(B.SOUND_CLASSES),) * 2, dtype=int)
    for t, p in zip(tc, pc):
        conf[t, p] += 1
    pairs = [(conf[i, j], i, j) for i in range(len(conf)) for j in range(len(conf)) if i != j]
    for cnt, i, j in sorted(pairs, reverse=True)[:8]:
        print(f"  {B.SOUND_CLASSES[i]:<14} -> {B.SOUND_CLASSES[j]:<14} {cnt:>4}회")
    print()

    err = np.abs(ta_deg - pa_deg)
    print("=== azimuth 예측 ===")
    for tol in (0, 5, 10, 20):
        print(f"  |오차| <= {tol:>2}도 : {(err <= tol).mean() * 100:5.2f}%")
    print(f"  평균 절대오차 = {err.mean():.2f}도, 중앙값 = {np.median(err):.1f}도")
    print(f"  오차 40도 초과(완전 실패) = {(err > 40).mean() * 100:.2f}%")


if __name__ == "__main__":
    main()
