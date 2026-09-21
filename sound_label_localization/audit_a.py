#!/usr/bin/env python3
"""최소 감사 A — 기존 가중치 후보를 쓰기 전에 필요한 검사만 한다.

PUBLIC_080_57H_PLAN.md §4.1의 1~7번을 순서대로 수행하고
output/audit_a/ 에 report.json·split_ids.csv 를 남긴다.

  python audit_a.py              # 전체
  python audit_a.py --quick      # 재추론(A4)·특징대조(A5)의 표본을 줄인다

새 학습·test 추론·제출은 하지 않는다. 기존 파일은 덮어쓰지 않는다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import build_candidate as BC
import fusion
import improve_experiments as X

engine, T = X.engine, X.T
PROJECT_ROOT = Path(__file__).resolve().parent
AUDIT_ROOT = PROJECT_ROOT / "output" / "audit_a"

# c27 구성과 이번에 쓸 후보의 구성원
C27_CLASS = ("student_mel128", "stereo_mel64")
C27_DIR = "direction_attn"
CANDIDATES = {
    "c27": dict(cls=("stereo_mel64", "student_mel128"), w=0.55, direction="direction_attn"),
    "t01_dir288": dict(cls=("stereo_mel64", "student_mel128"), w=0.55,
                       direction="direction_attn_288ep"),
    "t03_classpair": dict(cls=("stereo_mel64", "stereo_mel128_slim"), w=0.55,
                          direction="direction_attn"),
}
ALL_MEMBERS = sorted({m for c in CANDIDATES.values() for m in c["cls"]}
                     | {c["direction"] for c in CANDIDATES.values()}
                     | {"direction_attn_w80"})

TOL = dict(atol=1e-5, rtol=1e-5)
report: dict = {}
failures: list[str] = []


def section(name):
    print(f"\n{'=' * 70}\n{name}\n{'=' * 70}")


def check(label, ok, detail=""):
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {label}{(' — ' + detail) if detail else ''}")
    if not ok:
        failures.append(label)
    return bool(ok)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# -----------------------------------------------------------------------------
# A1. 환경·해시
# -----------------------------------------------------------------------------
def a1_environment():
    section("A1. HEAD·환경·자산 해시")
    git = lambda *a: subprocess.run(["git", *a], cwd=PROJECT_ROOT,
                                    capture_output=True, text=True).stdout.strip()
    info = {
        "head": git("rev-parse", "HEAD"),
        "dirty": git("status", "--porcelain"),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "platform": platform.platform(),
        "workers": engine.LOADER_OPTS.get("num_workers"),
        "seed": engine.SEED,
        "n_splits": engine.N_SPLITS,
        "timestamp_kst": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    print(f"  HEAD {info['head'][:12]}  dirty={'yes' if info['dirty'] else 'no'}")
    print(f"  torch {info['torch']}  {info['device']}  workers={info['workers']}")

    hashes = {}
    for name in ALL_MEMBERS:
        directory = X.IMPROVE_ROOT / name
        for weight in sorted(directory.glob("*_model.pt")):
            hashes[f"improve/{name}/{weight.name}"] = sha256(weight)
    for csv in ("submission_c27.csv", "submission_c8.csv"):
        path = PROJECT_ROOT / csv
        if path.exists():
            hashes[csv] = sha256(path)
    for runtime in sorted((engine.__file__, T.__file__)):
        hashes[f"runtime/{Path(runtime).name}"] = sha256(Path(runtime))
    for data in ("train.csv", "class_map.csv", "sample_submission.csv"):
        path = Path(T.DATA) / data
        if path.exists():
            hashes[f"data/{data}"] = sha256(path)
    print(f"  해시 {len(hashes)}개 기록")
    check("c27 CSV 해시 존재", "submission_c27.csv" in hashes)
    report["a1"] = {"info": info, "hashes": hashes}


# -----------------------------------------------------------------------------
# A2. 분할·입력 전제
# -----------------------------------------------------------------------------
def a2_split():
    section("A2. train ID·분할·WAV 헤더")
    frame, fold_of = X.folds()
    ids = frame["id"].astype(str)

    check("train ID 유일", ids.is_unique, f"{len(ids):,}개")
    check("train 12,000행", len(frame) == 12000, f"{len(frame):,}")

    support = frame.groupby(["sound_class", "azimuth"]).size()
    check("클래스x각도 200셀", len(support) == 8 * 25, f"{len(support)}셀")
    check("셀별 support 균일", support.min() == support.max(),
          f"min={support.min()} max={support.max()}")

    sizes = [int((fold_of == k).sum()) for k in range(engine.N_SPLITS)]
    check("fold별 2,400개", all(s == 2400 for s in sizes), str(sizes))

    overlaps = []
    for k in range(engine.N_SPLITS):
        fit = set(ids[fold_of != k])
        val = set(ids[fold_of == k])
        overlaps.append(len(fit & val))
    check("fit∩val = 0", all(o == 0 for o in overlaps), str(overlaps))
    check("fold 합집합 = 전체", len(set(ids)) == sum(sizes), f"{sum(sizes):,}")

    # 각 fold 안에서도 클래스x각도가 고르게 나뉘었는지
    per_fold_cells = []
    for k in range(engine.N_SPLITS):
        sub = frame[fold_of == k]
        per_fold_cells.append(int(sub.groupby(["sound_class", "azimuth"]).size().nunique()))
    check("fold 내부 셀 균일", all(c == 1 for c in per_fold_cells), str(per_fold_cells))

    AUDIT_ROOT.mkdir(parents=True, exist_ok=True)
    split = pd.DataFrame({"id": ids, "row": np.arange(len(frame)), "fold": fold_of,
                          "sound_class": frame["sound_class"].astype(str),
                          "azimuth": frame["azimuth"].astype(int)})
    split_path = AUDIT_ROOT / "split_ids.csv"
    split.to_csv(split_path, index=False)
    split_hash = sha256(split_path)
    print(f"  분할 저장 {split_path.name}  sha256={split_hash[:16]}…")

    # 클래스 순서: fusion.class_names()(CSV 행 순서) vs class_id 오름차순
    class_map = pd.read_csv(Path(T.DATA) / "class_map.csv")
    by_id = class_map.sort_values("class_id")["sound_class"].astype(str).tolist()
    check("class_map 행 순서 == class_id 오름차순",
          class_map["sound_class"].astype(str).tolist() == by_id, str(by_id))
    check("T.SOUND_CLASSES == class_id 순서", list(T.SOUND_CLASSES) == by_id)
    check("fusion.class_names() == class_id 순서",
          fusion.class_names().tolist() == by_id)

    grid = [-80, -65, -55, -45, -40, -35, -30, -25, -20, -15, -10, -5, 0,
            5, 10, 15, 20, 25, 30, 35, 40, 45, 55, 65, 80]
    check("각도 격자 25개 일치", list(T.AZIMUTHS) == grid)
    check("fusion.AZIMUTHS 일치", [int(a) for a in fusion.AZIMUTHS] == grid)

    # WAV 헤더: 16 kHz / stereo / 16-bit PCM
    rng = np.random.default_rng(17)
    picks = rng.choice(len(frame), 64, replace=False)
    headers = set()
    for i in picks:
        with wave.open(str(T.train_audio / str(frame.iloc[i]["filename"]))) as handle:
            headers.add((handle.getframerate(), handle.getnchannels(),
                         handle.getsampwidth()))
    test_frame = T.test_run
    for i in rng.choice(len(test_frame), 64, replace=False):
        row = test_frame.iloc[i]
        name = str(row["filename"]) if "filename" in test_frame.columns else f"{row['id']}.wav"
        with wave.open(str(T.test_audio / name)) as handle:
            headers.add((handle.getframerate(), handle.getnchannels(),
                         handle.getsampwidth()))
    check("WAV 16kHz/stereo/16bit (train+test 128개)",
          headers == {(16000, 2, 2)}, str(sorted(headers)))

    report["a2"] = {"fold_sizes": sizes, "overlaps": overlaps,
                    "split_ids_sha256": split_hash, "class_order": by_id,
                    "wav_headers": sorted(str(h) for h in headers),
                    "support_per_cell": int(support.min())}
    return frame, fold_of


# -----------------------------------------------------------------------------
# A3. 저장된 NPZ 무결성
# -----------------------------------------------------------------------------
def a3_npz():
    section("A3. 저장 예측 NPZ 무결성")
    rows = {}
    for name in ALL_MEMBERS:
        directory = X.IMPROVE_ROOT / name
        for path in sorted(directory.glob("fold*_pred.npz")):
            data = np.load(path)
            entry = {}
            ok = True
            for key, value in data.items():
                width = 8 if key == "class_prob" else 25
                finite = bool(np.isfinite(value).all())
                shape_ok = value.shape == (2400, width)
                sums = value.sum(1)
                sum_ok = bool(np.allclose(sums, 1.0, atol=1e-4))
                nonneg = bool((value >= 0).all())
                ok &= finite and shape_ok and sum_ok and nonneg
                entry[key] = {"shape": list(value.shape), "finite": finite,
                              "sum_min": float(sums.min()), "sum_max": float(sums.max()),
                              "nonneg": nonneg}
            entry["has_ids"] = "ids" in data
            rows[f"{name}/{path.name}"] = entry
            if not ok:
                check(f"{name}/{path.name}", False, json.dumps(entry))
    check(f"NPZ {len(rows)}개 shape·유한·확률합·비음수", not failures or
          all(not f.endswith("_pred.npz") for f in failures))
    with_ids = sum(1 for v in rows.values() if v["has_ids"])
    print(f"  ID 포함 NPZ {with_ids}/{len(rows)} — ID 없는 파일은 'ID 검증 완료'로 보지 않는다")
    report["a3"] = {"files": rows, "with_ids": with_ids, "total": len(rows)}


# -----------------------------------------------------------------------------
# A4. provenance — 저장 예측과 가중치 재추론의 대응
# -----------------------------------------------------------------------------
def predict_member(name, spec, frame):
    """run_experiment가 fold 예측을 만들 때 쓴 것과 같은 경로로 추론한다."""
    kind = spec["kind"]
    cfg = spec.get("config_name", "v4")
    model, _, head, mono, _ = None, None, None, None, None
    if kind == "direction":
        model = X.build_direction_model(
            spec["channels"], spec.get("arch", "gap"), spec.get("freq_keep", 1),
            X.direction_in_channels(spec), spec.get("time_stride", 16))
        return model, lambda m: engine.predict(
            m, X.plain_loader(frame, T.train_audio, "train", cfg,
                              spec["aug"].get("linear_ild", False),
                              spec["aug"].get("gcc_phat", False),
                              spec.get("feature_variant")), False)[1], "az_prob"
    shape = engine.input_shape_of(engine.resolve_config(cfg)[0])
    if kind == "stereo_student":
        model = X.build_class_model(spec.get("arch", "tcn"), (5,) + shape[1:],
                                    se=spec.get("se", False), width=spec.get("width"),
                                    time_stride=spec.get("time_stride", 8),
                                    dilations=spec.get("dilations", (1, 2, 4)))
        return model, lambda m: X.predict_stereo_student(
            m, frame, T.train_audio, "train", cfg), "class_prob"
    if kind == "student":
        import try_cascade_b as B
        B.configure(use_hand=False)
        with X.mono_input_shape((1,) + shape[1:]):
            model = B.MonoTCN(0)
        return model, lambda m: X.predict_student(
            m, frame, T.train_audio, "train", cfg), "class_prob"
    raise ValueError(kind)


def a4_provenance(frame, fold_of, limit):
    section("A4. 저장 예측 provenance 재추론")
    results = {}
    for name in ALL_MEMBERS:
        spec = X.EXPERIMENTS[name]
        weight = X.IMPROVE_ROOT / name / "fold0_model.pt"
        stored_path = X.IMPROVE_ROOT / name / "fold0_pred.npz"
        if not (weight.exists() and stored_path.exists()):
            print(f"  - {name}: fold0 산출물 없음, 건너뜀")
            continue
        val = frame[fold_of == 0].reset_index(drop=True)
        subset = val.head(limit).reset_index(drop=True)
        model, runner, key = predict_member(name, spec, subset)
        model.load_state_dict(torch.load(weight, map_location=T.DEVICE, weights_only=True))
        model = model.to(T.DEVICE).eval()
        fresh = runner(model)
        stored = np.load(stored_path)[key][:limit]
        close = bool(np.allclose(fresh, stored, **TOL))
        delta = float(np.abs(fresh - stored).max())
        agree = float((fresh.argmax(1) == stored.argmax(1)).mean())
        check(f"{name} fold0 앞 {limit}행 재현", close,
              f"max|Δ|={delta:.3e} argmax일치={agree:.4f}")
        results[name] = {"allclose": close, "max_abs_diff": delta,
                         "argmax_agreement": agree, "rows": int(limit), "key": key}
        del model
        torch.cuda.empty_cache()
    report["a4"] = results


# -----------------------------------------------------------------------------
# A5. 특징 경로 일치와 좌우반전
# -----------------------------------------------------------------------------
def a5_features(frame, count):
    section("A5. 학습/평가/제출 특징 경로와 좌우반전")
    from torch.utils.data import DataLoader

    results = {}
    for cfg_name in ("v4", "v4+mel128"):
        config = engine.resolve_config(cfg_name)[0]
        sub = frame.head(count).reset_index(drop=True)

        # (1) split="train" 캐시 경로 (학습·검증이 쓰는 것)
        cached = engine.make_dataset(sub, T.train_audio, False, config, "train")
        cached_feats = torch.stack([cached[i]["features"] for i in range(len(sub))])

        # (2) split=None — WAV에서 직접 추출 (제출 시 test 경로와 같은 코드)
        direct = engine.make_dataset(sub, T.train_audio, False, config, None)
        direct_feats = torch.stack([direct[i]["features"] for i in range(len(sub))])

        same = bool(torch.allclose(cached_feats, direct_feats, **TOL))
        delta = float((cached_feats - direct_feats).abs().max())
        check(f"[{cfg_name}] 캐시 특징 == WAV 직접 추출", same, f"max|Δ|={delta:.3e}")

        # (3) 파형 좌우교환 후 재추출 == 특징 mirror
        mirrored_feature = engine.mirror_features(direct_feats)
        swapped = []
        feature_config = dict(T.DEFAULT_FEATURE_CONFIG)
        feature_config.update(config["feature"])
        rate = int(feature_config["sample_rate"])
        samples = int(round(rate * float(feature_config["clip_seconds"])))
        for i in range(len(sub)):
            waveform, sample_rate = T.load_audio(
                T.train_audio / str(sub.iloc[i]["filename"]))
            waveform = T.prepare_waveform(waveform, sample_rate, rate, samples,
                                          random_crop=False)
            swapped.append(T.extract_spatial_features(
                torch.flip(waveform, dims=[0]), rate, feature_config))
        swapped = torch.stack(swapped)
        mirror_ok = bool(torch.allclose(mirrored_feature, swapped, **TOL))
        mirror_delta = float((mirrored_feature - swapped).abs().max())
        check(f"[{cfg_name}] 파형 L/R 교환 == mirror_features", mirror_ok,
              f"max|Δ|={mirror_delta:.3e}")

        # (4) 두 번 반전하면 원복
        twice = engine.mirror_features(engine.mirror_features(direct_feats))
        involution = bool(torch.allclose(twice, direct_feats, atol=0, rtol=0))
        check(f"[{cfg_name}] mirror 두 번 = 항등", involution)

        finite = bool(torch.isfinite(direct_feats).all())
        check(f"[{cfg_name}] 특징 유한", finite)

        results[cfg_name] = {
            "shape": list(direct_feats.shape),
            "cache_vs_direct": {"allclose": same, "max_abs_diff": delta},
            "mirror_vs_waveform_swap": {"allclose": mirror_ok,
                                        "max_abs_diff": mirror_delta},
            "mirror_involution": involution, "finite": finite,
        }

    # (5) 방향 모델 logits: 특징 mirror 입력의 각도 확률이 MIRROR 순열과 대응하는지
    spec = X.EXPERIMENTS[C27_DIR]
    config = engine.resolve_config(spec["config_name"])[0]
    sub = frame.head(count).reset_index(drop=True)
    loader = DataLoader(engine.make_dataset(sub, T.train_audio, False, config, "train"),
                        shuffle=False, **engine.LOADER_OPTS)
    model = X.build_direction_model(spec["channels"], spec["arch"], spec["freq_keep"],
                                    X.direction_in_channels(spec),
                                    spec.get("time_stride", 16))
    model.load_state_dict(torch.load(X.IMPROVE_ROOT / C27_DIR / "full_model.pt",
                                     map_location=T.DEVICE, weights_only=True))
    model = model.to(T.DEVICE).eval()
    with torch.inference_mode():
        batch = next(iter(loader))
        features = batch["features"].to(T.DEVICE)
        base = torch.softmax(model(features)[1], -1).cpu().numpy()
        flipped = torch.softmax(model(engine.mirror_features(features))[1], -1).cpu().numpy()
    mirror_index = BC.MIRROR
    check("MIRROR 순열이 각도 부호 반전",
          all(float(T.AZIMUTHS[mirror_index[i]]) == -float(T.AZIMUTHS[i])
              for i in range(len(T.AZIMUTHS))))
    corr = float(np.mean([np.corrcoef(base[i], flipped[i][mirror_index])[0, 1]
                          for i in range(len(base))]))
    print(f"  좌우반전 예측 상관(진단용) {corr:.4f}")
    results["direction_mirror_corr"] = corr
    del model
    torch.cuda.empty_cache()
    report["a5"] = results


# -----------------------------------------------------------------------------
# A6. MMAC과 fresh-process 복원
# -----------------------------------------------------------------------------
def a6_budget():
    section("A6. 후보별 실제 MMAC과 복원")
    per_member = {}
    for name in ALL_MEMBERS:
        if not (X.IMPROVE_ROOT / name / "full_model.pt").exists():
            print(f"  - {name}: full 가중치 없음 (MMAC만 측정)")
            spec = X.EXPERIMENTS[name]
            config = spec.get("config_name", "v4")
            shape = engine.input_shape_of(engine.resolve_config(config)[0])
            model = X.build_direction_model(
                spec["channels"], spec.get("arch", "gap"), spec.get("freq_keep", 1),
                X.direction_in_channels(spec), spec.get("time_stride", 16))
            shape = (X.direction_in_channels(spec),) + shape[1:]
            per_member[name] = {"mmac": float(engine.count_mmac(model, shape)),
                                "shape": list(shape), "full_weight": False}
            continue
        model, config, head, mono, mmac, variant = BC.member_model(name)
        shape = engine.input_shape_of(engine.resolve_config(config)[0])
        if mono:
            shape = (1,) + shape[1:]
        elif head == "class":
            shape = (5,) + shape[1:]
        else:
            shape = (X.direction_in_channels(X.EXPERIMENTS[name]),) + shape[1:]
        per_member[name] = {"mmac": float(mmac), "shape": list(shape),
                            "config": config, "head": head, "mono": mono,
                            "full_weight": True}
        print(f"  {name:24s} {mmac:9.6f} MMAC  shape={tuple(shape)}")
        del model
        torch.cuda.empty_cache()

    totals = {}
    for tag, spec in CANDIDATES.items():
        members = list(spec["cls"]) + [spec["direction"]]
        missing = [m for m in members if not per_member[m].get("full_weight")]
        total = sum(per_member[m]["mmac"] for m in members)
        totals[tag] = {"members": members, "total_mmac": total, "tta": False,
                       "missing_full_weight": missing}
        check(f"{tag} 예산 <100 MMAC", total < 100.0 and not missing,
              f"{total:.6f} MMAC" + (f" / full 없음 {missing}" if missing else ""))

    # w80 + TTA 예상 (T0-2용, 아직 full 가중치 없음)
    w80 = per_member["direction_attn_w80"]["mmac"]
    t02 = (per_member["stereo_mel64"]["mmac"] + per_member["stereo_mel128_slim"]["mmac"]
           + 2 * w80)
    totals["t02_dirtta_projection"] = {"total_mmac": t02, "tta": True,
                                       "note": "full 가중치 학습 후 재측정 필요"}
    print(f"  t02(w80 x2 TTA) 예상 {t02:.6f} MMAC — full 학습 후 재측정")

    report["a6"] = {"members": per_member, "candidates": totals}


def a6b_fresh_restore():
    section("A6b. fresh process에서 config→model→state_dict 복원")
    script = (
        "import torch, json, sys;"
        "sys.path.insert(0, %r);" % str(PROJECT_ROOT) +
        "import build_candidate as BC;"
        "out={};"
        "names=%r;" % (ALL_MEMBERS,) +
        "\nfor n in names:\n"
        "    try:\n"
        "        m,c,h,mo,mm,fv = BC.member_model(n)\n"
        "        out[n]={'mmac': float(mm), 'ok': True}\n"
        "    except SystemExit as e:\n"
        "        out[n]={'ok': False, 'error': str(e)}\n"
        "print('JSONSTART'+json.dumps(out))"
    )
    proc = subprocess.run([sys.executable, "-c", script], cwd=PROJECT_ROOT,
                          capture_output=True, text=True)
    marker = proc.stdout.find("JSONSTART")
    if marker < 0:
        check("fresh process 복원", False, proc.stderr[-400:])
        report["a6b"] = {"ok": False, "stderr": proc.stderr[-2000:]}
        return
    data = json.loads(proc.stdout[marker + 9:])
    for name, entry in data.items():
        has_full = (X.IMPROVE_ROOT / name / "full_model.pt").exists()
        if has_full:
            check(f"{name} 복원", entry["ok"], entry.get("error", ""))
        else:
            print(f"  - {name}: full 가중치 없음 (복원 검사 제외)")
    same = all(abs(data[n]["mmac"] - report["a6"]["members"][n]["mmac"]) < 1e-9
               for n in data if data[n]["ok"])
    check("fresh process MMAC 동일", same)
    report["a6b"] = data


# -----------------------------------------------------------------------------
# A7. 채점식 단위 검사
# -----------------------------------------------------------------------------
def a7_scoring():
    section("A7. 채점식·디코딩 단위 검사")
    names = np.asarray(T.SOUND_CLASSES)
    n = len(names)

    # 완전 정답
    true_class = np.repeat(names, 5)
    true_az = np.tile(np.array([-80.0, -5.0, 0.0, 5.0, 80.0]), n)
    joint, per = fusion.joint_macro_f1(true_class, true_az, true_class, true_az, names)
    check("완전 정답 Joint = 1", abs(joint - 1.0) < 1e-12, f"{joint}")

    # 전부 클래스 오답 (한 칸씩 밀기)
    wrong = names[(np.arange(len(true_class)) // 5 + 1) % n].repeat(1)
    wrong = np.repeat(names[(np.arange(n) + 1) % n], 5)
    joint_w, _ = fusion.joint_macro_f1(true_class, true_az, wrong, true_az, names)
    check("전부 클래스 오답 Joint = 0", joint_w == 0.0, f"{joint_w}")

    # 허용오차 경계: |Δ|=5,10,20은 포함, 초과는 제외
    single_true_c = np.array([names[0]])
    boundary = {}
    for delta, expect in ((5.0, 3), (10.0, 2), (20.0, 1), (25.0, 0)):
        j, p = fusion.joint_macro_f1(np.array([names[0]]), np.array([0.0]),
                                     np.array([names[0]]), np.array([delta]), names)
        hit = sum(1 for v in p if v > 0)
        boundary[str(delta)] = {"joint": j, "tolerances_hit": hit}
        check(f"|Δ|={delta:g} → {expect}개 허용오차 적중", hit == expect, f"{p}")

    # -80 -> 80 은 160도 오차이며 wrap 금지
    j_wrap, p_wrap = fusion.joint_macro_f1(np.array([names[0]]), np.array([-80.0]),
                                           np.array([names[0]]), np.array([80.0]), names)
    check("-80→80 오차 160° (wrap 없음)", j_wrap == 0.0, f"joint={j_wrap}")

    # expected 디코딩. one-hot 항등은 이 규칙의 성질이 아니다:
    # 격자 간격이 5°인 -45~45 구간에서는 한 각도의 이웃도 δ=5,10,20을 모두 만족해
    # 진짜 3중 동점이 생기고, np.argmax가 가장 작은 인덱스(가장 음수)를 고른다.
    # 따라서 검사할 성질은 "항등"이 아니라 "동점 집합 안에 있다"이다.
    eye = np.eye(len(fusion.AZIMUTHS))
    decoded = fusion.decode_azimuth(eye, "expected")
    scores = eye @ fusion.TOLERANCE_WEIGHT.T
    in_tie = all(scores[i][list(fusion.AZIMUTHS).index(decoded[i])] == scores[i].max()
                 for i in range(len(eye)))
    check("expected 디코딩이 동점 최대집합 안에 있음", in_tie)
    check("argmax 디코딩 one-hot 항등",
          np.array_equal(fusion.decode_azimuth(eye, "argmax"), fusion.AZIMUTHS))

    # 실제 예측에서 동점이 실제로 생기는가 — 생긴다면 음수쪽 편향이 남는다
    az = np.concatenate([np.load(X.IMPROVE_ROOT / C27_DIR / f"fold{k}_pred.npz")["az_prob"]
                         for k in range(engine.N_SPLITS)])
    real_scores = az @ fusion.TOLERANCE_WEIGHT.T
    tie_rows = int(((real_scores >= real_scores.max(1, keepdims=True) - 1e-9).sum(1) > 1).sum())
    check("저장 OOF에 expected 동점 없음", tie_rows == 0, f"{tie_rows}/{len(az)}행")

    # 좌우 대칭: 거울 분포의 디코딩은 부호만 바뀌어야 한다
    mirror_index = BC.MIRROR
    forward = fusion.decode_azimuth(az, "expected")
    backward = fusion.decode_azimuth(az[:, mirror_index], "expected")
    symmetric = int((forward != -backward).sum())
    check("expected 디코딩 좌우 대칭", symmetric == 0, f"불일치 {symmetric}/{len(az)}행")

    report["a7"] = {"perfect": joint, "all_wrong": joint_w, "boundary": boundary,
                    "wrap": j_wrap, "onehot_in_tie_set": in_tie,
                    "real_tie_rows": tie_rows, "decode_asymmetric_rows": symmetric,
                    "note": "one-hot 항등은 expected 규칙의 성질이 아니다(진짜 동점). "
                            "실제 예측에서는 동점이 0행이라 tie-break 편향이 발현되지 않는다"}


# -----------------------------------------------------------------------------
# A8. 기존 c27 재채점 (§3.2 대조)
# -----------------------------------------------------------------------------
def a8_rescore(frame, fold_of):
    section("A8. 저장 OOF 재채점 — 계획서 §3.2 대조")
    names = np.asarray(T.SOUND_CLASSES)

    def parts_for(class_members, direction, weight=0.55):
        parts = []
        for k in range(engine.N_SPLITS):
            val = frame[fold_of == k].reset_index(drop=True)
            first = np.load(X.IMPROVE_ROOT / class_members[0] / f"fold{k}_pred.npz")["class_prob"]
            second = np.load(X.IMPROVE_ROOT / class_members[1] / f"fold{k}_pred.npz")["class_prob"]
            az = np.load(X.IMPROVE_ROOT / direction / f"fold{k}_pred.npz")["az_prob"]
            parts.append({"up_c": first, "student": second, "dir_a": az,
                          "class_only_partner": True,
                          "true_class": val["sound_class"].astype(str).to_numpy(),
                          "true_azimuth": val["azimuth"].astype(float).to_numpy()})
        return parts

    rows = {}
    configs = {
        "c27": (("stereo_mel64", "student_mel128"), "direction_attn", 5),
        "t03_classpair": (("stereo_mel64", "stereo_mel128_slim"), "direction_attn", 5),
        "t03_pair_w80": (("stereo_mel64", "stereo_mel128_slim"), "direction_attn_w80", 5),
    }
    for tag, (members, direction, nfold) in configs.items():
        parts = parts_for(members, direction)
        metrics = fusion.evaluate(parts, names, 0.0, 0.55, "geometric", "expected")
        error = np.abs(np.concatenate([
            fusion.fuse(p, 0.0, 0.55, "geometric", "expected")[1] for p in parts])
            - np.concatenate([p["true_azimuth"] for p in parts]))
        metrics["mae"] = float(error.mean())
        rows[tag] = metrics
        print(f"  {tag:16s} 5-fold Joint {metrics['joint']:.9f}  "
              f"class {metrics['class_accuracy']:.4f}%  ±5° {metrics['azimuth_5']:.4f}%  "
              f"MAE {metrics['mae']:.4f}°")

    # R0만 있는 후보는 fold0로 비교
    for tag, direction in (("c27_R0", "direction_attn"), ("t01_dir288_R0", "direction_attn_288ep")):
        val = frame[fold_of == 0].reset_index(drop=True)
        first = np.load(X.IMPROVE_ROOT / "stereo_mel64" / "fold0_pred.npz")["class_prob"]
        second = np.load(X.IMPROVE_ROOT / "student_mel128" / "fold0_pred.npz")["class_prob"]
        az = np.load(X.IMPROVE_ROOT / direction / "fold0_pred.npz")["az_prob"]
        part = [{"up_c": first, "student": second, "dir_a": az, "class_only_partner": True,
                 "true_class": val["sound_class"].astype(str).to_numpy(),
                 "true_azimuth": val["azimuth"].astype(float).to_numpy()}]
        metrics = fusion.evaluate(part, names, 0.0, 0.55, "geometric", "expected")
        azimuth = fusion.fuse(part[0], 0.0, 0.55, "geometric", "expected")[1]
        metrics["mae"] = float(np.abs(azimuth - part[0]["true_azimuth"]).mean())
        rows[tag] = metrics
        print(f"  {tag:16s} R0     Joint {metrics['joint']:.9f}  "
              f"class {metrics['class_accuracy']:.4f}%  ±5° {metrics['azimuth_5']:.4f}%  "
              f"MAE {metrics['mae']:.4f}°")

    expected = {"c27": 0.877891495, "t03_classpair": 0.877679170,
                "t03_pair_w80": 0.876592414, "c27_R0": 0.871644282,
                "t01_dir288_R0": 0.874714613}
    for tag, value in expected.items():
        got = rows[tag]["joint"]
        check(f"{tag} 계획서 §3.2 수치 재현", abs(got - value) < 1e-6,
              f"기록 {value:.9f} / 재계산 {got:.9f}")
    report["a8"] = rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    limit = 256 if args.quick else 512
    feature_count = 16 if args.quick else 32

    started = time.time()
    a1_environment()
    frame, fold_of = a2_split()
    a3_npz()
    a7_scoring()
    a8_rescore(frame, fold_of)
    a5_features(frame, feature_count)
    a4_provenance(frame, fold_of, limit)
    a6_budget()
    a6b_fresh_restore()

    section("결과")
    report["failures"] = failures
    report["elapsed_seconds"] = time.time() - started
    AUDIT_ROOT.mkdir(parents=True, exist_ok=True)
    path = AUDIT_ROOT / "report.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    print(f"  보고서 {path}")
    print(f"  소요 {engine.format_seconds(time.time() - started)}")
    if failures:
        print(f"  FAIL {len(failures)}건: {failures}")
        raise SystemExit(1)
    print("  모든 검사 PASS")


if __name__ == "__main__":
    main()
