#!/usr/bin/env python3
"""
run_track_a_eval.py — Blind Public Benchmark Harness (Track A).

Enforces all 4 contract laws of `module public_eval_track_a`:
  - law blind_isolation  : predict(image_only) never receives or imports gt_calib
  - law honest_rejection : Err(Degenerate) is always counted in rejection_rate (never dropped)
  - law baseline_compare : always runs and emits delta vs baseline (k1=0, no diag45)
  - law manifest_locked  : verifies baseline_v1_0_SHA256.txt before running any evaluation
"""
from __future__ import annotations

import hashlib
import json
import math
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

import sys
STAGE_DIR = Path(__file__).resolve().parent.parent
for _p in (STAGE_DIR / "core_q8", STAGE_DIR / "solvers"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from blind_solver_track_a_v1_2 import predict

BASELINE_DIR = STAGE_DIR / "core_q8"
MANIFEST_PATH = BASELINE_DIR / "CORE_Q8_SHA256.txt"
FROZEN_PARAMS_PATH = STAGE_DIR / "solvers" / "frozen_solver_params.json"


def verify_baseline_manifest(baseline_dir: Path = BASELINE_DIR) -> Tuple[bool, int, List[str]]:
    """law manifest_locked: verify every SHA-256 entry in CORE_Q8_SHA256.txt (or baseline_v1_0_SHA256.txt)."""
    manifest = baseline_dir / "CORE_Q8_SHA256.txt"
    if not manifest.exists():
        manifest = baseline_dir / "baseline_v1_0_SHA256.txt"
    if not manifest.exists():
        return False, 0, ["missing_manifest"]
    mismatches = []
    count = 0
    for ln in manifest.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        expected_hash, rel_path = ln.split(None, 1)
        rel_path = rel_path.strip()
        fpath = baseline_dir / rel_path
        count += 1
        if not fpath.exists():
            mismatches.append(f"missing:{rel_path}")
            continue
        actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if actual != expected_hash:
            mismatches.append(f"mismatch:{rel_path}")
    return len(mismatches) == 0, count, mismatches


def score_prediction(pred: Dict[str, Any], gt_calib: Dict[str, Any]) -> Dict[str, Any]:
    """
    Scoring function (ONLY place where gt_calib is visible).
    Handles both valid Manhattan scenes (expect_degenerate=False) and non-Manhattan scenes (expect_degenerate=True).
    """
    expect_deg = bool(gt_calib.get("expect_degenerate", False))
    is_deg = pred.get("status") != "Ok"

    if expect_deg:
        return {
            "expected_degenerate": True,
            "is_degenerate": is_deg,
            "honest_reject_ok": is_deg,
            "reason": pred.get("reason") if is_deg else "FALSE_POSITIVE_HALLUCINATED_GRID",
            "f_rel_err_pct": None,
            "horizon_ang_err_deg": None,
            "k1_abs_err": None,
        }

    if is_deg:
        return {
            "expected_degenerate": False,
            "is_degenerate": True,
            "honest_reject_ok": False,
            "reason": pred.get("reason", "unknown"),
            "f_rel_err_pct": None,
            "horizon_ang_err_deg": None,
            "k1_abs_err": None,
        }

    f_gt = float(gt_calib["f_px"])
    f_est = float(pred["f_est_px"])
    f_rel_err_pct = 100.0 * abs(f_est - f_gt) / max(1e-9, f_gt)

    dz_gt = np.array(gt_calib["dz_vec"], dtype=np.float64)
    dz_gt /= np.linalg.norm(dz_gt)
    dz_est = np.array(pred["dz_vec"], dtype=np.float64)
    dz_est /= np.linalg.norm(dz_est)
    cos_a = max(-1.0, min(1.0, abs(float(np.dot(dz_gt, dz_est)))))
    horizon_ang_err_deg = math.degrees(math.acos(cos_a))

    k1_gt = float(gt_calib.get("k1_at_f720", 0.0))
    k1_abs_err = abs(float(pred["k1_est_at_f720"]) - k1_gt)

    return {
        "expected_degenerate": False,
        "is_degenerate": False,
        "honest_reject_ok": None,
        "reason": None,
        "f_rel_err_pct": round(f_rel_err_pct, 2),
        "horizon_ang_err_deg": round(horizon_ang_err_deg, 2),
        "k1_abs_err": round(k1_abs_err, 4),
    }


def evaluate_dataset(
    scenes: List[Dict[str, Any]],
    *,
    baseline_dir: Path = BASELINE_DIR,
    predictor_fn: Callable = predict,
) -> Dict[str, Any]:
    """
    Run blind evaluation across all scenes in both `full` and `baseline_k1_0` modes.
    Each scene dict has: {"name": str, "image_bgr": np.ndarray, "gt_calib": dict}.
    """
    ok_lock, n_hashed, mismatches = verify_baseline_manifest(baseline_dir)
    if not ok_lock:
        raise RuntimeError(f"law manifest_locked VIOLATED: {mismatches}")

    fp_path = baseline_dir / "configs" / "frozen_solver_params.json"
    if not fp_path.exists():
        fp_path = FROZEN_PARAMS_PATH
    frozen_params = json.loads(fp_path.read_text(encoding="utf-8"))

    per_scene = []
    for sc in scenes:
        img_only = sc["image_bgr"]
        gt = sc["gt_calib"]
        entry: Dict[str, Any] = {"name": sc["name"], "expect_degenerate": bool(gt.get("expect_degenerate", False))}

        for mode in ("full", "baseline_k1_0"):
            tracemalloc.start()
            t0 = time.process_time()
            # STRICT BLIND ISOLATION: only img_only and frozen_params cross into predict()!
            pred = predictor_fn(img_only, frozen_params, mode=mode)
            cpu_ms = (time.process_time() - t0) * 1000.0
            _cur, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            sc_res = score_prediction(pred, gt)
            entry[mode] = {
                "prediction": pred,
                "score": sc_res,
                "cpu_ms": round(cpu_ms, 2),
                "peak_ram_mib": round(peak_bytes / (1024.0 * 1024.0), 2),
            }
        per_scene.append(entry)

    # Aggregate metrics (honest_rejection: ALWAYS include Degenerate in denominator!)
    def agg_mode(mode: str) -> Dict[str, Any]:
        valid_gt = [e[mode] for e in per_scene if not e["expect_degenerate"]]
        deg_gt = [e[mode] for e in per_scene if e["expect_degenerate"]]
        n_valid_total = len(valid_gt)
        n_valid_rej = sum(1 for r in valid_gt if r["score"]["is_degenerate"])
        ok_valid = [r for r in valid_gt if not r["score"]["is_degenerate"]]
        n_deg_total = len(deg_gt)
        n_deg_caught = sum(1 for r in deg_gt if r["score"]["is_degenerate"])

        all_runs = [e[mode] for e in per_scene]
        return {
            "n_total_scenes": len(per_scene),
            "n_valid_manhattan_scenes": n_valid_total,
            "n_valid_accepted": len(ok_valid),
            "n_valid_rejected": n_valid_rej,
            "valid_rejection_rate_pct": round(100.0 * n_valid_rej / max(1, n_valid_total), 1),
            "n_gridless_scenes": n_deg_total,
            "gridless_honest_reject_rate_pct": round(100.0 * n_deg_caught / max(1, n_deg_total), 1),
            "mean_f_rel_err_pct": round(float(np.mean([r["score"]["f_rel_err_pct"] for r in ok_valid])), 2) if ok_valid else None,
            "mean_horizon_ang_err_deg": round(float(np.mean([r["score"]["horizon_ang_err_deg"] for r in ok_valid])), 2) if ok_valid else None,
            "mean_k1_abs_err": round(float(np.mean([r["score"]["k1_abs_err"] for r in ok_valid])), 4) if ok_valid else None,
            "mean_cpu_ms": round(float(np.mean([r["cpu_ms"] for r in all_runs])), 2),
            "max_peak_ram_mib": round(float(np.max([r["peak_ram_mib"] for r in all_runs])), 2),
        }

    sum_full = agg_mode("full")
    sum_base = agg_mode("baseline_k1_0")

    def delta(a, b):
        return round(a - b, 3) if (a is not None and b is not None) else None

    return {
        "schema": "optic-3d-track-a-eval/1.0",
        "manifest_locked": {"pass": ok_lock, "n_files_verified": n_hashed},
        "summary_full": sum_full,
        "summary_baseline_k1_0": sum_base,
        "delta_full_minus_baseline": {
            "f_rel_err_pct": delta(sum_full["mean_f_rel_err_pct"], sum_base["mean_f_rel_err_pct"]),
            "horizon_ang_err_deg": delta(sum_full["mean_horizon_ang_err_deg"], sum_base["mean_horizon_ang_err_deg"]),
            "k1_abs_err": delta(sum_full["mean_k1_abs_err"], sum_base["mean_k1_abs_err"]),
            "valid_rejection_rate_pct": delta(sum_full["valid_rejection_rate_pct"], sum_base["valid_rejection_rate_pct"]),
        },
        "per_scene": per_scene,
    }
