#!/usr/bin/env python3
"""
synthetic_track_a_v1_0_1_multires.py — 9-scene multiresolution 3D Manhattan synthetic gate (480p / 720p / 1080p):
  - 7 valid 3D Manhattan scenes (floor + 3D columns/beams with clean X, Y, Z support and overscanned k1 warp, zero black borders)
  - 2 gridless non-Manhattan scenes (noise + concentric circles -> honest Err(Degenerate))
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

STAGE_DIR = Path(__file__).resolve().parent.parent
for _p in (STAGE_DIR / "core_q8", STAGE_DIR / "solvers", STAGE_DIR / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from blind_solver_track_a_v1_2 import predict as predict_v12
from run_track_a_eval import evaluate_dataset
from synthetic_track_a_suite import render_gridless_scene


def render_manhattan_multires(
    f_px: float,
    pitch_deg: float,
    roll_deg: float,
    yaw_deg: float,
    k1_at_h: float,
    w: int,
    h: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Render a clean 3D Manhattan scene (floor tiles + 3D architectural columns & overhead beams)
    using overscan before radial distortion so zero artificial black borders appear.
    """
    # Use overscan when k1 != 0 so radial barrel remap pulls valid scene pixels from outside [0..w, 0..h]
    os_scale = 1.6 if abs(k1_at_h) > 1e-6 else 1.0
    w_os = int(round(w * os_scale))
    h_os = int(round(h * os_scale))
    cx_os, cy_os = w_os * 0.5, h_os * 0.5

    K = np.array([[f_px, 0.0, cx_os], [0.0, f_px, cy_os], [0.0, 0.0, 1.0]], dtype=np.float64)
    p_r, r_r, y_r = np.radians(pitch_deg), np.radians(roll_deg), np.radians(yaw_deg)
    Rz = np.array([[np.cos(y_r), -np.sin(y_r), 0], [np.sin(y_r), np.cos(y_r), 0], [0, 0, 1]], dtype=np.float64)
    Rx = np.array([[1, 0, 0], [0, np.cos(p_r), -np.sin(p_r)], [0, np.sin(p_r), np.cos(p_r)]], dtype=np.float64)
    Rroll = np.array([[np.cos(r_r), -np.sin(r_r), 0], [np.sin(r_r), np.cos(r_r), 0], [0, 0, 1]], dtype=np.float64)
    R_w2c0 = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)
    R = Rroll @ Rx @ R_w2c0 @ Rz

    # Moderate camera height & setback so floor + vertical columns + cross-beams are all clearly in frame
    t_cam_w = np.array([0.0, -7.5, 2.2], dtype=np.float64)
    tvec = -R @ t_cam_w
    dz_cam = R @ np.array([0.0, 0.0, -1.0])
    if dz_cam[1] < 0:
        dz_cam = -dz_cam

    bg_col = (215, 212, 206)
    img_os = np.full((h_os, w_os, 3), bg_col, dtype=np.uint8)
    lw = max(2, int(round(2.5 * h / 720.0)))

    def proj(pt3: np.ndarray):
        pc = R @ pt3 + tvec
        if pc[2] <= 0.2:
            return None
        uv = K @ (pc / pc[2])
        return (int(round(uv[0])), int(round(uv[1])))

    def draw_seg(p0: np.ndarray, p1: np.ndarray, col=(45, 48, 55)) -> None:
        pts = [proj(p0 * (1.0 - t) + p1 * t) for t in np.linspace(0.0, 1.0, 24)]
        pts = [p for p in pts if p is not None]
        if len(pts) >= 2:
            cv2.polylines(img_os, [np.array(pts, dtype=np.int32)], False, col, lw, cv2.LINE_AA)

    # 1. Floor grid (Z = 0)
    for x in range(-6, 7):
        draw_seg(np.array([float(x), -2.0, 0.0]), np.array([float(x), 14.0, 0.0]))
    for y in range(-2, 15):
        draw_seg(np.array([-6.0, float(y), 0.0]), np.array([6.0, float(y), 0.0]))

    # 2. 3D Manhattan columns (Z-axis, extending down & up in view) + horizontal bays (X/Y at Z=1.5, 3.0)
    col_xs = (-4.0, -2.0, 0.0, 2.0, 4.0)
    col_ys = (0.0, 4.0, 8.0, 12.0)
    for vx in col_xs:
        for vy in col_ys:
            draw_seg(np.array([vx, vy, -1.5]), np.array([vx, vy, 3.2]), (35, 42, 52))
    for vz in (1.5, 3.0):
        for vy in (4.0, 8.0, 12.0):
            draw_seg(np.array([-4.0, vy, vz]), np.array([4.0, vy, vz]), (55, 62, 72))
        for vx in (-4.0, 0.0, 4.0):
            draw_seg(np.array([vx, 0.0, vz]), np.array([vx, 12.0, vz]), (55, 62, 72))

    if abs(k1_at_h) > 1e-6:
        f_ref = float(h)
        K_ref = np.array([[f_ref, 0.0, cx_os], [0.0, f_ref, cy_os], [0.0, 0.0, 1.0]], dtype=np.float64)
        D_ref = np.array([k1_at_h, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        yy, xx = np.mgrid[0:h_os, 0:w_os].astype(np.float64)
        pts = np.stack([xx, yy], axis=-1).reshape(-1, 1, 2)
        src = cv2.undistortPoints(pts, K_ref, D_ref, P=K_ref).reshape(h_os, w_os, 2)
        img_os = cv2.remap(
            img_os,
            src[:, :, 0].astype(np.float32),
            src[:, :, 1].astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=bg_col,
        )

    # Crop central (w, h) cleanly -> zero artificial black borders!
    x0 = (w_os - w) // 2
    y0 = (h_os - h) // 2
    img = img_os[y0:y0 + h, x0:x0 + w].copy()

    return img, {
        "expect_degenerate": False,
        "image_wh": [w, h],
        "f_px": f_px,
        "pitch_deg": pitch_deg,
        "roll_deg": roll_deg,
        "yaw_deg": yaw_deg,
        "k1_at_f720": k1_at_h,  # normalized at f_ref = h
        "dz_vec": dz_cam.tolist(),
    }


def main() -> None:
    scenes: List[Dict[str, Any]] = []
    # 7 valid 3D Manhattan scenes across 480p, 720p, 1080p (moderate pitch 18-24 deg so 3 VPs are well-supported)
    for name, f_px, pitch, roll, yaw, k1, w, h in (
        ("syn_720p_pinhole_f1000", 1000.0, 18.0, 2.0, 32.0, 0.0, 1280, 720),
        ("syn_720p_pinhole_f1200", 1200.0, 20.0, -3.5, 40.0, 0.0, 1280, 720),
        ("syn_720p_barrel_m014_f1125", 1125.0, 18.0, 1.5, 36.0, -0.14, 1280, 720),
        ("syn_720p_barrel_m020_f1050", 1050.0, 18.0, -2.0, 38.0, -0.20, 1280, 720),
        ("syn_480p_pinhole_f667", 667.0, 18.0, 2.0, 34.0, 0.0, 640, 480),
        ("syn_480p_barrel_wide_f300", 300.0, 18.0, -1.5, 36.0, -0.18, 640, 480),
        ("syn_1080p_barrel_m014_f1688", 1688.0, 18.0, 1.5, 36.0, -0.14, 1920, 1080),
    ):
        img, gt = render_manhattan_multires(f_px, pitch, roll, yaw, k1, w, h)
        scenes.append({"name": name, "image_bgr": img, "gt_calib": gt})

    for name, kind in (("syn_720p_gridless_noise", "noise"), ("syn_720p_gridless_circles", "circles")):
        img, gt = render_gridless_scene(kind, 1280, 720)
        scenes.append({"name": name, "image_bgr": img, "gt_calib": gt})

    res = evaluate_dataset(scenes, predictor_fn=predict_v12)
    sf, sb, d = res["summary_full"], res["summary_baseline_k1_0"], res["delta_full_minus_baseline"]

    print("=== STANDALONE MULTIRES SYNTHETIC GATE (v1.2+Q8) COMPLETE ===")
    print("FULL:", json.dumps(sf))
    print("BASE:", json.dumps(sb))
    print("DELTA:", json.dumps(d))
    print(f"{'Scene':30s} | {'f_gt':>6s} | {'f_est':>7s} | {'f_err%':>6s} | {'k1_gt':>6s} | {'k1_est':>6s} | {'hor_err':>7s} | {'low_sup':>7s} | {'ambig':>5s}")
    print("-" * 105)
    for e, sc in zip(res["per_scene"], scenes):
        pf, sf_s = e["full"]["prediction"], e["full"]["score"]
        gt = sc["gt_calib"]
        f_gt = f"{gt.get('f_px'):.1f}" if gt.get("f_px") else "-"
        f_est = f"{pf.get('f_est_px'):.2f}" if pf.get("f_est_px") else "-"
        f_err = f"{sf_s.get('f_rel_err_pct'):.2f}%" if sf_s.get("f_rel_err_pct") is not None else "-"
        k1_gt = f"{gt.get('k1_at_f720'):+.2f}" if "k1_at_f720" in gt else "-"
        k1_est = f"{pf.get('k1_est_at_f_ref'):+.3f}" if pf.get("k1_est_at_f_ref") is not None else "-"
        herr = f"{sf_s.get('horizon_ang_err_deg'):.2f}d" if sf_s.get("horizon_ang_err_deg") is not None else "-"
        ls = str(pf.get("low_axis_support", "-"))
        am = str(pf.get("vert_ambig", "-"))
        print(f"{e['name']:30s} | {f_gt:>6s} | {f_est:>7s} | {f_err:>6s} | {k1_gt:>6s} | {k1_est:>6s} | {herr:>7s} | {ls:>7s} | {am:>5s}")
    assert sf["n_valid_accepted"] == 7, sf
    assert sf["gridless_honest_reject_rate_pct"] == 100.0, sf


if __name__ == "__main__":
    main()
