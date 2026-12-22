#!/usr/bin/env python3
"""
render_hero_clip_gif.py — Reusable split-screen GIF generator for any fixed CC0/own video clip.

Pipeline:
  1. Blind 3-VP Manhattan calibration on first clean frame (`blind_solver_track_a_v1_2` + `manhattan_3vp_core_q8_v1_2`).
  2. `YOLOX-S` CPU detection + IoU tracking.
  3. Pure-integer `Q8` metrology (`ground_ratios_q8` + `track_filter_q8`) + `SpatialRaySolver` Plimpton-60 ray projection.
  4. Split-screen export (left: annotated video + horizon + semantic boxes + CR; right: live top-down radar + telemetry).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

STAGE_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = STAGE_ROOT.parent
for _p in (REPO_ROOT, STAGE_ROOT / "core_q8", STAGE_ROOT / "solvers"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import blind_solver_track_a_v1_2 as solver_v12
import ground_ratios_q8 as gr_q8
import track_filter_q8 as tf_q8
from optic_nerve.spatial_ray_solver import angle_to_sector
from optic_nerve.stage15b_dnn import Stage15bConfig, YoloxStage15bClassifier

BG = (23, 17, 13)
PANEL = (32, 24, 19)
BORDER = (88, 72, 62)
TXT = (242, 238, 232)
MUTED = (176, 162, 148)
CYAN = (255, 225, 45)
GREEN = (120, 235, 85)
AMBER = (65, 190, 255)


def put_lbl(img: np.ndarray, text: str, x: int, y: int, color=TXT, scale: float = 0.42, thick: int = 1, pad: int = 4) -> None:
    (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    cv2.rectangle(img, (max(0, x - pad), max(0, y - th - pad)), (min(img.shape[1] - 1, x + tw + pad), min(img.shape[0] - 1, y + bl + pad)), BG, -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def iou_xyxy(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1, ua)


def vp_and_horizon_from_v12(pred: dict[str, Any], w: int, h: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    f_px = float(pred["f_est_px"])
    rv = [x / 256.0 for x in pred["r_vert_q8"]]
    rx, ry, rz = rv
    if ry < 0:
        rx, ry, rz = -rx, -ry, -rz
    if abs(rz) < 1e-4:
        sc = 1000.0 / max(abs(rx), abs(ry), 1e-9)
        vp_h = (int(round(rx * sc)), int(round(ry * sc)), 0)
    else:
        px = w * 0.5 + f_px * rx / rz
        py = h * 0.5 + f_px * ry / rz
        if max(abs(px), abs(py)) <= 4096:
            vz_i = min(10, max(1, int(4000 // max(abs(px), abs(py), 1.0))))
            vp_h = (int(round(px * vz_i)), int(round(py * vz_i)), vz_i)
        else:
            sc = 4000.0 / max(abs(px), abs(py))
            vp_h = (int(round(px * sc)), int(round(py * sc)), 0)
    l = pred["l_inf"]
    a, b, c_v = float(l[0]), float(l[1]), float(l[2])
    if a * (w * 0.5) + b * (h - 40) + c_v < 0:
        a, b, c_v = -a, -b, -c_v
    sc_l = 1000.0 / max(abs(a), abs(b), 1e-9)
    l_int = (int(round(a * sc_l)), int(round(b * sc_l)), int(round(c_v * sc_l)))
    return vp_h, l_int


def draw_ground_grid(img: np.ndarray, pred: dict[str, Any], w: int, h: int) -> None:
    """Draw a subtle ground-plane Manhattan grid from v1.2+Q8 rotation & focal length."""
    f_px = float(pred["f_est_px"])
    r1 = np.array([x / 256.0 for x in pred["r_h1_q8"]], dtype=np.float64)
    r2 = np.array([x / 256.0 for x in pred["r_h2_q8"]], dtype=np.float64)
    rv = np.array([x / 256.0 for x in pred["r_vert_q8"]], dtype=np.float64)
    if rv[1] < 0:
        rv = -rv
    # Orthonormalize basis [r1, r2, rv] -> ground plane spanned by (r1, r2), camera at +1.0 * (-rv) above ground
    r1 /= max(1e-9, np.linalg.norm(r1))
    r2 = r2 - np.dot(r2, r1) * r1
    r2 /= max(1e-9, np.linalg.norm(r2))
    cam_pos = np.array([0.0, 0.0, 0.0])  # ground is Z_world = -1.0 along (-rv)
    g_origin = rv * 1.0  # point directly beneath camera on ground plane (in cam coords: +rv is down)
    K = np.array([[f_px, 0.0, w * 0.5], [0.0, f_px, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    ov = img.copy()
    for a in np.linspace(-6.0, 6.0, 13):
        pts = []
        for b in np.linspace(1.5, 16.0, 20):
            p3 = g_origin + a * r1 + b * r2
            if p3[2] <= 0.3:
                p3 = g_origin + a * r1 - b * r2
            if p3[2] > 0.3:
                uv = K @ p3
                pts.append((int(round(uv[0] / uv[2])), int(round(uv[1] / uv[2]))))
        for i in range(len(pts) - 1):
            cv2.line(ov, pts[i], pts[i + 1], (90, 170, 110), 1, cv2.LINE_AA)
    for b in np.linspace(2.0, 16.0, 8):
        pts = []
        for a in np.linspace(-6.0, 6.0, 17):
            p3 = g_origin + a * r1 + b * r2
            if p3[2] <= 0.3:
                p3 = g_origin + a * r1 - b * r2
            if p3[2] > 0.3:
                uv = K @ p3
                pts.append((int(round(uv[0] / uv[2])), int(round(uv[1] / uv[2]))))
        for i in range(len(pts) - 1):
            cv2.line(ov, pts[i], pts[i + 1], (90, 170, 110), 1, cv2.LINE_AA)
    cv2.addWeighted(ov, 0.35, img, 0.65, 0.0, dst=img)


def render_hero_gif(
    input_path: Path,
    out_path: Path,
    model_path: str,
    max_frames: int = 40,
    stride: int = 2,
    width: int = 800,
    conf_thr: float = 0.35,
    calib_frame: int = 0,
) -> dict[str, Any]:
    fp = json.loads((STAGE_ROOT / "solvers" / "frozen_solver_params.json").read_text(encoding="utf-8"))
    clf = YoloxStage15bClassifier(Stage15bConfig(model_path=model_path, conf_threshold=conf_thr))
    if not clf.available:
        raise RuntimeError(f"YOLOX-S model unavailable: {clf.load_error}")

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path}")

    # Calibrate on requested source frame index first
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, calib_frame))
    ok_cal, cal_fr = cap.read()
    if not ok_cal or cal_fr is None:
        raise RuntimeError(f"Cannot read calib frame {calib_frame} from {input_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # Sample frames sequentially
    frames: list[np.ndarray] = []
    idx = 0
    while len(frames) < max_frames:
        ok = cap.grab()
        if not ok:
            break
        if idx % max(1, stride) == 0:
            ok2, fr = cap.retrieve()
            if ok2 and fr is not None:
                frames.append(fr)
        idx += 1
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames decoded from {input_path}")

    h0, w0 = frames[0].shape[:2]
    pred_cal = solver_v12.predict(cal_fr, fp, mode="full")
    if pred_cal["status"] != "Ok":
        raise RuntimeError(f"Blind calibration failed on frame {calib_frame}: {pred_cal}")
    vp_h, l_int = vp_and_horizon_from_v12(pred_cal, w0, h0)
    k1_ref = float(pred_cal.get("k1_est_at_f720", 0.0))
    f_est = float(pred_cal["f_est_px"])
    low_sup = bool(pred_cal.get("low_axis_support", False))
    vert_src = str(pred_cal.get("vert_axis_source", "unknown"))

    # Track state & telemetry
    tracks: list[dict[str, Any]] = []
    next_tid = 1
    dnn_ms_list: list[float] = []
    q8_us_list: list[float] = []
    filter_counts = {"side_border_crop": 0, "feet_occluded": 0, "occlusion_jump": 0, "clean": 0}
    person_tids: set[int] = set()
    vehicle_tids: set[int] = set()

    is_vertical = h0 > w0
    out_h = int(round(width * (0.76 if is_vertical else 0.50)))
    left_w = int(round(width * (0.45 if is_vertical else 0.62)))
    right_w = width - left_w - 16
    vh = out_h - 40
    frame_records: list[dict[str, Any]] = []
    all_x: list[float] = []
    all_z: list[float] = []

    for fi, fr in enumerate(frames):
        if abs(k1_ref) > 1e-6:
            f_ref = float(h0)
            K_ref = np.array([[f_ref, 0.0, w0 * 0.5], [0.0, f_ref, h0 * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
            D_ref = np.array([k1_ref, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
            und = cv2.undistort(fr, K_ref, D_ref, None, K_ref)
        else:
            und = fr.copy()

        all_dets, ms_dnn = clf.detect_frame(und)
        dets = [d for d in all_dets if d.generic_class in ("PERSON_DETECTED", "VEHICLE_DETECTED")]
        dnn_ms_list.append(ms_dnn)

        vis_l = und.copy()
        if not low_sup:
            draw_ground_grid(vis_l, pred_cal, w0, h0)
        # Horizon
        l = pred_cal["l_inf"]
        if abs(l[1]) > 1e-6:
            y0, y1 = int(round(-l[2] / l[1])), int(round(-(l[0] * (w0 - 1) + l[2]) / l[1]))
            cv2.line(vis_l, (0, y0), (w0 - 1, y1), CYAN, 2, cv2.LINE_AA)

        radar_pts: list[tuple[int, float, float, bool, str]] = []
        for d in dets:
            x, y, bw, bh = d.bbox
            b = (x, y, x + bw, y + bh)
            best_tr, best_iou = None, 0.25
            for tr in tracks:
                if tr["cls"] == d.generic_class and fi - tr["last_f"] <= 3:
                    val = iou_xyxy(tr["last_box"], b)
                    if val > best_iou:
                        best_iou, best_tr = val, tr
            if best_tr is None:
                best_tr = {"tid": next_tid, "cls": d.generic_class, "last_f": fi, "last_box": b, "hist_h": [], "prev_fg": None, "trail": []}
                tracks.append(best_tr)
                next_tid += 1
            dt_f = max(1, fi - best_tr["last_f"])
            best_tr["last_f"] = fi
            best_tr["last_box"] = b
            if d.generic_class == "PERSON_DETECTED":
                person_tids.add(best_tr["tid"])
            else:
                vehicle_tids.add(best_tr["tid"])

            cx_px = (b[0] + b[2]) >> 1
            y_hor = -(l_int[0] * cx_px + l_int[2]) / max(1, l_int[1])
            dy_hor = max(12.0, float(b[3]) - y_hor)
            z_rel = min(12.0, f_est / dy_hor)
            x_rel = ((cx_px - w0 * 0.5) / max(1.0, f_est)) * z_rel
            fg_q8 = (int(round(x_rel * 256.0)), int(round(z_rel * 256.0)))

            if d.generic_class == "PERSON_DETECTED":
                t_q0 = time.perf_counter()
                gr = gr_q8.compute_ground_ratios_q8(b, (w0, h0), vp_h, l_int, max_person_q8=512)
                if gr["status"] == "Ok":
                    tf = tf_q8.filter_track_obs_q8(
                        b, (w0, h0), gr["height_cam_q8"], fg_q8, gr["feet_occluded"],
                        best_tr["hist_h"], best_tr["prev_fg"], dt_f, max_step_q8=256,
                    )
                    q8_us_list.append((time.perf_counter() - t_q0) * 1e6)
                    if tf["update_history"]:
                        best_tr["hist_h"].append(gr["height_cam_q8"])
                        if len(best_tr["hist_h"]) > 5:
                            best_tr["hist_h"] = best_tr["hist_h"][-5:]
                        best_tr["prev_fg"] = fg_q8
                    clean = bool(tf["clean_for_stats"])
                    if clean:
                        filter_counts["clean"] += 1
                    else:
                        if tf.get("side_border_crop"):
                            filter_counts["side_border_crop"] += 1
                        if tf.get("feet_occluded") or gr.get("feet_occluded"):
                            filter_counts["feet_occluded"] += 1
                        if tf.get("gnd_jump"):
                            filter_counts["occlusion_jump"] += 1
                    col = GREEN if clean else AMBER
                    ray_idx = angle_to_sector(fg_q8[0], max(1, fg_q8[1]))
                    lbl = f"P{best_tr['tid']} CR={gr['height_cam_q8']}Q8 r={ray_idx}"
                    best_tr["trail"].append((x_rel, z_rel))
                    if len(best_tr["trail"]) > 16:
                        best_tr["trail"] = best_tr["trail"][-16:]
                    radar_pts.append((best_tr["tid"], x_rel, z_rel, clean, "P"))
                    all_x.append(x_rel)
                    all_z.append(z_rel)
                else:
                    q8_us_list.append((time.perf_counter() - t_q0) * 1e6)
                    col = AMBER
                    lbl = f"P{best_tr['tid']} {gr['status']}"
            else:
                col = CYAN
                lbl = f"V{best_tr['tid']} {d.coco_name}"
                best_tr["trail"].append((x_rel, z_rel))
                if len(best_tr["trail"]) > 16:
                    best_tr["trail"] = best_tr["trail"][-16:]
                radar_pts.append((best_tr["tid"], x_rel, z_rel, True, "V"))
                all_x.append(x_rel)
                all_z.append(z_rel)

            cv2.rectangle(vis_l, (b[0], b[1]), (b[2], b[3]), col, 2)
            put_lbl(vis_l, lbl, b[0], max(20, b[1] - 6), col, 0.42, 1)

        active_trails = [
            (tr["cls"], list(tr["trail"]))
            for tr in tracks
            if fi - tr["last_f"] <= 3 and len(tr["trail"]) >= 2
        ]
        frame_records.append({
            "vis_l": vis_l,
            "radar_pts": radar_pts,
            "active_trails": active_trails,
            "n_p": len(person_tids),
            "n_v": len(vehicle_tids),
            "avg_dnn": float(np.mean(dnn_ms_list)) if dnn_ms_list else 0.0,
            "avg_q8": float(np.mean(q8_us_list)) if q8_us_list else 0.0,
        })

    # Percentile-based isotropic radar zoom (fits p5..p95 detections cleanly)
    if all_z:
        z_lo = max(0.0, float(np.percentile(all_z, 5)) - 0.5)
        z_hi = max(z_lo + 1.8, float(np.percentile(all_z, 95)) + 0.6)
        x_abs = max(1.2, float(np.percentile(np.abs(all_x), 95)) + 0.5)
    else:
        z_lo, z_hi, x_abs = 0.0, 8.0, 4.0

    rx0, ry0 = 12 + left_w, 32
    sx = (right_w - 56) / max(0.5, 2.0 * x_abs)
    sz = (vh - 130) / max(0.5, z_hi - z_lo)
    radar_scale = min(sx, sz)
    rc_x = rx0 + right_w // 2
    rc_y_bottom = ry0 + vh - 96
    cam_y = min(ry0 + vh - 90, int(round(rc_y_bottom - (0.0 - z_lo) * radar_scale)))

    pil_frames: list[Image.Image] = []
    for fi, rec in enumerate(frame_records):
        canvas = np.full((out_h, width, 3), BG, dtype=np.uint8)
        mode_tag = "3-VP Lock" if not low_sup else f"1-VP Frontal ({vert_src})"
        put_lbl(canvas, f"Optic Nerve v1.4.0 | {mode_tag} (f={f_est:.0f}px, k1={k1_ref:+.2f})", 10, 22, TXT, 0.45, 1)

        # Left video pane
        sc = min(left_w / w0, vh / h0)
        nw, nh = max(1, int(round(w0 * sc))), max(1, int(round(h0 * sc)))
        rs = cv2.resize(rec["vis_l"], (nw, nh), interpolation=cv2.INTER_AREA)
        ox, oy = 8 + (left_w - nw) // 2, 32 + (vh - nh) // 2
        canvas[oy:oy + nh, ox:ox + nw] = rs
        cv2.rectangle(canvas, (8, 32), (8 + left_w, 32 + vh), BORDER, 1)

        # Right radar + telemetry pane
        cv2.rectangle(canvas, (rx0, ry0), (rx0 + right_w, ry0 + vh), PANEL, -1)
        cv2.rectangle(canvas, (rx0, ry0), (rx0 + right_w, ry0 + vh), BORDER, 1)
        put_lbl(canvas, "Top-Down Ground Radar (Q8 Rays)", rx0 + 8, ry0 + 20, CYAN, 0.40, 1)

        cv2.circle(canvas, (rc_x, cam_y), 4, CYAN, -1)
        for rad in (45, 95, 145):
            cv2.circle(canvas, (rc_x, rc_y_bottom - int(round((z_hi - z_lo) * 0.5 * radar_scale))), rad, (42, 36, 32), 1)

        for tr_cls, trail in rec["active_trails"]:
            pts_t = []
            for xr, zr in trail:
                px = int(round(rc_x + xr * radar_scale))
                py = int(round(rc_y_bottom - (zr - z_lo) * radar_scale))
                if rx0 + 4 < px < rx0 + right_w - 4 and ry0 + 28 < py < ry0 + vh - 84:
                    pts_t.append((px, py))
            tcol = (95, 190, 95) if tr_cls == "PERSON_DETECTED" else (190, 175, 65)
            for k_i in range(len(pts_t) - 1):
                cv2.line(canvas, pts_t[k_i], pts_t[k_i + 1], tcol, 2, cv2.LINE_AA)

        placed_lbls: list[tuple[int, int, int, int]] = []
        pts_sorted = sorted(rec["radar_pts"], key=lambda p: (0 if p[4] == "V" else 1, p[2]))
        for tid, xr, zr, cln, kind in pts_sorted:
            px = int(round(rc_x + xr * radar_scale))
            py = int(round(rc_y_bottom - (zr - z_lo) * radar_scale))
            if rx0 + 4 < px < rx0 + right_w - 4 and ry0 + 28 < py < ry0 + vh - 84:
                cv2.line(canvas, (rc_x, cam_y), (px, py), (68, 108, 76), 1, cv2.LINE_AA)
                pcol = (CYAN if kind == "V" else (GREEN if cln else AMBER))
                cv2.circle(canvas, (px, py), 4, pcol, -1)
                tag = f"{kind}{tid}"
                (tw, th), bl = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1)
                for dx_o, dy_o in ((6, -3), (6, 10), (-tw - 6, -3), (-tw - 6, 10), (6, -14), (-tw - 6, -14)):
                    lx, ly = px + dx_o, py + dy_o
                    bx1, by1, bx2, by2 = lx - 2, ly - th - 2, lx + tw + 2, ly + bl + 2
                    if not (rx0 + 4 <= bx1 and bx2 <= rx0 + right_w - 4 and ry0 + 28 <= by1 and by2 <= ry0 + vh - 86):
                        continue
                    if any(not (bx2 < ox1 or bx1 > ox2 or by2 < oy1 or by1 > oy2) for ox1, oy1, ox2, oy2 in placed_lbls):
                        continue
                    placed_lbls.append((bx1, by1, bx2, by2))
                    put_lbl(canvas, tag, lx, ly, TXT, 0.34, 1, pad=1)
                    break

        put_lbl(canvas, f"Frame {fi+1:02d}/{len(frames)} | P={rec['n_p']} V={rec['n_v']}", rx0 + 8, ry0 + vh - 66, TXT, 0.36, 1, pad=2)
        put_lbl(canvas, f"low_sup={low_sup} | pitch={pred_cal.get('pitch_deg', 0):.1f}deg", rx0 + 8, ry0 + vh - 46, MUTED, 0.35, 1, pad=2)
        put_lbl(canvas, f"YOLOX-S: {rec['avg_dnn']:.0f} ms/f", rx0 + 8, ry0 + vh - 26, AMBER, 0.36, 1, pad=2)
        put_lbl(canvas, f"Q8 core: {rec['avg_q8']:.1f} us/obs (0 float)", rx0 + 8, ry0 + vh - 8, GREEN, 0.36, 1, pad=2)

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        pil_frames.append(Image.fromarray(rgb).quantize(colors=64, method=Image.Quantize.MEDIANCUT))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames[0].save(
        out_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=110,
        loop=0,
        optimize=True,
    )
    l_inf = pred_cal.get("l_inf", [0.0, 1.0, 0.0])
    hy = -(l_inf[0] * (w0 * 0.5) + l_inf[2]) / l_inf[1] if abs(l_inf[1]) > 1e-6 else None
    return {
        "out": str(out_path),
        "width": width,
        "height": out_h,
        "n_frames": len(pil_frames),
        "size_mib": round(out_path.stat().st_size / (1024.0 * 1024.0), 3),
        "calib_frame": calib_frame,
        "f_est_px": f_est,
        "k1_est_at_f720": k1_ref,
        "horizon_y_px": round(float(hy), 2) if hy is not None else None,
        "vert_axis_source": vert_src,
        "low_axis_support": low_sup,
        "pitch_deg": pred_cal.get("pitch_deg"),
        "roll_deg": pred_cal.get("roll_deg"),
        "n_inliers": pred_cal.get("n_inliers"),
        "unique_persons": len(person_tids),
        "unique_vehicles": len(vehicle_tids),
        "filter_counts": filter_counts,
        "mean_dnn_ms": round(float(np.mean(dnn_ms_list)), 1) if dnn_ms_list else 0.0,
        "mean_q8_us": round(float(np.mean(q8_us_list)), 1) if q8_us_list else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Render split-screen Q8 + YOLOX-S hero GIF from a fixed-camera video.")
    ap.add_argument("--input", required=True, type=Path, help="Input fixed-camera video (.mp4/.avi)")
    ap.add_argument("--out", default=Path("docs/media/hero_live_perception.gif"), type=Path, help="Output GIF path")
    ap.add_argument("--model", default=os.environ.get("YOLOX_S_MODEL_PATH", "models/yolox_s.onnx"), help="YOLOX-S ONNX path")
    ap.add_argument("--max-frames", type=int, default=40, help="Max sampled frames")
    ap.add_argument("--stride", type=int, default=2, help="Frame sampling stride")
    ap.add_argument("--width", type=int, default=800, help="Output GIF width")
    ap.add_argument("--conf", type=float, default=0.35, help="YOLOX-S confidence threshold")
    ap.add_argument("--calib-frame", type=int, default=0, help="Source frame index used for blind 3-VP calibration")
    args = ap.parse_args()

    stats = render_hero_gif(args.input, args.out, args.model, args.max_frames, args.stride, args.width, args.conf, args.calib_frame)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
