#!/usr/bin/env python3
"""
blind_solver_track_a_v1_2.py — 3-VP Manhattan Triplet blind predictor (v1.2),
backed by `manhattan_3vp_core_q8_v1_2.py` (adds k1_at_f_bound, no_warped_2vp_fake,
and low_axis_support flag).

CONTRACT (`law blind_isolation`):
  - Strictly image-only blind predictor (no external reference data).
  - Baseline comparison mode `baseline_k1_0` sets k1 = 0 (neither mode uses diag45).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

import manhattan_3vp_core_q8_v1_2 as core_q8

CORE_TOL_COS2_Q16 = 498   # sin^2(5 deg)
CORE_TOL_F_REL_Q8 = 51    # ~20% spread across finite pairs


def _prepare_lines(segs: np.ndarray):
    n = len(segs)
    p1 = np.column_stack([segs[:, 0], segs[:, 1], np.ones(n)])
    p2 = np.column_stack([segs[:, 2], segs[:, 3], np.ones(n)])
    lines = np.cross(p1, p2)
    ln = np.hypot(lines[:, 0], lines[:, 1])
    lines /= np.maximum(1e-12, ln)[:, None]
    mids = 0.5 * (p1 + p2)
    lens = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    angs = np.degrees(np.arctan2(segs[:, 3] - segs[:, 1], segs[:, 2] - segs[:, 0])) % 180.0
    return lines, mids, lens, angs


def _vp_errs_vec(segs: np.ndarray, mids: np.ndarray, vp_h: np.ndarray) -> np.ndarray:
    n = len(segs)
    l_mv = np.cross(mids, vp_h)
    norm = np.hypot(l_mv[:, 0], l_mv[:, 1])
    valid = norm > 1e-12
    out = np.full(n, 999.0, dtype=np.float64)
    if np.any(valid):
        l_v = l_mv[valid] / norm[valid, None]
        out[valid] = np.abs(l_v[:, 0] * segs[valid, 0] + l_v[:, 1] * segs[valid, 1] + l_v[valid, 2])
    return out


def _fit_vp_ransac_vec(
    segs: np.ndarray,
    lines: np.ndarray,
    mids: np.ndarray,
    lens: np.ndarray,
    thresh_px: float,
    seed: int = 42,
    n_iter_cap: int = 320,
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(segs)
    if n < 2:
        return np.array([0.0, 0.0, 1.0]), np.zeros(n, dtype=bool)
    rng = np.random.default_rng(seed)
    n_iter = min(n_iter_cap, max(50, n * (n - 1) // 2))
    best_sc, best_vp, best_m = -1.0, np.array([0.0, 0.0, 1.0]), np.zeros(n, dtype=bool)
    for _ in range(n_iter):
        i, j = rng.choice(n, size=2, replace=False)
        vp = np.cross(lines[i], lines[j])
        nv = np.linalg.norm(vp)
        if nv < 1e-12:
            continue
        vp /= nv
        m = _vp_errs_vec(segs, mids, vp) <= thresh_px
        sc = float(np.sum(lens[m]))
        if sc > best_sc:
            best_sc, best_vp, best_m = sc, vp, m

    vp, m = best_vp.copy(), best_m.copy()
    for _ in range(3):
        idx = np.where(m)[0]
        if len(idx) < 2:
            break
        A = lines[idx] * np.sqrt(lens[idx])[:, None]
        _, _, vt = np.linalg.svd(A)
        vp = vt[-1] / max(1e-12, np.linalg.norm(vt[-1]))
        m = _vp_errs_vec(segs, mids, vp) <= thresh_px
    return vp, m


def _extract_lsd_segments(gray: np.ndarray, min_len: float) -> Tuple[np.ndarray, np.ndarray]:
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    det = lsd.detect(gray)[0]
    if det is None or len(det) == 0:
        return np.zeros((0, 4), dtype=np.float64), np.zeros(0, dtype=np.float64)
    raw = det.reshape(-1, 4).astype(np.float64)
    lens = np.hypot(raw[:, 2] - raw[:, 0], raw[:, 3] - raw[:, 1])
    keep = lens >= min_len
    return raw[keep], lens[keep]


def _extract_candidate_vps(
    segs: np.ndarray,
    thresh_px: float,
    min_inl: int,
    max_families: int = 6,
) -> Tuple[List[Dict[str, Any]], float]:
    n_tot = len(segs)
    if n_tot < 2 * min_inl:
        return [], 0.0
    lines, mids, lens, angs = _prepare_lines(segs)
    tot_len = max(1e-6, float(np.sum(lens)))
    rem_mask = np.ones(n_tot, dtype=bool)
    fams: List[Dict[str, Any]] = []
    for fi in range(max_families):
        idx = np.where(rem_mask)[0]
        if len(idx) < min_inl:
            break
        vp, m_loc = _fit_vp_ransac_vec(segs[idx], lines[idx], mids[idx], lens[idx], thresh_px, seed=101 + fi * 37)
        n_in = int(np.sum(m_loc))
        if n_in < min_inl:
            break
        in_idx = idx[m_loc]
        fams.append({
            "vp_h": vp,
            "idx": in_idx,
            "n_inliers": n_in,
            "inlier_len": float(np.sum(lens[in_idx])),
            "med_ang_deg": float(np.median(angs[in_idx])),
        })
        rem_mask[in_idx] = False
    return fams, tot_len


def _quantize_vp_to_q8_int(vp_h: np.ndarray, w: int, h: int, support_w: int, cap: int = 2048) -> Tuple[int, int, int, int]:
    cx, cy = w * 0.5, h * 0.5
    fh = float(h)
    vx, vy, vz = float(vp_h[0]), float(vp_h[1]), float(vp_h[2])
    if abs(vz) < 1e-6:
        hx, hy, hz = vx, vy, 0.0
    else:
        hx = (vx - cx * vz) / fh
        hy = (vy - cy * vz) / fh
        hz = vz
    m = max(abs(hx), abs(hy), abs(hz))
    if m < 1e-12:
        return (0, 0, 0, int(support_w))
    s = float(cap) / m
    return (
        max(-cap, min(cap, int(round(hx * s)))),
        max(-cap, min(cap, int(round(hy * s)))),
        max(-cap, min(cap, int(round(hz * s)))),
        int(max(0, support_w)),
    )


def _ray_q8_to_vp_h(r_q8: Tuple[int, int, int], f_est: float, cx: float, cy: float) -> np.ndarray:
    rx, ry, rz = float(r_q8[0]), float(r_q8[1]), float(r_q8[2])
    vp_h = np.array([f_est * rx + cx * rz, f_est * ry + cy * rz, rz], dtype=np.float64)
    nv = np.linalg.norm(vp_h)
    return vp_h / nv if nv >= 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _third_vp_support(
    segs: np.ndarray, mids: np.ndarray, lens: np.ndarray, vp3_h: np.ndarray, used_mask: np.ndarray, thresh_px: float
) -> Tuple[int, float]:
    rem_idx = np.where(~used_mask)[0]
    if len(rem_idx) == 0:
        return 0, 0.0
    m = _vp_errs_vec(segs[rem_idx], mids[rem_idx], vp3_h) <= thresh_px
    return int(np.sum(m)), float(np.sum(lens[rem_idx][m]))


def _straight_err_q8(inl_frac: float, mean_inl_len_px: float, h: int) -> int:
    norm_len = min(4.0, mean_inl_len_px / max(1.0, float(h) * 0.08))
    quality = inl_frac * math.sqrt(max(0.05, norm_len))
    return int(round(max(0.0, 512.0 - quality * 256.0)))


def _solve_3vp_with_core_q8(
    segs: np.ndarray,
    w: int,
    h: int,
    thresh_px: float,
    min_inl: int,
    max_ortho_err_deg: float,
    k1_q8: int,
    k0_valid: bool,
) -> Optional[Dict[str, Any]]:
    cx, cy = w * 0.5, h * 0.5
    diag = math.hypot(float(w), float(h))
    diag_over_h_q8 = int(round((diag / float(h)) * core_q8.Q8_SCALE))
    tol_cos2_q16 = max(CORE_TOL_COS2_Q16, int(round((math.sin(math.radians(min(max_ortho_err_deg, 6.0))) ** 2) * core_q8.Q16_SCALE)))

    fams, tot_len = _extract_candidate_vps(segs, thresh_px, min_inl, max_families=6)
    if len(fams) < 2:
        return None
    _lines_all, mids_all, lens_all, _angs_all = _prepare_lines(segs)

    f_nom = diag * 0.85
    best: Optional[Dict[str, Any]] = None
    best_score = -1.0

    for i in range(len(fams)):
        for j in range(i + 1, len(fams)):
            fi, fj = fams[i], fams[j]
            adiff = min(abs(fi["med_ang_deg"] - fj["med_ang_deg"]), 180.0 - abs(fi["med_ang_deg"] - fj["med_ang_deg"]))
            if adiff < 15.0:
                continue
            vi_q8 = _quantize_vp_to_q8_int(fi["vp_h"], w, h, fi["n_inliers"])
            vj_q8 = _quantize_vp_to_q8_int(fj["vp_h"], w, h, fj["n_inliers"])
            pair_ev = core_q8.eval_pair_implied_third_q8(vi_q8, vj_q8, diag_over_h_q8)
            if pair_ev["status"] != "Ok":
                continue

            f_pair_px = (pair_ev["f_over_h_q8"] / float(core_q8.Q8_SCALE)) * float(h)
            vp3_h = _ray_q8_to_vp_h(pair_ev["r_c"], f_pair_px, cx, cy)
            used = np.zeros(len(segs), dtype=bool)
            used[fi["idx"]] = True
            used[fj["idx"]] = True
            n3, l3 = _third_vp_support(segs, mids_all, lens_all, vp3_h, used, thresh_px)

            pair_inl_frac = (fi["inlier_len"] + fj["inlier_len"]) / tot_len
            is_planar_2vp = (n3 < min_inl) and (pair_inl_frac >= 0.90) and (fi["n_inliers"] >= 2 * min_inl) and (fj["n_inliers"] >= 2 * min_inl)
            if n3 < min_inl and not is_planar_2vp:
                continue

            src_kind = core_q8.SRC_PLANAR_2VP if is_planar_2vp else core_q8.SRC_Q8_3VP
            vc_sup = n3 if n3 >= min_inl else 1
            vc_xyz = pair_ev["v_c_xyz"]
            vc_q8 = (vc_xyz[0], vc_xyz[1], vc_xyz[2], vc_sup)

            q8_res = core_q8.solve_manhattan_3vp_q8(
                [vi_q8, vj_q8, vc_q8],
                diag_over_h_q8,
                k1_q8=k1_q8,
                src_kind=src_kind,
                k0_valid=k0_valid,
                axis_counts=(fi["n_inliers"], fj["n_inliers"], n3),
                tol_cos2_q16=tol_cos2_q16,
                tol_f_rel_q8=CORE_TOL_F_REL_Q8,
                min_support_per_axis=1,
            )
            if q8_res["status"] != "Ok":
                continue

            total_inl_len = fi["inlier_len"] + fj["inlier_len"] + l3
            inl_frac = total_inl_len / tot_len
            if inl_frac < 0.42:
                continue

            f_est = (q8_res["f_over_h_q8"] / float(core_q8.Q8_SCALE)) * float(h)
            log_f_ratio = abs(math.log(max(1e-6, f_est / f_nom)))
            f_prior = math.exp(-0.22 * (log_f_ratio ** 2))
            third_bonus = 1.0 + 0.15 * min(1.0, l3 / max(1e-6, tot_len * 0.25))
            mean_inl_len = total_inl_len / max(1, fi["n_inliers"] + fj["n_inliers"] + n3)
            score = inl_frac * math.sqrt(mean_inl_len) * third_bonus * f_prior

            if score > best_score:
                best_score = score
                rv = np.array(q8_res["r_vert"], dtype=np.float64); rv /= max(1e-12, np.linalg.norm(rv))
                rh1 = np.array(q8_res["r_h1"], dtype=np.float64); rh1 /= max(1e-12, np.linalg.norm(rh1))
                rh2 = np.array(q8_res["r_h2"], dtype=np.float64); rh2 /= max(1e-12, np.linalg.norm(rh2))
                vp_orth_est = np.column_stack([rh1, rv, rh2])
                ha, hb, hc = q8_res["horizon_abc"]
                a_px, b_px = float(ha), float(hb)
                c_px = float(hc) * float(h) - a_px * cx - b_px * cy
                ln = math.hypot(a_px, b_px)
                if ln < 1e-12:
                    continue
                l_inf = np.array([a_px / ln, b_px / ln, c_px / ln], dtype=np.float64)

                best = {
                    "score": score,
                    "straight_err_q8": _straight_err_q8(inl_frac, mean_inl_len, h),
                    "f_est_px": f_est,
                    "dz_vec": rv,
                    "vp_orth_est": vp_orth_est,
                    "l_inf": l_inf,
                    "inl_frac": inl_frac,
                    "n_inliers": [fi["n_inliers"], fj["n_inliers"], n3],
                    "vert_axis_source": "planar_2vp_implied_z" if is_planar_2vp else f"q8_3vp_idx{q8_res['vert_idx']}",
                    "q8_res": q8_res,
                    "is_planar_2vp": is_planar_2vp,
                    "n3": n3,
                    "diag_over_h_q8": diag_over_h_q8,
                }
    return best


def predict(
    image_bgr: np.ndarray,
    frozen_params: Dict[str, Any],
    *,
    mode: str = "full",
) -> Dict[str, Any]:
    """
    3-VP blind monocular Manhattan + k1 predictor (v1.2) backed by manhattan_3vp_core_q8_v1_2.
    """
    if image_bgr is None or image_bgr.ndim < 2:
        return {"status": "Err", "error": "Degenerate", "reason": "invalid_image"}

    gray_raw = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    h, w = gray_raw.shape[:2]
    diag = math.hypot(float(w), float(h))
    diag_over_h_q8 = int(round((diag / float(h)) * core_q8.Q8_SCALE))

    f_ref = float(h)
    cx, cy = w * 0.5, h * 0.5
    vp_cfg = frozen_params["manhattan_vp_thresholds"]
    pl_cfg = frozen_params["plumbline_thresholds"]
    min_len = max(18.0, float(vp_cfg["min_lsd_len_px"]) * (float(h) / 720.0))
    thresh = max(1.2, float(vp_cfg["ransac_thresh_px"]) * (float(h) / 720.0))
    min_inl = int(vp_cfg["min_inliers_per_family"])
    max_ortho = float(vp_cfg["max_vp_ortho_err_deg"])
    K_ref = np.array([[f_ref, 0.0, cx], [0.0, f_ref, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    def eval_at_k1(kt: float, k0_valid: bool) -> Optional[Dict[str, Any]]:
        if abs(kt) > 1e-6:
            D = np.array([kt, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
            gu = cv2.undistort(gray_raw, K_ref, D, None, K_ref)
        else:
            gu = gray_raw
        segs, _lens = _extract_lsd_segments(gu, min_len)
        if len(segs) < 2 * min_inl:
            return None
        kt_q8 = int(round(kt * core_q8.Q8_SCALE))
        res = _solve_3vp_with_core_q8(segs, w, h, thresh, min_inl, max_ortho, kt_q8, k0_valid)
        if res is not None:
            res["k1"] = kt
        return res

    if mode == "full":
        r0 = eval_at_k1(0.0, k0_valid=True)
        k0_valid = r0 is not None
        best = r0
        res_k0_q8 = r0["q8_res"] if r0 is not None else {"status": "Err", "error": "Degenerate"}
        k0_err_q8 = r0["straight_err_q8"] if r0 is not None else 512
        k1_min = max(-0.28, float(pl_cfg["k1_search_min"]))

        for kt in (-0.06, -0.12, -0.18, -0.24):
            if kt < k1_min:
                continue
            rt = eval_at_k1(kt, k0_valid=k0_valid)
            if rt is None:
                continue
            if not k0_valid:
                if not (rt["n3"] >= 3 * min_inl and rt["inl_frac"] >= 0.70):
                    continue
                if not core_q8.accept_k1_candidate_q8(res_k0_q8, rt["q8_res"], k0_err_q8, rt["straight_err_q8"], diag_over_h_q8, min_rescue_support=9):
                    continue
            else:
                if not core_q8.accept_k1_candidate_q8(res_k0_q8, rt["q8_res"], k0_err_q8, rt["straight_err_q8"], diag_over_h_q8, k1_improve_q8=12):
                    continue
            if best is None or rt["score"] > best["score"]:
                best = rt

        if best is not None and abs(best["k1"]) > 1e-6:
            k0 = best["k1"]
            for dk in (-0.03, -0.015, +0.015, +0.03):
                kt = round(k0 + dk, 4)
                if not (k1_min <= kt < 0.0):
                    continue
                rt = eval_at_k1(kt, k0_valid=k0_valid)
                if rt is None:
                    continue
                if not k0_valid and not (rt["n3"] >= 3 * min_inl and rt["inl_frac"] >= 0.70):
                    continue
                if not core_q8.accept_k1_candidate_q8(
                    res_k0_q8, rt["q8_res"], k0_err_q8, rt["straight_err_q8"], diag_over_h_q8,
                    k1_improve_q8=12 if k0_valid else 2, min_rescue_support=9
                ):
                    continue
                if rt["score"] > best["score"]:
                    best = rt
    else:
        best = eval_at_k1(0.0, k0_valid=True)

    if best is None:
        return {"status": "Err", "error": "Degenerate", "reason": "no_valid_orthogonal_3vp_triplet"}

    q8_res = best["q8_res"]
    f_est = float(best["f_est_px"])
    k1_est = round(float(best["k1"]), 4)
    dz = best["dz_vec"]
    pitch_deg = math.degrees(math.asin(max(-1.0, min(1.0, abs(float(dz[2]))))))
    roll_deg = math.degrees(math.atan2(float(dz[0]), float(dz[1])))

    return {
        "status": "Ok",
        "solver_version": "1.2.0",
        "mode": mode,
        "image_wh": [int(w), int(h)],
        "f_ref_px": round(f_ref, 1),
        "f_est_px": round(f_est, 2),
        "f_over_h_q8": int(q8_res["f_over_h_q8"]),
        "k1_est_at_f_ref": k1_est,
        "k1_est_at_f720": k1_est,
        "k1_est_at_f": round(k1_est * (f_est / f_ref) ** 2, 4),
        "k1_q8": int(q8_res["k1_q8"]),
        "k1_at_f_q8": int(q8_res["k1_at_f_q8"]),
        "pitch_deg": round(pitch_deg, 2),
        "roll_deg": round(roll_deg, 2),
        "dz_vec": [round(float(v), 5) for v in dz],
        "r_vert_q8": list(q8_res["r_vert"]),
        "r_h1_q8": list(q8_res["r_h1"]),
        "r_h2_q8": list(q8_res["r_h2"]),
        "horizon_abc_q8": list(q8_res["horizon_abc"]),
        "vert_ambig": bool(q8_res["vert_ambig"]),
        "low_axis_support": bool(q8_res["low_axis_support"]),
        "vp_orth_est": [[round(float(x), 5) for x in row] for row in best["vp_orth_est"]],
        "l_inf": [round(float(v), 6) for v in best["l_inf"]],
        "manhattan_inlier_frac": round(float(best["inl_frac"]), 3),
        "n_inliers": best["n_inliers"],
        "max_cos2_q16": int(q8_res["max_cos2_q16"]),
        "vert_axis_source": best["vert_axis_source"],
        "core_q8_ok": True,
    }
