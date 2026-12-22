#!/usr/bin/env python3
"""
manhattan_3vp_core_q8_v1_2.py — Pure integer Q8/Q16 algebraic core for 3-VP Manhattan calibration (v1.2).

module manhattan_3vp_core_q8_v1_2 @pure @total {
  unit px_norm, h_u, ratio = 1
  type Q8<U>  = fixed<i32, scale=256,   unit=U>
  type Q16<U> = fixed<i32, scale=65536, unit=U>
  param max_k1_at_f_q8 : Q8<ratio> = 90   // ~0.352 (|k1| * (f/h)^2 <= 0.352)
  param min_axis_lines : i32       = 8    // low_axis_support flag threshold
  budget { float: forbid_in_core, div: forbid_in_core, alloc: 0_per_event }
}

Explicit Python / Q8 boundary:
  - Outside this module (Python front-end): image I/O, LSD, radial warp k1, RANSAC candidates.
  - Inside this module: 0 floats, 0 '/', 0 sqrt, 0 external imports.
  - Audited integer floor division ('//') is confined strictly to bounded integer helpers.
"""
from __future__ import annotations

Q8_SCALE = 256
Q16_SCALE = 65536
COORD_INF_MAX = 4096
RAY_INF_MAX = 256

# Inherited v1.1 contract parameters
DEFAULT_F_MIN_DIAG_Q8 = 64       # 0.25 * diag
DEFAULT_F_MAX_DIAG_Q8 = 640      # 2.50 * diag
DEFAULT_TOL_COS2_Q16 = 180       # sin^2(3 deg) ~ 0.00274 (498 ~ 5 deg)
DEFAULT_TOL_F_REL_Q8 = 38        # ~15% max spread across f12, f23, f13
DEFAULT_EPS_ZZ = 16              # guard |z_i * z_j| near infinity
DEFAULT_MIN_VERT_Q16 = 32768     # cos^2(45 deg) = 0.50
DEFAULT_K1_IMPROVE_Q8 = 2        # min plumb-line improvement to accept k1 < 0

# New v1.2 contract parameters
DEFAULT_MAX_K1_AT_F_Q8 = 90      # 90 / 256 = 0.3515625 (~0.352)
DEFAULT_MIN_AXIS_LINES = 8       # low_axis_support threshold
SRC_Q8_3VP = "Q8_3VP"
SRC_PLANAR_2VP = "PLANAR_2VP_IMPLIED_Z"


def _div_round_i64(num: int, den: int) -> int:
    """Audited integer half-away-from-zero division (den > 0)."""
    if num >= 0:
        return (num + (den >> 1)) // den
    return -((-num + (den >> 1)) // den)


def _isqrt_u64(n: int) -> int:
    """Exact integer floor(sqrt(n)) for n >= 0 using bit-shift Newton iteration."""
    if n <= 0:
        return 0
    if n < 4:
        return 1
    x = 1 << ((n.bit_length() + 1) >> 1)
    while True:
        y = (x + (n // x)) >> 1
        if y >= x:
            return x
        x = y


def _dot3(a: tuple[int, int, int], b: tuple[int, int, int]) -> int:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _norm2(a: tuple[int, int, int]) -> int:
    return a[0] * a[0] + a[1] * a[1] + a[2] * a[2]


def _cross3(a: tuple[int, int, int], b: tuple[int, int, int]) -> tuple[int, int, int]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _det3(c1: tuple[int, int, int], c2: tuple[int, int, int], c3: tuple[int, int, int]) -> int:
    return _dot3(c1, _cross3(c2, c3))


def _normalize_inf256(x: int, y: int, z: int) -> tuple[int, int, int]:
    m = max(abs(x), abs(y), abs(z))
    if m == 0:
        return (0, 0, 0)
    return (
        _div_round_i64(x * RAY_INF_MAX, m),
        _div_round_i64(y * RAY_INF_MAX, m),
        _div_round_i64(z * RAY_INF_MAX, m),
    )


def _pair_cos2_q16(a: tuple[int, int, int], b: tuple[int, int, int]) -> int:
    na = _norm2(a)
    nb = _norm2(b)
    den = na * nb
    if den <= 0:
        return Q16_SCALE
    d = _dot3(a, b)
    num = d * d * Q16_SCALE
    return (num + den - 1) // den


def _pair_is_ortho(a: tuple[int, int, int], b: tuple[int, int, int], tol_cos2_q16: int) -> bool:
    na = _norm2(a)
    nb = _norm2(b)
    if na == 0 or nb == 0:
        return False
    d = _dot3(a, b)
    return d * d * Q16_SCALE <= tol_cos2_q16 * na * nb


def _median_i32(vals: list[int]) -> int:
    s = sorted(vals)
    n = len(s)
    if n == 1:
        return s[0]
    if n == 2:
        return (s[0] + s[1]) >> 1
    return s[n >> 1]


def _check_input_bound(v: tuple[int, int, int, int]) -> bool:
    return (
        abs(v[0]) <= COORD_INF_MAX
        and abs(v[1]) <= COORD_INF_MAX
        and abs(v[2]) <= COORD_INF_MAX
    )


def check_k1_at_f_bound_q8(
    k1_q8: int,
    f_over_h_q8: int,
    max_k1_at_f_q8: int = DEFAULT_MAX_K1_AT_F_Q8,
) -> bool:
    """
    law k1_at_f_bound:
      |k1_q8| * f_over_h_q8 * f_over_h_q8 <= max_k1_at_f_q8 * 65536
    Safe in i64: with |k1_q8| <= 256 and f_over_h_q8 <= 4096,
      LHS <= 256 * 16_777_216 = 4.29e9 << 9.22e18.
    """
    if f_over_h_q8 <= 0 or f_over_h_q8 > COORD_INF_MAX:
        return False
    if abs(k1_q8) > COORD_INF_MAX:
        return False
    lhs = abs(k1_q8) * f_over_h_q8 * f_over_h_q8
    rhs = max_k1_at_f_q8 * Q16_SCALE
    return lhs <= rhs


def _pair_f_q8(
    va: tuple[int, int, int, int],
    vb: tuple[int, int, int, int],
    eps_zz: int,
) -> tuple[str, int]:
    zz = va[2] * vb[2]
    if abs(zz) <= eps_zz:
        return ("inf", 0)
    num_xy = -(va[0] * vb[0] + va[1] * vb[1])
    if (num_xy > 0 and zz < 0) or (num_xy < 0 and zz > 0) or num_xy == 0:
        return ("neg", 0)
    f_sq_q16 = (abs(num_xy) * Q16_SCALE) // abs(zz)
    if f_sq_q16 <= 0:
        return ("neg", 0)
    return ("ok", _isqrt_u64(f_sq_q16))


def _orient_and_select_vertical(
    rays: list[tuple[int, int, int]],
    supports: list[int],
    min_vert_q16: int,
) -> tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int], int, bool, int]:
    best_idx = 0
    for idx in (1, 2):
        lhs = rays[idx][1] * rays[idx][1] * _norm2(rays[best_idx])
        rhs = rays[best_idx][1] * rays[best_idx][1] * _norm2(rays[idx])
        if lhs > rhs or (lhs == rhs and supports[idx] > supports[best_idx]):
            best_idx = idx

    rv = rays[best_idx]
    if rv[1] < 0 or (rv[1] == 0 and rv[2] < 0):
        rv = (-rv[0], -rv[1], -rv[2])

    vert_ambig = (rv[1] * rv[1] * Q16_SCALE) < (min_vert_q16 * _norm2(rv))

    others = [k for k in (0, 1, 2) if k != best_idx]
    rh1 = rays[others[0]]
    rh2 = rays[others[1]]
    if rh1[2] < 0 or (rh1[2] == 0 and rh1[0] < 0):
        rh1 = (-rh1[0], -rh1[1], -rh1[2])
    if rh2[2] < 0 or (rh2[2] == 0 and rh2[0] < 0):
        rh2 = (-rh2[0], -rh2[1], -rh2[2])

    det_val = _det3(rh1, rv, rh2)
    if det_val < 0:
        rh1, rh2 = rh2, rh1
        det_val = -det_val

    return (rv, rh1, rh2, best_idx, vert_ambig, det_val)


def _eval_triplet(
    va: tuple[int, int, int, int],
    vb: tuple[int, int, int, int],
    vc: tuple[int, int, int, int],
    f_min_q8: int,
    f_max_q8: int,
    tol_cos2_q16: int,
    tol_f_rel_q8: int,
    eps_zz: int,
    min_vert_q16: int,
) -> dict:
    f_vals: list[int] = []
    for p1, p2 in ((va, vb), (vb, vc), (va, vc)):
        kind, fq = _pair_f_q8(p1, p2, eps_zz)
        if kind == "neg":
            return {"status": "Err", "error": "Degenerate", "reason": "non_orthogonal_vps_negative_f_sq"}
        if kind == "ok":
            f_vals.append(fq)

    if len(f_vals) == 0:
        return {"status": "Err", "error": "Degenerate", "reason": "all_vps_at_infinity"}

    f_min_est = min(f_vals)
    f_max_est = max(f_vals)
    f_med_q8 = _median_i32(f_vals)

    if f_min_est < f_min_q8 or f_max_est > f_max_q8 or f_med_q8 <= 0:
        return {"status": "Err", "error": "Degenerate", "reason": "focal_out_of_physical_range"}

    if len(f_vals) >= 2:
        if (f_max_est - f_min_est) * Q8_SCALE > tol_f_rel_q8 * f_med_q8:
            return {"status": "Err", "error": "Degenerate", "reason": "focal_inconsistent_across_pairs"}

    r0 = _normalize_inf256(va[0] * Q8_SCALE, va[1] * Q8_SCALE, va[2] * f_med_q8)
    r1 = _normalize_inf256(vb[0] * Q8_SCALE, vb[1] * Q8_SCALE, vb[2] * f_med_q8)
    r2 = _normalize_inf256(vc[0] * Q8_SCALE, vc[1] * Q8_SCALE, vc[2] * f_med_q8)

    if not (
        _pair_is_ortho(r0, r1, tol_cos2_q16)
        and _pair_is_ortho(r1, r2, tol_cos2_q16)
        and _pair_is_ortho(r0, r2, tol_cos2_q16)
    ):
        return {"status": "Err", "error": "Degenerate", "reason": "triplet_not_orthogonal"}

    rv, rh1, rh2, vert_idx, vert_ambig, det_val = _orient_and_select_vertical(
        [r0, r1, r2], [va[3], vb[3], vc[3]], min_vert_q16
    )
    if det_val <= 0:
        return {"status": "Err", "error": "Degenerate", "reason": "coplanar_degenerate_basis"}

    if not (_pair_is_ortho(rv, rh1, tol_cos2_q16) and _pair_is_ortho(rv, rh2, tol_cos2_q16)):
        return {"status": "Err", "error": "Degenerate", "reason": "horizon_not_perp_vertical"}

    horizon_abc = (rv[0] * Q8_SCALE, rv[1] * Q8_SCALE, rv[2] * f_med_q8)
    max_cos2_q16 = max(
        _pair_cos2_q16(r0, r1),
        _pair_cos2_q16(r1, r2),
        _pair_cos2_q16(r0, r2),
    )

    return {
        "status": "Ok",
        "f_over_h_q8": f_med_q8,
        "r_vert": rv,
        "r_h1": rh1,
        "r_h2": rh2,
        "horizon_abc": horizon_abc,
        "vert_ambig": vert_ambig,
        "vert_idx": vert_idx,
        "det_rh": det_val,
        "n_finite_pairs": len(f_vals),
        "max_cos2_q16": max_cos2_q16,
        "total_support": va[3] + vb[3] + vc[3],
    }


def eval_pair_implied_third_q8(
    va: tuple[int, int, int, int],
    vb: tuple[int, int, int, int],
    diag_over_h_q8: int,
    *,
    f_min_diag_q8: int = DEFAULT_F_MIN_DIAG_Q8,
    f_max_diag_q8: int = DEFAULT_F_MAX_DIAG_Q8,
    eps_zz: int = DEFAULT_EPS_ZZ,
) -> dict:
    if not (_check_input_bound(va) and _check_input_bound(vb)):
        return {"status": "Err", "error": "Degenerate", "reason": "input_overflow_bound"}
    f_min_q8 = (f_min_diag_q8 * diag_over_h_q8) // Q8_SCALE
    f_max_q8 = (f_max_diag_q8 * diag_over_h_q8) // Q8_SCALE
    kind, f_q8 = _pair_f_q8(va, vb, eps_zz)
    if kind != "ok":
        return {"status": "Err", "error": "Degenerate", "reason": "pair_no_valid_f"}
    if f_q8 < f_min_q8 or f_q8 > f_max_q8:
        return {"status": "Err", "error": "Degenerate", "reason": "focal_out_of_physical_range"}
    ra = _normalize_inf256(va[0] * Q8_SCALE, va[1] * Q8_SCALE, va[2] * f_q8)
    rb = _normalize_inf256(vb[0] * Q8_SCALE, vb[1] * Q8_SCALE, vb[2] * f_q8)
    rc_raw = _cross3(ra, rb)
    rc = _normalize_inf256(rc_raw[0], rc_raw[1], rc_raw[2])
    if rc == (0, 0, 0):
        return {"status": "Err", "error": "Degenerate", "reason": "collinear_pair"}
    px = rc[0] * f_q8
    py = rc[1] * f_q8
    pz = rc[2] * Q8_SCALE
    m = max(abs(px), abs(py), abs(pz))
    if m == 0:
        return {"status": "Err", "error": "Degenerate", "reason": "degenerate_third_vp"}
    cap = 2048
    if m > cap:
        vc = (_div_round_i64(px * cap, m), _div_round_i64(py * cap, m), _div_round_i64(pz * cap, m))
    else:
        vc = (px, py, pz)
    return {
        "status": "Ok",
        "f_over_h_q8": f_q8,
        "r_a": ra,
        "r_b": rb,
        "r_c": rc,
        "v_c_xyz": vc,
    }


def solve_manhattan_3vp_q8(
    cand_vps: list[tuple[int, int, int, int]],
    diag_over_h_q8: int,
    k1_q8: int = 0,
    *,
    src_kind: str = SRC_Q8_3VP,
    k0_valid: bool = True,
    axis_counts: tuple[int, int, int] | None = None,
    f_min_diag_q8: int = DEFAULT_F_MIN_DIAG_Q8,
    f_max_diag_q8: int = DEFAULT_F_MAX_DIAG_Q8,
    tol_cos2_q16: int = DEFAULT_TOL_COS2_Q16,
    tol_f_rel_q8: int = DEFAULT_TOL_F_REL_Q8,
    eps_zz: int = DEFAULT_EPS_ZZ,
    min_vert_q16: int = DEFAULT_MIN_VERT_Q16,
    min_support_per_axis: int = 1,
    max_k1_at_f_q8: int = DEFAULT_MAX_K1_AT_F_Q8,
    min_axis_lines: int = DEFAULT_MIN_AXIS_LINES,
) -> dict:
    """
    Pure total integer solver (v1.2):
      - All 8 inherited v1.1 laws.
      - law no_warped_2vp_fake  : blocks PLANAR_2VP_IMPLIED_Z when k1_q8 < 0 and !k0_valid.
      - law k1_at_f_bound       : enforces |k1_q8| * f_over_h_q8^2 <= max_k1_at_f_q8 * 65536.
      - law low_support_flagged : result.low_axis_support == (min(axis_counts) < min_axis_lines).
    """
    if diag_over_h_q8 <= 0:
        return {"status": "Err", "error": "Degenerate", "reason": "invalid_diag_over_h"}
    n = len(cand_vps)
    if n < 3:
        return {"status": "Err", "error": "Degenerate", "reason": "fewer_than_3_candidates"}

    # law no_warped_2vp_fake
    if src_kind == SRC_PLANAR_2VP and k1_q8 < 0 and not k0_valid:
        return {"status": "Err", "error": "Degenerate", "reason": "warped_planar_2vp_blocked"}

    for v in cand_vps:
        if not _check_input_bound(v):
            return {"status": "Err", "error": "Degenerate", "reason": "input_overflow_bound"}

    f_min_q8 = (f_min_diag_q8 * diag_over_h_q8) // Q8_SCALE
    f_max_q8 = (f_max_diag_q8 * diag_over_h_q8) // Q8_SCALE
    if f_min_q8 <= 0 or f_max_q8 <= f_min_q8:
        return {"status": "Err", "error": "Degenerate", "reason": "invalid_focal_bounds"}

    best: dict | None = None
    last_reason = "no_valid_orthogonal_3vp_triplet"
    best_rank = (-1, -1, -Q16_SCALE)

    for i in range(n):
        if cand_vps[i][3] < min_support_per_axis:
            continue
        for j in range(i + 1, n):
            if cand_vps[j][3] < min_support_per_axis:
                continue
            for k in range(j + 1, n):
                if cand_vps[k][3] < min_support_per_axis:
                    continue
                ev = _eval_triplet(
                    cand_vps[i],
                    cand_vps[j],
                    cand_vps[k],
                    f_min_q8,
                    f_max_q8,
                    tol_cos2_q16,
                    tol_f_rel_q8,
                    eps_zz,
                    min_vert_q16,
                )
                if ev["status"] != "Ok":
                    last_reason = ev["reason"]
                    continue
                # law k1_at_f_bound (only constrains nonzero k1)
                if k1_q8 != 0 and not check_k1_at_f_bound_q8(k1_q8, ev["f_over_h_q8"], max_k1_at_f_q8):
                    last_reason = "k1_at_f_bound_exceeded"
                    continue
                rank = (
                    0 if ev["vert_ambig"] else 1,
                    ev["total_support"],
                    -ev["max_cos2_q16"],
                )
                if rank > best_rank:
                    best_rank = rank
                    ev["k1_q8"] = k1_q8
                    ev["triplet_indices"] = (i, j, k)
                    best = ev

    if best is None:
        return {"status": "Err", "error": "Degenerate", "reason": last_reason}

    ti, tj, tk = best["triplet_indices"]
    eff_counts = axis_counts if axis_counts is not None else (cand_vps[ti][3], cand_vps[tj][3], cand_vps[tk][3])
    # law low_support_flagged
    low_axis_support = min(eff_counts[0], eff_counts[1], eff_counts[2]) < min_axis_lines

    return {
        "status": "Ok",
        "f_over_h_q8": best["f_over_h_q8"],
        "k1_q8": best["k1_q8"],
        "k1_at_f_q8": (abs(best["k1_q8"]) * best["f_over_h_q8"] * best["f_over_h_q8"]) // Q16_SCALE,
        "r_vert": best["r_vert"],
        "r_h1": best["r_h1"],
        "r_h2": best["r_h2"],
        "horizon_abc": best["horizon_abc"],
        "vert_ambig": best["vert_ambig"],
        "low_axis_support": low_axis_support,
        "axis_counts": eff_counts,
        "src_kind": src_kind,
        "triplet_indices": best["triplet_indices"],
        "vert_idx": best["vert_idx"],
        "det_rh": best["det_rh"],
        "n_finite_pairs": best["n_finite_pairs"],
        "max_cos2_q16": best["max_cos2_q16"],
        "total_support": best["total_support"],
    }


def accept_k1_candidate_q8(
    res_k0: dict,
    res_kt: dict,
    straight_k0_q8: int,
    straight_err_q8: int,
    diag_over_h_q8: int,
    *,
    f_min_diag_q8: int = DEFAULT_F_MIN_DIAG_Q8,
    f_max_diag_q8: int = DEFAULT_F_MAX_DIAG_Q8,
    k1_improve_q8: int = DEFAULT_K1_IMPROVE_Q8,
    min_rescue_support: int = 9,
    max_k1_at_f_q8: int = DEFAULT_MAX_K1_AT_F_Q8,
) -> bool:
    """
    law k1_coupling_guard + v1.2 laws (k1_at_f_bound + no_warped_2vp_fake).
    """
    if res_kt.get("status") != "Ok":
        return False
    k1_q8 = res_kt.get("k1_q8", 0)
    if k1_q8 >= 0:
        return False
    k0_ok = res_k0.get("status") == "Ok"
    # law no_warped_2vp_fake
    if res_kt.get("src_kind", SRC_Q8_3VP) == SRC_PLANAR_2VP and not k0_ok:
        return False
    f_q8 = res_kt.get("f_over_h_q8", -1)
    # law k1_at_f_bound
    if not check_k1_at_f_bound_q8(k1_q8, f_q8, max_k1_at_f_q8):
        return False
    f_min_q8 = (f_min_diag_q8 * diag_over_h_q8) // Q8_SCALE
    f_max_q8 = (f_max_diag_q8 * diag_over_h_q8) // Q8_SCALE
    if f_q8 < f_min_q8 or f_q8 > f_max_q8:
        return False
    if straight_err_q8 + k1_improve_q8 > straight_k0_q8:
        return False
    if k0_ok:
        if res_kt["max_cos2_q16"] > res_k0["max_cos2_q16"]:
            return False
        return True
    return res_kt.get("total_support", 0) >= min_rescue_support
