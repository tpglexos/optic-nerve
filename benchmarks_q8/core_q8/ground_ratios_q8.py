#!/usr/bin/env python3
"""
ground_ratios_q8.py — Pure integer Q8/Q16 single-view metrology & ground-plane projection core.

module ground_ratios_q8 @pure @total {
  unit px, cam_h, ground_u = 1
  type Q8<U> = fixed<i32, scale=256, unit=U>
  param occl_margin_q8 : Q8<ratio> = 248   // y2 >= 0.97 * H -> feet_occluded=true
  param eps_den        : i64 = 16          // near-zero denominator guard
  param min_person_q8  : Q8<cam_h> = 26    // ~0.10 * Z_c
  param max_person_q8  : Q8<cam_h> = 384   // ~1.50 * Z_c
  param f_cond_min_zz  : i64 = 64          // frontal 1-VP ill-conditioning guard
  budget { float: forbid_in_core, div: forbid_in_core, alloc: 0_per_event }
}

Explicit Python / Q8 boundary:
  - Outside this module: video decoding, k1 undistortion, detector/tracker (v1.3.0 / GT),
    and cosmetic metric scaling ONLY inside scoring.
  - Inside this module: 0 floats, 0 '/', 0 sqrt, 0 external imports.
  - Audited integer floor division ('//') is strictly limited to bounded helpers listed in AST check.
"""
from __future__ import annotations

Q8_SCALE = 256
I64_MAX = (1 << 63) - 1
I64_SAFE_BOUND = 1 << 30

DEFAULT_OCCL_MARGIN_Q8 = 248    # 248 / 256 = 0.96875 (~0.97)
DEFAULT_EPS_DEN = 16
DEFAULT_MIN_PERSON_Q8 = 26      # ~0.10 * Z_c
DEFAULT_MAX_PERSON_Q8 = 384     # ~1.50 * Z_c
DEFAULT_F_COND_MIN_ZZ = 64


def _div_round_i64(num: int, den: int) -> int:
    """Audited integer half-away-from-zero division (den != 0)."""
    if den < 0:
        num = -num
        den = -den
    if num >= 0:
        return (num + (den >> 1)) // den
    return -((-num + (den >> 1)) // den)


def _dot3_i64(a: tuple[int, int, int], b: tuple[int, int, int]) -> int:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross3_i64(a: tuple[int, int, int], b: tuple[int, int, int]) -> tuple[int, int, int]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _project_ground_q8(
    foot_xy: tuple[int, int],
    H_img_to_gnd: tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]],
    eps_den: int,
) -> tuple[bool, tuple[int, int] | None, str]:
    """
    Project integer pixel foot (bx, by, 1) via scaled homography H to Q8<ground_u>.
    law ground_front_only: reject if W <= eps_den (behind camera / on horizon).
    """
    bx, by = foot_xy
    xg = H_img_to_gnd[0][0] * bx + H_img_to_gnd[0][1] * by + H_img_to_gnd[0][2]
    yg = H_img_to_gnd[1][0] * bx + H_img_to_gnd[1][1] * by + H_img_to_gnd[1][2]
    wg = H_img_to_gnd[2][0] * bx + H_img_to_gnd[2][1] * by + H_img_to_gnd[2][2]
    if wg <= eps_den:
        return False, None, "ground_point_behind_camera_or_horizon"
    # Scale numerator by Q8_SCALE and round via audited integer division
    u_q8 = _div_round_i64(xg * Q8_SCALE, wg)
    v_q8 = _div_round_i64(yg * Q8_SCALE, wg)
    if abs(u_q8) > I64_SAFE_BOUND or abs(v_q8) > I64_SAFE_BOUND:
        return False, None, "ground_coord_overflow"
    return True, (u_q8, v_q8), ""


def _height_ratio_q8_from_cross_ratio(
    top_xy: tuple[int, int],
    foot_xy: tuple[int, int],
    vp_vert_h: tuple[int, int, int],
    horizon_abc: tuple[int, int, int],
    eps_den: int,
) -> tuple[bool, int, str]:
    """
    Pure integer single-view metrology (Criminisi et al. cross-ratio in units of camera height Z_c):
      Given:
        b = (bx, by, 1)  foot on ground plane
        t = (tx, ty, 1)  head vertically above b
        v = (vx, vy, vz) vertical vanishing point (|.| <= 4096; vz == 0 level camera)
        l = (a, b_l, c)  horizon line l . x == 0 (signed so ground is below horizon)

      Let i be the intersection of the vertical line (b x v) with horizon l:
        i = (b x v) x l
      For any point p on the vertical line, the projective height ratio h_p / Z_c is:
        (l . b) * ||t - v||   ...  simplified WITHOUT sqrt using exact signed homogeneous cross-ratio:
      In exact projective algebra (Criminisi Eq. 4, invariant to projective scale & vz == 0!):
        Let d_b = l . b,  d_t = l . t,  d_v = l . v
        h_p / Z_c = 1 - (d_t * (v_w - b_w)) / ...  even cleaner:
        For finite v (vz != 0):
          h_p / Z_c = (d_b - d_t) * vz / (d_b * vz - d_t * vz_? )
        Wait — derive EXACT projective formula for ANY vz (including vz == 0!):
          Let b = (bx, by, 1),  t = (tx, ty, 1),  v = (vx, vy, vz),  l = (a, bl, c).
          Because t lies on the line through b and v, write:
            t = alpha * b + beta * v   (in homogeneous coords)
          Then the 3rd coordinate gives: 1 = alpha + beta * vz.
          The horizon intersection is the point i = alpha_i * b + beta_i * v with l . i = 0:
            alpha_i * (l . b) + beta_i * (l . v) = 0  =>  i = (l . v) * b - (l . b) * v.
          Since cross-ratio (b, i; t, v) = h_p / Z_c:
            - When t == b: height = 0
            - When l . t == 0 (t == i): height = 1 * Z_c
            - When t == v: height = infinity!
          Let's plug t = alpha * b + beta * v into the 1D projective parameter u = beta / alpha:
            - b has u_b = 0
            - i has u_i = -(l . b) / (l . v)
            - t has u_t = beta / alpha
            - v has u_v = infinity
          Therefore the cross-ratio is EXACTLY:
            h_p / Z_c = (u_t - u_b) / (u_i - u_b) = u_t / u_i
                      = -(beta * (l . v)) / (alpha * (l . b))!
          And from t_coord = alpha * b_coord + beta * v_coord, solve (alpha, beta) via ANY
          coordinate using exact determinant with b x v -> specifically cross product!
          For 2D point p, the 1D coordinate along vertical ray b -> v gives:
            Let w = (t - b) and u_dir = v - vz * b (pure image-space direction from b to v!)
            Actually even simpler:
              Take l . t = alpha * (l . b) + beta * (l . v)
              => beta * (l . v) = (l . t) - alpha * (l . b)
              Substitute into h_p / Z_c = -beta * (l . v) / (alpha * (l . b)):
              h_p / Z_c = 1 - (l . t) / (alpha * (l . b))!
            And what is alpha from t = alpha * b + beta * v?
              Take cross product with v:  t x v = alpha * (b x v)!
              Take dot with (b x v) or pick largest component k of (b x v):
                alpha = (t x v)_k / (b x v)_k!
            Substitute directly (ONE single integer fraction, NO sqrt, EXACT for vz == 0 AND vz != 0!):
              Wait: for vz == 0 (level camera, vertical lines parallel, v = (0, vy, 0)):
                (b x v) = (-vy, 0, bx * vy)
                (t x v) = (-vy, 0, tx * vy)
                alpha = (-vy) / (-vy) = 1!
                => h_p / Z_c = 1 - (l . t) / (l . b) = (l . b - l . t) / (l . b)
                             = (b_y - t_y) / (b_y - i_y)!!  EXACT MATCH TO CONTRACT!!
              And for t == b: (t x v) == (b x v) => alpha = 1, l . t == l . b => h_p / Z_c = 0!!
              And for l . t == 0: h_p / Z_c = 1 - 0 = 1 (256 Q8)!!
              And for t == v: (t x v) == 0 => alpha = 0 => DEN == 0 -> Err(Degenerate)!!
    """
    bx, by = foot_xy
    tx, ty = top_xy
    if tx == bx and ty == by:
        return True, 0, ""

    b_h = (bx, by, 1)
    # When camera is tilted and person is off-center horizontally, an axis-aligned bbox
    # gives head row y1 = ty while the true head point lies on the vertical ray (b x v)
    # intersected with the horizontal line y = ty:
    #   line_bv = b x v = (lx, ly, lz);  line_y = (0, 1, -ty)
    #   t_proj_h = line_bv x line_y = (-ly*ty - lz, lx*ty, lx)
    if vp_vert_h[2] != 0:
        bv_line = _cross3_i64(b_h, vp_vert_h)
        if abs(bv_line[0]) > eps_den:
            tx_num = -(bv_line[1] * ty + bv_line[2])
            tx_den = bv_line[0]
            tx = _div_round_i64(tx_num, tx_den)

    t_h = (tx, ty, 1)
    lb = _dot3_i64(horizon_abc, b_h)
    lt = _dot3_i64(horizon_abc, t_h)
    lv = _dot3_i64(horizon_abc, vp_vert_h)

    # Check foot is strictly below horizon (positive side matching horizon_abc convention)
    # Normalize orientation by sign of l . v (vertical VP is orthogonal to horizon, wait:
    # if camera looks slightly down, ground points b lie on the side OPPOSITE the zenith or same as +Y nadir).
    # We use the sign of (b_y - i_y) convention via lb * (lb - lt) > 0:
    if abs(lb) <= eps_den:
        return False, 0, "foot_on_horizon"

    # Special fast exact path for level camera (vz == 0, parallel verticals)
    if vp_vert_h[2] == 0:
        num = (lb - lt) * Q8_SCALE
        h_q8 = _div_round_i64(num, lb)
        if h_q8 < 0:
            return False, 0, "foot_above_horizon"
        return True, h_q8, ""

    # Exact projective cross-ratio using t = alpha * b + beta * v:
    #   alpha = (t x v)_k / (b x v)_k, choosing k = argmax |(b x v)_k| for max numerical stability!
    # Wait: use exact integer cross-products along the dominant component of b x v!
    # Then:
    #   num_alpha = (t x v)_k
    #   den_alpha = (b x v)_k
    #   h_p / Z_c = 1 - lt / (alpha * lb)
    #             = (num_alpha * lb - lt * den_alpha) / (num_alpha * lb)
    bv = _cross3_i64(b_h, vp_vert_h)
    tv = _cross3_i64(t_h, vp_vert_h)
    # Pick component with largest |bv|
    k = 0
    if abs(bv[1]) > abs(bv[k]):
        k = 1
    if abs(bv[2]) > abs(bv[k]):
        k = 2
    den_alpha = bv[k]
    num_alpha = tv[k]
    if abs(den_alpha) <= eps_den:
        return False, 0, "foot_at_vertical_vp"
    # Check head is not at/beyond vertical VP (sign flip relative to den_alpha)
    if num_alpha == 0 or (num_alpha > 0 and den_alpha < 0) or (num_alpha < 0 and den_alpha > 0):
        return False, 0, "head_at_or_beyond_vertical_vp"
    # Also guard close proximity of head to vertical VP: |num_alpha| must exceed eps_den
    if abs(num_alpha) * 16 < abs(den_alpha):
        return False, 0, "head_too_close_to_vertical_vp"

    # Wait: what if `lb` has negative sign (horizon normal flipped)? Ratio (num_alpha * lb - lt * den_alpha) / (num_alpha * lb)
    # is invariant to flipping horizon_abc -> -horizon_abc!
    # Check that ground foot is on the nadir/below-horizon side when horizon orientation is passed via lb * lv check:
    # Specifically, for a standing person between ground and sky, the foot b is BELOW horizon (same side as nadir).
    # In exact projective terms, if the horizon separates b and t, lt * lb < 0 (meaning head is above horizon -> h > Z_c, VALID!).
    # Wait: if head is BELOW horizon (0 < h < Z_c), lt * lb > 0 AND |lt * den_alpha| < |num_alpha * lb|.
    # What if foot b is ABOVE horizon (so b lies in the sky side)? Since we pass arbitrary sign of l_inf,
    # check sign relative to vp_vert_h:
    #   For a pinhole camera looking down (vz > 0, vy > 0 -> nadir), `lb` and `lv` share sign when b is below horizon!
    #   Let's double-check: l = rv = (0, cos p, -sin p), nadir = rv, so l . rv = +1 > 0.
    #   At horizon, l . i = 0. Below horizon (y > y_hor), l . b > 0!
    #   Wait: if user passes l_inf with opposite sign, lv = l . v < 0, and lb < 0 => lb * lv > 0 STILL holds!
    #   Wait: if camera looks UP (vp_vert is zenith, vy < 0), then nadir is -v, so we only enforce `lb` vs `lv`
    #   when lv != 0 and vp_vert is oriented downward (vy * vz >= 0).
    if vp_vert_h[1] * vp_vert_h[2] > 0 and lv != 0:
        if (lb > 0 and lv < 0) or (lb < 0 and lv > 0):
            return False, 0, "foot_above_horizon"

    # Notice: for tiny |num_alpha * lb| relative to den, guard against division overflow
    denom = num_alpha * lb
    numer = denom - lt * den_alpha
    if abs(denom) <= eps_den:
        return False, 0, "cross_ratio_denom_near_zero"

    # Exact ratio in Q8<cam_h> via single integer division
    h_q8 = _div_round_i64(numer * Q8_SCALE, denom)
    if h_q8 < 0:
        return False, 0, "negative_height_ratio"
    return True, h_q8, ""


def compute_ground_ratios_q8(
    bbox_px: tuple[int, int, int, int],
    img_wh: tuple[int, int],
    vp_vert_h: tuple[int, int, int],
    horizon_abc: tuple[int, int, int],
    *,
    H_img_to_gnd: tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]] | None = None,
    occl_margin_q8: int = DEFAULT_OCCL_MARGIN_Q8,
    eps_den: int = DEFAULT_EPS_DEN,
    min_person_q8: int = DEFAULT_MIN_PERSON_Q8,
    max_person_q8: int = DEFAULT_MAX_PERSON_Q8,
    f_cond_min_zz: int = DEFAULT_F_COND_MIN_ZZ,
) -> dict:
    """
    Pure total integer single-view ground-plane & height-ratio estimator.
    """
    w, h = img_wh
    x1, y1, x2, y2 = bbox_px
    if w <= 0 or h <= 0:
        return {"status": "Err", "error": "Degenerate", "reason": "invalid_image_wh"}
    if x2 < x1 or y2 < y1:
        return {"status": "Err", "error": "Degenerate", "reason": "invalid_bbox"}

    # Check bounded inputs for law no_i64_overflow
    if abs(vp_vert_h[0]) > 4096 or abs(vp_vert_h[1]) > 4096 or abs(vp_vert_h[2]) > 4096:
        return {"status": "Err", "error": "Degenerate", "reason": "vp_vert_overflow_bound"}

    bx = (x1 + x2) >> 1
    by = y2
    tx = bx
    ty = y1

    # law feet_occl_flag
    feet_occluded = (y2 * Q8_SCALE) >= (occl_margin_q8 * h)

    # Frontal 1-VP conditioning flag (note: vz == 0 is exact level camera, NOT ill-conditioned;
    # 0 < |vz| < f_cond_min_zz signals nearly-infinite VP where focal recovery is ill-conditioned)
    f_ill_conditioned = (vp_vert_h[2] != 0) and (abs(vp_vert_h[2]) < f_cond_min_zz)

    ok_h, height_q8, err_h = _height_ratio_q8_from_cross_ratio(
        (tx, ty), (bx, by), vp_vert_h, horizon_abc, eps_den
    )
    if not ok_h:
        return {"status": "Err", "error": "Degenerate", "reason": err_h}

    # Exact zero height allowed only when t == b (law cross_ratio_limits)
    if tx == bx and ty == by:
        height_q8 = 0
    else:
        if height_q8 < min_person_q8:
            return {"status": "Err", "error": "Degenerate", "reason": "person_height_below_min"}
        if height_q8 > max_person_q8:
            return {"status": "Err", "error": "Degenerate", "reason": "person_height_above_max"}

    foot_gnd_q8: tuple[int, int] | None = None
    if H_img_to_gnd is not None:
        ok_g, fg, err_g = _project_ground_q8((bx, by), H_img_to_gnd, eps_den)
        if not ok_g:
            return {"status": "Err", "error": "Degenerate", "reason": err_g}
        foot_gnd_q8 = fg

    return {
        "status": "Ok",
        "foot_gnd_q8": foot_gnd_q8,
        "height_cam_q8": height_q8,
        "feet_occluded": feet_occluded,
        "f_ill_conditioned": f_ill_conditioned,
    }
