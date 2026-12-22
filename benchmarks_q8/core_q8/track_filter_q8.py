#!/usr/bin/env python3
"""
track_filter_q8.py — Pure integer Q8 track quality & occlusion-jump filter.

module track_filter_q8 @pure @total {
  unit px, cam_h, ground_u, frames = 1
  type Q8<U> = fixed<i32, scale=256, unit=U>

  // Pure integer core: 0 floats, 0 '/', 0 sqrt, 0 external imports.
  // Audited integer floor division ('//') ONLY inside bounded helpers listed by AST check.
  param side_margin_q8 : Q8<ratio> = 5   // ~2% width (W=360 -> ~7 px)
  param min_hist_n     : i32       = 2   // min clean obs to judge height jump
  param h_jump_rel_q8  : Q8<ratio> = 31  // ~12% relative deviation vs recent median
  param max_step_q8    : i64       = 20  // max allowed ground step per frame
  budget { float: forbid_in_core, div: forbid_in_core, alloc: 0_per_event }
}
"""
from __future__ import annotations

Q8_SCALE = 256
I64_SAFE_COORD = 1 << 29  # dx^2 + dy^2 <= 2 * (2^30)^2 = 2^61 < i64 max (2^63 - 1)

DEFAULT_SIDE_MARGIN_Q8 = 5    # 5 / 256 = 0.0195 (~2% width)
DEFAULT_MIN_HIST_N = 2
DEFAULT_H_JUMP_REL_Q8 = 31    # 31 / 256 = 0.1211 (~12%)
DEFAULT_MAX_STEP_Q8 = 20


def _median_q8(vals: list[int]) -> int:
    """Audited integer median (uses bit-shift '>> 1', zero '/' or '//')."""
    s = sorted(vals)
    n = len(s)
    mid = n >> 1
    if (n & 1) == 1:
        return s[mid]
    return (s[mid - 1] + s[mid]) >> 1


def filter_track_obs_q8(
    bbox_px: tuple[int, int, int, int],
    img_wh: tuple[int, int],
    height_cam_q8: int,
    foot_gnd_q8: tuple[int, int],
    feet_occluded: bool,
    prev_heights_q8: list[int],
    prev_foot_gnd: tuple[int, int] | None,
    dt_frames: int,
    *,
    side_margin_q8: int = DEFAULT_SIDE_MARGIN_Q8,
    min_hist_n: int = DEFAULT_MIN_HIST_N,
    h_jump_rel_q8: int = DEFAULT_H_JUMP_REL_Q8,
    max_step_q8: int = DEFAULT_MAX_STEP_Q8,
) -> dict:
    """
    Pure total integer downstream filter over `ground_ratios_q8` outputs.
    Operates strictly on integers (0 float, 0 '/', 0 '//', 0 sqrt, 0 external imports).
    """
    w, _h = img_wh
    x1, _y1, x2, _y2 = bbox_px
    eff_dt = dt_frames if dt_frames >= 1 else 1

    # law side_crop_exact
    side_border_crop = (
        (x1 * Q8_SCALE <= side_margin_q8 * w)
        or (x2 * Q8_SCALE >= (Q8_SCALE - side_margin_q8) * w)
    )

    # Recent height median from clean history (<= 5 obs)
    hist = prev_heights_q8[-5:] if len(prev_heights_q8) > 5 else prev_heights_q8
    height_jump = False
    h_med_q8: int | None = None
    if len(hist) >= min_hist_n:
        h_med_q8 = _median_q8(hist)
        if h_med_q8 > 0:
            # Cross-multiplied relative height check (zero division!)
            dh = height_cam_q8 - h_med_q8
            if dh < 0:
                dh = -dh
            height_jump = (dh * Q8_SCALE) > (h_jump_rel_q8 * h_med_q8)
        elif height_cam_q8 != h_med_q8:
            height_jump = True
    elif len(hist) > 0:
        h_med_q8 = _median_q8(hist)

    # Ground-plane displacement spike check (dx^2 + dy^2 <= (max_step * dt)^2)
    gnd_jump = False
    if prev_foot_gnd is not None:
        dx = foot_gnd_q8[0] - prev_foot_gnd[0]
        dy = foot_gnd_q8[1] - prev_foot_gnd[1]
        # law no_i64_overflow: guard before squaring
        if abs(dx) > I64_SAFE_COORD or abs(dy) > I64_SAFE_COORD:
            gnd_jump = True
        else:
            step_lim = max_step_q8 * eff_dt
            if step_lim < 0 or step_lim > I64_SAFE_COORD:
                gnd_jump = False
            else:
                gnd_jump = (dx * dx + dy * dy) > (step_lim * step_lim)

    # law single_spike_catch
    occlusion_jump = height_jump or gnd_jump
    clean_for_stats = not (feet_occluded or side_border_crop or occlusion_jump)
    # law jump_no_poison: never update clean history on occlusion_jump or any unflagged issue
    update_history = clean_for_stats

    return {
        "side_border_crop": side_border_crop,
        "occlusion_jump": occlusion_jump,
        "height_jump": height_jump,
        "gnd_jump": gnd_jump,
        "clean_for_stats": clean_for_stats,
        "update_history": update_history,
        "h_med_q8": h_med_q8,
    }
