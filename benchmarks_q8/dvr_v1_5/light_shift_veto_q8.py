#!/usr/bin/env python3
"""
Pure-integer DAY_COLOR light-shift veto using Census-8bit + 256-byte POPCNT_LUT.
AST-pure: 0 floats, 0 '/', 0 '//', 0 '%', no .bit_count().
"""

from __future__ import annotations
from typing import Sequence, Tuple

POPCNT_LUT = (
    0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
    1, 2, 2, 3, 2, 3, 3, 4, 2, 3, 3, 4, 3, 4, 4, 5,
    1, 2, 2, 3, 2, 3, 3, 4, 2, 3, 3, 4, 3, 4, 4, 5,
    2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 6,
    1, 2, 2, 3, 2, 3, 3, 4, 2, 3, 3, 4, 3, 4, 4, 5,
    2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 6,
    2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 6,
    3, 4, 4, 5, 4, 5, 5, 6, 4, 5, 5, 6, 5, 6, 6, 7,
    1, 2, 2, 3, 2, 3, 3, 4, 2, 3, 3, 4, 3, 4, 4, 5,
    2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 6,
    2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 6,
    3, 4, 4, 5, 4, 5, 5, 6, 4, 5, 5, 6, 5, 6, 6, 7,
    2, 3, 3, 4, 3, 4, 4, 5, 3, 4, 4, 5, 4, 5, 5, 6,
    3, 4, 4, 5, 4, 5, 5, 6, 4, 5, 5, 6, 5, 6, 6, 7,
    3, 4, 4, 5, 4, 5, 5, 6, 4, 5, 5, 6, 5, 6, 6, 7,
    4, 5, 5, 6, 5, 6, 6, 7, 5, 6, 6, 7, 6, 7, 7, 8,
)

DEFAULT_CXOR_THR_Q8 = 600
DEFAULT_BGE_THR_Q8 = 160
DEFAULT_MIN_TEX_CNT = 16


def census8_at_q8(y_buf: Sequence[int], x: int, y: int, w: int) -> int:
    """8-neighbor radius-2 Census bitmask around (x, y) with +2 luma hysteresis."""
    c = y_buf[y * w + x] + 2
    r0 = (y - 2) * w
    r1 = (y - 1) * w
    r2 = y * w
    r3 = (y + 1) * w
    r4 = (y + 2) * w
    code = 0
    if y_buf[r0 + x] > c:
        code |= 1
    if y_buf[r1 + x + 1] > c:
        code |= 2
    if y_buf[r2 + x + 2] > c:
        code |= 4
    if y_buf[r3 + x + 1] > c:
        code |= 8
    if y_buf[r4 + x] > c:
        code |= 16
    if y_buf[r3 + x - 1] > c:
        code |= 32
    if y_buf[r2 + x - 2] > c:
        code |= 64
    if y_buf[r1 + x - 1] > c:
        code |= 128
    return code


def day_light_shift_veto_q8(
    cur_y: Sequence[int],
    bg_y: Sequence[int],
    fg_mask: Sequence[int],
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    w: int,
    h: int,
    cxor_thr_q8: int = DEFAULT_CXOR_THR_Q8,
    bge_thr_q8: int = DEFAULT_BGE_THR_Q8,
    min_tex_cnt: int = DEFAULT_MIN_TEX_CNT,
) -> Tuple[bool, int, int, int]:
    """
    Division-free DAY_COLOR light-shift veto on 2x2 grid (step=2).
    Veto condition (with explicit guard cnt_tex >= min_tex_cnt):
      (cxor_sum << 8) < cnt_tex * cxor_thr_q8 and (bge_sum << 8) < cnt_tex * bge_thr_q8
    Returns (is_vetoed, cnt_tex, cxor_sum, bge_sum).
    """
    if w < 5 or h < 5 or x2 < x1 or y2 < y1:
        return False, 0, 0, 0
    x_lo = 2 if x1 < 2 else x1
    x_hi = (w - 3) if x2 > (w - 3) else x2
    y_lo = 2 if y1 < 2 else y1
    y_hi = (h - 3) if y2 > (h - 3) else y2

    cnt_tex = 0
    cxor_sum = 0
    bge_sum = 0
    py = y_lo
    while py <= y_hi:
        row_off = py * w
        px = x_lo
        while px <= x_hi:
            if fg_mask[row_off + px]:
                cb = census8_at_q8(bg_y, px, py, w)
                if POPCNT_LUT[cb] >= 2:
                    cc = census8_at_q8(cur_y, px, py, w)
                    cnt_tex += 1
                    cxor_sum += POPCNT_LUT[cc ^ cb]
                    if POPCNT_LUT[cc] <= 1:
                        bge_sum += 1
            px += 2
        py += 2

    if cnt_tex < min_tex_cnt:
        return False, cnt_tex, cxor_sum, bge_sum

    vetoed = ((cxor_sum << 8) < cnt_tex * cxor_thr_q8) and ((bge_sum << 8) < cnt_tex * bge_thr_q8)
    return vetoed, cnt_tex, cxor_sum, bge_sum
