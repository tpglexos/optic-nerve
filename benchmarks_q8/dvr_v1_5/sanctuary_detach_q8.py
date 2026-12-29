#!/usr/bin/env python3
"""
Pure-integer DAY_COLOR exterior contact-shadow peel (peel3 without holefill).
AST-pure: 0 floats, 0 '/', 0 '//', 0 '%'.
"""

from __future__ import annotations
from typing import List, Sequence, Tuple


def is_shadow_pixel_rgb_q8(
    cur_r: int,
    cur_g: int,
    cur_b: int,
    bg_r: int,
    bg_g: int,
    bg_b: int,
    k_lo: int = 112,
    k_hi: int = 236,
    tol_q8: int = 36,
) -> bool:
    """Division-free RGB shadow chromaticity + luma-ratio check in Q8."""
    cur_y4 = cur_r + (cur_g << 1) + cur_b
    bg_y4 = bg_r + (bg_g << 1) + bg_b
    if bg_y4 < 64:
        return False
    cy_256 = cur_y4 << 8
    if cy_256 < bg_y4 * k_lo or cy_256 > bg_y4 * k_hi:
        return False

    cg = cur_g if cur_g >= 16 else 16
    bg = bg_g if bg_g >= 16 else 16
    cr = cur_r if cur_r >= 16 else 16
    br = bg_r if bg_r >= 16 else 16

    d_rg = cur_r * bg_g - bg_r * cur_g
    if d_rg < 0:
        d_rg = -d_rg
    if (d_rg << 8) > tol_q8 * cg * bg:
        return False

    d_bg = cur_b * bg_g - bg_b * cur_g
    if d_bg < 0:
        d_bg = -d_bg
    if (d_bg << 8) > tol_q8 * cg * bg:
        return False

    d_rb = cur_r * bg_b - bg_r * cur_b
    if d_rb < 0:
        d_rb = -d_rb
    cb = cur_b if cur_b >= 16 else 16
    bb = bg_b if bg_b >= 16 else 16
    if (d_rb << 8) > tol_q8 * cr * bb and (d_rb << 8) > tol_q8 * cb * br:
        return False
    return True


def sanctuary_detach_peel3_grid_q8(
    cur_rgb: Sequence[int],
    bg_rgb: Sequence[int],
    fg_mask: Sequence[int],
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    width: int,
    height: int,
    k_lo: int = 112,
    k_hi: int = 236,
    tol_q8: int = 36,
    peel_iters: int = 3,
) -> Tuple[List[int], List[int], int, int, int]:
    """
    2x2 subsampled exterior contact-shadow peel + conditional thin-bridge opening (no holefill).
    Returns (fg_g, peeled_g, gx, gy, sh_cnt).
    """
    x1 = 0 if x1 < 0 else x1
    y1 = 0 if y1 < 0 else y1
    x2 = (width - 1) if x2 >= width else x2
    y2 = (height - 1) if y2 >= height else y2
    if x2 < x1 or y2 < y1:
        return [], [], 0, 0, 0
    gx = 0
    px = x1
    while px <= x2:
        gx += 1
        px += 2
    gy = 0
    py = y1
    while py <= y2:
        gy += 1
        py += 2

    n_grid = gx * gy
    fg_g = [0] * n_grid
    sh_cand_g = [0] * n_grid
    weak_g = [0] * n_grid

    ry = 0
    py = y1
    while ry < gy:
        row_off = py * width
        g_off = ry * gx
        rx = 0
        px = x1
        while rx < gx:
            idx = row_off + px
            if fg_mask[idx] > 0:
                ro = idx + idx + idx
                cy4 = cur_rgb[ro] + (cur_rgb[ro + 1] << 1) + cur_rgb[ro + 2]
                by4 = bg_rgb[ro] + (bg_rgb[ro + 1] << 1) + bg_rgb[ro + 2]
                dy4 = cy4 - by4
                if dy4 < 0:
                    dy4 = -dy4
                fg_g[g_off + rx] = 1
                if is_shadow_pixel_rgb_q8(
                    cur_rgb[ro], cur_rgb[ro + 1], cur_rgb[ro + 2],
                    bg_rgb[ro], bg_rgb[ro + 1], bg_rgb[ro + 2],
                    k_lo=k_lo, k_hi=k_hi, tol_q8=tol_q8,
                ):
                    sh_cand_g[g_off + rx] = 1
                if dy4 < 112:
                    weak_g[g_off + rx] = 1
            rx += 1
            px += 2
        ry += 1
        py += 2

    peeled_g = [0] * n_grid
    sh_cnt = 0
    it = 0
    while it < peel_iters:
        to_peel = []
        ry = 0
        while ry < gy:
            g_off = ry * gx
            rx = 0
            while rx < gx:
                gi = g_off + rx
                if fg_g[gi] == 1 and sh_cand_g[gi] == 1:
                    ext = (rx == 0 or rx == gx - 1 or ry == 0 or ry == gy - 1)
                    if not ext:
                        if fg_g[gi - 1] == 0 or fg_g[gi + 1] == 0 or fg_g[gi - gx] == 0 or fg_g[gi + gx] == 0:
                            ext = True
                    if ext:
                        to_peel.append(gi)
                rx += 1
            ry += 1
        if not to_peel:
            break
        for gi in to_peel:
            fg_g[gi] = 0
            peeled_g[gi] = 1
            sh_cnt += 1
        it += 1

    cut_list = []
    ry = 1
    while ry < gy - 1:
        g_off = ry * gx
        rx = 1
        while rx < gx - 1:
            gi = g_off + rx
            if fg_g[gi] == 1 and weak_g[gi] == 1:
                nb = fg_g[gi - 1] + fg_g[gi + 1] + fg_g[gi - gx] + fg_g[gi + gx]
                if nb < 2:
                    cut_list.append(gi)
            rx += 1
        ry += 1
    for gi in cut_list:
        fg_g[gi] = 0
        peeled_g[gi] = 1
        sh_cnt += 1

    return fg_g, peeled_g, gx, gy, sh_cnt


def sanctuary_detach_peel3_mask_q8(
    cur_rgb: Sequence[int],
    bg_rgb: Sequence[int],
    fg_mask: Sequence[int],
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    width: int,
    height: int,
    k_lo: int = 112,
    k_hi: int = 236,
    tol_q8: int = 36,
    peel_iters: int = 3,
) -> Tuple[bytearray, Tuple[int, int, int, int], int]:
    """
    Apply peel3 on 2x2 grid and project back to full-resolution bbox mask.
    Returns (clean_mask, (nx1, ny1, nx2, ny2), clean_fg).
    """
    x1 = 0 if x1 < 0 else x1
    y1 = 0 if y1 < 0 else y1
    x2 = (width - 1) if x2 >= width else x2
    y2 = (height - 1) if y2 >= height else y2
    if x2 < x1 or y2 < y1:
        return bytearray(fg_mask), (0, 0, 0, 0), 0
    fg_g, _, gx, gy, _ = sanctuary_detach_peel3_grid_q8(
        cur_rgb, bg_rgb, fg_mask, x1, y1, x2, y2, width, height,
        k_lo=k_lo, k_hi=k_hi, tol_q8=tol_q8, peel_iters=peel_iters,
    )
    cl_m = bytearray(len(fg_mask))
    nx1, ny1, nx2, ny2 = width, height, -1, -1
    cl_fg = 0
    y = y1
    while y <= y2:
        row = y * width
        gy_i = (y - y1) >> 1
        if gy_i >= gy:
            gy_i = gy - 1
        g_row = gy_i * gx
        x = x1
        while x <= x2:
            idx = row + x
            if fg_mask[idx]:
                gx_i = (x - x1) >> 1
                if gx_i >= gx:
                    gx_i = gx - 1
                if fg_g[g_row + gx_i]:
                    cl_m[idx] = 1
                    cl_fg += 1
                    if x < nx1:
                        nx1 = x
                    if x > nx2:
                        nx2 = x
                    if y < ny1:
                        ny1 = y
                    if y > ny2:
                        ny2 = y
            x += 1
        y += 1
    if cl_fg == 0:
        return bytearray(fg_mask), (x1, y1, x2, y2), 0
    return cl_m, (nx1, ny1, nx2, ny2), cl_fg
