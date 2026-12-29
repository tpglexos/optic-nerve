#!/usr/bin/env python3
"""
render_v15_real_showcase.py — Clean raw-source before-vs-after GIFs for Optic Nerve v1.5.0
using `vtest.avi` (raw AVI excluded from repo) + architecture badge update.

Exports:
  1. benchmarks_q8/media/v15_vtest_shadow_light_veto.gif
  2. benchmarks_q8/media/v15_vtest_1fps_track_gate.gif
  3. benchmarks_q8/media/v15_architecture_overview.png (badge fix)
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List, Tuple

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DVR_V15_DIR = REPO_ROOT / "benchmarks_q8" / "dvr_v1_5"
SOLVERS_DIR = REPO_ROOT / "benchmarks_q8" / "solvers"
MEDIA_DIR = REPO_ROOT / "benchmarks_q8" / "media"

for _p in (str(DVR_V15_DIR), str(SOLVERS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dvr_track_gate_1fps_q8 import CausalTracker1FpsQ8
from light_shift_veto_q8 import day_light_shift_veto_q8
from run_v15_open_assets_audit import (
    compute_temporal_median_bg,
    decode_video_window_rgb,
    probe_bg_and_ccs,
    rgb_to_y,
)
from sanctuary_detach_q8 import sanctuary_detach_peel3_mask_q8
from stage15_dvr_prefilter_q8 import detect_is_ir_q8
from stage15_v2_dvr_q8 import CcBoxQ8, HotZoneGrid20x12Q8, cc_merge_boxes_q8

BG = (13, 17, 23)
PANEL = (22, 27, 34)
PANEL_ALT = (30, 36, 44)
BORDER = (48, 54, 61)
TXT = (230, 237, 243)
MUTED = (139, 148, 158)
BLUE = (88, 166, 255)
GREEN = (63, 185, 80)
AMBER = (240, 136, 62)
RED = (248, 81, 73)


def _load_font(size: int, mono: bool = False) -> ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        ]
        if mono
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for p in candidates:
        if os.path.isfile(p):
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


FONT_TITLE = _load_font(15)
FONT_SUB = _load_font(12)
FONT_LABEL = _load_font(11, mono=True)
FONT_SMALL = _load_font(10, mono=True)


def draw_header(draw: ImageDraw.ImageDraw, width: int, title: str, subtitle: str, badge: str) -> None:
    draw.rectangle([0, 0, width, 52], fill=PANEL)
    draw.line([0, 52, width, 52], fill=BORDER, width=1)
    draw.text((16, 8), title, fill=TXT, font=FONT_TITLE)
    draw.text((16, 30), subtitle, fill=MUTED, font=FONT_SUB)
    bw = draw.textbbox((0, 0), badge, font=FONT_SMALL)[2] + 14
    draw.rounded_rectangle([width - bw - 16, 13, width - 16, 37], radius=5, fill=PANEL_ALT, outline=BLUE, width=1)
    draw.text((width - bw - 9, 18), badge, fill=BLUE, font=FONT_SMALL)


def update_architecture_badge(png_path: Path) -> None:
    """Replace the synthetic badge on v15_architecture_overview.png with ARCHITECTURE & LICENSE MAP."""
    if not png_path.is_file():
        return
    im = Image.open(png_path).convert("RGB")
    dr = ImageDraw.Draw(im)
    W = im.size[0]
    # Clear old badge area on top-right header
    dr.rectangle([W - 290, 6, W - 8, 48], fill=PANEL)
    badge = "ARCHITECTURE & LICENSE MAP"
    bw = dr.textbbox((0, 0), badge, font=FONT_SMALL)[2] + 16
    dr.rounded_rectangle([W - bw - 18, 14, W - 18, 38], radius=5, fill=PANEL_ALT, outline=BLUE, width=1)
    dr.text((W - bw - 10, 19), badge, fill=BLUE, font=FONT_SMALL)
    im.save(png_path, optimize=True)


def _place_pill(
    dr: ImageDraw.ImageDraw,
    placed: List[Tuple[int, int, int, int]],
    rx: int,
    ry: int,
    pw: int,
    ph: int,
    bx1: int,
    by1: int,
    tag: str,
    col: Tuple[int, int, int],
) -> None:
    tb = dr.textbbox((0, 0), tag, font=FONT_SMALL)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    w_box, h_box = tw + 6, th + 4
    base_x = min(rx + pw - w_box - 2, max(rx + 2, bx1))
    base_y = max(ry + 2, by1 - h_box - 2)

    # Try vertical offsets to avoid colliding with already-placed pills
    chosen_x, chosen_y = base_x, base_y
    for dy in (0, -h_box - 2, h_box + 2, -2 * (h_box + 2), 2 * (h_box + 2), -3 * (h_box + 2), 3 * (h_box + 2)):
        cy = min(ry + ph - h_box - 2, max(ry + 2, base_y + dy))
        rect = (base_x, cy, base_x + w_box, cy + h_box)
        if not any(
            not (rect[2] < p[0] or rect[0] > p[2] or rect[3] < p[1] or rect[1] > p[3])
            for p in placed
        ):
            chosen_x, chosen_y = base_x, cy
            break
    placed.append((chosen_x, chosen_y, chosen_x + w_box, chosen_y + h_box))
    dr.rectangle([chosen_x, chosen_y, chosen_x + w_box, chosen_y + h_box], fill=BG, outline=col, width=1)
    dr.text((chosen_x + 3, chosen_y + 1), tag, fill=col, font=FONT_SMALL)


def render_vtest_shadow_gif(video_path: Path, out_path: Path) -> int:
    """Hero #1: 3-panel live view on vtest.avi (25.0s - 49.0s, pedestrians + cast shadows)."""
    W, H = 640, 360
    all_frames = decode_video_window_rgb(video_path, 0.0, None, None, W, H, stride=1)
    bg_rgb = compute_temporal_median_bg(all_frames, n_samples=15)
    bg_y = rgb_to_y(bytes(bg_rgb), W, H)

    CW, CH = 960, 420
    PW, PH = 352, 198
    Y_TOP = 68
    MIN_DISP_AREA = 120

    def sx(x: int) -> int:
        return (x * PW) // W

    def sy(y: int) -> int:
        return (y * PH) // H

    gif_frames: List[Image.Image] = []
    cxor_hist: List[int] = []
    peak_idx, peak_boxes = 0, -1

    # Window 25.0s - 49.0s (frames 250..490 @ 10 fps), stride 4 -> 60 frames
    for f_idx in range(250, min(490, len(all_frames)), 4):
        rgb = all_frames[f_idx]
        cur_y = rgb_to_y(rgb, W, H)
        fg_mask, raw_ccs = probe_bg_and_ccs(rgb, bg_rgb, W, H, update_bg=False)
        is_ir = detect_is_ir_q8(rgb, W, H, stride_step=16)

        remaining = list(raw_ccs)
        merged_boxes: List[CcBoxQ8] = []
        while remaining:
            mbox, _, used = cc_merge_boxes_q8(remaining)
            merged_boxes.append(mbox)
            used_set = set(used)
            remaining = [b for idx_b, b in enumerate(remaining) if idx_b not in used_set]

        disp_boxes = [b for b in merged_boxes if b.fg_area >= MIN_DISP_AREA][:8]
        box_stats = []
        peeled_total_mask = bytearray(W * H)
        peeled_px_frame = 0

        for idx_b, mb in enumerate(disp_boxes):
            vetoed, cnt_tex, cxor_sum, bge_sum = day_light_shift_veto_q8(
                cur_y, bg_y, fg_mask, mb.x1, mb.y1, mb.x2, mb.y2, W, H
            )
            cx_q8 = (cxor_sum << 8) // cnt_tex if cnt_tex > 0 else 0
            bg_q8 = (bge_sum << 8) // cnt_tex if cnt_tex > 0 else 0
            box_stats.append((idx_b + 1, mb, vetoed, cnt_tex, cx_q8, bg_q8))

            cl_m, _, cl_fg = sanctuary_detach_peel3_mask_q8(
                rgb, bg_rgb, fg_mask, mb.x1, mb.y1, mb.x2, mb.y2, W, H, peel_iters=3
            )
            in_box = 0
            for yy in range(max(0, mb.y1), min(H, mb.y2 + 1)):
                ro = yy * W
                for xx in range(max(0, mb.x1), min(W, mb.x2 + 1)):
                    idx = ro + xx
                    if fg_mask[idx]:
                        in_box += 1
                    if cl_m[idx]:
                        peeled_total_mask[idx] = 1
            peeled_px_frame += max(0, in_box - cl_fg)

        # Pick consistent focus box: first vetoed box if any_veto, else largest evaluated box
        vetoed_list = [s for s in box_stats if s[2]]
        eval_list = [s for s in box_stats if s[3] >= 16]
        if vetoed_list:
            focus = vetoed_list[0]
            focus_lbl = f"veto box #{focus[0]}"
            any_veto = True
        elif eval_list:
            focus = eval_list[0]
            focus_lbl = f"focus box #{focus[0]}"
            any_veto = False
        else:
            focus = (0, None, False, 0, 0, 0)
            focus_lbl = "no box >=16 tex"
            any_veto = False

        cxor_hist.append(focus[4])
        if len(disp_boxes) > peak_boxes:
            peak_boxes = len(disp_boxes)
            peak_idx = len(gif_frames)

        canvas = Image.new("RGB", (CW, CH), BG)
        dr = ImageDraw.Draw(canvas)
        draw_header(
            dr, CW,
            "Optic Nerve v1.5.0 — Fixed-Camera Shadow Peel & Light-Shift Veto",
            f"vtest.avi (raw, 0 HUD) | Frame {f_idx:03d}/794 | Temporal-median bg (0 ghost)",
            "RAW FIXED CAM — 0 HUD",
        )

        lx, ly = 16, Y_TOP
        vid_im = Image.frombytes("RGB", (W, H), rgb).resize((PW, PH), Image.Resampling.BILINEAR)
        canvas.paste(vid_im, (lx, ly))
        dr.rectangle([lx, ly, lx + PW, ly + PH], outline=BORDER, width=1)
        dr.text((lx + 6, ly + PH + 6), f"1. Raw Frame + cc_merge ({'IR' if is_ir else 'DAY_COLOR'})", fill=TXT, font=FONT_LABEL)
        for _, mb, vt, _, _, _ in box_stats:
            col = AMBER if vt else BLUE
            dr.rectangle([lx + sx(mb.x1), ly + sy(mb.y1), lx + sx(mb.x2), ly + sy(mb.y2)], outline=col, width=2)

        cx, cy = 16 + PW + 14, Y_TOP
        mask_im = Image.new("RGB", (PW, PH), (18, 22, 28))
        mpx = mask_im.load()
        for py in range(PH):
            oy = (py * H) // PH
            ro = oy * W
            for px in range(PW):
                ox = (px * W) // PW
                idx = ro + ox
                if peeled_total_mask[idx]:
                    mpx[px, py] = GREEN
                elif fg_mask[idx]:
                    mpx[px, py] = AMBER
        canvas.paste(mask_im, (cx, cy))
        dr.rectangle([cx, cy, cx + PW, cy + PH], outline=BORDER, width=1)
        dr.text((cx + 6, cy + PH + 6), "2. Raw Mask (Amber=Peeled) vs Kept (Green)", fill=TXT, font=FONT_LABEL)

        rx, ry = cx + PW + 14, Y_TOP
        rw = CW - rx - 16
        dr.rounded_rectangle([rx, ry, rx + rw, ry + PH], radius=6, fill=PANEL, outline=BORDER, width=1)
        dr.text((rx + 10, ry + 8), f"3. Telemetry ({focus_lbl})", fill=BLUE, font=FONT_LABEL)
        dr.line([rx + 8, ry + 26, rx + rw - 8, ry + 26], fill=BORDER, width=1)
        t_lines = [
            (f"raw->merged: {len(raw_ccs)} -> {len(merged_boxes)}", TXT),
            (f"cxor_q8   : {focus[4]} (veto < 600)", AMBER if any_veto else TXT),
            (f"bge_q8    : {focus[5]} (veto < 160)", AMBER if any_veto else TXT),
            (f"light_veto: {'YES (both < thr)' if any_veto else 'NO'}", AMBER if any_veto else GREEN),
            (f"peeled_px : {peeled_px_frame}", AMBER if peeled_px_frame > 0 else MUTED),
        ]
        yy = ry + 34
        for txt_l, col_l in t_lines:
            dr.text((rx + 10, yy), txt_l, fill=col_l, font=FONT_SMALL)
            yy += 18

        sp_x0, sp_y0, sp_x1, sp_y1 = rx + 10, ry + 132, rx + rw - 10, ry + PH - 12
        dr.rectangle([sp_x0, sp_y0, sp_x1, sp_y1], fill=PANEL_ALT, outline=BORDER)
        thr_y = sp_y1 - ((600 * (sp_y1 - sp_y0)) // 1600)
        dr.line([sp_x0, thr_y, sp_x1, thr_y], fill=AMBER, width=1)
        dr.text((sp_x0 + 3, max(sp_y0 + 1, thr_y - 11)), "cxor=600", fill=AMBER, font=FONT_SMALL)
        if len(cxor_hist) > 1:
            pts = []
            for k, val in enumerate(cxor_hist[-45:]):
                px = sp_x0 + (k * (sp_x1 - sp_x0)) // max(1, min(44, len(cxor_hist) - 1))
                v_clamp = min(1600, max(0, val))
                py = sp_y1 - ((v_clamp * (sp_y1 - sp_y0)) // 1600)
                pts.append((px, py))
            dr.line(pts, fill=BLUE, width=2)

        fy = Y_TOP + PH + 32
        dr.rounded_rectangle([16, fy, CW - 16, CH - 14], radius=6, fill=PANEL, outline=BORDER)
        dr.text((28, fy + 10), "Legend: Blue box = Kept CC | Amber box = light_shift_veto_q8 | Green mask = peel3 kept | Amber mask = peel3 removed", fill=TXT, font=FONT_SMALL)
        dr.text((28, fy + 30), f"Display: area >= {MIN_DISP_AREA} px (audit JSON is unfiltered). Raw vtest.avi excluded from repo; default v1.5.0 thresholds.", fill=MUTED, font=FONT_SMALL)

        gif_frames.append(canvas.quantize(colors=96))

    gif_frames[0].save(
        out_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=140,
        loop=0,
        optimize=True,
    )
    return peak_idx


def render_vtest_1fps_gif(video_path: Path, out_path: Path) -> int:
    """Hero #2: Full vtest.avi @ 1 fps (80 samples across 79.5s) with collision-free T* pills."""
    W, H = 640, 360
    all_frames = decode_video_window_rgb(video_path, 0.0, None, None, W, H, stride=1)
    bg_rgb = compute_temporal_median_bg(all_frames, n_samples=15)

    hz_grid = HotZoneGrid20x12Q8(mode="runtime_cooldown", window_w=192, trigger_m=3, cooldown=128, area_bypass=4000)
    tracker = CausalTracker1FpsQ8(max_dx=96, max_dy=96, max_missed=2, track_ttl=6, cat_area_cap=7500)

    CW, CH = 960, 440
    PW, PH = 448, 252
    Y_TOP = 66
    MIN_DISP_AREA = 120

    def sx(x: int) -> int:
        return (x * PW) // W

    def sy(y: int) -> int:
        return (y * PH) // H

    gif_frames: List[Image.Image] = []
    peak_idx, peak_tracks = 0, -1

    for f_idx, rgb in enumerate(all_frames):
        _, raw_ccs = probe_bg_and_ccs(rgb, bg_rgb, W, H, update_bg=False)
        is_ir = detect_is_ir_q8(rgb, W, H, stride_step=16)

        remaining = list(raw_ccs)
        merged_boxes: List[CcBoxQ8] = []
        while remaining:
            mbox, _, used = cc_merge_boxes_q8(remaining)
            merged_boxes.append(mbox)
            used_set = set(used)
            remaining = [b for idx_b, b in enumerate(remaining) if idx_b not in used_set]

        suppressed_slots = set()
        for mb in merged_boxes:
            kept = hz_grid.update(f_idx, mb.x1, mb.y1, mb.x2, mb.y2, mb.fg_area, 1 if is_ir else 0)
            if not kept:
                suppressed_slots.add(hz_grid.cell_slot(mb.x1, mb.y1, mb.x2, mb.y2, 1 if is_ir else 0))

        if (f_idx % 10) != 0:
            continue

        s_idx = f_idx // 10
        disp_boxes = [b for b in merged_boxes if b.fg_area >= MIN_DISP_AREA][:6]
        for mb in disp_boxes:
            tracker.update("vtest_raw", "cam0", "IR" if is_ir else "DA", s_idx, mb.x1, mb.y1, mb.x2, mb.y2, mb.fg_area, 0, 0)
        tracker.step_frame(s_idx + 1)

        g4_live_n = 0
        g4_block_n = 0
        for tr in tracker.active:
            if tracker.passes_g4_stationary_strict(tr, min_hits=3):
                g4_live_n += 1
            elif tr.hits >= 3:
                g4_block_n += 1

        if (s_idx % 3) != 0:
            continue

        if len(tracker.active) > peak_tracks:
            peak_tracks = len(tracker.active)
            peak_idx = len(gif_frames)

        canvas = Image.new("RGB", (CW, CH), BG)
        dr = ImageDraw.Draw(canvas)
        draw_header(
            dr, CW,
            "Optic Nerve v1.5.0 — Fixed-Camera 1-FPS HotZone 20x12 & Causal G4 Gate",
            f"vtest.avi (raw, 79.5s) | 1 fps sample {s_idx+1}/80 (frame {f_idx:03d}) | Temporal-median bg",
            "RAW FIXED CAM — 1 FPS",
        )

        lx, ly = 16, Y_TOP
        vid_im = Image.frombytes("RGB", (W, H), rgb).resize((PW, PH), Image.Resampling.BILINEAR)
        overlay = vid_im.copy()
        odr = ImageDraw.Draw(overlay)
        for gy in range(12):
            for gx in range(20):
                slot = gy * 20 + gx + (240 if is_ir else 0)
                x0, y0 = sx(gx * 32), sy(gy * 30)
                x1, y1 = sx((gx + 1) * 32), sy((gy + 1) * 30)
                if slot in suppressed_slots:
                    odr.rectangle([x0, y0, x1, y1], fill=(180, 50, 45), outline=RED)
                else:
                    odr.rectangle([x0, y0, x1, y1], outline=(50, 60, 72))
        blended = Image.blend(vid_im, overlay, 0.35)
        canvas.paste(blended, (lx, ly))
        for mb in disp_boxes:
            dr.rectangle([lx + sx(mb.x1), ly + sy(mb.y1), lx + sx(mb.x2), ly + sy(mb.y2)], outline=BLUE, width=2)
        dr.rectangle([lx, ly, lx + PW, ly + PH], outline=BORDER, width=1)
        dr.text((lx + 6, ly + PH + 6), f"1. HotZone 20x12 + cc_merge (raw={len(raw_ccs)} -> merged={len(merged_boxes)})", fill=TXT, font=FONT_LABEL)

        rx, ry = 16 + PW + 32, Y_TOP
        canvas.paste(vid_im, (rx, ry))
        placed_pills: List[Tuple[int, int, int, int]] = []
        for tr in tracker.active:
            bx1, by1, bx2, by2 = tr.last_bbox
            is_live = tracker.passes_g4_stationary_strict(tr, min_hits=3)
            if is_live:
                col = GREEN
                tag = f"T{tr.tid} G4_LIVE d={tr.net_disp_px}"
            elif tr.hits >= 3:
                col = RED
                tag = f"T{tr.tid} G4_BLK d={tr.net_disp_px}"
            else:
                col = AMBER
                tag = f"T{tr.tid} WARM h={tr.hits}"
            dr.rectangle([rx + sx(bx1), ry + sy(by1), rx + sx(bx2), ry + sy(by2)], outline=col, width=2)
            _place_pill(dr, placed_pills, rx, ry, PW, PH, rx + sx(bx1), ry + sy(by1), tag, col)

        dr.rectangle([rx, ry, rx + PW, ry + PH], outline=BORDER, width=1)
        dr.text((rx + 6, ry + PH + 6), f"2. CausalTracker1FpsQ8 (G4_live={g4_live_n}, G4_blocked={g4_block_n})", fill=TXT, font=FONT_LABEL)

        fy = Y_TOP + PH + 30
        dr.rounded_rectangle([16, fy, CW - 16, CH - 14], radius=6, fill=PANEL, outline=BORDER)
        dr.text((28, fy + 10), f"Live Counters (1 fps): raw={len(raw_ccs)} | merged={len(merged_boxes)} | suppressed_cells={len(suppressed_slots)} | G4_live={g4_live_n} | G4_blk={g4_block_n}", fill=TXT, font=FONT_LABEL)
        dr.text((28, fy + 32), f"Display: area >= {MIN_DISP_AREA} px (audit JSON is unfiltered). Raw vtest.avi excluded from repo.", fill=MUTED, font=FONT_SMALL)

        gif_frames.append(canvas.quantize(colors=64))

    gif_frames[0].save(
        out_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=420,
        loop=0,
        optimize=True,
    )
    return peak_idx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="Path to raw vtest.avi")
    args = ap.parse_args()

    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    p1 = MEDIA_DIR / "v15_vtest_shadow_light_veto.gif"
    p2 = MEDIA_DIR / "v15_vtest_1fps_track_gate.gif"
    p_arch = MEDIA_DIR / "v15_architecture_overview.png"

    vp = Path(args.video)
    peak1 = render_vtest_shadow_gif(vp, p1)
    peak2 = render_vtest_1fps_gif(vp, p2)
    update_architecture_badge(p_arch)

    print(f"GENERATED {p1.relative_to(REPO_ROOT)} ({p1.stat().st_size} bytes), peak_idx={peak1}")
    print(f"GENERATED {p2.relative_to(REPO_ROOT)} ({p2.stat().st_size} bytes), peak_idx={peak2}")
    print(f"UPDATED {p_arch.relative_to(REPO_ROOT)} ({p_arch.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
