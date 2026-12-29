#!/usr/bin/env python3
"""
run_v15_open_assets_audit.py — Reproducible smoke audit of `benchmarks_q8/dvr_v1_5/`
over clean raw video windows (zero HUD overlays, zero hardcoded local paths).

Probe Front-End (separate from v1.5.0 pure-integer core):
  - Decodes raw video via ffmpeg.
  - Supports `temporal_median` (15 evenly-spaced frames, eliminates frame-0 ghosts
    on fixed cameras) or `ema_warmup` background initialization.
  - Extracts 4-connected foreground components on a 2x2 grid.

Pure-Integer v1.5.0 Core (`benchmarks_q8/dvr_v1_5/`):
  - Called with default thresholds and `osd_rects=()` (disabled for non-DVR).
  - Unpacks `(is_vetoed, cnt_tex, cxor_sum, bge_sum)` with `cnt_tex > 0` guard.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DVR_V15_DIR = REPO_ROOT / "benchmarks_q8" / "dvr_v1_5"
DEFAULT_OUT = REPO_ROOT / "benchmarks_q8" / "results" / "v15_open_assets_audit.json"

if str(DVR_V15_DIR) not in sys.path:
    sys.path.insert(0, str(DVR_V15_DIR))

from dvr_track_gate_1fps_q8 import CausalTracker1FpsQ8
from light_shift_veto_q8 import day_light_shift_veto_q8
from sanctuary_detach_q8 import sanctuary_detach_peel3_mask_q8
from stage15_dvr_prefilter_q8 import IsIrFrameCache, detect_is_ir_q8, prefilter_candidate_q8
from stage15_v2_dvr_q8 import CcBoxQ8, HotZoneGrid20x12Q8, cc_merge_boxes_q8


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def decode_video_window_rgb(
    path: Path,
    start_s: float,
    end_s: Optional[float],
    crop: Optional[str],
    w: int,
    h: int,
    stride: int = 1,
) -> List[bytes]:
    vf_parts = []
    if stride > 1:
        vf_parts.append(f"select=not(mod(n\\,{stride}))")
    if crop:
        vf_parts.append(f"crop={crop}")
    vf_parts.append(f"scale={w}:{h}")
    vf_str = ",".join(vf_parts)

    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{start_s}"]
    if end_s is not None:
        cmd.extend(["-t", f"{end_s - start_s}"])
    cmd.extend(["-i", str(path), "-vsync", "vfr", "-vf", vf_str, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    frame_bytes = w * h * 3
    n = len(raw) // frame_bytes
    return [raw[i * frame_bytes : (i + 1) * frame_bytes] for i in range(n)]


def rgb_to_y(rgb: bytes, w: int, h: int) -> bytearray:
    y = bytearray(w * h)
    j = 0
    for i in range(w * h):
        y[i] = (rgb[j] + (rgb[j + 1] << 1) + rgb[j + 2]) >> 2
        j += 3
    return y


def compute_temporal_median_bg(frames: List[bytes], n_samples: int = 15) -> bytearray:
    """Compute pixel-wise temporal median across evenly spaced frames (no frame-0 ghost)."""
    n_f = len(frames)
    k = min(n_samples, n_f)
    if k <= 1:
        return bytearray(frames[0])
    idxs = [((i * (n_f - 1)) // (k - 1)) for i in range(k)]
    sampled = [frames[idx] for idx in idxs]
    mid = k >> 1
    n_bytes = len(frames[0])
    bg = bytearray(n_bytes)
    for b in range(n_bytes):
        vals = sorted(fr[b] for fr in sampled)
        bg[b] = vals[mid]
    return bg


def probe_bg_and_ccs(
    rgb: bytes,
    bg_rgb: bytearray,
    w: int,
    h: int,
    diff_thr: int = 48,
    min_cc_area_grid: int = 35,
    update_bg: bool = True,
) -> Tuple[bytearray, List[CcBoxQ8]]:
    gw, gh = w >> 1, h >> 1
    fg_full = bytearray(w * h)
    fg_grid = bytearray(gw * gh)

    for gy in range(gh):
        sy = gy << 1
        row_off = sy * w
        grow = gy * gw
        for gx in range(gw):
            sx = gx << 1
            idx = row_off + sx
            p = idx * 3
            dr = rgb[p] - bg_rgb[p]
            dg = rgb[p + 1] - bg_rgb[p + 1]
            db = rgb[p + 2] - bg_rgb[p + 2]
            if dr < 0:
                dr = -dr
            if dg < 0:
                dg = -dg
            if db < 0:
                db = -db
            if (dr + dg + db) > diff_thr:
                fg_grid[grow + gx] = 1
                fg_full[idx] = 1
                fg_full[idx + 1] = 1
                fg_full[idx + w] = 1
                fg_full[idx + w + 1] = 1
            elif update_bg:
                bg_rgb[p] += (rgb[p] - bg_rgb[p]) >> 4
                bg_rgb[p + 1] += (rgb[p + 1] - bg_rgb[p + 1]) >> 4
                bg_rgb[p + 2] += (rgb[p + 2] - bg_rgb[p + 2]) >> 4

    visited = bytearray(gw * gh)
    ccs: List[CcBoxQ8] = []
    q: deque[int] = deque()

    for start in range(gw * gh):
        if not fg_grid[start] or visited[start]:
            continue
        visited[start] = 1
        q.append(start)
        area_g = 0
        gx1, gy1, gx2, gy2 = gw, GH_MAX if False else gh, -1, -1
        while q:
            cur = q.popleft()
            area_g += 1
            cy = cur // gw
            cx = cur - cy * gw
            if cx < gx1:
                gx1 = cx
            if cx > gx2:
                gx2 = cx
            if cy < gy1:
                gy1 = cy
            if cy > gy2:
                gy2 = cy
            if cx > 0 and fg_grid[cur - 1] and not visited[cur - 1]:
                visited[cur - 1] = 1
                q.append(cur - 1)
            if cx + 1 < gw and fg_grid[cur + 1] and not visited[cur + 1]:
                visited[cur + 1] = 1
                q.append(cur + 1)
            if cy > 0 and fg_grid[cur - gw] and not visited[cur - gw]:
                visited[cur - gw] = 1
                q.append(cur - gw)
            if cy + 1 < gh and fg_grid[cur + gw] and not visited[cur + gw]:
                visited[cur + gw] = 1
                q.append(cur + gw)

        if area_g >= min_cc_area_grid:
            x1 = gx1 << 1
            y1 = gy1 << 1
            x2 = (gx2 << 1) + 1
            y2 = (gy2 << 1) + 1
            bw = x2 - x1 + 1
            bh = y2 - y1 + 1
            fg_area = area_g << 2
            edges = 0
            if x1 <= 2:
                edges += 1
            if x2 >= w - 3:
                edges += 1
            if y1 <= 2:
                edges += 1
            if y2 >= h - 3:
                edges += 1
            ccs.append(CcBoxQ8(x1, y1, x2, y2, bw, bh, fg_area, strong_px_q8=160, edges_touched=edges))

    ccs.sort(key=lambda c: c.fg_area, reverse=True)
    return fg_full, ccs[:12]


def pct_stats(vals: List[int]) -> Dict[str, int]:
    if not vals:
        return {"p50": 0, "p95": 0, "max": 0}
    s = sorted(vals)
    n = len(s)
    return {"p50": s[n // 2], "p95": s[min(n - 1, int(n * 0.95))], "max": s[-1]}


def audit_video(
    name: str,
    path: Path,
    start_s: float,
    end_s: Optional[float],
    crop: Optional[str],
    w: int,
    h: int,
    native_fps: float,
    stride: int = 1,
    bg_mode: str = "temporal_median",
    warmup_frames: int = 0,
) -> Dict[str, Any]:
    src_sha = sha256_file(path)
    frames = decode_video_window_rgb(path, start_s, end_s, crop, w, h, stride=stride)
    eff_fps = native_fps / max(1, stride)
    fps_step = max(1, int(round(eff_fps)))

    if bg_mode == "temporal_median":
        bg_rgb = compute_temporal_median_bg(frames, n_samples=15)
        bg_y = rgb_to_y(bytes(bg_rgb), w, h)
        warmup_frames = 0
        update_bg = False
    else:
        bg_rgb = bytearray(frames[0])
        bg_y = rgb_to_y(frames[0], w, h)
        update_bg = True

    ir_cache = IsIrFrameCache(refresh_every_n=25)
    hz_grid = HotZoneGrid20x12Q8(mode="runtime_cooldown", window_w=192, trigger_m=3, cooldown=128, area_bypass=4000)
    tracker = CausalTracker1FpsQ8(max_dx=96, max_dy=96, max_missed=2, track_ttl=6, cat_area_cap=7500)

    ir_true_direct = 0
    cache_hits = 0
    raw_cc_total = 0
    merged_cc_total = 0
    prefilter_ok_total = 0
    hz_kept_total = 0
    hz_suppressed_total = 0
    suppressed_cells = set()

    ls_eval_boxes = 0
    ls_vetoed_boxes = 0
    cxor_q8_vals: List[int] = []
    bge_q8_vals: List[int] = []
    worst_ls_event: Dict[str, Any] = {"cxor_q8": -1}

    peel_raw_px = 0
    peel_removed_px = 0
    peel_calls = 0
    lat_us_list: List[int] = []
    samples_1fps = 0
    eval_frames = len(frames) - warmup_frames

    for f_idx, rgb in enumerate(frames):
        cur_y = rgb_to_y(rgb, w, h)
        fg_mask, raw_ccs = probe_bg_and_ccs(rgb, bg_rgb, w, h, update_bg=update_bg)

        if f_idx < warmup_frames:
            for i in range(w * h):
                bg_y[i] += (cur_y[i] - bg_y[i]) >> 4
            continue

        raw_cc_total += len(raw_ccs)
        t0 = time.perf_counter_ns()
        is_ir_dir = detect_is_ir_q8(rgb, w, h, stride_step=16)
        if is_ir_dir:
            ir_true_direct += 1

        prev_state = ir_cache._state.get(name)
        is_ir_cached = ir_cache.get_or_update(name, f_idx, rgb, w, h, stride_step=16)
        if prev_state is not None and abs(f_idx - prev_state[0]) < ir_cache.refresh_every_n:
            cache_hits += 1

        remaining = list(raw_ccs)
        merged_boxes: List[CcBoxQ8] = []
        while remaining:
            mbox, _, used = cc_merge_boxes_q8(remaining)
            merged_boxes.append(mbox)
            used_set = set(used)
            remaining = [b for idx_b, b in enumerate(remaining) if idx_b not in used_set]
        merged_cc_total += len(merged_boxes)

        for mb in merged_boxes:
            pre = prefilter_candidate_q8(
                mb.fg_area, mb.bw, mb.bh, mb.edges_touched,
                strong_cnt=(mb.fg_area >> 1), is_ir_px=is_ir_cached, bbox_y1=mb.y1,
            )
            if pre["accepted"]:
                prefilter_ok_total += 1

            kept = hz_grid.update(f_idx, mb.x1, mb.y1, mb.x2, mb.y2, mb.fg_area, 1 if is_ir_cached else 0)
            if kept:
                hz_kept_total += 1
            else:
                hz_suppressed_total += 1
                suppressed_cells.add(hz_grid.cell_slot(mb.x1, mb.y1, mb.x2, mb.y2, 1 if is_ir_cached else 0))

            if not is_ir_cached:
                vetoed, cnt_tex, cxor_sum, bge_sum = day_light_shift_veto_q8(
                    cur_y, bg_y, fg_mask, mb.x1, mb.y1, mb.x2, mb.y2, w, h
                )
                if cnt_tex >= 16 and cnt_tex > 0:
                    ls_eval_boxes += 1
                    cx_q8 = (cxor_sum << 8) // cnt_tex
                    bg_q8 = (bge_sum << 8) // cnt_tex
                    cxor_q8_vals.append(cx_q8)
                    bge_q8_vals.append(bg_q8)
                    if vetoed:
                        ls_vetoed_boxes += 1
                    if cx_q8 > worst_ls_event["cxor_q8"]:
                        worst_ls_event = {
                            "frame": f_idx,
                            "vetoed": vetoed,
                            "cnt_tex": cnt_tex,
                            "cxor_q8": cx_q8,
                            "bge_q8": bg_q8,
                        }

                _, _, cl_fg = sanctuary_detach_peel3_mask_q8(
                    rgb, bg_rgb, fg_mask, mb.x1, mb.y1, mb.x2, mb.y2, w, h, peel_iters=3
                )
                raw_in_box = 0
                for yy in range(max(0, mb.y1), min(h, mb.y2 + 1)):
                    ro = yy * w
                    for xx in range(max(0, mb.x1), min(w, mb.x2 + 1)):
                        if fg_mask[ro + xx]:
                            raw_in_box += 1
                peel_raw_px += raw_in_box
                peel_removed_px += max(0, raw_in_box - cl_fg)
                peel_calls += 1

        if ((f_idx - warmup_frames) % fps_step) == 0:
            s_idx = (f_idx - warmup_frames) // fps_step
            samples_1fps += 1
            for mb in merged_boxes[:6]:
                tracker.update(name, "cam0", "IR" if is_ir_cached else "DA", s_idx, mb.x1, mb.y1, mb.x2, mb.y2, mb.fg_area, 0, 0)
            tracker.step_frame(s_idx + 1)

        t1 = time.perf_counter_ns()
        lat_us_list.append((t1 - t0) // 1000)

        if update_bg:
            for i in range(w * h):
                if not fg_mask[i]:
                    bg_y[i] += (cur_y[i] - bg_y[i]) >> 4

    all_tracks = tracker.active + tracker.closed
    g4_blocked = 0
    g4_live = 0
    veto_max_cat = 0
    for tr in all_tracks:
        if tracker.passes_g4_stationary_strict(tr, min_hits=3):
            g4_live += 1
        elif tr.hits >= 3:
            g4_blocked += 1
        if tr.max_fg_area > tracker.cat_area_cap:
            veto_max_cat += 1

    return {
        "source_filename": path.name,
        "source_sha256": src_sha,
        "window_s": [start_s, end_s],
        "duration_s": round(len(frames) / eff_fps, 2),
        "crop": crop or "none",
        "eval_resolution": [w, h],
        "native_fps": native_fps,
        "eval_stride": stride,
        "effective_fps": eff_fps,
        "bg_init_method": f"{bg_mode} (probe front-end)",
        "frames_total": len(frames),
        "warmup_frames": warmup_frames,
        "eval_frames": eval_frames,
        "samples_1fps": samples_1fps,
        "osd_rects": "disabled (non-DVR clip)",
        "is_ir_pct": round(100.0 * ir_true_direct / max(1, eval_frames), 2),
        "is_ir_cache_hits": cache_hits,
        "raw_ccs": raw_cc_total,
        "merged_ccs": merged_cc_total,
        "cc_merge_reduction_pct": round(100.0 * (raw_cc_total - merged_cc_total) / max(1, raw_cc_total), 2),
        "prefilter_accepted_boxes": prefilter_ok_total,
        "hotzone_kept": hz_kept_total,
        "hotzone_suppressed": hz_suppressed_total,
        "hotzone_suppressed_cells": len(suppressed_cells),
        "light_shift_eval_boxes": ls_eval_boxes,
        "light_shift_vetoed_boxes": ls_vetoed_boxes,
        "cxor_q8": pct_stats(cxor_q8_vals),
        "bge_q8": pct_stats(bge_q8_vals),
        "worst_light_shift_event": worst_ls_event,
        "peel3_calls": peel_calls,
        "peel3_raw_px": peel_raw_px,
        "peel3_removed_px": peel_removed_px,
        "peel3_removed_pct": round(100.0 * peel_removed_px / max(1, peel_raw_px), 2),
        "tracker_1fps": {
            "tracks_created": len(all_tracks),
            "g4_live": g4_live,
            "g4_blocked_ge3hits": g4_blocked,
            "veto_track_max_hits": veto_max_cat,
        },
        "v15_python_latency_us_per_frame": pct_stats(lat_us_list),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Clean raw-source descriptive audit for benchmarks_q8/dvr_v1_5/")
    ap.add_argument("--spec", action="append", default=[], help="name|path|start|end|crop|w|h|fps|stride")
    ap.add_argument("--video", type=str, default=None)
    ap.add_argument("--name", type=str, default="clip")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--crop", type=str, default=None)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--bg-mode", choices=("temporal_median", "ema_warmup"), default="temporal_median")
    ap.add_argument("--warmup-frames", type=int, default=12)
    ap.add_argument("--merge-from", type=str, default=None)
    ap.add_argument("--demos-dir", type=str, default=str(REPO_ROOT / "benchmarks_q8" / "media" / "demos_cc0_pd"))
    ap.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    args = ap.parse_args()

    clip_results: Dict[str, Any] = {}
    if args.merge_from and Path(args.merge_from).is_file():
        prev = json.loads(Path(args.merge_from).read_text(encoding="utf-8"))
        clip_results.update(prev.get("clips", {}))

    specs = []
    for raw_s in args.spec:
        parts = raw_s.split("|")
        if len(parts) != 9:
            raise SystemExit(f"Expected 9 pipe-separated fields in --spec: {raw_s}")
        nm, vp, st, en, cr, ww, hh, fp, sd = parts
        specs.append((nm, Path(vp), float(st), None if en == "none" else float(en), None if cr == "none" else cr, int(ww), int(hh), float(fp), int(sd)))

    if args.video:
        specs.append((args.name, Path(args.video), args.start, args.end, args.crop, args.width, args.height, args.fps, args.stride))

    for nm, vp, st, en, cr, ww, hh, fp, sd in specs:
        clip_results[nm] = audit_video(
            nm, vp, st, en, cr, ww, hh, fp, stride=sd, bg_mode=args.bg_mode, warmup_frames=args.warmup_frames
        )
        r = clip_results[nm]
        print(
            f"AUDITED {nm}: frames={r['eval_frames']}, 1fps={r['samples_1fps']}, "
            f"raw_cc={r['raw_ccs']}->merged={r['merged_ccs']}, peel={r['peel3_removed_pct']}%, "
            f"ls_veto={r['light_shift_vetoed_boxes']}/{r['light_shift_eval_boxes']}, "
            f"tracks={r['tracker_1fps']['tracks_created']} (live={r['tracker_1fps']['g4_live']}, blk={r['tracker_1fps']['g4_blocked_ge3hits']})"
        )

    photo_ir = {}
    demos_p = Path(args.demos_dir)
    if demos_p.is_dir():
        for p in sorted(demos_p.glob("*.jpg")):
            im = Image.open(p).convert("RGB").resize((640, 360), Image.Resampling.BILINEAR)
            photo_ir[p.name] = detect_is_ir_q8(im.tobytes(), 640, 360, stride_step=16)

    out_data = {
        "environment": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "machine": platform.machine(),
            "note": "Descriptive smoke audit on clean raw fixed-camera & out-of-domain clips (zero HUD overlays, zero EPFL frames redistributed).",
        },
        "clips": clip_results,
        "demos_cc0_pd_is_ir": photo_ir,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_data, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {out_p.name}")


if __name__ == "__main__":
    main()
