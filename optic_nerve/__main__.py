#!/usr/bin/env python3
"""
CLI entrypoint for Optic Nerve v0.9.0 (powered by native 128B Geo60 AVX2):
    python -m optic_nerve --source <video.mp4|avi> [--bank <bank_128.npz>] [--prune-mode conservative] [--out <out.mp4>] [--no-slm]
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from optic_nerve import __version__
from optic_nerve._core.cue_consensus import TemporalBackgroundModel
from optic_nerve._core.fast_retina import extract_fast_candidates
from optic_nerve.event_emitter import DEFAULT_CAMERA_ID, EventEmitter
from optic_nerve.geo60_adapter import (
    DEFAULT_MAX_TOPK_ENTROPY,
    DEFAULT_MIN_CONFIDENCE,
    DIST_LOW_SIGNAL_MIN,
    UNCLASSIFIED_LABEL,
    UNKNOWN_LABEL,
    Geo60_128Index,
    is_tracking_only_provider,
    load_geo60_encoder,
    parse_prune_mode,
)
from optic_nerve.hud_renderer import HUD_HEIGHT, HUD_WIDTH, TelemetryHUDRenderer
from optic_nerve.outdoor_guard import OutdoorMotionGuard
from optic_nerve.slm_cortex import OllamaSLMCortex
from optic_nerve.temporal_tracker import DEFAULT_HFOV_DEG, TemporalTracker

LABEL_COLORS = {
    "pedestrian": (60, 220, 90),
    "vehicle": (240, 170, 40),
    "animal": (60, 140, 255),
    "unclassified": (180, 210, 230),
    "unknown": (155, 165, 180),
}

TRACKING_ONLY_BANNER = (
    '[OPTIC NERVE] Running in TRACKING-ONLY mode (Geo60 classifier disabled or unavailable). '
    'Blobs will be emitted as "unclassified".'
)


def _draw_overlay(
    frame_bgr: np.ndarray,
    frame_idx: int,
    dets: List[Dict[str, Any]],
    track_updates: List[Dict[str, Any]],
    live_fps: float,
    bank_kib: float,
    slm_calls: int,
    is_warmup: bool = False,
    tracking_only: bool = False,
) -> np.ndarray:
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]
    cv2.rectangle(vis, (0, 0), (w, 32), (18, 20, 26), -1)
    mode_str = "TRACKING-ONLY" if tracking_only else f"128B Bank {bank_kib:.1f} KiB"
    if is_warmup:
        hud = f"Optic Nerve v{__version__} | F{frame_idx:03d} | Q8 BG WARMUP | {mode_str}"
        cv2.putText(vis, hud, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 200, 255), 1, cv2.LINE_AA)
        return vis

    hud = (
        f"Optic Nerve v{__version__} | F{frame_idx:03d} | {live_fps:4.1f} FPS (CPU) | "
        f"{mode_str} | SLM: {slm_calls}"
    )
    cv2.putText(vis, hud, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 245), 1, cv2.LINE_AA)

    for det, tu in zip(dets, track_updates):
        if tu.get("is_ghost"):
            continue
        bx, by, bw, bh = tu.get("bbox", det["bbox"])
        x1, y1 = max(0, int(round(bx * w))), max(34, int(round(by * h)))
        x2, y2 = min(w - 1, int(round((bx + bw) * w))), min(h - 1, int(round((by + bh) * h)))
        lbl = str(tu["stable_label"])
        tid = int(tu["track_id"])
        if tracking_only:
            col = LABEL_COLORS["unclassified"]
            tag = f"#{tid} {UNCLASSIFIED_LABEL} [TRACKING_ONLY]"
        else:
            d1 = int(det["top_3"][0]["dist_l1"]) if det.get("top_3") else -1
            if lbl == UNKNOWN_LABEL:
                disp_verdict, col = "LOW_CONF", LABEL_COLORS["unknown"]
            elif tu.get("locked_label"):
                disp_verdict, col = "LOCKED", LABEL_COLORS.get(lbl, (200, 200, 200))
            elif d1 > DIST_LOW_SIGNAL_MIN:
                disp_verdict, col = "LOW_SIGNAL", (145, 165, 195)
            else:
                disp_verdict, col = str(tu["event_verdict"]), LABEL_COLORS.get(lbl, (200, 200, 200))
            tag = f"#{tid} {lbl} d={d1} [{disp_verdict}]"

        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        ty1 = max(34, y1 - th - 6)
        tx1 = min(x1, max(0, w - tw - 8))
        cv2.rectangle(vis, (tx1, ty1), (min(w - 1, tx1 + tw + 6), ty1 + th + 6), (18, 20, 26), -1)
        cv2.putText(vis, tag, (tx1 + 3, ty1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
    return vis


def run_cli(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="optic_nerve",
        description="Pure-CPU integer visual perception & temporal tracking powered by Geo60 128B AVX2.",
    )
    parser.add_argument("--source", "--video", dest="source", required=True, help="Path to input fixed-camera video (.mp4/.avi)")
    parser.add_argument("--bank", default=None, help="Path to Geo60-128B reference bank (.npz; defaults to assets/cctv_bank_128.npz)")
    parser.add_argument("--out", "--save-video", dest="out", default=None, help="Optional path to write annotated output video (.mp4)")
    parser.add_argument("--hud", action="store_true", help="Render 1280x720 real-time telemetry HUD with 16x8 Geo60 128B bytecode inspector")
    parser.add_argument("--max-frames", type=int, default=200, help="Maximum frames to process (default: 200)")
    parser.add_argument("--warmup-frames", type=int, default=15, help="Q8 background warmup frames (default: 15)")
    parser.add_argument("--geo60-lib", default=None, help="Optional path to libgeo60.so (defaults to GEO60_LIB_PATH or bundled binary)")
    parser.add_argument("--geo60-plugin", default=None, help="Optional custom 128B encoder plugin 'module:fn' or '/path/to/plugin.py[:fn]'")
    parser.add_argument("--tracking-only", action="store_true", help="Run in TRACKING-ONLY mode (skip Geo60 classification, emit 'unclassified')")
    parser.add_argument(
        "--prune-mode",
        choices=("off", "conservative", "moderate", "aggressive"),
        default="conservative",
        help="Slot-0 early-pruning mode for Geo60 128B Micro-VM search (default: conservative)",
    )
    parser.add_argument("--slm", action="store_true", help="Enable optional local Ollama SLM cortex for gray-zone tracks")
    parser.add_argument("--no-slm", action="store_true", help="Disable SLM cortex (default)")
    parser.add_argument("--slm-model", default="qwen2.5:1.5b", help="Ollama model name (default: qwen2.5:1.5b)")
    parser.add_argument("--emit-events", default=None, help="Optional JSONL event output path or '-' for stdout")
    parser.add_argument("--node-id", default="optic-node-01", help="Edge node identifier for JSONL events")
    parser.add_argument("--camera-id", default=DEFAULT_CAMERA_ID, help=f"Camera identifier for multi-camera ray telemetry (default: {DEFAULT_CAMERA_ID})")
    parser.add_argument(
        "--hfov",
        type=float,
        default=DEFAULT_HFOV_DEG,
        help=f"Horizontal field of view in degrees for pinhole ray projection (default: {DEFAULT_HFOV_DEG})",
    )
    parser.add_argument("--heartbeat-frames", type=int, default=50, help="Emit heartbeat every N evaluated frames (default: 50)")
    parser.add_argument(
        "--bg-lr",
        type=float,
        default=0.0015,
        help="Conservative background learning rate while tracks are active (default: 0.0015)",
    )
    parser.add_argument(
        "--ghost-static-frames",
        type=int,
        default=16,
        help="Frames of immobile centroid + near-zero inter-frame delta before expiring a ghost blob (0=off, default: 16)",
    )
    parser.add_argument(
        "--sway-static-frames",
        type=int,
        default=22,
        help="Frames without net translation (<0.028) before expiring wind-sway foliage ghosts regardless of pixel delta (0=off, default: 22)",
    )
    parser.add_argument(
        "--lock-votes",
        type=int,
        default=3,
        help="Consistent confident classifications required to lock a track's class label (0=off, default: 3)",
    )
    parser.add_argument(
        "--recheck-interval",
        type=int,
        default=12,
        help="Frames between Geo60 encoder rechecks once a track's class is locked (default: 12)",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=DEFAULT_MIN_CONFIDENCE,
        help=f"Minimum Geo60 confidence [0..1] to assign a bank class; below returns 'unknown' (default: {DEFAULT_MIN_CONFIDENCE})",
    )
    parser.add_argument(
        "--max-topk-entropy",
        type=float,
        default=DEFAULT_MAX_TOPK_ENTROPY,
        help=f"Maximum normalized Top-5 Shannon entropy [0..1]; above returns 'unknown' (default: {DEFAULT_MAX_TOPK_ENTROPY})",
    )
    parser.add_argument(
        "--no-shadow-reject",
        action="store_true",
        help="Disable strict MOG2 (>200) cast-shadow rejection",
    )
    args = parser.parse_args(argv)

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {args.source}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 10.0

    prune_mode = parse_prune_mode(args.prune_mode)
    encoder_fn, encoder_name = load_geo60_encoder(
        args.geo60_plugin,
        lib_path=args.geo60_lib,
        tracking_only=bool(args.tracking_only),
    )
    tracking_only = is_tracking_only_provider(encoder_name)
    if tracking_only:
        print(TRACKING_ONLY_BANNER, file=sys.stderr, flush=True)

    index: Optional[Geo60_128Index] = None
    if not tracking_only:
        if args.bank:
            index = Geo60_128Index(args.bank, lib_path=args.geo60_lib, prune_mode=prune_mode)
        else:
            default_bank = Path(__file__).resolve().parents[1] / "assets" / "cctv_bank_128.npz"
            if default_bank.is_file():
                index = Geo60_128Index(default_bank, lib_path=args.geo60_lib, prune_mode=prune_mode)
            else:
                raise FileNotFoundError("--bank is required when default assets/cctv_bank_128.npz is absent")

    bank_kib = index.disk_kib if index is not None else 0.0
    bank_ram_kib = index.ram_kib if index is not None else 0.0
    bank_items = index.num_items if index is not None else 0
    bank_stem = index.bank_path.stem if index is not None else "none"
    has_avx2 = index.has_avx2 if index is not None else False

    use_slm = bool(args.slm and not args.no_slm and not tracking_only)
    cortex: Optional[OllamaSLMCortex] = None
    if use_slm:
        c = OllamaSLMCortex(model=args.slm_model)
        if c.is_available():
            cortex = c

    use_hud = bool(args.hud)
    hud: Optional[TelemetryHUDRenderer] = (
        TelemetryHUDRenderer(
            version=__version__,
            bank_ram_kib=bank_ram_kib,
            bank_name=bank_stem,
            has_avx2=has_avx2,
            prune_mode_name=prune_mode.name.lower(),
        )
        if use_hud
        else None
    )

    writer = None
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        out_size = (HUD_WIDTH, HUD_HEIGHT) if use_hud else (w, h)
        writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, out_size)

    emitter: Optional[EventEmitter] = (
        EventEmitter(args.emit_events, node_id=args.node_id, camera_id=args.camera_id) if args.emit_events else None
    )
    log_stream = sys.stderr if args.emit_events == "-" else sys.stdout

    bg_model = TemporalBackgroundModel(active_diff_thresh=20, noise_floor=8)
    guard = OutdoorMotionGuard(
        max_dim=256,
        active_bg_lr=args.bg_lr,
        shadow_reject=not args.no_shadow_reject,
        enable_fg_bg_lock=True,
    )
    tracker = TemporalTracker(
        window_size=7,
        mature_frames=5,
        max_missed=6,
        tracking_only=tracking_only,
        ghost_static_frames=args.ghost_static_frames,
        sway_static_frames=args.sway_static_frames,
        lock_votes=args.lock_votes,
        recheck_interval=args.recheck_interval,
        min_confidence=args.min_confidence,
        max_topk_entropy=args.max_topk_entropy,
        hfov_deg=args.hfov,
        frame_width=w,
        frame_height=h,
        fps=fps,
        geo60_engine=index._engine if index is not None else None,
    )

    idle_ms: List[float] = []
    active_ms: List[float] = []
    eval_frames = 0
    encoder_calls_total = 0
    encoder_skips_total = 0
    hb_interval = max(1, int(args.heartbeat_frames))
    mode_tag = "tracking_only" if tracking_only else None

    try:
        for fidx in range(args.max_frames):
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            frame_small = guard.resize_small(frame)

            if fidx < args.warmup_frames:
                _ = guard.compute_frame_diff(frame_small)
                guard.update_shadow_mask(
                    frame_small,
                    learning_rate=guard.select_learning_rate(is_warmup=True, has_active_tracks=False),
                    morph=False,
                )
                _ = extract_fast_candidates(
                    frame_small, max_dim=256, min_area_ratio=0.005, max_candidates=4,
                    bg_model=bg_model, focus_policy="FIXED_CAM", idle_thresh=0.004,
                    motion_shift=guard.select_motion_shift(is_warmup=True, has_active_tracks=False),
                )
                if writer is not None:
                    if hud is not None:
                        writer.write(
                            hud.render_frame(
                                frame,
                                frame_idx=fidx,
                                dets=[],
                                track_updates=[],
                                encoder_calls=encoder_calls_total,
                                encoder_skips=encoder_skips_total,
                                active_track_ids=[],
                                is_warmup=True,
                                tracking_only=tracking_only,
                            )
                        )
                    else:
                        writer.write(
                            _draw_overlay(
                                frame, fidx, [], [], 0.0, bank_kib, tracker.slm_calls_total,
                                is_warmup=True, tracking_only=tracking_only,
                            )
                        )
                continue

            eval_frames += 1
            t0 = time.perf_counter()
            has_live = bool(tracker.active_tracks)
            protected = tracker.protected_bboxes()
            bg_snap = guard.snapshot_bg(bg_model) if protected else None
            m_shift = guard.select_motion_shift(is_warmup=False, has_active_tracks=has_live)
            cands = extract_fast_candidates(
                frame_small, max_dim=256, min_area_ratio=0.005, max_candidates=4,
                bg_model=bg_model, focus_policy="FIXED_CAM", idle_thresh=0.004, motion_shift=m_shift,
            )
            if bg_snap is not None:
                guard.restore_protected_rois(bg_model, bg_snap, protected)

            frame_diff = guard.compute_frame_diff(frame_small)
            if not cands:
                if has_live or (eval_frames % 4 == 0):
                    guard.update_shadow_mask(
                        frame_small,
                        learning_rate=guard.select_learning_rate(is_warmup=False, has_active_tracks=has_live),
                        morph=False,
                    )
                t_ret = (time.perf_counter() - t0) * 1000.0
                idle_ms.append(t_ret)
                tracker.update(fidx, [], cortex=cortex, emitter=emitter, vision_ms=t_ret)
                live_fps = 1000.0 / max(0.1, t_ret)
                if writer is not None:
                    if hud is not None:
                        writer.write(
                            hud.render_frame(
                                frame,
                                frame_idx=fidx,
                                dets=[],
                                track_updates=[],
                                frame_ms=t_ret,
                                live_fps=live_fps,
                                encoder_calls=encoder_calls_total,
                                encoder_skips=encoder_skips_total,
                                active_track_ids=list(tracker.active_tracks.keys()),
                                tracking_only=tracking_only,
                            )
                        )
                    else:
                        writer.write(
                            _draw_overlay(
                                frame, fidx, [], [], live_fps, bank_kib, tracker.slm_calls_total,
                                tracking_only=tracking_only,
                            )
                        )
                frame_state = "IDLE"
            else:
                strict_fg = guard.update_shadow_mask(
                    frame_small,
                    learning_rate=guard.select_learning_rate(is_warmup=False, has_active_tracks=True),
                    morph=True,
                )
                refined = guard.refine_candidates(
                    cands, frame_small, frame_diff, strict_fg, bg_model, min_area_ratio=0.005,
                )
                t_ret = (time.perf_counter() - t0) * 1000.0

                if not refined:
                    idle_ms.append(t_ret)
                    tracker.update(fidx, [], cortex=cortex, emitter=emitter, vision_ms=t_ret)
                    live_fps = 1000.0 / max(0.1, t_ret)
                    if writer is not None:
                        if hud is not None:
                            writer.write(
                                hud.render_frame(
                                    frame,
                                    frame_idx=fidx,
                                    dets=[],
                                    track_updates=[],
                                    frame_ms=t_ret,
                                    live_fps=live_fps,
                                    encoder_calls=encoder_calls_total,
                                    encoder_skips=encoder_skips_total,
                                    active_track_ids=list(tracker.active_tracks.keys()),
                                    tracking_only=tracking_only,
                                )
                            )
                        else:
                            writer.write(
                                _draw_overlay(
                                    frame, fidx, [], [], live_fps, bank_kib, tracker.slm_calls_total,
                                    tracking_only=tracking_only,
                                )
                            )
                    frame_state = "IDLE"
                else:
                    t1 = time.perf_counter()
                    dets: List[Dict[str, Any]] = []
                    det_masks: List[Optional[np.ndarray]] = []
                    det_bytecodes: List[Optional[np.ndarray]] = []
                    pending_indices: List[int] = []
                    pending_masks: List[np.ndarray] = []

                    for c, motion_energy in refined:
                        s = c.to_summary_dict()
                        s["motion_energy"] = round(motion_energy, 3)
                        s["mask_256"] = c.mask_256
                        det_masks.append(c.mask_256)
                        det_bytecodes.append(None)
                        det_idx = len(dets)
                        dets.append(s)
                        if tracking_only or index is None:
                            s["top_3"] = [{"class": UNCLASSIFIED_LABEL, "dist_l1": -1}]
                            s["margin_1_2"] = 0.0
                        else:
                            needs_encode, matched_tr = tracker.should_classify_bbox(fidx, c.bbox_norm)
                            if not needs_encode and matched_tr is not None and matched_tr.locked_label is not None:
                                encoder_skips_total += 1
                                s["classification_skipped"] = True
                                s["label"] = matched_tr.locked_label
                                s["confidence"] = matched_tr.last_confidence
                                s["top_3"] = [{"class": matched_tr.locked_label, "dist_l1": matched_tr.last_dist_l1}]
                                s["margin_1_2"] = 0.0
                                s["below_min_confidence"] = False
                            else:
                                pending_indices.append(det_idx)
                                pending_masks.append(c.mask_256)

                    if pending_indices and index is not None:
                        batch_res, batch_vecs = index.encode_and_search_batch(
                            pending_masks,
                            top_k=3,
                            min_confidence=args.min_confidence,
                            max_topk_entropy=args.max_topk_entropy,
                            prune_mode=prune_mode,
                            encoder_fn=encoder_fn,
                            assume_binary=True,
                        )
                        encoder_calls_total += len(pending_indices)
                        for di, res, vec in zip(pending_indices, batch_res, batch_vecs):
                            s = dets[di]
                            s["top_3"] = [{"class": x["class"], "dist_l1": x["dist_l1"]} for x in res["top_k"]]
                            s["margin_1_2"] = res["margin_1_2"]
                            s["confidence"] = res["confidence"]
                            s["topk_entropy"] = res["topk_entropy"]
                            s["label"] = res["label"]
                            s["below_min_confidence"] = res["below_min_confidence"]
                            s["above_max_entropy"] = res["above_max_entropy"]
                            s["bytecode_128"] = vec
                            det_bytecodes[di] = vec

                    vis_ms = t_ret + (time.perf_counter() - t1) * 1000.0
                    active_ms.append(vis_ms)
                    live_fps = 1000.0 / max(0.1, vis_ms)

                    updates = tracker.update(fidx, dets, cortex=cortex, emitter=emitter, vision_ms=vis_ms)
                    for ghost_bbox in tracker.ghost_bboxes_this_frame:
                        guard.heal_ghost_roi(
                            bg_model, frame_small, ghost_bbox, frame_lab=getattr(guard, "_last_lab_cache", None)
                        )

                    if writer is not None:
                        if hud is not None:
                            writer.write(
                                hud.render_frame(
                                    frame,
                                    frame_idx=fidx,
                                    dets=dets,
                                    track_updates=updates,
                                    masks_256=det_masks,
                                    bytecodes=det_bytecodes,
                                    frame_ms=vis_ms,
                                    live_fps=live_fps,
                                    encoder_calls=encoder_calls_total,
                                    encoder_skips=encoder_skips_total,
                                    active_track_ids=list(tracker.active_tracks.keys()),
                                    tracking_only=tracking_only,
                                )
                            )
                        else:
                            writer.write(
                                _draw_overlay(
                                    frame, fidx, dets, updates, live_fps, bank_kib, tracker.slm_calls_total,
                                    tracking_only=tracking_only,
                                )
                            )
                    frame_state = "ACTIVE"

            if emitter is not None and (eval_frames % hb_interval == 0):
                all_lat = active_ms if active_ms else idle_ms
                med_lat = statistics.median(all_lat) if all_lat else 0.0
                hb_fps = (1000.0 / med_lat) if med_lat > 0 else 0.0
                emitter.emit_heartbeat(
                    frame_idx=fidx,
                    state=frame_state,
                    active_tracks=len(tracker.active_tracks),
                    fps_vision=hb_fps,
                    idle_gate_ratio=len(idle_ms) / float(max(1, eval_frames)),
                    slm_calls_total=tracker.slm_calls_total,
                    mode=mode_tag,
                )
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if emitter is not None:
            emitter.close()
        if cortex is not None and hasattr(cortex, "close"):
            cortex.close()

    jstat = tracker.jitter_summary()
    med_act = statistics.median(active_ms) if active_ms else 0.0
    act_fps = (1000.0 / med_act) if med_act > 0 else 0.0
    mode_label = "tracking_only" if tracking_only else "classified"
    print(
        f"[Optic Nerve v{__version__}] mode={mode_label} | encoder={encoder_name} | "
        f"prune={prune_mode.name.lower()} | bank={bank_items} protos ({bank_kib:.2f} KiB)",
        file=log_stream,
    )
    print(f"  Frames evaluated : {eval_frames} (idle={len(idle_ms)}, active={len(active_ms)})", file=log_stream)
    print(f"  Active vision    : {med_act:.2f} ms median ({act_fps:.1f} FPS pure CPU)", file=log_stream)
    print(f"  Tracks / Jitter  : {jstat['total_tracks']} tracks ({jstat['matured_tracks']} matured, {jstat['locked_tracks']} locked) | jitter {jstat['raw_jitter_rate']:.1%} -> {jstat['stable_jitter_rate']:.1%} (-{jstat['jitter_reduction_pct']:.1f}%)", file=log_stream)
    if not tracking_only:
        total_enc_ops = encoder_calls_total + encoder_skips_total
        saved_pct = (100.0 * encoder_skips_total / total_enc_ops) if total_enc_ops > 0 else 0.0
        print(f"  Geo60 128B calls : {encoder_calls_total} ({encoder_skips_total} skipped via class lock, -{saved_pct:.1f}%)", file=log_stream)
    print(f"  SLM calls        : {jstat['slm_calls_total']}", file=log_stream)
    if emitter is not None:
        print(f"  Events emitted   : {emitter.events_emitted} ({emitter.bytes_written / 1024.0:.2f} KiB) -> {args.emit_events} {emitter.counts_by_type}", file=log_stream)
    if args.out:
        print(f"  Output video     : {args.out}", file=log_stream)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli())
