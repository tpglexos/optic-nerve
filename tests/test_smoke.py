#!/usr/bin/env python3
"""
Autonomous smoke test suite for `optic_nerve` v0.7.1.
Verifies:
  1. CCTV reference bank (`assets/cctv_bank_512.npz`) integrity (< 50 KiB, Z_240 [0..239]).
  2. Compiled `_core` blackbox modules (`cue_consensus`, `fast_retina`) bit-exact determinism
     and Q8 policy contract (sum == 256).
  3. Q8 TemporalBackgroundModel idle gate short-circuit (0 false alarms on static/drifting scene).
  4. End-to-end CLI execution (`python -m optic_nerve --no-slm`) on a synthetic fixed-cam clip.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from optic_nerve import (
    DEFAULT_MAX_TOPK_ENTROPY,
    DEFAULT_MIN_CONFIDENCE,
    ENTROPY_SPIKE_ENTER,
    ENTROPY_SPIKE_EXIT,
    FOCUS_PRESETS,
    SCHEMA_VERSION,
    TRACKING_ONLY_MODE,
    UNCLASSIFIED_LABEL,
    UNKNOWN_LABEL,
    EventEmitter,
    Geo60_512Index,
    OutdoorMotionGuard,
    TemporalBackgroundModel,
    TemporalTracker,
    __version__,
    compute_label_shannon_entropy,
    compute_topk_shannon_entropy,
    dist_l1_to_confidence,
    extract_cue_lanes,
    extract_fast_candidates,
    fuse_consensus,
    load_geo60_encoder,
    project_bbox_to_ray,
)
from optic_nerve.__main__ import TRACKING_ONLY_BANNER, run_cli
from optic_nerve.build_bank import build_bank, extract_object_mask, run_cli as build_bank_cli

REPO_ROOT = Path(__file__).resolve().parents[1]
BANK_PATH = REPO_ROOT / "assets" / "cctv_bank_512.npz"


class TestOpticNerveSmoke(unittest.TestCase):
    def test_bank_integrity_and_size(self) -> None:
        self.assertTrue(BANK_PATH.is_file(), f"Missing bank: {BANK_PATH}")
        self.assertLess(BANK_PATH.stat().st_size, 50 * 1024, "CCTV bank must be < 50 KiB")
        idx = Geo60_512Index(BANK_PATH)
        self.assertEqual(idx.descriptors.shape[1], 512)
        self.assertEqual(idx.descriptors.dtype, np.uint8)
        self.assertGreaterEqual(int(idx.descriptors.min()), 0)
        self.assertLessEqual(int(idx.descriptors.max()), 239)
        # Exact self-match must give distance 0
        res = idx.search_l1_z240(idx.descriptors[0], top_k=3)
        self.assertEqual(res["top_k"][0]["dist_l1"], 0)

    def test_core_determinism_and_q8_presets(self) -> None:
        for name, pol in FOCUS_PRESETS.items():
            total = pol.w_chroma + pol.w_luma + pol.w_edge + pol.w_thermal + pol.w_motion
            self.assertEqual(total, 256, f"Preset {name} weights must sum to 256")

        rng = np.random.default_rng(12345)
        img = rng.integers(30, 220, size=(192, 256, 3), dtype=np.uint8)
        cv2.circle(img, (128, 96), 36, (20, 40, 220), -1)

        c1 = fuse_consensus(extract_cue_lanes(img), FOCUS_PRESETS["BALANCED"])
        c2 = fuse_consensus(extract_cue_lanes(img), FOCUS_PRESETS["BALANCED"])
        h1 = hashlib.sha256(c1.tobytes()).hexdigest()
        h2 = hashlib.sha256(c2.tobytes()).hexdigest()
        self.assertEqual(h1, h2)

    def test_idle_gate_short_circuit(self) -> None:
        rng = np.random.default_rng(2026)
        base = rng.integers(80, 160, size=(192, 256, 3), dtype=np.uint8)
        bg = TemporalBackgroundModel(active_diff_thresh=22, noise_floor=10)
        # Warm-up frame
        self.assertEqual(extract_fast_candidates(base, bg_model=bg, focus_policy="FIXED_CAM"), [])
        # 5 idle frames with mild sensor noise -> 0 false alarms
        for _ in range(5):
            noisy = np.clip(base.astype(np.int16) + rng.integers(-3, 4, size=base.shape), 0, 255).astype(np.uint8)
            cands = extract_fast_candidates(noisy, bg_model=bg, focus_policy="FIXED_CAM")
            self.assertEqual(cands, [])

    def test_cli_end_to_end_no_slm(self) -> None:
        enc, _name = load_geo60_encoder()
        dummy = np.zeros((256, 256), dtype=np.uint8)
        cv2.rectangle(dummy, (64, 64), (192, 192), 255, -1)
        vec = enc(dummy)
        self.assertEqual(vec.shape, (512,))
        self.assertEqual(vec.dtype, np.uint8)

        with tempfile.TemporaryDirectory() as tmpdir:
            vid_in = Path(tmpdir) / "in.mp4"
            vid_out = Path(tmpdir) / "out.mp4"
            writer = cv2.VideoWriter(str(vid_in), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
            rng = np.random.default_rng(7)
            bg = rng.integers(90, 140, size=(240, 320, 3), dtype=np.uint8)
            for t in range(30):
                frame = bg.copy()
                if t >= 10:
                    cx = 40 + (t - 10) * 10
                    cv2.rectangle(frame, (cx, 80), (cx + 36, 170), (20, 30, 210), -1)
                writer.write(frame)
            writer.release()

            rc = run_cli([
                "--source", str(vid_in),
                "--bank", str(BANK_PATH),
                "--out", str(vid_out),
                "--max-frames", "30",
                "--warmup-frames", "8",
                "--no-slm",
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(vid_out.is_file() and vid_out.stat().st_size > 0)

    def test_jsonl_event_emitter_lifecycle_and_no_spam(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ev_path = Path(tmpdir) / "events.jsonl"
            tracker = TemporalTracker(window_size=7, mature_frames=5, max_missed=3)
            with EventEmitter(ev_path, node_id="cam-test-01") as emitter:
                # 15 consecutive frames of a stable object -> should emit track_created (1) & track_classified (1, NO spam)
                for fidx in range(15):
                    det = {
                        "bbox": [0.20 + fidx * 0.005, 0.30, 0.12, 0.25],
                        "area_ratio": 0.03,
                        "contrast_score": 0.65,
                        "top_3": [
                            {"class": "pedestrian", "dist_l1": 1800},
                            {"class": "vehicle", "dist_l1": 2800},
                            {"class": "animal", "dist_l1": 3100},
                        ],
                        "margin_1_2": 0.357,
                    }
                    tracker.update(fidx, [det], cortex=None, emitter=emitter, vision_ms=9.5)
                    if fidx == 9:
                        emitter.emit_heartbeat(fidx, "ACTIVE", len(tracker.active_tracks), 105.0, 0.0, 0)

                # 5 empty frames -> track expires and emits track_lost (1)
                for fidx in range(15, 20):
                    tracker.update(fidx, [], cortex=None, emitter=emitter, vision_ms=1.2)

            lines = [ln for ln in ev_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            events = [json.loads(ln) for ln in lines]
            types = [e["event_type"] for e in events]

            for ev in events:
                self.assertEqual(ev["schema_version"], SCHEMA_VERSION)
                self.assertEqual(ev["node_id"], "cam-test-01")
                self.assertIsInstance(ev["timestamp_ms"], int)
                self.assertIsInstance(ev["frame_idx"], int)
                self.assertIsInstance(ev["payload"], dict)

            self.assertEqual(types.count("track_created"), 1)
            self.assertEqual(types.count("track_classified"), 1, "track_classified must not spam frame-by-frame")
            self.assertEqual(types.count("track_lost"), 1)
            self.assertEqual(types.count("heartbeat"), 1)

            cls_ev = next(e for e in events if e["event_type"] == "track_classified")
            for k in ("track_id", "class", "confidence_tier", "dist_l1", "geo60_margin", "bbox", "slm_invoked", "latency_ms"):
                self.assertIn(k, cls_ev["payload"])
            self.assertEqual(cls_ev["payload"]["class"], "pedestrian")
            self.assertEqual(cls_ev["payload"]["confidence_tier"], "FAST_IDENTIFIED")

    def test_tracking_only_mode_without_plugin_emits_unclassified_and_banner(self) -> None:
        self.assertEqual(__version__, "0.8.3")

        with tempfile.TemporaryDirectory() as tmpdir:
            vid_in = Path(tmpdir) / "in.mp4"
            ev_no_plugin = Path(tmpdir) / "events_no_plugin.jsonl"
            ev_missing_plugin = Path(tmpdir) / "events_missing_plugin.jsonl"
            ev_valid_plugin = Path(tmpdir) / "events_valid_plugin.jsonl"

            writer = cv2.VideoWriter(str(vid_in), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
            rng = np.random.default_rng(7)
            bg = rng.integers(90, 140, size=(240, 320, 3), dtype=np.uint8)
            for t in range(36):
                frame = bg.copy()
                if 10 <= t < 26:
                    cx = 40 + (t - 10) * 10
                    cv2.rectangle(frame, (cx, 80), (cx + 36, 170), (20, 30, 210), -1)
                writer.write(frame)
            writer.release()

            # 1. Without --geo60-plugin -> stderr banner + strictly "unclassified" & confidence == 0.0
            err_buf = io.StringIO()
            out_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf), contextlib.redirect_stdout(out_buf):
                rc = run_cli([
                    "--source", str(vid_in),
                    "--bank", str(BANK_PATH),
                    "--emit-events", str(ev_no_plugin),
                    "--node-id", "cam-oob-01",
                    "--max-frames", "36",
                    "--warmup-frames", "8",
                    "--heartbeat-frames", "10",
                    "--no-slm",
                ])
            self.assertEqual(rc, 0)
            self.assertIn(TRACKING_ONLY_BANNER, err_buf.getvalue())

            events = [
                json.loads(ln)
                for ln in ev_no_plugin.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertGreater(len(events), 0)
            created_evs = [e for e in events if e["event_type"] == "track_created"]
            classified_evs = [e for e in events if e["event_type"] == "track_classified"]
            lost_evs = [e for e in events if e["event_type"] == "track_lost"]
            self.assertGreaterEqual(len(created_evs), 1)
            self.assertGreaterEqual(len(classified_evs), 1)

            bank_classes = set(Geo60_512Index(BANK_PATH).class_labels)
            for ev in events:
                self.assertEqual(ev["schema_version"], SCHEMA_VERSION)
                self.assertEqual(ev["payload"].get("mode"), TRACKING_ONLY_MODE)

            for ev in created_evs:
                p = ev["payload"]
                self.assertEqual(p["label"], UNCLASSIFIED_LABEL)
                self.assertEqual(p["confidence"], 0.0)
                self.assertNotIn(p["label"], bank_classes)

            for ev in classified_evs:
                p = ev["payload"]
                self.assertEqual(p["class"], UNCLASSIFIED_LABEL)
                self.assertEqual(p["label"], UNCLASSIFIED_LABEL)
                self.assertEqual(p["confidence"], 0.0)
                self.assertEqual(p["confidence_tier"], "TRACKING_ONLY")
                self.assertEqual(p["dist_l1"], -1)
                self.assertFalse(p["slm_invoked"])
                self.assertNotIn(p["class"], bank_classes)

            for ev in lost_evs:
                self.assertEqual(ev["payload"]["final_class"], UNCLASSIFIED_LABEL)

            # 2. Nonexistent --geo60-plugin path -> graceful tracking-only banner, zero random tags
            err_missing = io.StringIO()
            with contextlib.redirect_stderr(err_missing), contextlib.redirect_stdout(io.StringIO()):
                rc_m = run_cli([
                    "--source", str(vid_in),
                    "--geo60-plugin", str(Path(tmpdir) / "does_not_exist.py"),
                    "--emit-events", str(ev_missing_plugin),
                    "--max-frames", "30",
                    "--warmup-frames", "8",
                    "--no-slm",
                ])
            self.assertEqual(rc_m, 0)
            self.assertIn(TRACKING_ONLY_BANNER, err_missing.getvalue())
            m_events = [
                json.loads(ln)
                for ln in ev_missing_plugin.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            for ev in m_events:
                if ev["event_type"] == "track_classified":
                    self.assertEqual(ev["payload"]["class"], UNCLASSIFIED_LABEL)
                    self.assertEqual(ev["payload"]["confidence"], 0.0)

            # 3. Valid --geo60-plugin -> NO tracking-only banner, real classification preserved
            idx = Geo60_512Index(BANK_PATH)
            expected_cls = idx.class_labels[0]
            proto_bytes = idx.descriptors[0].tolist()
            plugin_file = Path(tmpdir) / "valid_plugin.py"
            plugin_file.write_text(
                "import numpy as np\n"
                f"_PROTO = np.array({proto_bytes!r}, dtype=np.uint8)\n"
                "def encode_mask_512(mask_256):\n"
                "    return _PROTO.copy()\n",
                encoding="utf-8",
            )
            err_valid = io.StringIO()
            with contextlib.redirect_stderr(err_valid), contextlib.redirect_stdout(io.StringIO()):
                rc_v = run_cli([
                    "--source", str(vid_in),
                    "--bank", str(BANK_PATH),
                    "--geo60-plugin", f"{plugin_file}:encode_mask_512",
                    "--emit-events", str(ev_valid_plugin),
                    "--max-frames", "36",
                    "--warmup-frames", "8",
                    "--no-slm",
                ])
            self.assertEqual(rc_v, 0)
            self.assertNotIn(TRACKING_ONLY_BANNER, err_valid.getvalue())
            v_events = [
                json.loads(ln)
                for ln in ev_valid_plugin.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            v_cls = [e for e in v_events if e["event_type"] == "track_classified"]
            self.assertGreaterEqual(len(v_cls), 1)
            for ev in v_cls:
                self.assertEqual(ev["payload"]["class"], expected_cls)
                self.assertEqual(ev["payload"]["dist_l1"], 0)
                self.assertNotIn("mode", ev["payload"])

    def test_stop_and_go_no_ghost_blob_and_shadow_rejection(self) -> None:
        """
        Regression test ("Stop-and-Go Ghost Test") for outdoor scenes:
          1. Stable textured outdoor background (20 frames).
          2. Foreground rectangle (+ attached darker cast shadow) enters to center,
             stops completely still in the center for 40 frames, then walks toward
             the left edge for 30 frames.
        Verifies:
          - At the end of the sequence, the moving track near the left edge exists.
          - ZERO persistent ghost tracks remain at the center stop coordinates.
          - Newly-uncovered warmup ghosts with near-zero inter-frame delta expire & heal.
          - Pure cast shadows are rejected by strict MOG2 (>200) + Lab shadow guard.
        """
        rng = np.random.default_rng(2026082)
        h, w = 240, 320
        # Greenish textured outdoor lawn background
        bg = np.empty((h, w, 3), dtype=np.uint8)
        bg[:, :, 0] = rng.integers(55, 80, size=(h, w), dtype=np.uint8)
        bg[:, :, 1] = rng.integers(125, 155, size=(h, w), dtype=np.uint8)
        bg[:, :, 2] = rng.integers(60, 85, size=(h, w), dtype=np.uint8)

        rect_w, rect_h = 34, 88
        rect_y = 76
        center_x = 144  # center norm x ~ 0.45..0.56 (centroid ~ 0.50)

        def _draw_person_with_shadow(base: np.ndarray, rx: int) -> np.ndarray:
            frame = base.copy()
            # Cast shadow on grass to the left of the person (0.6x luma, same hue)
            sx1 = max(0, rx - 22)
            sx2 = max(sx1 + 1, rx)
            sy1 = rect_y + 18
            sy2 = min(h, rect_y + rect_h)
            frame[sy1:sy2, sx1:sx2] = (frame[sy1:sy2, sx1:sx2].astype(np.uint16) * 60 // 100).astype(np.uint8)
            # High-contrast foreground person silhouette
            cv2.rectangle(frame, (rx, rect_y), (rx + rect_w, rect_y + rect_h), (25, 30, 210), -1)
            return frame

        # Build 98-frame Stop-and-Go sequence:
        #   0..19 : stable background (20 frames)
        #  20..27 : enters from right into center (8 frames)
        #  28..67 : stopped completely at center_x=144 (40 frames)
        #  68..97 : walks toward left edge (30 frames, ending at x=24)
        frames: list[np.ndarray] = []
        for t in range(98):
            if t < 20:
                frames.append(bg.copy())
            elif t < 28:
                rx = int(round(256 - (t - 20) * ((256 - center_x) / 7.0)))
                frames.append(_draw_person_with_shadow(bg, rx))
            elif t < 68:
                frames.append(_draw_person_with_shadow(bg, center_x))
            else:
                rx = max(14, center_x - (t - 67) * 4)
                frames.append(_draw_person_with_shadow(bg, rx))

        # --- Part A: Run full OutdoorMotionGuard + TemporalTracker pipeline on Stop-and-Go ---
        bg_model = TemporalBackgroundModel(active_diff_thresh=20, noise_floor=8)
        guard = OutdoorMotionGuard(max_dim=256, active_bg_lr=0.0015, shadow_reject=True, enable_fg_bg_lock=True)
        tracker = TemporalTracker(window_size=7, mature_frames=5, max_missed=6, tracking_only=True, ghost_static_frames=16)

        for fidx, frame in enumerate(frames):
            fsmall = guard.resize_small(frame)
            if fidx < 15:
                guard.compute_frame_diff(fsmall)
                guard.update_shadow_mask(fsmall, learning_rate=guard.select_learning_rate(is_warmup=True, has_active_tracks=False), morph=False)
                extract_fast_candidates(
                    frame, max_dim=256, min_area_ratio=0.005, max_candidates=4,
                    bg_model=bg_model, focus_policy="FIXED_CAM", idle_thresh=0.004,
                    motion_shift=guard.select_motion_shift(is_warmup=True, has_active_tracks=False),
                )
                continue

            has_live = bool(tracker.active_tracks)
            protected = tracker.protected_bboxes()
            bg_snap = guard.snapshot_bg(bg_model) if protected else None
            cands = extract_fast_candidates(
                frame, max_dim=256, min_area_ratio=0.005, max_candidates=4,
                bg_model=bg_model, focus_policy="FIXED_CAM", idle_thresh=0.004,
                motion_shift=guard.select_motion_shift(is_warmup=False, has_active_tracks=has_live),
            )
            if bg_snap is not None:
                guard.restore_protected_rois(bg_model, bg_snap, protected)
            fdiff = guard.compute_frame_diff(fsmall)
            strict_fg = guard.update_shadow_mask(
                fsmall,
                learning_rate=guard.select_learning_rate(is_warmup=False, has_active_tracks=bool(cands or has_live)),
                morph=bool(cands),
            )
            refined = guard.refine_candidates(cands, fsmall, fdiff, strict_fg, bg_model, min_area_ratio=0.005)
            dets = []
            for c, me in refined:
                s = c.to_summary_dict()
                s["motion_energy"] = me
                s["top_3"] = [{"class": UNCLASSIFIED_LABEL, "dist_l1": -1}]
                s["margin_1_2"] = 0.0
                dets.append(s)
            tracker.update(fidx, dets, cortex=None, emitter=None, vision_ms=5.0)
            for gbox in tracker.ghost_bboxes_this_frame:
                guard.heal_ghost_roi(bg_model, fsmall, gbox)

        active = list(tracker.active_tracks.values())
        self.assertGreaterEqual(len(active), 1, "Moving left-side track must still be active at end of sequence")
        left_tracks = [tr for tr in active if (tr.bbox[0] + 0.5 * tr.bbox[2]) < 0.30]
        center_ghosts = [tr for tr in active if 0.38 <= (tr.bbox[0] + 0.5 * tr.bbox[2]) <= 0.62]
        self.assertEqual(len(left_tracks), 1, f"Expected 1 moving track on the left, got active={[(t.track_id, t.bbox) for t in active]}")
        self.assertEqual(len(center_ghosts), 0, f"Found persistent center ghost track(s): {[(t.track_id, t.bbox) for t in center_ghosts]}")

        # Also verify end-to-end CLI with --bg-lr and --emit-events on the exact same video
        with tempfile.TemporaryDirectory() as tmpdir:
            vid_in = Path(tmpdir) / "stop_and_go.mp4"
            ev_out = Path(tmpdir) / "events.jsonl"
            writer = cv2.VideoWriter(str(vid_in), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
            for fr in frames:
                writer.write(fr)
            writer.release()

            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                rc = run_cli([
                    "--source", str(vid_in),
                    "--emit-events", str(ev_out),
                    "--max-frames", str(len(frames)),
                    "--warmup-frames", "15",
                    "--bg-lr", "0.0015",
                    "--ghost-static-frames", "16",
                    "--no-slm",
                ])
            self.assertEqual(rc, 0)
            evs = [json.loads(ln) for ln in ev_out.read_text(encoding="utf-8").splitlines() if ln.strip()]
            # Reconstruct live tracks at end of CLI run from JSONL v1.0 stream
            live_cli: dict[int, tuple[float, float, float, float]] = {}
            for ev in evs:
                et = ev["event_type"]
                p = ev["payload"]
                if et in ("track_created", "track_classified"):
                    live_cli[int(p["track_id"])] = tuple(p["bbox"])
                elif et == "track_lost":
                    live_cli.pop(int(p["track_id"]), None)
            cli_center_ghosts = [
                (tid, bb) for tid, bb in live_cli.items() if 0.38 <= (bb[0] + 0.5 * bb[2]) <= 0.62
            ]
            self.assertEqual(len(cli_center_ghosts), 0, f"CLI left center ghost(s): {cli_center_ghosts}")

        # --- Part B: Warmup-present object leaves -> newly-uncovered center ghost must expire & heal ---
        bg2 = TemporalBackgroundModel(active_diff_thresh=20, noise_floor=8)
        guard2 = OutdoorMotionGuard(max_dim=256, active_bg_lr=0.0015, shadow_reject=False, enable_fg_bg_lock=True)
        tracker2 = TemporalTracker(window_size=7, mature_frames=5, max_missed=6, tracking_only=True, ghost_static_frames=12)

        for t in range(55):
            if t < 18:
                # Object already parked at center during entire warmup!
                frame = bg.copy()
                cv2.rectangle(frame, (center_x, rect_y), (center_x + rect_w, rect_y + rect_h), (25, 30, 210), -1)
            else:
                # Object walks rapidly left, uncovering empty grass at center (classic ghost!)
                rx = max(12, center_x - (t - 17) * 5)
                frame = bg.copy()
                cv2.rectangle(frame, (rx, rect_y), (rx + rect_w, rect_y + rect_h), (25, 30, 210), -1)

            fsmall = guard2.resize_small(frame)
            if t < 15:
                guard2.compute_frame_diff(fsmall)
                extract_fast_candidates(frame, max_dim=256, min_area_ratio=0.005, max_candidates=4, bg_model=bg2, focus_policy="FIXED_CAM", motion_shift=3)
                continue

            cands2 = extract_fast_candidates(frame, max_dim=256, min_area_ratio=0.005, max_candidates=4, bg_model=bg2, focus_policy="FIXED_CAM", motion_shift=8)
            fdiff2 = guard2.compute_frame_diff(fsmall)
            refined2 = guard2.refine_candidates(cands2, fsmall, fdiff2, None, bg2, min_area_ratio=0.005)
            dets2 = []
            for c, me in refined2:
                s = c.to_summary_dict()
                s["motion_energy"] = me
                s["top_3"] = [{"class": UNCLASSIFIED_LABEL, "dist_l1": -1}]
                s["margin_1_2"] = 0.0
                dets2.append(s)
            tracker2.update(t, dets2, cortex=None, emitter=None, vision_ms=5.0)
            for gbox in tracker2.ghost_bboxes_this_frame:
                guard2.heal_ghost_roi(bg2, fsmall, gbox)

        self.assertGreaterEqual(tracker2.ghosts_expired_total, 1, "Inter-frame delta anti-ghost filter must expire uncovered warmup ghost")
        self.assertGreaterEqual(guard2.ghost_heals_total, 1, "Expired ghost ROI must be healed into background model")
        remaining_center_ghosts = [
            tr for tr in tracker2.active_tracks.values() if 0.38 <= (tr.bbox[0] + 0.5 * tr.bbox[2]) <= 0.62
        ]
        self.assertEqual(len(remaining_center_ghosts), 0, "Zero center ghosts may persist after anti-ghost expiry")

        # --- Part C: Pure cast-shadow rejection via strict MOG2 (>200) ---
        g_shadow = OutdoorMotionGuard(max_dim=256, shadow_reject=True)
        bg_small = g_shadow.resize_small(bg)
        for _ in range(25):
            g_shadow.update_shadow_mask(bg_small, learning_rate=0.05, morph=False)
        # Cast a 0.65x darker shadow rectangle onto grass (same chromaticity)
        shadow_frame = bg_small.copy()
        shadow_frame[60:150, 90:160] = (shadow_frame[60:150, 90:160].astype(np.uint16) * 65 // 100).astype(np.uint8)
        strict_shadow_mask = g_shadow.update_shadow_mask(shadow_frame, learning_rate=0.0015, morph=True)
        self.assertIsNotNone(strict_shadow_mask)
        shadow_fg_ratio = float((strict_shadow_mask[60:150, 90:160] > 0).mean())
        self.assertLess(shadow_fg_ratio, 0.10, f"Strict MOG2 (>200) must discard cast shadows, got ratio={shadow_fg_ratio:.3f}")

    def test_class_lock_and_encoder_call_reduction(self) -> None:
        """
        Verify v0.8.3 Track-Level Class Lock & Adaptive Cadence:
          - After 3 consistent confident classifications (`lock_votes=3`), the track locks its class.
          - Subsequent noisy frames (different class or low confidence) do NOT mutate `locked_label`.
          - Geo60 encoder calls throttle to 1 per `recheck_interval=12` frames (>80% reduction).
        """
        tracker = TemporalTracker(
            window_size=7,
            mature_frames=5,
            max_missed=6,
            lock_votes=3,
            recheck_interval=12,
            min_confidence=0.45,
        )
        encode_calls = 0
        total_frames = 50
        for fidx in range(total_frames):
            bbox = (0.10 + fidx * 0.01, 0.30, 0.10, 0.22)
            needs_encode, matched = tracker.should_classify_bbox(fidx, bbox)
            if not needs_encode and matched is not None and matched.locked_label is not None:
                det = {
                    "bbox": list(bbox),
                    "area_ratio": 0.022,
                    "classification_skipped": True,
                    "label": matched.locked_label,
                    "confidence": matched.last_confidence,
                    "top_3": [{"class": matched.locked_label, "dist_l1": matched.last_dist_l1}],
                    "margin_1_2": 0.0,
                    "motion_energy": 8.0,
                }
            else:
                encode_calls += 1
                # First 3 encodes -> confident "pedestrian"; later rechecks inject noisy "vehicle" / low-conf!
                if encode_calls <= 3:
                    cls_name, d1, conf = "pedestrian", 1700, dist_l1_to_confidence(1700)
                else:
                    cls_name, d1, conf = "vehicle", 1900, dist_l1_to_confidence(1900)
                det = {
                    "bbox": list(bbox),
                    "area_ratio": 0.022,
                    "label": cls_name,
                    "confidence": conf,
                    "below_min_confidence": conf < 0.45,
                    "top_3": [{"class": cls_name, "dist_l1": d1}],
                    "margin_1_2": 0.30,
                    "motion_energy": 8.0,
                }
            updates = tracker.update(fidx, [det], cortex=None, emitter=None, vision_ms=4.0)
            self.assertEqual(len(updates), 1)
            if fidx >= 2:
                self.assertEqual(updates[0]["locked_label"], "pedestrian")
                self.assertEqual(updates[0]["stable_label"], "pedestrian")

        # 3 initial lock votes + rechecks at frames 14, 26, 38 -> only 6 calls out of 50 (88% saved!)
        self.assertLessEqual(encode_calls, 7, f"Expected >85% encoder call reduction, got {encode_calls}/{total_frames}")
        tr = next(iter(tracker.active_tracks.values()))
        self.assertEqual(tr.locked_label, "pedestrian")
        self.assertEqual(tr.last_stable_label, "pedestrian")

        # End-to-end CLI check with a call-counting plugin
        idx = Geo60_512Index(BANK_PATH)
        proto_bytes = idx.descriptors[0].tolist()
        expected_cls = idx.class_labels[0]
        with tempfile.TemporaryDirectory() as tmpdir:
            vid_in = Path(tmpdir) / "walk.mp4"
            count_file = Path(tmpdir) / "calls.txt"
            plugin_file = Path(tmpdir) / "counting_plugin.py"
            plugin_file.write_text(
                "import numpy as np\n"
                "from pathlib import Path\n"
                f"_PROTO = np.array({proto_bytes!r}, dtype=np.uint8)\n"
                f"_COUNT = Path({str(count_file)!r})\n"
                "def encode_mask_512(mask_256):\n"
                "    n = int(_COUNT.read_text()) if _COUNT.exists() else 0\n"
                "    _COUNT.write_text(str(n + 1))\n"
                "    return _PROTO.copy()\n",
                encoding="utf-8",
            )
            writer = cv2.VideoWriter(str(vid_in), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
            rng = np.random.default_rng(19)
            bg = rng.integers(85, 135, size=(240, 320, 3), dtype=np.uint8)
            for t in range(55):
                frame = bg.copy()
                if t >= 15:
                    cx = 20 + (t - 15) * 6
                    cv2.rectangle(frame, (cx, 75), (cx + 34, 165), (20, 30, 215), -1)
                writer.write(frame)
            writer.release()

            out_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(io.StringIO()):
                rc = run_cli([
                    "--source", str(vid_in),
                    "--bank", str(BANK_PATH),
                    "--geo60-plugin", f"{plugin_file}:encode_mask_512",
                    "--max-frames", "55",
                    "--warmup-frames", "12",
                    "--lock-votes", "3",
                    "--recheck-interval", "12",
                    "--no-slm",
                ])
            self.assertEqual(rc, 0)
            cli_calls = int(count_file.read_text().strip())
            self.assertLess(cli_calls, 12, f"CLI class lock should heavily cut Geo60 calls, got {cli_calls} over 40 active frames")
            self.assertIn("skipped via class lock", out_buf.getvalue())
            self.assertTrue(expected_cls)

    def test_wind_sway_ghost_expires_and_heals_without_killing_paused_walker(self) -> None:
        """
        Verify v0.8.3 Anti-Foliage Wind-Sway Ghost Expiry:
          1. An oscillating foliage/grass blob with HIGH motion_energy (>5.0) but
             negligible net translation (<0.028) expires as STATIC_SWAY_GHOST
             before 25 frames and heals the background (0 residual tracks).
          2. A real walker that traveled >= 0.05 before pausing is NOT expired.
        """
        rng = np.random.default_rng(2026083)
        h, w = 240, 320
        bg = np.empty((h, w, 3), dtype=np.uint8)
        bg[:, :, 0] = rng.integers(50, 75, size=(h, w), dtype=np.uint8)
        bg[:, :, 1] = rng.integers(120, 150, size=(h, w), dtype=np.uint8)
        bg[:, :, 2] = rng.integers(55, 80, size=(h, w), dtype=np.uint8)

        bg_model = TemporalBackgroundModel(active_diff_thresh=20, noise_floor=8)
        guard = OutdoorMotionGuard(max_dim=256, active_bg_lr=0.0015, shadow_reject=False, enable_fg_bg_lock=True)
        tracker = TemporalTracker(
            window_size=7,
            mature_frames=5,
            max_missed=6,
            tracking_only=True,
            ghost_static_frames=16,
            sway_static_frames=22,
        )

        # Warmup on static lawn (15 frames)
        for _ in range(15):
            fsmall = guard.resize_small(bg)
            guard.compute_frame_diff(fsmall)
            extract_fast_candidates(bg, max_dim=256, min_area_ratio=0.005, max_candidates=4, bg_model=bg_model, focus_policy="FIXED_CAM", motion_shift=3)

        # 25 frames of high-energy wind-swaying bush in place (alternating brightness + +-2 px jitter -> motion_energy > 5.0!)
        saw_high_motion = False
        for t in range(25):
            frame = bg.copy()
            dx = 2 if (t % 2 == 0) else -2
            col = (25, 215, 35) if (t % 2 == 0) else (15, 60, 20)
            cv2.rectangle(frame, (140 + dx, 80), (176 + dx, 160), col, -1)

            fsmall = guard.resize_small(frame)
            has_live = bool(tracker.active_tracks)
            protected = tracker.protected_bboxes()
            snap = guard.snapshot_bg(bg_model) if protected else None
            cands = extract_fast_candidates(
                frame, max_dim=256, min_area_ratio=0.005, max_candidates=4,
                bg_model=bg_model, focus_policy="FIXED_CAM", idle_thresh=0.004,
                motion_shift=guard.select_motion_shift(is_warmup=False, has_active_tracks=has_live),
            )
            if snap is not None:
                guard.restore_protected_rois(bg_model, snap, protected)
            fdiff = guard.compute_frame_diff(fsmall)
            refined = guard.refine_candidates(cands, fsmall, fdiff, None, bg_model, min_area_ratio=0.005)
            dets = []
            for c, me in refined:
                if me > 5.0:
                    saw_high_motion = True
                s = c.to_summary_dict()
                s["motion_energy"] = me
                s["top_3"] = [{"class": UNCLASSIFIED_LABEL, "dist_l1": -1}]
                s["margin_1_2"] = 0.0
                dets.append(s)
            tracker.update(15 + t, dets, cortex=None, emitter=None, vision_ms=4.0)
            for gbox in tracker.ghost_bboxes_this_frame:
                guard.heal_ghost_roi(bg_model, fsmall, gbox)

        self.assertTrue(saw_high_motion, "Test setup must produce motion_energy > 5.0 to simulate wind sway")
        self.assertGreaterEqual(tracker.sway_ghosts_expired_total, 1, "Wind-swaying static blob must expire as STATIC_SWAY_GHOST before 25 frames")
        self.assertGreaterEqual(guard.ghost_heals_total, 1, "Expiring STATIC_SWAY_GHOST must call heal_ghost_roi")

        # After healing, verify 0 residual active tracks when wind settles to healed background
        for extra in range(8):
            fsmall = guard.resize_small(bg)
            cands = extract_fast_candidates(bg, max_dim=256, min_area_ratio=0.005, max_candidates=4, bg_model=bg_model, focus_policy="FIXED_CAM", motion_shift=4)
            tracker.update(40 + extra, [], cortex=None, emitter=None, vision_ms=2.0)
        self.assertEqual(len(tracker.active_tracks), 0)

        # Part B: A walker who traveled >= 0.05 before stopping for 30 frames must survive
        walker_tracker = TemporalTracker(sway_static_frames=22, ghost_static_frames=16, tracking_only=True)
        for f in range(40):
            x = (0.10 + f * 0.02) if f < 10 else 0.30  # travels 0.20 >> 0.05, then pauses 30 frames
            det = {
                "bbox": [x, 0.30, 0.10, 0.22],
                "area_ratio": 0.022,
                "motion_energy": 6.0 if f < 10 else 0.2,
                "top_3": [{"class": UNCLASSIFIED_LABEL, "dist_l1": -1}],
                "margin_1_2": 0.0,
            }
            walker_tracker.update(f, [det], cortex=None, emitter=None, vision_ms=3.0)
        self.assertEqual(len(walker_tracker.active_tracks), 1, "Paused walker that entered from outside must NOT be killed")
        self.assertEqual(walker_tracker.sway_ghosts_expired_total, 0)

    def test_confidence_gate_returns_unknown_for_high_dist_l1(self) -> None:
        """
        Verify v0.8.3 Confidence Gate (`--min-confidence 0.45`):
          - High circular L1 distance (confidence < 0.45) returns label == 'unknown'
            and does NOT contribute votes toward `locked_label`.
          - Exact prototype match (dist_l1 == 0) returns confidence == 1.0 and bank class.
        """
        idx = Geo60_512Index(BANK_PATH)

        # Exact match passes confidence gate with 1.0
        res_exact = idx.search_l1_z240(idx.descriptors[0], top_k=3, min_confidence=DEFAULT_MIN_CONFIDENCE)
        self.assertEqual(res_exact["confidence"], 1.0)
        self.assertFalse(res_exact["below_min_confidence"])
        self.assertEqual(res_exact["label"], idx.class_labels[0])

        # High-distance amorphous noise descriptor (antipodal in Z_240 -> huge L1 dist)
        rng = np.random.default_rng(999)
        noisy_vec = rng.integers(0, 240, size=(512,), dtype=np.uint8)
        res_noisy = idx.search_l1_z240(noisy_vec, top_k=3, min_confidence=DEFAULT_MIN_CONFIDENCE)
        self.assertLess(res_noisy["confidence"], DEFAULT_MIN_CONFIDENCE)
        self.assertTrue(res_noisy["below_min_confidence"])
        self.assertEqual(res_noisy["label"], UNKNOWN_LABEL)

        # Verify low-confidence detections never lock a track in TemporalTracker
        tracker = TemporalTracker(lock_votes=3, min_confidence=DEFAULT_MIN_CONFIDENCE)
        for f in range(6):
            det = {
                "bbox": [0.20 + f * 0.02, 0.30, 0.10, 0.20],
                "area_ratio": 0.02,
                "label": res_noisy["label"],
                "confidence": res_noisy["confidence"],
                "below_min_confidence": res_noisy["below_min_confidence"],
                "top_3": [{"class": x["class"], "dist_l1": x["dist_l1"]} for x in res_noisy["top_k"]],
                "margin_1_2": res_noisy["margin_1_2"],
                "motion_energy": 6.0,
            }
            updates = tracker.update(f, [det], cortex=None, emitter=None, vision_ms=4.0)
            self.assertEqual(updates[0]["stable_label"], UNKNOWN_LABEL)
            self.assertIsNone(updates[0]["locked_label"])
        tr = next(iter(tracker.active_tracks.values()))
        self.assertIsNone(tr.locked_label)

    def test_build_bank_e2e_and_classification(self) -> None:
        """
        Verify `optic_nerve.build_bank` E2E:
          - Compiles a custom `.npz` bank from 2 distinct geometric classes
            (`gear_ring` vs `cross_bracket`) via `--geo60-plugin`.
          - Validates binary schema compatibility with `Geo60_512Index`.
          - Confirms accurate classification of both parts, hidden-file & min-area
            filtering, alpha/otsu/bg_diff extraction, morph variants, and `[WARN]`
            ambiguity detection when inter-class L1 < 25.
        """
        def _make_gear_ring_rgba(size: int = 160) -> np.ndarray:
            rgba = np.zeros((size, size, 4), dtype=np.uint8)
            c = size // 2
            cv2.circle(rgba, (c, c), 52, (40, 180, 220, 255), -1)
            cv2.circle(rgba, (c, c), 22, (0, 0, 0, 0), -1)
            return rgba

        def _make_cross_bracket_bgr(size: int = 160, dark_bg: bool = False) -> np.ndarray:
            bg_val = 20 if dark_bg else 235
            fg_val = 230 if dark_bg else 30
            img = np.full((size, size, 3), bg_val, dtype=np.uint8)
            c = size // 2
            cv2.rectangle(img, (c - 16, c - 56), (c + 16, c + 56), (fg_val, fg_val, fg_val), -1)
            cv2.rectangle(img, (c - 56, c - 16), (c + 56, c + 16), (fg_val, fg_val, fg_val), -1)
            return img

        with tempfile.TemporaryDirectory() as tmpdir:
            td = Path(tmpdir)
            ds = td / "dataset"
            (ds / "gear_ring").mkdir(parents=True)
            (ds / "cross_bracket").mkdir(parents=True)
            (ds / ".hidden_class").mkdir(parents=True)

            # gear_ring: RGBA with real alpha + tiny noise image (< min_area) + hidden file
            cv2.imwrite(str(ds / "gear_ring" / "ring_01.png"), _make_gear_ring_rgba(160))
            cv2.imwrite(str(ds / "gear_ring" / ".hidden.png"), _make_gear_ring_rgba(160))
            tiny_noise = np.zeros((64, 64, 4), dtype=np.uint8)
            tiny_noise[30:34, 30:34] = (255, 255, 255, 255)  # 16 px < min_area=64
            cv2.imwrite(str(ds / "gear_ring" / "noise_tiny.png"), tiny_noise)

            # cross_bracket: light background & dark background (Otsu polarity auto-detection)
            cv2.imwrite(str(ds / "cross_bracket" / "cross_light.png"), _make_cross_bracket_bgr(160, dark_bg=False))
            cv2.imwrite(str(ds / "cross_bracket" / "cross_dark.jpg"), _make_cross_bracket_bgr(160, dark_bg=True))
            cv2.imwrite(str(ds / ".hidden_class" / "skip.png"), _make_cross_bracket_bgr(160))

            # Deterministic blackbox test plugin (delegates to public placeholder Z_240 encoder)
            plugin_file = td / "det_plugin.py"
            plugin_file.write_text(
                "from optic_nerve.geo60_adapter import public_placeholder_z240_encoder\n"
                "def encode_mask(mask_256):\n"
                "    return public_placeholder_z240_encoder(mask_256)\n",
                encoding="utf-8",
            )

            out_npz = td / "custom_bank.npz"
            out_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf):
                rc = build_bank_cli([
                    "--input-dir", str(ds),
                    "--output", str(out_npz),
                    "--geo60-plugin", f"{plugin_file}:encode_mask",
                    "--mask-mode", "auto",
                    "--morph-variants",
                    "--min-area", "64",
                ])
            self.assertEqual(rc, 0)
            self.assertTrue(out_npz.is_file())
            report_txt = out_buf.getvalue()
            self.assertIn("gear_ring", report_txt)
            self.assertIn("cross_bracket", report_txt)
            self.assertIn("KiB", report_txt)
            self.assertNotIn(".hidden_class", report_txt)

            # Verify exact .npz schema compatibility with cctv_bank_512.npz
            raw_npz = np.load(out_npz, allow_pickle=True)
            for key in ("descriptors", "labels", "class_names", "filenames", "sources"):
                self.assertIn(key, raw_npz.files)
            self.assertEqual(raw_npz["descriptors"].dtype, np.uint8)
            self.assertEqual(raw_npz["descriptors"].shape[1], 512)
            self.assertEqual(raw_npz["labels"].dtype, np.int32)
            self.assertEqual(set(raw_npz["class_names"].tolist()), {"cross_bracket", "gear_ring"})
            # 1 valid gear_ring image * 3 morph variants + 2 valid cross_bracket images * 3 morph variants = 9
            self.assertEqual(raw_npz["descriptors"].shape[0], 9)

            # Load into Geo60_512Index and verify classification of both parts
            idx = Geo60_512Index(out_npz)
            enc, _ = load_geo60_encoder(f"{plugin_file}:encode_mask")
            m_gear = extract_object_mask(_make_gear_ring_rgba(160), mask_mode="alpha", min_area=64)
            m_cross = extract_object_mask(_make_cross_bracket_bgr(160, dark_bg=False), mask_mode="otsu", min_area=64)
            self.assertIsNotNone(m_gear)
            self.assertIsNotNone(m_cross)

            res_gear = idx.search_l1_z240(enc(m_gear), top_k=2, min_confidence=DEFAULT_MIN_CONFIDENCE)
            res_cross = idx.search_l1_z240(enc(m_cross), top_k=2, min_confidence=DEFAULT_MIN_CONFIDENCE)
            self.assertEqual(res_gear["label"], "gear_ring")
            self.assertEqual(res_cross["label"], "cross_bracket")
            self.assertEqual(res_gear["top_k"][0]["dist_l1"], 0)
            self.assertEqual(res_cross["top_k"][0]["dist_l1"], 0)

            # Verify bg_diff mode extracts object cleanly against an empty background
            empty_bg = np.full((160, 160, 3), 120, dtype=np.uint8)
            obj_on_bg = empty_bg.copy()
            cv2.circle(obj_on_bg, (80, 80), 40, (20, 40, 220), -1)
            m_bgdiff = extract_object_mask(obj_on_bg, mask_mode="bg_diff", bg_bgr=empty_bg, min_area=64)
            self.assertIsNotNone(m_bgdiff)
            self.assertEqual(m_bgdiff.shape, (256, 256))

            # Verify [WARN] ambiguity warning when two classes share identical silhouettes (min L1 == 0 < 25)
            amb_dir = td / "ambiguous"
            (amb_dir / "part_a").mkdir(parents=True)
            (amb_dir / "part_b").mkdir(parents=True)
            cv2.imwrite(str(amb_dir / "part_a" / "same.png"), _make_gear_ring_rgba(160))
            cv2.imwrite(str(amb_dir / "part_b" / "same.png"), _make_gear_ring_rgba(160))
            warn_buf = io.StringIO()
            with contextlib.redirect_stdout(warn_buf):
                rep = build_bank(
                    amb_dir,
                    td / "amb.npz",
                    geo60_plugin=f"{plugin_file}:encode_mask",
                    morph_variants=False,
                )
            self.assertIn("[WARN]", warn_buf.getvalue())
            self.assertEqual(rep["min_inter_class_l1"], 0)
            self.assertEqual(len(rep["ambiguous_pairs"]), 1)

            # Verify [WARN] when intra-class dispersion >= min_inter_class_l1 (> 0)
            # Mix two very different geometries in `mixed_sku` while `clean_ring` has a slightly
            # shifted ring -> intra_l1(mixed_sku) >> min_inter_l1 > 0
            ov_dir = td / "overlap"
            (ov_dir / "mixed_sku").mkdir(parents=True)
            (ov_dir / "clean_ring").mkdir(parents=True)
            cv2.imwrite(str(ov_dir / "mixed_sku" / "a_ring.png"), _make_gear_ring_rgba(160))
            cv2.imwrite(str(ov_dir / "mixed_sku" / "b_cross.png"), _make_cross_bracket_bgr(160, dark_bg=False))
            ring_slightly_smaller = np.zeros((160, 160, 4), dtype=np.uint8)
            cv2.circle(ring_slightly_smaller, (80, 80), 48, (40, 180, 220, 255), -1)
            cv2.circle(ring_slightly_smaller, (80, 80), 20, (0, 0, 0, 0), -1)
            cv2.imwrite(str(ov_dir / "clean_ring" / "ring_s.png"), ring_slightly_smaller)

            ov_buf = io.StringIO()
            with contextlib.redirect_stdout(ov_buf):
                rep_ov = build_bank(
                    ov_dir,
                    td / "overlap.npz",
                    geo60_plugin=f"{plugin_file}:encode_mask",
                    morph_variants=False,
                )
            ov_txt = ov_buf.getvalue()
            self.assertGreater(rep_ov["min_inter_class_l1"], 0)
            self.assertGreaterEqual(len(rep_ov["overlap_warnings"]), 1)
            self.assertIn("[WARN]", ov_txt)
            self.assertIn("mixed_sku", ov_txt)
            self.assertIn("bg_diff", ov_txt)

    def test_build_bank_module_cli_zero_runpy_warnings(self) -> None:
        """
        Verify lazy loading in `optic_nerve/__init__.py`:
          - `python3 -B -W error -m optic_nerve.build_bank --help` exits 0 with zero warnings.
          - Lazy attribute imports `optic_nerve.build_bank` and `optic_nerve.build_bank_from_dir` work.
        """
        import optic_nerve

        self.assertTrue(callable(optic_nerve.build_bank_from_dir))
        self.assertIs(optic_nerve.build_bank.build_bank, optic_nerve.build_bank_from_dir)
        proc = subprocess.run(
            [sys.executable, "-B", "-W", "error", "-m", "optic_nerve.build_bank", "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}")
        self.assertEqual(proc.stderr.strip(), "", f"Unexpected stderr warnings: {proc.stderr}")
        self.assertIn("--input-dir", proc.stdout)

    def test_temporal_entropy_spike_hold_and_release(self) -> None:
        """
        Verify v0.8.3 Temporal Track Entropy (`H_track`, N=7):
          - Stable labels -> H_track == 0.0 (no hold).
          - Crossing / occlusion label oscillation -> H_track > 0.70 triggers
            ENTROPY_SPIKE hold, freezing last stable label and blocking both
            EventEmitter mutations and SLM wakeups.
          - Once labels stabilize and H_track < 0.45, hold releases cleanly.
        """
        self.assertEqual(compute_label_shannon_entropy(["pedestrian"] * 7), 0.0)
        self.assertGreater(
            compute_label_shannon_entropy(["pedestrian", "vehicle", "animal", "pedestrian", "vehicle", "animal"]),
            ENTROPY_SPIKE_ENTER,
        )

        class _SpyCortex:
            def __init__(self) -> None:
                self.calls = 0

            def evaluate_scene(self, _scene: dict) -> dict:
                self.calls += 1
                return {"verdict": "IDENTIFIED", "provider": "ollama:spy", "latency_ms": 1.0, "slm_attempted": True}

        spy = _SpyCortex()
        with tempfile.TemporaryDirectory() as tmpdir:
            ev_path = Path(tmpdir) / "entropy_events.jsonl"
            tracker = TemporalTracker(
                window_size=7,
                mature_frames=5,
                max_missed=6,
                lock_votes=0,  # Keep unlocked to stress-test entropy hold directly
                min_confidence=0.45,
            )
            with EventEmitter(ev_path, node_id="cam-ent-01") as emitter:
                # Frames 0..1: clean pedestrian (establishes stable label "pedestrian")
                for f in range(2):
                    det = {
                        "bbox": [0.20 + f * 0.02, 0.30, 0.10, 0.22],
                        "area_ratio": 0.022,
                        "top_3": [{"class": "pedestrian", "dist_l1": 3000}],
                        "margin_1_2": 0.10,
                        "motion_energy": 6.0,
                    }
                    out = tracker.update(f, [det], cortex=spy, emitter=emitter, vision_ms=3.0)
                    self.assertFalse(out[0]["entropy_hold"])
                    self.assertEqual(out[0]["stable_label"], "pedestrian")

                # Frames 2..6: crossing/occlusion chaos -> H_track > 0.70 -> ENTROPY_SPIKE hold!
                chaos_seq = ["vehicle", "animal", "vehicle", "animal", "vehicle"]
                entered_hold = False
                for i, cls_name in enumerate(chaos_seq):
                    f = 2 + i
                    det = {
                        "bbox": [0.24 + i * 0.02, 0.30, 0.10, 0.22],
                        "area_ratio": 0.022,
                        "top_3": [{"class": cls_name, "dist_l1": 3000}],
                        "margin_1_2": 0.10,
                        "motion_energy": 6.0,
                    }
                    out = tracker.update(f, [det], cortex=spy, emitter=emitter, vision_ms=3.0)
                    if out[0]["entropy_hold"]:
                        entered_hold = True
                        self.assertEqual(out[0]["event_verdict"], "ENTROPY_SPIKE")
                        self.assertEqual(out[0]["stable_label"], "pedestrian", "Must hold last stable label during spike")

                self.assertTrue(entered_hold, "Oscillating labels must trigger ENTROPY_SPIKE hold")
                self.assertEqual(spy.calls, 0, "SLM must NOT wake up during ENTROPY_SPIKE hold")

                # Frames 7..14: 8 clean pedestrian frames -> H_track drops below 0.45 -> releases hold
                for i in range(8):
                    f = 7 + i
                    det = {
                        "bbox": [0.34 + i * 0.02, 0.30, 0.10, 0.22],
                        "area_ratio": 0.022,
                        "top_3": [{"class": "pedestrian", "dist_l1": 1800}],
                        "margin_1_2": 0.30,
                        "motion_energy": 6.0,
                    }
                    out = tracker.update(f, [det], cortex=spy, emitter=emitter, vision_ms=3.0)

                self.assertFalse(out[0]["entropy_hold"], "Hold must release once H_track < 0.45")
                self.assertLess(out[0]["track_entropy"], ENTROPY_SPIKE_EXIT)
                self.assertEqual(out[0]["stable_label"], "pedestrian")

            evs = [json.loads(ln) for ln in ev_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            cls_evs = [e for e in evs if e["event_type"] == "track_classified"]
            self.assertGreaterEqual(len(cls_evs), 1)
            for ev in cls_evs:
                self.assertEqual(ev["payload"]["class"], "pedestrian", "No noisy class mutations may be emitted")

    def test_topk_shannon_entropy_gate_rejects_flat_distribution(self) -> None:
        """
        Verify v0.8.3 Top-K Shannon Entropy Gate (`--max-topk-entropy 0.90`):
          - Even if `confidence >= 0.45`, a flat Top-K L1 distance distribution
            (out-of-domain trash/bush equidistant to bank classes) produces
            `topk_entropy > 0.90` -> emits 'unknown' and adds 0 lock votes.
          - A sharp separation passes cleanly with low entropy.
        """
        self.assertLess(compute_topk_shannon_entropy([1400, 2600, 2900]), DEFAULT_MAX_TOPK_ENTROPY)
        self.assertGreater(compute_topk_shannon_entropy([2400, 2450, 2500]), DEFAULT_MAX_TOPK_ENTROPY)

        with tempfile.TemporaryDirectory() as tmpdir:
            bank_p = Path(tmpdir) / "tri_bank.npz"
            # 3 orthogonal prototypes equidistant from all-zeros query (each has circular L1 = 2048 -> conf = 0.685 >= 0.45)
            d0 = np.zeros(512, dtype=np.uint8)
            d0[0:64] = 32   # L1 to zero = 64 * 32 = 2048
            d1 = np.zeros(512, dtype=np.uint8)
            d1[64:128] = 32  # L1 to zero = 2048
            d2 = np.zeros(512, dtype=np.uint8)
            d2[128:192] = 32  # L1 to zero = 2048
            np.savez_compressed(
                str(bank_p),
                descriptors=np.vstack([d0, d1, d2]),
                labels=np.array([0, 1, 2], dtype=np.int32),
                class_names=np.array(["pedestrian", "vehicle", "animal"], dtype=str),
                filenames=np.array(["p0", "v0", "a0"], dtype=str),
                sources=np.array(["test", "test", "test"], dtype=str),
            )
            idx = Geo60_512Index(bank_p)

            # Equidistant query: high confidence (0.685) BUT flat Top-K entropy (1.0 > 0.90) -> "unknown"!
            flat_q = np.zeros(512, dtype=np.uint8)
            res_flat = idx.search_l1_z240(
                flat_q,
                top_k=3,
                min_confidence=DEFAULT_MIN_CONFIDENCE,
                max_topk_entropy=DEFAULT_MAX_TOPK_ENTROPY,
            )
            self.assertGreaterEqual(res_flat["confidence"], DEFAULT_MIN_CONFIDENCE)
            self.assertGreater(res_flat["topk_entropy"], DEFAULT_MAX_TOPK_ENTROPY)
            self.assertTrue(res_flat["above_max_entropy"])
            self.assertEqual(res_flat["label"], UNKNOWN_LABEL)

            # Exact match to d0: sharp separation (d=[0, 4096, 4096]) -> low entropy -> "pedestrian"
            res_sharp = idx.search_l1_z240(
                d0,
                top_k=3,
                min_confidence=DEFAULT_MIN_CONFIDENCE,
                max_topk_entropy=DEFAULT_MAX_TOPK_ENTROPY,
            )
            self.assertLess(res_sharp["topk_entropy"], 0.20)
            self.assertFalse(res_sharp["above_max_entropy"])
            self.assertEqual(res_sharp["label"], "pedestrian")

            # Verify high-entropy detections never lock a track
            tr_mgr = TemporalTracker(lock_votes=3, min_confidence=DEFAULT_MIN_CONFIDENCE, max_topk_entropy=DEFAULT_MAX_TOPK_ENTROPY)
            for f in range(5):
                det = {
                    "bbox": [0.20 + f * 0.02, 0.30, 0.10, 0.20],
                    "area_ratio": 0.02,
                    "label": res_flat["label"],
                    "confidence": res_flat["confidence"],
                    "topk_entropy": res_flat["topk_entropy"],
                    "below_min_confidence": res_flat["below_min_confidence"],
                    "above_max_entropy": res_flat["above_max_entropy"],
                    "top_3": [{"class": x["class"], "dist_l1": x["dist_l1"]} for x in res_flat["top_k"]],
                    "margin_1_2": res_flat["margin_1_2"],
                    "motion_energy": 6.0,
                }
                u = tr_mgr.update(f, [det], cortex=None, emitter=None, vision_ms=3.0)
                self.assertEqual(u[0]["stable_label"], UNKNOWN_LABEL)
                self.assertIsNone(u[0]["locked_label"])

    def test_optical_ray_projection_angular_velocity_and_entropy_spike_jsonl(self) -> None:
        """
        Verify v0.8.3 Pinhole Optical Ray & Kinematics JSONL v1.0 contract:
          1. Optical center (0.5, 0.5) -> az == 0.0, el == 0.0; exact quadrant signs.
          2. Exact sign & magnitude of `angular_vel_deg_s` under known lateral motion
             (`[0.0, 0.0]` on first frame).
          3. `camera_id`, `ray_azimuth_deg`, `ray_elevation_deg`, `angular_vel_deg_s`,
             and `entropy_spike: True` propagate cleanly into JSONL v1.0 events.
        """
        # 1. Optical center & 4-quadrant signs (hfov=70.0, 640x480)
        az0, el0 = project_bbox_to_ray((0.45, 0.45, 0.10, 0.10), hfov_deg=70.0, frame_width=640, frame_height=480)
        self.assertEqual(az0, 0.0)
        self.assertEqual(el0, 0.0)

        # Top-right quadrant (cx=0.75, cy=0.25) -> az > 0, el > 0
        az_tr, el_tr = project_bbox_to_ray((0.70, 0.20, 0.10, 0.10), hfov_deg=70.0, frame_width=640, frame_height=480)
        self.assertGreater(az_tr, 0.0)
        self.assertGreater(el_tr, 0.0)

        # Bottom-left quadrant (cx=0.25, cy=0.75) -> az < 0, el < 0 (exact symmetry)
        az_bl, el_bl = project_bbox_to_ray((0.20, 0.70, 0.10, 0.10), hfov_deg=70.0, frame_width=640, frame_height=480)
        self.assertAlmostEqual(az_bl, -az_tr, places=4)
        self.assertAlmostEqual(el_bl, -el_tr, places=4)

        # Verify exact pinhole formula at right border (cx=1.0 -> +hfov/2 = +35.0 deg)
        az_edge, _ = project_bbox_to_ray((0.95, 0.45, 0.10, 0.10), hfov_deg=70.0, frame_width=640, frame_height=480)
        self.assertAlmostEqual(az_edge, 35.0, places=3)

        # 2. Angular velocity magnitude & sign + 3. entropy_spike propagation in JSONL
        with tempfile.TemporaryDirectory() as tmpdir:
            ev_path = Path(tmpdir) / "ray_events.jsonl"
            tracker = TemporalTracker(
                window_size=7,
                mature_frames=5,
                max_missed=2,
                lock_votes=0,
                hfov_deg=70.0,
                frame_width=640,
                frame_height=480,
                fps=10.0,
            )
            with EventEmitter(ev_path, node_id="node-ray", camera_id="cam-north-02") as emitter:
                # Frame 0: centered at (0.50, 0.50) -> angular_vel == [0.0, 0.0]
                out0 = tracker.update(
                    0,
                    [{
                        "bbox": [0.45, 0.45, 0.10, 0.10],
                        "area_ratio": 0.01,
                        "top_3": [{"class": "pedestrian", "dist_l1": 1800}],
                        "margin_1_2": 0.30,
                        "motion_energy": 6.0,
                    }],
                    emitter=emitter,
                    vision_ms=3.0,
                )
                self.assertEqual(out0[0]["ray_azimuth_deg"], 0.0)
                self.assertEqual(out0[0]["ray_elevation_deg"], 0.0)
                self.assertEqual(out0[0]["angular_vel_deg_s"], [0.0, 0.0])

                # Frame 1: shift right by +0.05 in cx (dt = 0.1 s at 10 FPS)
                expected_az1 = math.degrees(math.atan(0.05 * 2.0 * math.tan(math.radians(35.0))))
                expected_vaz1 = round(expected_az1 / 0.1, 4)
                out1 = tracker.update(
                    1,
                    [{
                        "bbox": [0.50, 0.45, 0.10, 0.10],
                        "area_ratio": 0.01,
                        "top_3": [{"class": "pedestrian", "dist_l1": 1800}],
                        "margin_1_2": 0.30,
                        "motion_energy": 6.0,
                    }],
                    emitter=emitter,
                    vision_ms=3.0,
                )
                self.assertAlmostEqual(out1[0]["ray_azimuth_deg"], expected_az1, places=3)
                self.assertGreater(out1[0]["angular_vel_deg_s"][0], 0.0)
                self.assertAlmostEqual(out1[0]["angular_vel_deg_s"][0], expected_vaz1, places=2)
                self.assertEqual(out1[0]["angular_vel_deg_s"][1], 0.0)

                # Frames 2..4: induce label instability -> ENTROPY_SPIKE -> must emit entropy_spike=True in JSONL
                for idx_c, cls_name in enumerate(("vehicle", "animal", "vehicle")):
                    f = 2 + idx_c
                    cx_left = 0.50 + (idx_c + 1) * 0.02
                    tracker.update(
                        f,
                        [{
                            "bbox": [cx_left, 0.45, 0.10, 0.10],
                            "area_ratio": 0.01,
                            "top_3": [{"class": cls_name, "dist_l1": 2200}],
                            "margin_1_2": 0.20,
                            "motion_energy": 6.0,
                        }],
                        emitter=emitter,
                        vision_ms=3.0,
                    )

                # Expire track -> emits track_lost with ray fields
                for f in (5, 6, 7, 8):
                    tracker.update(f, [], emitter=emitter, vision_ms=1.0)

            evs = [json.loads(ln) for ln in ev_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            track_evs = [e for e in evs if e["event_type"] in ("track_created", "track_classified", "track_lost")]
            self.assertGreaterEqual(len(track_evs), 3)

            for ev in track_evs:
                self.assertEqual(ev["schema_version"], SCHEMA_VERSION)
                p = ev["payload"]
                self.assertEqual(p["camera_id"], "cam-north-02")
                self.assertIn("ray_azimuth_deg", p)
                self.assertIn("ray_elevation_deg", p)
                self.assertIn("angular_vel_deg_s", p)
                self.assertIn("entropy_spike", p)
                self.assertEqual(len(p["angular_vel_deg_s"]), 2)

            created_ev = next(e for e in track_evs if e["event_type"] == "track_created")
            self.assertEqual(created_ev["payload"]["angular_vel_deg_s"], [0.0, 0.0])
            self.assertFalse(created_ev["payload"]["entropy_spike"])

            spike_evs = [e for e in track_evs if e["event_type"] == "track_classified" and e["payload"]["entropy_spike"]]
            self.assertGreaterEqual(len(spike_evs), 1, "ENTROPY_SPIKE must propagate entropy_spike=True into JSONL")
            self.assertEqual(spike_evs[0]["payload"]["class"], "pedestrian", "Held label must remain frozen during spike")
            self.assertGreater(spike_evs[0]["payload"]["angular_vel_deg_s"][0], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
