#!/usr/bin/env python3
"""
Autonomous test suite for `optic_nerve` v1.0.0 (native 128B Geo60 AVX2 engine).
Verifies:
  1. 128B CCTV bank (`assets/cctv_bank_128.npz`) integrity, 64B alignment, Slot-0 invariants & AVX2 search.
  2. Compiled `_core` blackbox modules (`cue_consensus`, `fast_retina`) bit-exact determinism & Q8 presets.
  3. Q8 TemporalBackgroundModel idle gate short-circuit (0 false alarms on static/drifting scene).
  4. Out-of-the-box native `libgeo60.so` 128B CLI execution + `PruneMode` sweep + JSONL v1.0 lifecycle.
  5. Explicit `--tracking-only` & missing `--geo60-plugin` graceful fallback (zero random tags).
  6. Stop-and-Go outdoor anti-ghosting & strict MOG2 (>200) shadow rejection.
  7. Track-Level Class Lock & encoder call reduction (>85%).
  8. Anti-Foliage Wind-Sway ghost expiry (`STATIC_SWAY_GHOST`) preserving paused walkers.
  9. Calibrated 128B confidence gate & Top-5 Shannon entropy gate (`unknown` on OOD / flat dists).
  10. `optic_nerve.build_bank` E2E with native `libgeo60.so` (128B), ambiguity & overlap `[WARN]`, zero runpy warnings.
  11. Temporal track entropy spike hold/release & optical ray pinhole kinematics JSONL v1.0 contract.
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
    GEO60_BYTECODE_ALIGN,
    GEO60_BYTECODE_LEN,
    SCHEMA_VERSION,
    TRACKING_ONLY_MODE,
    UNCLASSIFIED_LABEL,
    UNKNOWN_LABEL,
    EventEmitter,
    Geo60_128Index,
    HUD_HEIGHT,
    HUD_WIDTH,
    OllamaSLMCortex,
    OutdoorMotionGuard,
    PruneMode,
    TelemetryHUDRenderer,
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
BANK_PATH = REPO_ROOT / "assets" / "cctv_bank_128.npz"


class TestOpticNerveV09(unittest.TestCase):
    def test_bank_128_integrity_alignment_and_avx2_search(self) -> None:
        self.assertEqual(__version__, "1.1.0")
        self.assertTrue(BANK_PATH.is_file(), f"Missing 128B bank: {BANK_PATH}")
        self.assertLess(BANK_PATH.stat().st_size, 16 * 1024, "128B CCTV bank must be < 16 KiB")

        idx = Geo60_128Index(BANK_PATH, prune_mode=PruneMode.CONSERVATIVE)
        self.assertEqual(idx.descriptors.shape[1], GEO60_BYTECODE_LEN)
        self.assertEqual(idx.descriptors.dtype, np.uint8)
        self.assertEqual(idx.descriptors.ctypes.data % GEO60_BYTECODE_ALIGN, 0)
        # Slot-0 invariants across all prototypes
        self.assertTrue(np.all(idx.descriptors[:, 0] == 0x01))
        wsums = (
            idx.descriptors[:, 1].astype(np.int32)
            + idx.descriptors[:, 2].astype(np.int32)
            + idx.descriptors[:, 3].astype(np.int32)
        )
        self.assertTrue(np.all(wsums == 16))

        # Exact self-match via both search_top1 and search_128 gives distance 0
        best_i, best_cls, best_d = idx.search_top1(idx.descriptors[0])
        self.assertEqual(best_i, 0)
        self.assertEqual(best_cls, idx.class_labels[0])
        self.assertEqual(best_d, 0)

        res = idx.search_128(idx.descriptors[0], top_k=3)
        self.assertEqual(res["top_k"][0]["dist_l1"], 0)
        self.assertEqual(res["confidence"], 1.0)
        self.assertEqual(res["label"], idx.class_labels[0])

    def test_core_determinism_and_q8_presets(self) -> None:
        for name, pol in FOCUS_PRESETS.items():
            total = pol.w_chroma + pol.w_luma + pol.w_edge + pol.w_thermal + pol.w_motion
            self.assertEqual(total, 256, f"Preset {name} weights must sum to 256")

        rng = np.random.default_rng(12345)
        img = rng.integers(30, 220, size=(192, 256, 3), dtype=np.uint8)
        cv2.circle(img, (128, 96), 36, (20, 40, 220), -1)

        c1 = fuse_consensus(extract_cue_lanes(img), FOCUS_PRESETS["BALANCED"])
        c2 = fuse_consensus(extract_cue_lanes(img), FOCUS_PRESETS["BALANCED"])
        self.assertEqual(hashlib.sha256(c1.tobytes()).hexdigest(), hashlib.sha256(c2.tobytes()).hexdigest())

    def test_idle_gate_short_circuit(self) -> None:
        rng = np.random.default_rng(2026)
        base = rng.integers(80, 160, size=(192, 256, 3), dtype=np.uint8)
        bg = TemporalBackgroundModel(active_diff_thresh=22, noise_floor=10)
        self.assertEqual(extract_fast_candidates(base, bg_model=bg, focus_policy="FIXED_CAM"), [])
        for _ in range(5):
            noisy = np.clip(base.astype(np.int16) + rng.integers(-3, 4, size=base.shape), 0, 255).astype(np.uint8)
            self.assertEqual(extract_fast_candidates(noisy, bg_model=bg, focus_policy="FIXED_CAM"), [])

    def test_native_libgeo60_cli_end_to_end_no_slm(self) -> None:
        enc, provider = load_geo60_encoder()
        self.assertTrue(provider.startswith("libgeo60:"), f"Expected native libgeo60, got {provider}")
        dummy = np.zeros((256, 256), dtype=np.uint8)
        cv2.rectangle(dummy, (64, 64), (192, 192), 255, -1)
        vec = enc(dummy)
        self.assertEqual(vec.shape, (128,))
        self.assertEqual(vec.dtype, np.uint8)
        self.assertEqual(int(vec[1]) + int(vec[2]) + int(vec[3]), 16)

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

            out_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(io.StringIO()):
                rc = run_cli([
                    "--source", str(vid_in),
                    "--bank", str(BANK_PATH),
                    "--prune-mode", "conservative",
                    "--out", str(vid_out),
                    "--max-frames", "30",
                    "--warmup-frames", "8",
                    "--no-slm",
                ])
            self.assertEqual(rc, 0)
            self.assertTrue(vid_out.is_file() and vid_out.stat().st_size > 0)
            self.assertIn("libgeo60:", out_buf.getvalue())
            self.assertIn("prune=conservative", out_buf.getvalue())

    def test_jsonl_event_emitter_lifecycle_and_no_spam(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ev_path = Path(tmpdir) / "events.jsonl"
            tracker = TemporalTracker(window_size=7, mature_frames=5, max_missed=3)
            with EventEmitter(ev_path, node_id="cam-test-01") as emitter:
                for fidx in range(15):
                    det = {
                        "bbox": [0.20 + fidx * 0.005, 0.30, 0.12, 0.25],
                        "area_ratio": 0.03,
                        "contrast_score": 0.65,
                        "top_3": [
                            {"class": "pedestrian", "dist_l1": 360},
                            {"class": "vehicle", "dist_l1": 620},
                            {"class": "animal", "dist_l1": 710},
                        ],
                        "margin_1_2": 0.419,
                    }
                    tracker.update(fidx, [det], cortex=None, emitter=emitter, vision_ms=4.5)
                    if fidx == 9:
                        emitter.emit_heartbeat(fidx, "ACTIVE", len(tracker.active_tracks), 220.0, 0.0, 0)

                for fidx in range(15, 20):
                    tracker.update(fidx, [], cortex=None, emitter=emitter, vision_ms=1.1)

            events = [json.loads(ln) for ln in ev_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            types = [e["event_type"] for e in events]
            for ev in events:
                self.assertEqual(ev["schema_version"], SCHEMA_VERSION)
                self.assertEqual(ev["node_id"], "cam-test-01")

            self.assertEqual(types.count("track_created"), 1)
            self.assertEqual(types.count("track_classified"), 1, "track_classified must not spam frame-by-frame")
            self.assertEqual(types.count("track_lost"), 1)
            self.assertEqual(types.count("heartbeat"), 1)

            cls_ev = next(e for e in events if e["event_type"] == "track_classified")
            self.assertEqual(cls_ev["payload"]["class"], "pedestrian")
            self.assertEqual(cls_ev["payload"]["confidence_tier"], "FAST_IDENTIFIED")

    def test_tracking_only_mode_and_valid_128b_plugin(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            vid_in = Path(tmpdir) / "in.mp4"
            ev_track = Path(tmpdir) / "events_track_only.jsonl"
            ev_missing = Path(tmpdir) / "events_missing.jsonl"
            ev_valid = Path(tmpdir) / "events_valid.jsonl"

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

            # 1. Explicit --tracking-only -> banner + strictly "unclassified" & confidence == 0.0
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf), contextlib.redirect_stdout(io.StringIO()):
                rc = run_cli([
                    "--source", str(vid_in),
                    "--tracking-only",
                    "--emit-events", str(ev_track),
                    "--node-id", "cam-oob-01",
                    "--max-frames", "36",
                    "--warmup-frames", "8",
                    "--heartbeat-frames", "10",
                    "--no-slm",
                ])
            self.assertEqual(rc, 0)
            self.assertIn(TRACKING_ONLY_BANNER, err_buf.getvalue())
            events = [json.loads(ln) for ln in ev_track.read_text(encoding="utf-8").splitlines() if ln.strip()]
            bank_classes = set(Geo60_128Index(BANK_PATH).class_labels)
            for ev in events:
                self.assertEqual(ev["payload"].get("mode"), TRACKING_ONLY_MODE)
                if ev["event_type"] == "track_classified":
                    self.assertEqual(ev["payload"]["class"], UNCLASSIFIED_LABEL)
                    self.assertEqual(ev["payload"]["confidence"], 0.0)
                    self.assertNotIn(ev["payload"]["class"], bank_classes)

            # 2. Missing --geo60-plugin -> graceful tracking-only banner, zero random tags
            err_m = io.StringIO()
            with contextlib.redirect_stderr(err_m), contextlib.redirect_stdout(io.StringIO()):
                rc_m = run_cli([
                    "--source", str(vid_in),
                    "--geo60-plugin", str(Path(tmpdir) / "missing_plugin.py"),
                    "--emit-events", str(ev_missing),
                    "--max-frames", "30",
                    "--warmup-frames", "8",
                    "--no-slm",
                ])
            self.assertEqual(rc_m, 0)
            self.assertIn(TRACKING_ONLY_BANNER, err_m.getvalue())

            # 3. Valid custom 128B plugin -> exact match, NO banner
            idx = Geo60_128Index(BANK_PATH)
            expected_cls = idx.class_labels[0]
            proto_bytes = idx.descriptors[0].tolist()
            plugin_file = Path(tmpdir) / "valid_plugin_128.py"
            plugin_file.write_text(
                "import numpy as np\n"
                f"_PROTO = np.array({proto_bytes!r}, dtype=np.uint8)\n"
                "def encode_mask_128(mask_256):\n"
                "    return _PROTO.copy()\n",
                encoding="utf-8",
            )
            err_v = io.StringIO()
            with contextlib.redirect_stderr(err_v), contextlib.redirect_stdout(io.StringIO()):
                rc_v = run_cli([
                    "--source", str(vid_in),
                    "--bank", str(BANK_PATH),
                    "--geo60-plugin", f"{plugin_file}:encode_mask_128",
                    "--emit-events", str(ev_valid),
                    "--max-frames", "36",
                    "--warmup-frames", "8",
                    "--no-slm",
                ])
            self.assertEqual(rc_v, 0)
            self.assertNotIn(TRACKING_ONLY_BANNER, err_v.getvalue())
            v_cls = [
                e for e in (json.loads(ln) for ln in ev_valid.read_text(encoding="utf-8").splitlines() if ln.strip())
                if e["event_type"] == "track_classified"
            ]
            self.assertGreaterEqual(len(v_cls), 1)
            for ev in v_cls:
                self.assertEqual(ev["payload"]["class"], expected_cls)
                self.assertEqual(ev["payload"]["dist_l1"], 0)
                self.assertNotIn("mode", ev["payload"])

    def test_stop_and_go_no_ghost_blob_and_shadow_rejection(self) -> None:
        rng = np.random.default_rng(2026082)
        h, w = 240, 320
        bg = np.empty((h, w, 3), dtype=np.uint8)
        bg[:, :, 0] = rng.integers(55, 80, size=(h, w), dtype=np.uint8)
        bg[:, :, 1] = rng.integers(125, 155, size=(h, w), dtype=np.uint8)
        bg[:, :, 2] = rng.integers(60, 85, size=(h, w), dtype=np.uint8)

        rect_w, rect_h = 34, 88
        rect_y = 76
        center_x = 144

        def _draw_person_with_shadow(base: np.ndarray, rx: int) -> np.ndarray:
            frame = base.copy()
            sx1, sx2 = max(0, rx - 22), max(1, rx)
            frame[rect_y + 18 : min(h, rect_y + rect_h), sx1:sx2] = (
                frame[rect_y + 18 : min(h, rect_y + rect_h), sx1:sx2].astype(np.uint16) * 60 // 100
            ).astype(np.uint8)
            cv2.rectangle(frame, (rx, rect_y), (rx + rect_w, rect_y + rect_h), (25, 30, 210), -1)
            return frame

        frames = []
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

        bg_model = TemporalBackgroundModel(active_diff_thresh=20, noise_floor=8)
        guard = OutdoorMotionGuard(max_dim=256, active_bg_lr=0.0015, shadow_reject=True, enable_fg_bg_lock=True)
        tracker = TemporalTracker(window_size=7, mature_frames=5, max_missed=6, tracking_only=True, ghost_static_frames=16)

        for fidx, frame in enumerate(frames):
            fsmall = guard.resize_small(frame)
            if fidx < 15:
                guard.compute_frame_diff(fsmall)
                guard.update_shadow_mask(fsmall, learning_rate=guard.select_learning_rate(is_warmup=True, has_active_tracks=False), morph=False)
                extract_fast_candidates(frame, max_dim=256, min_area_ratio=0.005, max_candidates=4, bg_model=bg_model, focus_policy="FIXED_CAM", motion_shift=3)
                continue
            has_live = bool(tracker.active_tracks)
            protected = tracker.protected_bboxes()
            bg_snap = guard.snapshot_bg(bg_model) if protected else None
            cands = extract_fast_candidates(frame, max_dim=256, min_area_ratio=0.005, max_candidates=4, bg_model=bg_model, focus_policy="FIXED_CAM", motion_shift=guard.select_motion_shift(is_warmup=False, has_active_tracks=has_live))
            if bg_snap is not None:
                guard.restore_protected_rois(bg_model, bg_snap, protected)
            fdiff = guard.compute_frame_diff(fsmall)
            strict_fg = guard.update_shadow_mask(fsmall, learning_rate=guard.select_learning_rate(is_warmup=False, has_active_tracks=bool(cands or has_live)), morph=bool(cands))
            refined = guard.refine_candidates(cands, fsmall, fdiff, strict_fg, bg_model, min_area_ratio=0.005)
            dets = [dict(c.to_summary_dict(), motion_energy=me, top_3=[{"class": UNCLASSIFIED_LABEL, "dist_l1": -1}], margin_1_2=0.0) for c, me in refined]
            tracker.update(fidx, dets, cortex=None, emitter=None, vision_ms=5.0)
            for gbox in tracker.ghost_bboxes_this_frame:
                guard.heal_ghost_roi(bg_model, fsmall, gbox)

        active = list(tracker.active_tracks.values())
        left_tracks = [tr for tr in active if (tr.bbox[0] + 0.5 * tr.bbox[2]) < 0.30]
        center_ghosts = [tr for tr in active if 0.38 <= (tr.bbox[0] + 0.5 * tr.bbox[2]) <= 0.62]
        self.assertEqual(len(left_tracks), 1)
        self.assertEqual(len(center_ghosts), 0)

    def test_class_lock_and_encoder_call_reduction(self) -> None:
        tracker = TemporalTracker(window_size=7, mature_frames=5, max_missed=6, lock_votes=3, recheck_interval=12, min_confidence=0.45)
        encode_calls = 0
        for fidx in range(50):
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
                if encode_calls <= 3:
                    cls_name, d1, conf = "pedestrian", 380, dist_l1_to_confidence(380)
                else:
                    cls_name, d1, conf = "vehicle", 420, dist_l1_to_confidence(420)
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
            updates = tracker.update(fidx, [det], cortex=None, emitter=None, vision_ms=2.0)
            if fidx >= 2:
                self.assertEqual(updates[0]["locked_label"], "pedestrian")
                self.assertEqual(updates[0]["stable_label"], "pedestrian")
        self.assertLessEqual(encode_calls, 7)

    def test_wind_sway_ghost_expires_without_killing_paused_walker(self) -> None:
        walker_tracker = TemporalTracker(sway_static_frames=22, ghost_static_frames=16, tracking_only=True)
        for f in range(40):
            x = (0.10 + f * 0.02) if f < 10 else 0.30
            det = {"bbox": [x, 0.30, 0.10, 0.22], "area_ratio": 0.022, "motion_energy": 6.0 if f < 10 else 0.2, "top_3": [{"class": UNCLASSIFIED_LABEL, "dist_l1": -1}], "margin_1_2": 0.0}
            walker_tracker.update(f, [det], cortex=None, emitter=None, vision_ms=2.0)
        self.assertEqual(len(walker_tracker.active_tracks), 1)
        self.assertEqual(walker_tracker.sway_ghosts_expired_total, 0)

        sway_tracker = TemporalTracker(sway_static_frames=22, ghost_static_frames=16, tracking_only=True)
        expired_at = None
        for f in range(25):
            dx = 0.005 if (f % 2 == 0) else -0.005
            det = {"bbox": [0.45 + dx, 0.35, 0.10, 0.22], "area_ratio": 0.022, "motion_energy": 9.5, "top_3": [{"class": UNCLASSIFIED_LABEL, "dist_l1": -1}], "margin_1_2": 0.0}
            sway_tracker.update(f, [det], cortex=None, emitter=None, vision_ms=2.0)
            if sway_tracker.sway_ghosts_expired_total >= 1:
                expired_at = f
                break
        self.assertIsNotNone(expired_at, "Wind-sway ghost must expire before 25 frames")
        self.assertGreaterEqual(sway_tracker.sway_ghosts_expired_total, 1)
        self.assertEqual(len(sway_tracker.active_tracks), 0)

    def test_calibrated_128b_confidence_and_topk_entropy_gates(self) -> None:
        idx = Geo60_128Index(BANK_PATH, prune_mode=PruneMode.OFF)

        # Exact prototype match -> confidence == 1.0
        res_exact = idx.search_128(idx.descriptors[0], top_k=3, min_confidence=DEFAULT_MIN_CONFIDENCE)
        self.assertEqual(res_exact["confidence"], 1.0)
        self.assertFalse(res_exact["below_min_confidence"])
        self.assertEqual(res_exact["label"], idx.class_labels[0])

        # High-distance amorphous noise descriptor -> confidence < 0.45 -> 'unknown'
        rng = np.random.default_rng(999)
        noisy = rng.integers(0, 256, size=(128,), dtype=np.uint8)
        noisy[0] = 0x01
        noisy[1:4] = (8, 4, 4)
        noisy[56:64] = np.minimum(noisy[56:64], 112)
        res_noisy = idx.search_128(noisy, top_k=3, min_confidence=DEFAULT_MIN_CONFIDENCE)
        self.assertLess(res_noisy["confidence"], DEFAULT_MIN_CONFIDENCE)
        self.assertTrue(res_noisy["below_min_confidence"])
        self.assertEqual(res_noisy["label"], UNKNOWN_LABEL)

        # Calibrated Top-K entropy gate (tau=85.0): sharp vs flat 128B distances
        self.assertLess(compute_topk_shannon_entropy([280, 560, 640]), DEFAULT_MAX_TOPK_ENTROPY)
        self.assertGreater(compute_topk_shannon_entropy([520, 535, 545]), DEFAULT_MAX_TOPK_ENTROPY)

        # Equidistant synthetic 128B bank: high confidence BUT flat Top-K entropy -> 'unknown'
        with tempfile.TemporaryDirectory() as tmpdir:
            bank_p = Path(tmpdir) / "tri_128.npz"
            base = np.zeros(128, dtype=np.uint8)
            base[0] = 0x01
            base[1:4] = (8, 4, 4)
            # Three disjoint 8-byte bumps in Trunk Block 1 [8..40] (weight 8/16 -> d_trunk = 0.5 * 8 * 100 = 400 -> conf = 0.704)
            d0 = base.copy(); d0[8:16] = 100
            d1 = base.copy(); d1[16:24] = 100
            d2 = base.copy(); d2[24:32] = 100
            np.savez_compressed(
                str(bank_p),
                descriptors=np.vstack([d0, d1, d2]),
                labels=np.array([0, 1, 2], dtype=np.int32),
                class_names=np.array(["pedestrian", "vehicle", "animal"], dtype=str),
                filenames=np.array(["p0", "v0", "a0"], dtype=str),
                sources=np.array(["test", "test", "test"], dtype=str),
            )
            tri = Geo60_128Index(bank_p, prune_mode=PruneMode.OFF)
            res_flat = tri.search_128(base, top_k=3, min_confidence=DEFAULT_MIN_CONFIDENCE, max_topk_entropy=DEFAULT_MAX_TOPK_ENTROPY)
            self.assertGreaterEqual(res_flat["confidence"], DEFAULT_MIN_CONFIDENCE)
            self.assertGreater(res_flat["topk_entropy"], DEFAULT_MAX_TOPK_ENTROPY)
            self.assertTrue(res_flat["above_max_entropy"])
            self.assertEqual(res_flat["label"], UNKNOWN_LABEL)

            res_sharp = tri.search_128(d0, top_k=3, min_confidence=DEFAULT_MIN_CONFIDENCE, max_topk_entropy=DEFAULT_MAX_TOPK_ENTROPY)
            self.assertLess(res_sharp["topk_entropy"], 0.20)
            self.assertEqual(res_sharp["label"], "pedestrian")

    def test_build_bank_128b_native_e2e_and_warnings(self) -> None:
        def _make_gear_ring_rgba(size: int = 160) -> np.ndarray:
            rgba = np.zeros((size, size, 4), dtype=np.uint8)
            c = size // 2
            cv2.circle(rgba, (c, c), 52, (40, 180, 220, 255), -1)
            cv2.circle(rgba, (c, c), 22, (0, 0, 0, 0), -1)
            return rgba

        def _make_cross_bracket_bgr(size: int = 160, dark_bg: bool = False) -> np.ndarray:
            bg_val, fg_val = (20, 230) if dark_bg else (235, 30)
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

            cv2.imwrite(str(ds / "gear_ring" / "ring_01.png"), _make_gear_ring_rgba(160))
            cv2.imwrite(str(ds / "cross_bracket" / "cross_light.png"), _make_cross_bracket_bgr(160, dark_bg=False))
            cv2.imwrite(str(ds / "cross_bracket" / "cross_dark.jpg"), _make_cross_bracket_bgr(160, dark_bg=True))
            cv2.imwrite(str(ds / ".hidden_class" / "skip.png"), _make_cross_bracket_bgr(160))

            # Build natively with bundled libgeo60.so (zero --geo60-plugin needed!)
            out_npz = td / "custom_128.npz"
            out_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf):
                rc = build_bank_cli([
                    "--input-dir", str(ds),
                    "--output", str(out_npz),
                    "--mask-mode", "auto",
                    "--morph-variants",
                    "--min-area", "64",
                ])
            self.assertEqual(rc, 0)
            raw_npz = np.load(out_npz, allow_pickle=True)
            self.assertEqual(raw_npz["descriptors"].shape, (9, 128))
            self.assertEqual(raw_npz["descriptors"].dtype, np.uint8)

            # Classify rotated masks using Geo60_128Index + native libgeo60.so
            idx = Geo60_128Index(out_npz, prune_mode=PruneMode.CONSERVATIVE)
            enc, _ = load_geo60_encoder()
            m_gear = extract_object_mask(_make_gear_ring_rgba(160), mask_mode="alpha", min_area=64)
            m_cross = extract_object_mask(_make_cross_bracket_bgr(160, dark_bg=False), mask_mode="otsu", min_area=64)
            self.assertEqual(idx.search_128(enc(m_gear), top_k=2, min_confidence=DEFAULT_MIN_CONFIDENCE)["label"], "gear_ring")
            self.assertEqual(idx.search_128(enc(m_cross), top_k=2, min_confidence=DEFAULT_MIN_CONFIDENCE)["label"], "cross_bracket")

            # Overlap [WARN] when mixing heterogeneous geometries in one SKU folder
            ov_dir = td / "overlap"
            (ov_dir / "mixed_sku").mkdir(parents=True)
            (ov_dir / "clean_ring").mkdir(parents=True)
            cv2.imwrite(str(ov_dir / "mixed_sku" / "a_ring.png"), _make_gear_ring_rgba(160))
            cv2.imwrite(str(ov_dir / "mixed_sku" / "b_cross.png"), _make_cross_bracket_bgr(160, dark_bg=False))
            ring_s = np.zeros((160, 160, 4), dtype=np.uint8)
            cv2.circle(ring_s, (80, 80), 48, (40, 180, 220, 255), -1)
            cv2.circle(ring_s, (80, 80), 20, (0, 0, 0, 0), -1)
            cv2.imwrite(str(ov_dir / "clean_ring" / "ring_s.png"), ring_s)

            ov_buf = io.StringIO()
            with contextlib.redirect_stdout(ov_buf):
                rep_ov = build_bank(ov_dir, td / "overlap.npz", morph_variants=False)
            self.assertGreater(rep_ov["min_inter_class_l1"], 0)
            self.assertGreaterEqual(len(rep_ov["overlap_warnings"]), 1)
            self.assertIn("[WARN]", ov_buf.getvalue())

    def test_build_bank_module_cli_zero_runpy_warnings(self) -> None:
        import optic_nerve

        self.assertTrue(callable(optic_nerve.build_bank_from_dir))
        proc = subprocess.run(
            [sys.executable, "-B", "-W", "error", "-m", "optic_nerve.build_bank", "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}")
        self.assertEqual(proc.stderr.strip(), "")
        self.assertIn("--input-dir", proc.stdout)

    def test_temporal_entropy_spike_and_optical_ray_jsonl(self) -> None:
        self.assertEqual(compute_label_shannon_entropy(["pedestrian"] * 7), 0.0)
        self.assertGreater(
            compute_label_shannon_entropy(["pedestrian", "vehicle", "animal", "pedestrian", "vehicle", "animal"]),
            ENTROPY_SPIKE_ENTER,
        )

        az0, el0 = project_bbox_to_ray((0.45, 0.45, 0.10, 0.10), hfov_deg=70.0, frame_width=640, frame_height=480)
        self.assertEqual((az0, el0), (0.0, 0.0))
        az_tr, el_tr = project_bbox_to_ray((0.70, 0.20, 0.10, 0.10), hfov_deg=70.0, frame_width=640, frame_height=480)
        self.assertGreater(az_tr, 0.0)
        self.assertGreater(el_tr, 0.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            ev_path = Path(tmpdir) / "ray_events.jsonl"
            tracker = TemporalTracker(
                window_size=7, mature_frames=5, max_missed=2, lock_votes=0,
                hfov_deg=70.0, frame_width=640, frame_height=480, fps=10.0,
            )
            with EventEmitter(ev_path, node_id="node-ray", camera_id="cam-north-02") as emitter:
                out0 = tracker.update(
                    0,
                    [{"bbox": [0.45, 0.45, 0.10, 0.10], "area_ratio": 0.01, "top_3": [{"class": "pedestrian", "dist_l1": 380}], "margin_1_2": 0.30, "motion_energy": 6.0}],
                    emitter=emitter, vision_ms=2.5,
                )
                self.assertEqual(out0[0]["angular_vel_deg_s"], [0.0, 0.0])

                expected_az1 = math.degrees(math.atan(0.05 * 2.0 * math.tan(math.radians(35.0))))
                out1 = tracker.update(
                    1,
                    [{"bbox": [0.50, 0.45, 0.10, 0.10], "area_ratio": 0.01, "top_3": [{"class": "pedestrian", "dist_l1": 380}], "margin_1_2": 0.30, "motion_energy": 6.0}],
                    emitter=emitter, vision_ms=2.5,
                )
                self.assertAlmostEqual(out1[0]["ray_azimuth_deg"], expected_az1, places=3)
                self.assertGreater(out1[0]["angular_vel_deg_s"][0], 0.0)

                for i, cls_name in enumerate(("vehicle", "animal", "vehicle")):
                    tracker.update(
                        2 + i,
                        [{"bbox": [0.52 + i * 0.02, 0.45, 0.10, 0.10], "area_ratio": 0.01, "top_3": [{"class": cls_name, "dist_l1": 450}], "margin_1_2": 0.20, "motion_energy": 6.0}],
                        emitter=emitter, vision_ms=2.5,
                    )
                for f in (5, 6, 7, 8):
                    tracker.update(f, [], emitter=emitter, vision_ms=1.0)

            evs = [json.loads(ln) for ln in ev_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            spike_evs = [e for e in evs if e["event_type"] == "track_classified" and e["payload"]["entropy_spike"]]
            self.assertGreaterEqual(len(spike_evs), 1)
            self.assertEqual(spike_evs[0]["payload"]["class"], "pedestrian")
            self.assertEqual(spike_evs[0]["payload"]["camera_id"], "cam-north-02")

    def test_hud_renderer_1280x720_and_cli_flag(self) -> None:
        """
        Verify v0.9.0 TelemetryHUDRenderer (`--hud`) & `--video`/`--save-video` CLI aliases:
          - Renders exact 1280x720 uint8 BGR canvas with live 16x8 bytecode, Slot-0 weights,
            Top-3 L1 ranking, latency sparkline, and trajectory trail.
          - End-to-end CLI `--video ... --hud --save-video ...` produces a 1280x720 MP4.
        """
        idx = Geo60_128Index(BANK_PATH)
        hud = TelemetryHUDRenderer(
            version=__version__,
            bank_ram_kib=idx.ram_kib,
            bank_name="cctv_bank_128",
            has_avx2=idx.has_avx2,
            prune_mode_name="conservative",
        )
        frame = np.full((240, 320, 3), 90, dtype=np.uint8)
        mask = np.zeros((256, 256), dtype=np.uint8)
        cv2.rectangle(mask, (90, 40), (166, 216), 255, -1)
        det = {
            "bbox": [0.35, 0.25, 0.14, 0.36],
            "area_ratio": 0.05,
            "confidence": 0.72,
            "margin_1_2": 0.31,
            "classification_skipped": False,
            "top_3": [
                {"class": "pedestrian", "dist_l1": 378},
                {"class": "animal", "dist_l1": 620},
                {"class": "vehicle", "dist_l1": 740},
            ],
        }
        tu = {
            "track_id": 1,
            "bbox": [0.35, 0.25, 0.14, 0.36],
            "stable_label": "pedestrian",
            "locked_label": "pedestrian",
            "event_verdict": "FAST_IDENTIFIED",
            "entropy_hold": False,
            "is_ghost": False,
        }
        out_img = hud.render_frame(
            frame,
            frame_idx=25,
            dets=[det],
            track_updates=[tu],
            masks_256=[mask],
            bytecodes=[idx.descriptors[0]],
            frame_ms=34.2,
            live_fps=29.2,
            encoder_calls=4,
            encoder_skips=12,
            active_track_ids=[1],
        )
        self.assertEqual(out_img.shape, (HUD_HEIGHT, HUD_WIDTH, 3))
        self.assertEqual(out_img.dtype, np.uint8)
        self.assertGreater(int(out_img.max()), 150)

        with tempfile.TemporaryDirectory() as tmpdir:
            vid_in = Path(tmpdir) / "in.mp4"
            vid_out = Path(tmpdir) / "hud_out.mp4"
            writer = cv2.VideoWriter(str(vid_in), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
            rng = np.random.default_rng(11)
            bg = rng.integers(85, 135, size=(240, 320, 3), dtype=np.uint8)
            for t in range(24):
                fr = bg.copy()
                if t >= 8:
                    cx = 40 + (t - 8) * 10
                    cv2.rectangle(fr, (cx, 70), (cx + 34, 170), (20, 35, 220), -1)
                writer.write(fr)
            writer.release()

            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc = run_cli([
                    "--video", str(vid_in),
                    "--bank", str(BANK_PATH),
                    "--hud",
                    "--save-video", str(vid_out),
                    "--max-frames", "24",
                    "--warmup-frames", "6",
                    "--no-slm",
                ])
            self.assertEqual(rc, 0)
            self.assertTrue(vid_out.is_file() and vid_out.stat().st_size > 0)
            cap = cv2.VideoCapture(str(vid_out))
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), HUD_WIDTH)
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), HUD_HEIGHT)
            cap.release()

    def test_v10_async_slm_nonblocking_2s_endpoint(self) -> None:
        """Slow 2s HTTP endpoint must never stall the perception loop (<5 ms/frame)."""
        import http.server
        import threading
        import time

        stop_evt = threading.Event()
        req_count = 0

        class _SlowOllamaHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                nonlocal req_count
                length = int(self.headers.get("Content-Length", "0"))
                if length > 0:
                    _ = self.rfile.read(length)
                req_count += 1
                stop_evt.wait(2.0)
                body = json.dumps({
                    "response": json.dumps({
                        "scene_objects": [{"candidate_id": 1, "label": "pedestrian", "confidence": 0.88}],
                        "verdict": "IDENTIFIED",
                        "reasoning": "slow mock async verification",
                    })
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SlowOllamaHandler)
        httpd.daemon_threads = True
        port = httpd.server_address[1]
        srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        srv_thread.start()

        cortex = OllamaSLMCortex(base_url=f"http://127.0.0.1:{port}", timeout_sec=5.0)
        tracker = TemporalTracker(window_size=7, mature_frames=4, max_missed=5)
        frame_latencies_ms = []
        try:
            # Gray-zone det: d1=680 (between 620 and 820), margin=0.22 (>=0.04) -> triggers SLM on mature track
            for fidx in range(10):
                det = {
                    "bbox": [0.20 + fidx * 0.015, 0.35, 0.12, 0.25],
                    "area_ratio": 0.03,
                    "top_3": [
                        {"class": "pedestrian", "dist_l1": 680},
                        {"class": "animal", "dist_l1": 872},
                        {"class": "vehicle", "dist_l1": 940},
                    ],
                    "margin_1_2": 0.2202,
                    "confidence": 0.60,
                    "motion_energy": 6.5,
                }
                t0 = time.perf_counter()
                tracker.update(fidx, [det], cortex=cortex, vision_ms=0.5)
                frame_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            self.assertLess(max(frame_latencies_ms), 5.0, f"Unexpected stall: {frame_latencies_ms}")
            tr = next(iter(tracker.active_tracks.values()))
            self.assertTrue(tr.slm_pending)
            self.assertEqual(tr.event_verdict, "PENDING_SLM")

            # Wait up to 3.0s while continuing zero-stall frames until async HTTP response applies
            deadline = time.monotonic() + 3.0
            f_next = 10
            while time.monotonic() < deadline and not tr.event_resolved:
                time.sleep(0.05)
                det = {
                    "bbox": [0.35 + (f_next - 10) * 0.002, 0.35, 0.12, 0.25],
                    "area_ratio": 0.03,
                    "top_3": [{"class": "pedestrian", "dist_l1": 680}, {"class": "animal", "dist_l1": 872}],
                    "margin_1_2": 0.2202,
                    "confidence": 0.60,
                    "motion_energy": 6.5,
                }
                t0 = time.perf_counter()
                tracker.update(f_next, [det], cortex=cortex, vision_ms=0.5)
                self.assertLess((time.perf_counter() - t0) * 1000.0, 5.0)
                f_next += 1

            self.assertTrue(tr.event_resolved)
            self.assertEqual(tr.event_verdict, "IDENTIFIED")
            self.assertGreaterEqual(req_count, 1)
            self.assertEqual(tracker.slm_calls_total, 1)
        finally:
            stop_evt.set()
            cortex.close(timeout_sec=1.0)
            httpd.shutdown()
            httpd.server_close()
            srv_thread.join(timeout=1.0)

    def test_v10_bounded_finished_tracks_24_7_memory_cap(self) -> None:
        """Expired track history must stay bounded at <=256 over 1,000+ tracks while summary stays exact."""
        tracker = TemporalTracker(window_size=5, mature_frames=2, max_missed=1, max_finished_tracks=256)
        fidx = 0
        n_cycles = 1050
        for cycle in range(n_cycles):
            det = {
                "bbox": [0.10 + (cycle % 5) * 0.15, 0.20, 0.10, 0.20],
                "area_ratio": 0.02,
                "top_3": [{"class": "pedestrian", "dist_l1": 340}, {"class": "vehicle", "dist_l1": 680}],
                "margin_1_2": 0.50,
                "motion_energy": 8.0,
            }
            tracker.update(fidx, [det], vision_ms=1.0)
            tracker.update(fidx + 1, [det], vision_ms=1.0)
            tracker.update(fidx + 2, [], vision_ms=0.5)
            tracker.update(fidx + 3, [], vision_ms=0.5)
            fidx += 4

        self.assertEqual(len(tracker.active_tracks), 0)
        self.assertLessEqual(len(tracker.finished_tracks), 256)
        self.assertEqual(len(tracker.finished_tracks), 256)
        js = tracker.jitter_summary()
        self.assertEqual(js["total_tracks"], n_cycles)
        self.assertEqual(js["matured_tracks"], n_cycles)
        self.assertEqual(js["finished_tracks_retained"], 256)

    def test_v10_crossing_tracks_id_preservation_with_128b_tiebreak(self) -> None:
        """Kinematic prediction + 128B descriptor distance prevent ID swap during crossing trajectories."""
        idx = Geo60_128Index(BANK_PATH)
        m_a = np.zeros((256, 256), dtype=np.uint8)
        cv2.rectangle(m_a, (108, 28), (148, 228), 255, -1)
        m_b = np.zeros((256, 256), dtype=np.uint8)
        cv2.circle(m_b, (128, 128), 88, 255, -1)
        cv2.circle(m_b, (128, 128), 46, 0, -1)
        bc_a = idx._engine.encode_128(m_a)
        bc_b = idx._engine.encode_128(m_b)
        self.assertGreater(idx._engine.distance_128(bc_a, bc_b), 700)

        tracker = TemporalTracker(
            window_size=7,
            mature_frames=3,
            max_missed=4,
            max_centroid_dist=0.14,
            lock_votes=3,
            recheck_interval=12,
            geo60_engine=idx._engine,
        )

        # Track A moves right across y=0.45; Track B moves left across same horizontal corridor
        id_a_init = None
        id_b_init = None
        id_a_end = None
        id_b_end = None
        for f in range(25):
            xa = 0.12 + f * 0.030
            xb = 0.84 - f * 0.030
            det_a = {
                "bbox": [xa, 0.36, 0.08, 0.18],
                "area_ratio": 0.014,
                "top_3": [{"class": "pedestrian", "dist_l1": 350}, {"class": "vehicle", "dist_l1": 740}],
                "margin_1_2": 0.52,
                "motion_energy": 8.0,
                "bytecode_128": bc_a,
            }
            det_b = {
                "bbox": [xb, 0.38, 0.12, 0.14],
                "area_ratio": 0.017,
                "top_3": [{"class": "vehicle", "dist_l1": 340}, {"class": "pedestrian", "dist_l1": 760}],
                "margin_1_2": 0.55,
                "motion_energy": 8.0,
                "bytecode_128": bc_b,
            }
            outs = tracker.update(f, [det_a, det_b], vision_ms=1.5)
            # Match outputs back by exact input position
            by_x = sorted(outs, key=lambda o: abs(o["bbox"][0] - xa))
            cur_a_tid = by_x[0]["track_id"]
            cur_b_tid = by_x[1]["track_id"]
            if f == 0:
                id_a_init, id_b_init = cur_a_tid, cur_b_tid
            if f == 24:
                id_a_end, id_b_end = cur_a_tid, cur_b_tid

            # At crossing peak (f == 11..13), should_classify_bbox must keep re-encoding active
            if f in (11, 12, 13):
                needs_enc, _ = tracker.should_classify_bbox(f + 1, tuple(det_a["bbox"]))  # type: ignore[arg-type]
                self.assertTrue(needs_enc, "Crossing proximity should not skip 128B encoding")

        self.assertIsNotNone(id_a_init)
        self.assertNotEqual(id_a_init, id_b_init)
        self.assertEqual(id_a_end, id_a_init, "Track A swapped ID across intersection")
        self.assertEqual(id_b_end, id_b_init, "Track B swapped ID across intersection")

    def test_v11_morph_gate_and_eval_unified(self) -> None:
        """Gray-zone upright silhouette resolves locally via Geo60EvalResult/morph_gate with 0 SLM calls."""
        import ctypes
        from optic_nerve import Geo60EvalResult

        self.assertEqual(ctypes.sizeof(Geo60EvalResult), 64)
        idx = Geo60_128Index(BANK_PATH)

        # Synthetic upright silhouette (~1:2.5 aspect)
        ped_mask = np.zeros((256, 256), dtype=np.uint8)
        cv2.circle(ped_mask, (128, 46), 16, 255, -1)
        cv2.rectangle(ped_mask, (92, 64), (164, 144), 255, -1)
        cv2.rectangle(ped_mask, (102, 144), (123, 218), 255, -1)
        cv2.rectangle(ped_mask, (133, 144), (154, 218), 255, -1)

        # Synthetic wide vehicular rectangle
        veh_mask = np.zeros((256, 256), dtype=np.uint8)
        cv2.rectangle(veh_mask, (20, 100), (236, 168), 255, -1)
        cv2.rectangle(veh_mask, (64, 68), (186, 100), 255, -1)

        self.assertLessEqual(idx.morph_gate_score(ped_mask), 220)
        self.assertGreaterEqual(idx.morph_gate_score(veh_mask), 300)

        uni_res, uni_code = idx.eval_unified(ped_mask, use_index_bank=True)
        self.assertEqual(uni_code.shape, (128,))
        self.assertTrue(np.array_equal(uni_code, idx._engine.encode_128(ped_mask)))
        self.assertGreater(uni_res.raw_area, 5000)
        self.assertLess(uni_res.orientation_sector, 16)
        self.assertLessEqual(uni_res.structural_dist, 230)
        self.assertGreaterEqual(uni_res.perim_hull_ratio_q8, 256)
        self.assertGreater(uni_res.turning_excess_q8, 0)
        self.assertGreaterEqual(uni_res.hf_spike_energy_q8, 0)

        class _MockAsyncCortex:
            def __init__(self) -> None:
                self.submit_calls: list[dict] = []

            def submit_async(self, track_id: int, cand: dict, frame_idx: int) -> dict:
                self.submit_calls.append({"track_id": track_id, "cand": cand, "frame_idx": frame_idx})
                return {
                    "scene_objects": [{"candidate_id": track_id, "label": "vehicle", "confidence": 0.70}],
                    "verdict": "PENDING_SLM",
                    "reasoning": "mock_async",
                    "latency_ms": 0.1,
                    "provider": "mock",
                    "slm_attempted": False,
                    "async_pending": True,
                }

            def poll_completed(self) -> list[dict]:
                return []

        cortex = _MockAsyncCortex()
        tracker = TemporalTracker(
            window_size=7,
            mature_frames=5,
            max_missed=6,
            geo60_engine=idx._engine,
        )

        for f in range(6):
            # Case 1: Humanoid with top_1="pedestrian" inside gray zone (d1=690, margin=0.09)
            det_ped = {
                "bbox": [0.20 + f * 0.015, 0.30, 0.06, 0.16],
                "area_ratio": 0.010,
                "top_3": [
                    {"class": "pedestrian", "dist_l1": 690},
                    {"class": "animal", "dist_l1": 758},
                ],
                "margin_1_2": 0.09,
                "confidence": 0.49,
                "motion_energy": 6.5,
                "mask_256": ped_mask,
            }
            # Case 2: Wide vehicle rectangle inside gray zone (top_1="vehicle")
            det_veh = {
                "bbox": [0.65 - f * 0.015, 0.45, 0.18, 0.08],
                "area_ratio": 0.014,
                "top_3": [
                    {"class": "vehicle", "dist_l1": 705},
                    {"class": "pedestrian", "dist_l1": 775},
                ],
                "margin_1_2": 0.09,
                "confidence": 0.48,
                "motion_energy": 7.0,
                "mask_256": veh_mask,
            }
            # Case 3: Vehicle mask mistakenly classified top_1="pedestrian" in gray zone -> MORPH_REJECTED
            det_false_ped = {
                "bbox": [0.42 + f * 0.005, 0.72, 0.16, 0.07],
                "area_ratio": 0.011,
                "top_3": [
                    {"class": "pedestrian", "dist_l1": 710},
                    {"class": "vehicle", "dist_l1": 775},
                ],
                "margin_1_2": 0.084,
                "confidence": 0.47,
                "motion_energy": 6.5,
                "mask_256": veh_mask,
            }
            tracker.update(f, [det_ped, det_veh, det_false_ped], cortex=cortex, vision_ms=1.0)

        tracks_by_y = sorted(tracker.active_tracks.values(), key=lambda t: t.bbox[1])
        tr_ped, tr_veh, tr_false_ped = tracks_by_y

        self.assertTrue(tr_ped.event_resolved)
        self.assertEqual(tr_ped.event_verdict, "MORPH_CONFIRMED")
        self.assertEqual(tr_ped.event_label, "pedestrian")
        self.assertEqual(tr_veh.event_verdict, "PENDING_SLM")
        self.assertTrue(tr_false_ped.event_resolved)
        self.assertEqual(tr_false_ped.event_verdict, "MORPH_REJECTED")
        self.assertEqual(tr_false_ped.event_label, UNKNOWN_LABEL)
        self.assertEqual(len(cortex.submit_calls), 1)
        self.assertEqual(cortex.submit_calls[0]["track_id"], tr_veh.track_id)


if __name__ == "__main__":
    unittest.main(verbosity=2)
