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
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from optic_nerve import (
    FOCUS_PRESETS,
    SCHEMA_VERSION,
    TRACKING_ONLY_MODE,
    UNCLASSIFIED_LABEL,
    EventEmitter,
    Geo60_512Index,
    TemporalBackgroundModel,
    TemporalTracker,
    __version__,
    extract_cue_lanes,
    extract_fast_candidates,
    fuse_consensus,
    load_geo60_encoder,
)
from optic_nerve.__main__ import TRACKING_ONLY_BANNER, run_cli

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
        self.assertEqual(__version__, "0.8.1")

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
