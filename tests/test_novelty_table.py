#!/usr/bin/env python3
"""Unit tests for `optic_nerve.novelty_table` (12-sector integer table, decay, save/load, JSONL v1.0)."""
from __future__ import annotations

import os
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from optic_nerve import (
    SpatialTemporalNoveltyTable,
    build_event_jsonl_v1_0,
    compute_hour_bucket,
    estimate_is_ir_mode,
)


class TestNoveltyTable(unittest.TestCase):
    def test_score_record_decay_and_persistence(self) -> None:
        tbl = SpatialTemporalNoveltyTable(num_sectors=12, min_freq_routine=2, warmup_min_events=0)

        # First observation -> NOVEL (score 255)
        r0 = tbl.score_and_record(cam_id=1, sector_60=12, bbox_h_px=200, duration_frames=35)
        self.assertEqual(r0.novelty_bucket, "NOVEL")
        self.assertEqual(r0.novelty_score_q8, 255)
        self.assertEqual(r0.cell_count, 0)

        # Second observation in same 12-sector bin (sector 14 maps to same bin 2 as 12) -> UNCOMMON
        r1 = tbl.score_and_record(cam_id=1, sector_60=14, bbox_h_px=210, duration_frames=40)
        self.assertEqual(r1.novelty_bucket, "UNCOMMON")
        self.assertLess(r1.novelty_score_q8, 255)
        self.assertGreater(r1.novelty_score_q8, 0)

        # Third observation -> ROUTINE (score 0)
        r2 = tbl.score_and_record(cam_id=1, sector_60=13, bbox_h_px=190, duration_frames=30)
        self.assertEqual(r2.novelty_bucket, "ROUTINE")
        self.assertEqual(r2.novelty_score_q8, 0)

        # Save & load JSON round-trip
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "novelty.json"
            tbl.save_json(p)
            loaded = SpatialTemporalNoveltyTable.load_json(p)
            r_loaded = loaded.score_only(cam_id=1, sector_60=13, bbox_h_px=190, duration_frames=30)
            self.assertEqual(r_loaded.novelty_bucket, "ROUTINE")
            self.assertEqual(loaded.total_recorded, 3)

        # Integer decay_shift reduces counts deterministically
        for _ in range(10):
            tbl.decay_shift(shift=2)  # * 3/4 each step
        r_decayed = tbl.score_only(cam_id=1, sector_60=13, bbox_h_px=190, duration_frames=30)
        self.assertEqual(r_decayed.novelty_bucket, "NOVEL")

    def test_warmup_state_and_baseline_loaded_transition(self) -> None:
        tbl = SpatialTemporalNoveltyTable(num_sectors=12, min_freq_routine=2, warmup_min_events=5)
        # First 5 events for cam 1 -> WARMUP (score 0), while still recording counts
        for i in range(5):
            r = tbl.score_and_record(cam_id=1, sector_60=12, bbox_h_px=200, duration_frames=35)
            self.assertEqual(r.novelty_bucket, "WARMUP")
            self.assertEqual(r.novelty_score_q8, 0)

        # 6th event for cam 1 leaves WARMUP: same cell -> ROUTINE, brand new cell -> NOVEL
        r_same = tbl.score_and_record(cam_id=1, sector_60=12, bbox_h_px=200, duration_frames=35)
        self.assertEqual(r_same.novelty_bucket, "ROUTINE")
        r_new = tbl.score_and_record(cam_id=1, sector_60=48, bbox_h_px=300, duration_frames=120)
        self.assertEqual(r_new.novelty_bucket, "NOVEL")
        self.assertEqual(r_new.novelty_score_q8, 255)

        # Save & reload marks baseline_loaded=True so even unseen cam leaves WARMUP
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "warm_baseline.json"
            tbl.save_json(p)
            loaded = SpatialTemporalNoveltyTable.load_json(p)
            self.assertTrue(loaded.baseline_loaded)
            r_cam2 = loaded.score_only(cam_id=2, sector_60=10, bbox_h_px=180, duration_frames=30)
            self.assertEqual(r_cam2.novelty_bucket, "NOVEL")

    def test_build_event_jsonl_v1_0_compatible_with_lex_state_store(self) -> None:
        tbl = SpatialTemporalNoveltyTable(num_sectors=12, min_freq_routine=2, warmup_min_events=0)
        nov = tbl.score_and_record(cam_id=3, sector_60=24, bbox_h_px=480, duration_frames=34)
        line = build_event_jsonl_v1_0(
            node_id="optic-test-node",
            camera_id="cam-03",
            frame_idx=100,
            track_id=3009,
            bbox_norm=[0.25, 0.10, 0.22, 0.76],
            semantic_category="HUMAN_SILHOUETTE",
            novelty=nov,
            dist_l1=520,
            geo60_margin=0.22,
            sector_60=24,
            feet_xy=(460, 620),
            bbox_h_px=480,
            latency_ms=0.21,
            timestamp_ms=1797380702000,
        )

        # Validate strictly against LexStateStore (read-only import if available)
        _bridge_env = os.environ.get("LEX_MCP_BRIDGE_ROOT")
        bridge_root = Path(_bridge_env) if _bridge_env else None
        if bridge_root and bridge_root.exists():
            if str(bridge_root) not in sys.path:
                sys.path.insert(0, str(bridge_root))
            from lex_mcp_bridge.state_store import LexStateStore

            store = LexStateStore(ring_size=32)
            parsed = store.ingest_jsonl_line(line)
            self.assertIsNotNone(parsed)
            assert parsed is not None
            self.assertEqual(parsed["schema_version"], "1.0")
            self.assertEqual(parsed["payload"]["semantic_category"], "HUMAN_SILHOUETTE")
            self.assertEqual(parsed["payload"]["novelty_score_q8"], 255)

    def test_dur_bucket_equivalence_15fps_vs_25fps(self) -> None:
        t15 = SpatialTemporalNoveltyTable(num_sectors=12, source_fps=15.0)
        t25 = SpatialTemporalNoveltyTable(num_sectors=12, source_fps=25.0)
        # 15 frames @ 15 fps == 1.0 s == 25 frames @ 25 fps -> identical cell_key
        k15 = t15.make_key(cam_id=2, sector_60=18, bbox_h_px=180, duration_frames=15)
        k25 = t25.make_key(cam_id=2, sector_60=18, bbox_h_px=180, duration_frames=25)
        self.assertEqual(k15, k25)
        # Also explicit duration_s overrides frame count identically
        k_sec = t25.make_key(cam_id=2, sector_60=18, bbox_h_px=180, duration_frames=999, duration_s=1.0)
        self.assertEqual(k_sec, k25)
        # 6 frames @ 15 fps (0.4 s) == 10 frames @ 25 fps (0.4 s) -> bucket 0
        self.assertEqual(
            t15.make_key(cam_id=2, sector_60=18, bbox_h_px=180, duration_frames=6)[3],
            t25.make_key(cam_id=2, sector_60=18, bbox_h_px=180, duration_frames=10)[3],
        )

    def test_multiday_hour_bucket_ir_mode_and_legacy_json_compat(self) -> None:
        # IR vs visible color frame estimation
        ir_frame = np.full((360, 640, 3), 120, dtype=np.uint8)
        color_frame = np.zeros((360, 640, 3), dtype=np.uint8)
        color_frame[:, :, 1] = 180
        color_frame[:, :, 2] = 60
        self.assertTrue(estimate_is_ir_mode(ir_frame))
        self.assertFalse(estimate_is_ir_mode(color_frame))
        self.assertIn(compute_hour_bucket(1797380702000, num_hour_buckets=6), range(6))

        tbl = SpatialTemporalNoveltyTable(num_sectors=12, min_freq_routine=2, warmup_min_events=0, num_hour_buckets=6)
        # Daytime visible (hb=3, ir=False) vs nocturnal IR (hb=0, ir=True) occupy separate 6-tuple cells
        for _ in range(2):
            tbl.score_and_record(1, 12, 200, 30, hour_bucket=3, is_ir_mode=False)
        r_day = tbl.score_only(1, 12, 200, 30, hour_bucket=3, is_ir_mode=False)
        r_night = tbl.score_only(1, 12, 200, 30, hour_bucket=0, is_ir_mode=True)
        self.assertEqual(r_day.novelty_bucket, "ROUTINE")
        self.assertEqual(r_night.novelty_bucket, "NOVEL")
        self.assertEqual(len(r_day.cell_key), 6)

        # Round-trip save/load of 6-tuple keys AND backward compatibility with legacy 4-tuple JSON
        with tempfile.TemporaryDirectory() as td:
            p6 = Path(td) / "nov6.json"
            tbl.save_json(p6)
            loaded6 = SpatialTemporalNoveltyTable.load_json(p6)
            self.assertEqual(loaded6.score_only(1, 12, 200, 30, hour_bucket=3, is_ir_mode=False).novelty_bucket, "ROUTINE")

            p4 = Path(td) / "legacy4.json"
            p4.write_text(json.dumps({"num_sectors": 12, "min_freq_routine": 2, "total_recorded": 40, "cells": {"1:2:1:1": 32}}), encoding="utf-8")
            loaded4 = SpatialTemporalNoveltyTable.load_json(p4)
            self.assertTrue(loaded4.baseline_loaded)
            self.assertEqual(loaded4.score_only(1, 12, 200, 30).novelty_bucket, "ROUTINE")

        # JSONL v1.0 carries hour_bucket & is_ir_mode and passes LexStateStore
        ln = build_event_jsonl_v1_0(
            node_id="optic-test", camera_id="cam-01", frame_idx=10, track_id=99,
            bbox_norm=[0.1, 0.1, 0.2, 0.4], semantic_category="PERSON_DETECTED",
            novelty=r_day, hour_bucket=3, is_ir_mode=False, timestamp_ms=1797380702000,
        )
        p_ev = json.loads(ln)["payload"]
        self.assertEqual(p_ev["hour_bucket"], 3)
        self.assertFalse(p_ev["is_ir_mode"])
        _bridge_env = os.environ.get("LEX_MCP_BRIDGE_ROOT")
        bridge_root = Path(_bridge_env) if _bridge_env else None
        if bridge_root and bridge_root.exists():
            if str(bridge_root) not in sys.path:
                sys.path.insert(0, str(bridge_root))
            from lex_mcp_bridge.state_store import LexStateStore
            self.assertIsNotNone(LexStateStore(ring_size=16).ingest_jsonl_line(ln))

    def test_7tuple_semantic_class_isolation_and_noise_exclusion(self) -> None:
        # (a) Prior PERSON_DETECTED + SHADOW_OR_GLARE on CAM 1 must still mark VEHICLE_DETECTED as NOVEL
        tbl = SpatialTemporalNoveltyTable(
            num_sectors=12,
            min_freq_routine=2,
            warmup_min_events=0,
            num_hour_buckets=6,
            exclude_noise_classes=True,
        )
        for _ in range(4):
            tbl.score_and_record(1, 12, 200, 30, hour_bucket=5, is_ir_mode=True, semantic_class="PERSON_DETECTED")
            tbl.score_and_record(1, 12, 200, 30, hour_bucket=5, is_ir_mode=True, semantic_class="SHADOW_OR_GLARE")
            tbl.score_and_record(1, 12, 200, 30, hour_bucket=5, is_ir_mode=True, semantic_class="STATIC_ARTIFACT")

        # Noise classes were excluded from mutating _counts_q4 and return non-alert EXCLUDED
        self.assertEqual(tbl.total_recorded, 4)
        self.assertEqual(len(tbl._counts_q4), 1)
        r_glare = tbl.score_only(1, 12, 200, 30, hour_bucket=5, is_ir_mode=True, semantic_class="SHADOW_OR_GLARE")
        r_static = tbl.score_only(1, 12, 200, 30, hour_bucket=5, is_ir_mode=True, semantic_class="STATIC_ARTIFACT")
        self.assertEqual(r_glare.novelty_bucket, "EXCLUDED")
        self.assertEqual(r_glare.novelty_score_q8, 0)
        self.assertEqual(r_static.novelty_bucket, "EXCLUDED")
        self.assertEqual(r_static.novelty_score_q8, 0)
        # Verify EXCLUDED passes LexStateStore without error
        ln_excl = build_event_jsonl_v1_0(
            node_id="optic-test", camera_id="cam-01", frame_idx=12, track_id=101,
            bbox_norm=[0.1, 0.1, 0.2, 0.4], semantic_category="SHADOW_OR_GLARE",
            novelty=r_glare, hour_bucket=5, is_ir_mode=True, timestamp_ms=1797536776000,
        )
        _bridge_env = os.environ.get("LEX_MCP_BRIDGE_ROOT")
        bridge_root = Path(_bridge_env) if _bridge_env else None
        if bridge_root and bridge_root.exists():
            if str(bridge_root) not in sys.path:
                sys.path.insert(0, str(bridge_root))
            from lex_mcp_bridge.state_store import LexStateStore
            self.assertIsNotNone(LexStateStore(ring_size=16).ingest_jsonl_line(ln_excl))

        r_person = tbl.score_only(1, 12, 200, 30, hour_bucket=5, is_ir_mode=True, semantic_class="PERSON_DETECTED")
        r_vehicle = tbl.score_only(1, 12, 200, 30, hour_bucket=5, is_ir_mode=True, semantic_class="VEHICLE_DETECTED")
        self.assertEqual(len(r_vehicle.cell_key), 7)
        self.assertEqual(r_person.novelty_bucket, "ROUTINE")
        self.assertEqual(r_vehicle.novelty_bucket, "NOVEL")

        # (b) Same hour_bucket=5 separated by is_ir_mode (IR=True vs IR=False)
        r_person_color = tbl.score_only(1, 12, 200, 30, hour_bucket=5, is_ir_mode=False, semantic_class="PERSON_DETECTED")
        self.assertEqual(r_person_color.novelty_bucket, "NOVEL")

        # (c) 7-tuple save/load roundtrip + backward-compatible load of real 6-tuple seed JSON
        with tempfile.TemporaryDirectory() as td:
            p7 = Path(td) / "tbl7.json"
            tbl.save_json(p7)
            loaded7 = SpatialTemporalNoveltyTable.load_json(p7)
            self.assertTrue(loaded7.exclude_noise_classes)
            self.assertEqual(
                loaded7.score_only(1, 12, 200, 30, hour_bucket=5, is_ir_mode=True, semantic_class="PERSON_DETECTED").novelty_bucket,
                "ROUTINE",
            )
            self.assertEqual(
                loaded7.score_only(1, 12, 200, 30, hour_bucket=5, is_ir_mode=True, semantic_class="VEHICLE_DETECTED").novelty_bucket,
                "NOVEL",
            )

        _seed6_env = os.environ.get("OPTIC_NERVE_LEGACY_SEED6_JSON")
        seed6_path = Path(_seed6_env) if _seed6_env else None
        if seed6_path and seed6_path.exists():
            loaded6 = SpatialTemporalNoveltyTable.load_json(seed6_path)
            self.assertTrue(loaded6.baseline_loaded)
            self.assertGreater(len(loaded6._counts_q4), 100)
            # Legacy 6-tuple seed can be queried cleanly with either 6-tuple or 7-tuple without error
            sample_key = next(iter(loaded6._counts_q4.keys()))
            self.assertEqual(len(sample_key), 6)
            res_compat = loaded6.score_only(
                sample_key[0],
                sample_key[1] * 5,
                150 if sample_key[2] == 1 else (80 if sample_key[2] == 0 else 300),
                30 if sample_key[3] == 1 else (10 if sample_key[3] == 0 else 150),
                hour_bucket=sample_key[4],
                is_ir_mode=(sample_key[5] == 1),
                semantic_class="PERSON_DETECTED",
            )
            self.assertIn(res_compat.novelty_bucket, ("ROUTINE", "UNCOMMON", "NOVEL"))


if __name__ == "__main__":
    unittest.main()
