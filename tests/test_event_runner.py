#!/usr/bin/env python3
"""Unit tests for `optic_nerve.event_runner` (Stage 0->2 E2E, post-TTL CooldownCache, SLM routing)."""
from __future__ import annotations

import os
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

from optic_nerve import (
    CctvNightConfig,
    CooldownCache,
    EventRunnerConfig,
    NoveltyResult,
    SceneEventRunner,
)
from tests.test_spatial_ray_solver import _render_ray_silhouette


class TestEventRunner(unittest.TestCase):
    def test_e2e_synthetic_stage0_to_2_and_lex_state_store(self) -> None:
        mocked_calls: List[Dict[str, Any]] = []

        def fake_slm(payload: Dict[str, Any]) -> Dict[str, Any]:
            mocked_calls.append(payload)
            return {"verdict": "IDENTIFIED", "confidence": 0.9, "reason_code": "MOCK_OK"}

        ncfg = CctvNightConfig.indoor_residential(warmup_frames=6, ir_gate_enabled=False)
        rcfg = EventRunnerConfig(
            cam_id=3,
            min_track_hits=5,
            enable_slm=True,
            slm_route_policy="unusual_or_novel",
            night_config=ncfg,
        )
        runner = SceneEventRunner(rcfg, slm_consumer=fake_slm)
        rng = np.random.default_rng(101)

        for i in range(6):
            bg = rng.integers(28, 35, size=(720, 1280, 3), dtype=np.uint8)
            self.assertEqual(runner.process_frame(bg, i * 40), [])

        ped = _render_ray_silhouette(1, sector=0)
        ped_small = cv2.resize(ped, (100, 200), interpolation=cv2.INTER_AREA)
        ped_mask = ped_small > 127

        lines: List[str] = []
        # Present upright subject for 8 frames, then empty frames to finalize track
        for f in range(8):
            frame = rng.integers(28, 35, size=(720, 1280, 3), dtype=np.uint8)
            frame[200:400, 560:660][ped_mask] = (185, 185, 185)
            lines.extend(runner.process_frame(frame, 240 + f * 40))

        for f in range(16):
            bg = rng.integers(28, 35, size=(720, 1280, 3), dtype=np.uint8)
            lines.extend(runner.process_frame(bg, 600 + f * 40))

        lines.extend(runner.close())
        self.assertGreaterEqual(len(lines), 1)
        ev = json.loads(lines[0])
        self.assertEqual(ev["schema_version"], "1.0")
        self.assertEqual(ev["event_type"], "track_classified")
        self.assertIn("semantic_category", ev["payload"])
        self.assertIn("novelty_score_q8", ev["payload"])
        self.assertFalse(ev["payload"]["ttl_continuation"])

        # Validate strictly against LexStateStore if available
        _bridge_env = os.environ.get("LEX_MCP_BRIDGE_ROOT")
        bridge_root = Path(_bridge_env) if _bridge_env else None
        if bridge_root and bridge_root.exists():
            if str(bridge_root) not in sys.path:
                sys.path.insert(0, str(bridge_root))
            from lex_mcp_bridge.state_store import LexStateStore

            store = LexStateStore(ring_size=32)
            for ln in lines:
                self.assertIsNotNone(store.ingest_jsonl_line(ln))

        # Verify novelty state save/load
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "nov_state.json"
            runner.save_novelty_state(p)
            self.assertTrue(p.exists())
            runner.load_novelty_state(p)
            self.assertGreaterEqual(runner.novelty_table.total_recorded, 1)

    def test_post_ttl_continuation_deduplicates_novelty_and_slm(self) -> None:
        cache = CooldownCache(cooldown_frames=75, cooldown_ms=3000)
        cache.record_expiry(1, 4, "UNUSUAL_PATTERN", frame_idx=400, timestamp_ms=16000, bbox=(500, 200, 80, 180))
        # Re-opens 20 frames (800 ms) later nearby -> ttl_continuation=True
        self.assertTrue(
            cache.is_ttl_continuation(1, 4, "UNUSUAL_PATTERN", frame_idx=420, timestamp_ms=16800, bbox=(515, 205, 80, 180))
        )
        # Different category or expired window (>75f and >3000ms) -> False
        self.assertFalse(
            cache.is_ttl_continuation(1, 4, "HUMAN_SILHOUETTE", frame_idx=420, timestamp_ms=16800, bbox=(515, 205, 80, 180))
        )
        self.assertFalse(
            cache.is_ttl_continuation(1, 4, "UNUSUAL_PATTERN", frame_idx=520, timestamp_ms=21000, bbox=(515, 205, 80, 180))
        )

        # Verify SceneEventRunner suppresses novelty increment & SLM dispatch on ttl_continuation=True
        slm_calls: List[Any] = []
        rcfg = EventRunnerConfig(
            cam_id=1, enable_slm=True, slm_mode="advisory_text_only", slm_route_policy="ambiguous_only"
        )
        runner = SceneEventRunner(rcfg, slm_consumer=lambda p: (slm_calls.append(p) or {"verdict": "IDENTIFIED"}))

        base_tr = {
            "track_id": 10001,
            "first_frame": 10,
            "last_frame": 30,
            "first_ts_ms": 400,
            "last_ts_ms": 1200,
            "first_bbox": (500, 200, 80, 180),
            "last_bbox": (500, 200, 80, 180),
            "last_area": 8000,
            "hits": 8,
            "feet_xs": [540],
            "feet_ys": [380],
            "h_pxs": [180],
            "sectors": [20],
            "d1s": [710],
            "sdists": [280],
            "margins": [0.1],
            "semantic_cat": "AMBIGUOUS_MOTION",
            "reason_code": "PERSISTENT_SHARP_AMBIGUOUS",
            "stage15_ms": 0.4,
            "ttl_continuation": False,
        }
        ln1 = runner._finalize_track(dict(base_tr), record_cooldown=True)
        self.assertIsNotNone(ln1)
        assert ln1 is not None
        p1 = json.loads(ln1)["payload"]
        # Advisory-only mode: never overwrites semantic_category or emits SLM:IDENTIFIED
        self.assertEqual(p1["semantic_category"], "AMBIGUOUS_MOTION")
        self.assertEqual(p1["slm_role"], "advisory_text_only")
        self.assertNotIn("IDENTIFIED", json.dumps(p1))
        self.assertEqual(runner.novelty_table.total_recorded, 1)
        self.assertEqual(runner.slm_routed_count, 1)

        cont_tr = dict(base_tr, track_id=10002, first_frame=50, last_frame=70, ttl_continuation=True)
        ln2 = runner._finalize_track(cont_tr, record_cooldown=True)
        self.assertIsNotNone(ln2)
        assert ln2 is not None
        self.assertTrue(json.loads(ln2)["payload"]["ttl_continuation"])
        # Novelty table count & SLM routed count MUST NOT increase
        self.assertEqual(runner.novelty_table.total_recorded, 1)
        self.assertEqual(runner.slm_routed_count, 1)
        self.assertEqual(runner.ttl_continuations_suppressed, 1)
        runner.close()

    def test_slm_routing_enqueues_ambiguous_and_suppresses_glare_and_static(self) -> None:
        rcfg = EventRunnerConfig(cam_id=2, enable_slm=False, slm_route_policy="ambiguous_or_novel")
        runner = SceneEventRunner(rcfg)
        nov_novel = NoveltyResult("NOVEL", 255, 0, (2, 4, 1, 1))
        nov_routine = NoveltyResult("ROUTINE", 0, 5, (2, 4, 1, 1))
        nov_warmup = NoveltyResult("WARMUP", 0, 0, (2, 4, 1, 1))

        # AMBIGUOUS_MOTION always routes (when not ttl_continuation)
        self.assertTrue(runner._should_route_slm("AMBIGUOUS_MOTION", nov_routine, False))
        self.assertTrue(runner._should_route_slm("AMBIGUOUS_MOTION", nov_novel, False))
        # HUMAN_SILHOUETTE in WARMUP does NOT trigger NOVEL routing
        self.assertFalse(runner._should_route_slm("HUMAN_SILHOUETTE", nov_warmup, False))
        # SHADOW_OR_GLARE, STATIC_ARTIFACT, LIGHT_TRANSITION NEVER route even if NOVEL
        self.assertFalse(runner._should_route_slm("SHADOW_OR_GLARE", nov_novel, False))
        self.assertFalse(runner._should_route_slm("STATIC_ARTIFACT", nov_novel, False))
        self.assertFalse(runner._should_route_slm("LIGHT_TRANSITION", nov_novel, False))
        # ttl_continuation NEVER routes
        self.assertFalse(runner._should_route_slm("AMBIGUOUS_MOTION", nov_novel, True))
        runner.close()

    def test_fps_seconds_conversion_15fps_vs_25fps_and_keep_alive(self) -> None:
        c15 = CctvNightConfig.indoor_residential(
            source_fps=15.0, ir_gate_suppress_s=1.8, slm_cooldown_s=3.0, freeze_max_s=15.0
        )
        c25 = CctvNightConfig.indoor_residential(
            source_fps=25.0, ir_gate_suppress_s=1.8, slm_cooldown_s=3.0, freeze_max_s=15.0
        )
        self.assertEqual(c15.effective_ir_suppress_frames, 27)
        self.assertEqual(c25.effective_ir_suppress_frames, 45)
        self.assertEqual(c15.effective_slm_cooldown_frames, 45)
        self.assertEqual(c25.effective_slm_cooldown_frames, 75)
        self.assertEqual(c15.effective_freeze_max_frames, 225)
        self.assertEqual(c25.effective_freeze_max_frames, 375)

        r15 = EventRunnerConfig(source_fps=15.0, ttl_cooldown_s=3.0, ollama_keep_alive="30m")
        r25 = EventRunnerConfig(source_fps=25.0, ttl_cooldown_s=3.0, ollama_keep_alive=-1)
        self.assertEqual(r15.effective_ttl_cooldown_frames, 45)
        self.assertEqual(r25.effective_ttl_cooldown_frames, 75)
        self.assertEqual(r15.ollama_keep_alive, "30m")
        self.assertEqual(r25.ollama_keep_alive, -1)

    def test_cooldown_cache_strict_post_ttl_and_bbox_proximity(self) -> None:
        # Normal track closure (ttl_expired=False) MUST NOT populate CooldownCache
        runner = SceneEventRunner(EventRunnerConfig(cam_id=4, enable_slm=False))
        normal_tr = {
            "track_id": 40001,
            "first_frame": 10,
            "last_frame": 30,
            "first_ts_ms": 400,
            "last_ts_ms": 1200,
            "first_bbox": (500, 200, 80, 180),
            "last_bbox": (500, 200, 80, 180),
            "last_area": 8000,
            "hits": 8,
            "feet_xs": [540],
            "feet_ys": [380],
            "h_pxs": [180],
            "sectors": [20],
            "d1s": [710],
            "sdists": [280],
            "margins": [0.1],
            "semantic_cat": "AMBIGUOUS_MOTION",
            "stage15_ms": 0.4,
            "ttl_continuation": False,
            "ttl_expired": False,
        }
        runner._finalize_track(normal_tr, record_cooldown=True)
        # Same sector & bbox right after normal closure -> NOT a ttl_continuation
        self.assertFalse(
            runner.cooldown_cache.is_ttl_continuation(4, 4, "AMBIGUOUS_MOTION", 35, 1400, (505, 200, 80, 180))
        )

        # Actual TTL expiry at (500, 200, 80, 180): nearby box matches, far box in same 30-deg sector does NOT
        runner.cooldown_cache.record_expiry(4, 4, "AMBIGUOUS_MOTION", 100, 4000, (500, 200, 80, 180))
        self.assertTrue(
            runner.cooldown_cache.is_ttl_continuation(4, 4, "AMBIGUOUS_MOTION", 110, 4400, (520, 210, 80, 180))
        )
        self.assertFalse(
            runner.cooldown_cache.is_ttl_continuation(4, 4, "AMBIGUOUS_MOTION", 110, 4400, (900, 500, 80, 180))
        )
        runner.close()

    def test_dnn_traceability_fields_and_lex_state_store_compat(self) -> None:
        from optic_nerve.stage15b_dnn import Stage15bResult

        cfg = EventRunnerConfig(
            cam_id=1,
            enable_slm=False,
            use_multiday_context_keys=True,
            use_semantic_class_in_novelty=True,
            exclude_noise_from_novelty=True,
        )
        runner = SceneEventRunner(cfg)
        tr = {
            "track_id": 10042,
            "first_frame": 100,
            "last_frame": 150,
            "first_ts_ms": 1797536776000,
            "last_ts_ms": 1797536778000,
            "first_bbox": (100, 120, 80, 180),
            "last_bbox": (110, 130, 82, 184),
            "last_area": 9500,
            "hits": 12,
            "feet_xs": [150],
            "feet_ys": [314],
            "h_pxs": [182],
            "sectors": [10],
            "d1s": [620],
            "sdists": [210],
            "margins": [0.15],
            "semantic_cat": "AMBIGUOUS_MOTION",
            "is_ir_mode": False,
            "stage15_ms": 0.45,
            "ttl_continuation": False,
            "ttl_expired": False,
            "snap_meta": {
                "entry": (105, 1797536776200),
                "peak": (128, 1797536777120),
                "last": (150, 1797536778000),
            },
        }
        dnn_res = Stage15bResult(
            semantic_category="PERSON_DETECTED",
            dnn_used=True,
            dnn_model="yolox_s_640",
            dnn_conf=0.923,
            dnn_frame_slot="F2",
            dnn_raw_class="person",
            det_bbox=(95, 115, 110, 220),
            frames_evaluated=1,
            latency_ms=42.5,
        )
        ln = runner._emit_finalized_track(tr, dnn_res=dnn_res)
        self.assertIsNotNone(ln)
        ev = json.loads(ln)
        pl = ev["payload"]
        # Core fields remain intact
        self.assertEqual(ev["schema_version"], "1.0")
        self.assertEqual(ev["timestamp_ms"], 1797536776000)
        self.assertEqual(pl["bbox"], [round(110 / 1280.0, 4), round(130 / 720.0, 4), round(82 / 1280.0, 4), round(184 / 720.0, 4)])
        # New additive DNN traceability fields
        self.assertEqual(pl["det_bbox"], [95, 115, 110, 220])
        self.assertEqual(pl["dnn_frame_idx"], 128)
        self.assertEqual(pl["dnn_ts_ms"], 1797536777120)
        self.assertEqual(pl["dnn_slot"], "F2")
        self.assertEqual(pl["dnn_frame_slot"], "F2")

        # When DNN is off, traceability fields are None
        ln_nodnn = runner._emit_finalized_track(tr, dnn_res=None)
        pl_nodnn = json.loads(ln_nodnn)["payload"]
        self.assertIsNone(pl_nodnn["det_bbox"])
        self.assertIsNone(pl_nodnn["dnn_frame_idx"])
        self.assertIsNone(pl_nodnn["dnn_ts_ms"])
        self.assertIsNone(pl_nodnn["dnn_slot"])

        # LexStateStore compatibility check
        _bridge_env = os.environ.get("LEX_MCP_BRIDGE_ROOT")
        bridge_root = Path(_bridge_env) if _bridge_env else None
        if bridge_root and bridge_root.exists():
            if str(bridge_root) not in sys.path:
                sys.path.insert(0, str(bridge_root))
            from lex_mcp_bridge.state_store import LexStateStore
            store = LexStateStore(ring_size=16)
            self.assertIsNotNone(store.ingest_jsonl_line(ln))
            self.assertIsNotNone(store.ingest_jsonl_line(ln_nodnn))
        runner.close()


if __name__ == "__main__":
    unittest.main()
