#!/usr/bin/env python3
"""Unit tests for `optic_nerve.stage15b_dnn` (YOLOX-S 640 cv2.dnn, early-exit, dedup, AsyncDnnWorker, LexStateStore)."""
from __future__ import annotations

import os
import json
import sys
import time
import unittest
from pathlib import Path
from typing import List, Tuple

import numpy as np

from optic_nerve import (
    AsyncDnnWorker,
    DnnDetection,
    DnnSpatialDedupCache,
    EventRunnerConfig,
    SceneEventRunner,
    Stage15bConfig,
    YoloxStage15bClassifier,
    clean_stage15b_fallback,
    letterbox_yolox_bgr,
    map_coco_id_to_generic,
)


class _MockDnnClassifier(YoloxStage15bClassifier):
    """Deterministic mock avoiding ONNX runtime cost for fast unit tests."""

    def __init__(self, seq_dets: List[List[DnnDetection]], cfg: Stage15bConfig | None = None) -> None:
        self.cfg = cfg or Stage15bConfig(enabled=True, model_path="/nonexistent/mock.onnx", expected_sha256=None)
        self.available = True
        self.load_error = None
        self._net = None
        self._seq = list(seq_dets)
        self.calls = 0

    def detect_frame(self, bgr: np.ndarray) -> Tuple[List[DnnDetection], float]:
        idx = min(self.calls, len(self._seq) - 1) if self._seq else 0
        self.calls += 1
        return (self._seq[idx] if self._seq else []), 5.0


class TestStage15bDnn(unittest.TestCase):
    def test_letterbox_decode_and_coco_mapping(self) -> None:
        img = np.full((720, 1280, 3), 200, dtype=np.uint8)
        blob, r = letterbox_yolox_bgr(img, input_size=640)
        self.assertEqual(blob.shape, (1, 3, 640, 640))
        self.assertEqual(blob.dtype, np.float32)
        self.assertAlmostEqual(r, 0.5, places=4)
        # Top half is image (200.0, no /255), bottom pad is 114.0
        self.assertAlmostEqual(float(blob[0, 0, 10, 10]), 200.0, places=1)
        self.assertAlmostEqual(float(blob[0, 0, 500, 10]), 114.0, places=1)

        self.assertEqual(map_coco_id_to_generic(0), "PERSON_DETECTED")
        self.assertEqual(map_coco_id_to_generic(2), "VEHICLE_DETECTED")
        self.assertEqual(map_coco_id_to_generic(16), "ANIMAL_DETECTED")
        self.assertEqual(map_coco_id_to_generic(56), "OBJECT_DETECTED")

        # Synthetic decode of a single anchor in (1, 8400, 85)
        clf = YoloxStage15bClassifier(Stage15bConfig(enabled=True, model_path="/nonexistent/none.onnx", expected_sha256=None))
        raw = np.zeros((1, 8400, 85), dtype=np.float32)
        # Stride-8 anchor at grid (10, 10) -> index 10*80 + 10 = 810
        raw[0, 810, 0] = 0.0
        raw[0, 810, 1] = 0.0
        raw[0, 810, 2] = np.log(4.0)  # 4 * 8 = 32 px @ 640 -> 64 px @ 1280
        raw[0, 810, 3] = np.log(8.0)  # 8 * 8 = 64 px @ 640 -> 128 px @ 1280
        raw[0, 810, 4] = 0.90
        raw[0, 810, 5 + 0] = 0.95  # person
        dets = clf.decode_outputs(raw, scale_r=0.5, orig_wh=(1280, 720))
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0].generic_class, "PERSON_DETECTED")
        self.assertGreater(dets[0].confidence, 0.80)

    def test_early_exit_and_clean_fallback(self) -> None:
        dummy_fr = np.zeros((720, 1280, 3), dtype=np.uint8)
        mog_box = (200, 150, 100, 220)
        det_person = DnnDetection((190, 140, 120, 240), 0, "person", "PERSON_DETECTED", 0.88)

        # Early-exit on frame 1 (F2) when person >= 0.50 -> only 1 of 3 frames evaluated
        clf_ee = _MockDnnClassifier([[det_person], [det_person], [det_person]])
        res_ee = clf_ee.classify_track_frames(
            [("F2", dummy_fr, mog_box), ("F1", dummy_fr, mog_box), ("F3", dummy_fr, mog_box)],
            fallback_ir_category="AMBIGUOUS_MOTION",
        )
        self.assertEqual(res_ee.semantic_category, "PERSON_DETECTED")
        self.assertEqual(res_ee.frames_evaluated, 1)
        self.assertEqual(res_ee.dnn_frame_slot, "F2")
        self.assertEqual(clf_ee.calls, 1)

        # Clean fallback when DNN finds nothing: HUMAN_SILHOUETTE -> UNVERIFIED_MOTION; SHADOW_OR_GLARE stays
        clf_none = _MockDnnClassifier([[], [], []])
        res_fb1 = clf_none.classify_track_frames(
            [("F2", dummy_fr, mog_box), ("F1", dummy_fr, mog_box)],
            fallback_ir_category="HUMAN_SILHOUETTE",
        )
        self.assertEqual(res_fb1.semantic_category, "UNVERIFIED_MOTION")
        self.assertEqual(res_fb1.frames_evaluated, 2)
        self.assertEqual(clean_stage15b_fallback("SHADOW_OR_GLARE"), "SHADOW_OR_GLARE")
        self.assertEqual(clean_stage15b_fallback("STATIC_ARTIFACT"), "STATIC_ARTIFACT")
        self.assertEqual(clean_stage15b_fallback("HUMAN_SILHOUETTE"), "UNVERIFIED_MOTION")

    def test_dnn_spatial_dedup_cache(self) -> None:
        cache = DnnSpatialDedupCache(iou_threshold=0.50, window_s=2.0)
        # First detection -> not dup
        self.assertFalse(cache.check_and_record(1, "PERSON_DETECTED", 10_000, (100, 100, 120, 260)))
        # Overlapping detection 800 ms later -> dup!
        self.assertTrue(cache.check_and_record(1, "PERSON_DETECTED", 10_800, (105, 105, 120, 260)))
        # Far box within 2.0 s -> not dup
        self.assertFalse(cache.check_and_record(1, "PERSON_DETECTED", 11_000, (800, 100, 120, 260)))
        # Same box after > 2.0 s -> not dup
        self.assertFalse(cache.check_and_record(1, "PERSON_DETECTED", 13_500, (100, 100, 120, 260)))

    def test_graceful_fallback_on_missing_model_and_async_worker(self) -> None:
        clf = YoloxStage15bClassifier(Stage15bConfig(enabled=True, model_path="/tmp/does_not_exist_9999.onnx"))
        self.assertFalse(clf.available)
        self.assertIsNotNone(clf.load_error)

        def slow_consumer(x: int) -> dict:
            time.sleep(0.02)
            return {"val": x, "frames_evaluated": 2}

        worker = AsyncDnnWorker(slow_consumer, maxsize=2, drop_policy="drop_oldest")
        for i in range(6):
            worker.submit(i)
        worker.drain(timeout_s=5.0)
        st = worker.stats()
        worker.close()
        self.assertEqual(st["submitted"], 6)
        self.assertGreaterEqual(st["dropped"], 1)
        self.assertLessEqual(st["max_depth"], 2)
        self.assertGreater(st["completed"], 0)
        self.assertEqual(st["avg_frames_evaluated"], 2.0)

    def test_event_runner_dnn_jsonl_compatible_with_lex_state_store(self) -> None:
        dummy_fr = np.zeros((720, 1280, 3), dtype=np.uint8)
        det_person = DnnDetection((480, 180, 110, 220), 0, "person", "PERSON_DETECTED", 0.91)
        mock_clf = _MockDnnClassifier([[det_person]])
        rcfg = EventRunnerConfig(cam_id=1, enable_stage15b_dnn=True, dnn_async=False, enable_slm=False)
        runner = SceneEventRunner(rcfg, dnn_classifier=mock_clf)

        tr = {
            "track_id": 10057,
            "first_frame": 10,
            "last_frame": 30,
            "first_ts_ms": 1797380458000,
            "last_ts_ms": 1797380460000,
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
            "snaps": {"peak": (20, dummy_fr, (500, 200, 80, 180))},
        }
        ln1 = runner._finalize_track(dict(tr), record_cooldown=True)
        self.assertIsNotNone(ln1)
        assert ln1 is not None
        p1 = json.loads(ln1)["payload"]
        self.assertEqual(p1["semantic_category"], "PERSON_DETECTED")
        self.assertTrue(p1["dnn_used"])
        self.assertEqual(p1["dnn_model"], "yolox_s_640")
        self.assertAlmostEqual(p1["dnn_conf"], 0.91, places=2)
        self.assertEqual(p1["dnn_frame_slot"], "F2")
        self.assertFalse(p1["dnn_spatial_dup"])
        self.assertEqual(p1["dnn_raw_class"], "person")

        # Second overlapping track 500 ms later -> dnn_spatial_dup=True, novelty not incremented
        tr2 = dict(tr, track_id=10058, first_ts_ms=1797380458500, snaps={"peak": (25, dummy_fr, (502, 202, 80, 180))})
        ln2 = runner._finalize_track(tr2, record_cooldown=True)
        assert ln2 is not None
        p2 = json.loads(ln2)["payload"]
        self.assertTrue(p2["dnn_spatial_dup"])
        self.assertEqual(runner.dnn_spatial_dups_suppressed, 1)
        self.assertEqual(runner.novelty_table.total_recorded, 1)

        _bridge_env = os.environ.get("LEX_MCP_BRIDGE_ROOT")
        bridge_root = Path(_bridge_env) if _bridge_env else None
        if bridge_root and bridge_root.exists():
            if str(bridge_root) not in sys.path:
                sys.path.insert(0, str(bridge_root))
            from lex_mcp_bridge.state_store import LexStateStore

            store = LexStateStore(ring_size=32)
            self.assertIsNotNone(store.ingest_jsonl_line(ln1))
            self.assertIsNotNone(store.ingest_jsonl_line(ln2))
        runner.close()

    def test_optional_area_iou_and_allowed_classes_filters(self) -> None:
        dummy_fr = np.zeros((720, 1280, 3), dtype=np.uint8)
        mog_box = (200, 150, 100, 200)

        # 1) min_dnn_box_area_px rejects tiny detection -> clean fallback + reason
        tiny_det = DnnDetection((220, 180, 30, 30), 15, "cat", "ANIMAL_DETECTED", 0.72)  # 900 px^2
        clf_area = _MockDnnClassifier(
            [[tiny_det]],
            cfg=Stage15bConfig(enabled=True, model_path="/mock.onnx", expected_sha256=None, min_dnn_box_area_px=5000),
        )
        r_area = clf_area.classify_track_frames([("F2", dummy_fr, mog_box)], fallback_ir_category="HUMAN_SILHOUETTE")
        self.assertEqual(r_area.semantic_category, "UNVERIFIED_MOTION")
        self.assertIsNotNone(r_area.dnn_filtered_reason)
        self.assertTrue(str(r_area.dnn_filtered_reason).startswith("min_area:"))

        # 2) min_overlap_iou rejects barely touching giant box -> clean fallback + reason
        giant_det = DnnDetection((290, 340, 600, 380), 72, "refrigerator", "OBJECT_DETECTED", 0.52)
        clf_iou = _MockDnnClassifier(
            [[giant_det]],
            cfg=Stage15bConfig(enabled=True, model_path="/mock.onnx", expected_sha256=None, min_overlap_iou=0.10),
        )
        r_iou = clf_iou.classify_track_frames([("F2", dummy_fr, mog_box)], fallback_ir_category="SHADOW_OR_GLARE")
        self.assertEqual(r_iou.semantic_category, "SHADOW_OR_GLARE")
        self.assertIsNotNone(r_iou.dnn_filtered_reason)
        self.assertTrue(str(r_iou.dnn_filtered_reason).startswith("min_iou:"))

        # 3) allowed_dnn_classes filters VEHICLE_DETECTED -> clean fallback (never PERSON_DETECTED or HUMAN_SILHOUETTE)
        car_det = DnnDetection((180, 130, 260, 240), 2, "car", "VEHICLE_DETECTED", 0.91)
        clf_cls = _MockDnnClassifier(
            [[car_det]],
            cfg=Stage15bConfig(
                enabled=True,
                model_path="/mock.onnx",
                expected_sha256=None,
                allowed_dnn_classes=frozenset({"PERSON_DETECTED"}),
            ),
        )
        r_cls = clf_cls.classify_track_frames([("F2", dummy_fr, mog_box)], fallback_ir_category="HUMAN_SILHOUETTE")
        self.assertEqual(r_cls.semantic_category, "UNVERIFIED_MOTION")
        self.assertEqual(r_cls.dnn_filtered_reason, "class_not_allowed:VEHICLE_DETECTED")

        # 4) Default Stage15bConfig() backward compatibility (all classes allowed, area=0, iou=0.0)
        default_cfg = Stage15bConfig()
        self.assertEqual(default_cfg.min_dnn_box_area_px, 0)
        self.assertEqual(default_cfg.min_overlap_iou, 0.0)
        self.assertIsNone(default_cfg.allowed_dnn_classes)

    def test_stationary_vehicle_dedup_suppresses_parked_car_not_moving_or_person(self) -> None:
        cache = DnnSpatialDedupCache(
            iou_threshold=0.50,
            window_s=2.0,
            stationary_vehicle_window_s=90.0,
            stationary_vehicle_iou_thr=0.75,
            stationary_vehicle_max_center_shift_ratio=0.05,
        )
        car_box = (10, 10, 400, 300)  # diag = 500 px -> 5% = 25 px
        # Initial car arrival -> NOT dup
        dup0, r0 = cache.check_and_record_with_reason(1, "VEHICLE_DETECTED", 100_000, car_box)
        self.assertFalse(dup0)
        self.assertIsNone(r0)
        # Same parked car 35 s later (4 px jitter, IoU > 0.95) -> stationary_vehicle_dup!
        dup1, r1 = cache.check_and_record_with_reason(1, "VEHICLE_DETECTED", 135_000, (14, 12, 398, 300))
        self.assertTrue(dup1)
        self.assertEqual(r1, "stationary_vehicle_dup")
        # Car actually pulls forward by 90 px (> 5% of diag) 10 s later -> NOT suppressed!
        dup2, r2 = cache.check_and_record_with_reason(1, "VEHICLE_DETECTED", 145_000, (100, 10, 400, 300))
        self.assertFalse(dup2)
        self.assertIsNone(r2)
        # Stationary PERSON_DETECTED 15 s later on same box is NEVER suppressed by stationary_vehicle rule
        p0, _ = cache.check_and_record_with_reason(1, "PERSON_DETECTED", 200_000, (300, 100, 120, 260))
        p1, pr1 = cache.check_and_record_with_reason(1, "PERSON_DETECTED", 215_000, (300, 100, 120, 260))
        self.assertFalse(p0)
        self.assertFalse(p1)
        self.assertIsNone(pr1)

    def test_cam2_upper_glass_exclusion_and_out_of_order_vehicle_dedup(self) -> None:
        from optic_nerve.event_runner import EventRunnerConfig

        # 1. CAM 2 residential preset filters M1/M2/M4 glass bleed, preserves M3 (door open) & E1-E4 (hallway)
        cfg2 = Stage15bConfig.residential_cam(2, model_path="/nonexistent/none.onnx")
        clf2 = YoloxStage15bClassifier(cfg2)
        cases_filtered = [
            # M1: cx~0.42, cy=0.14, h=0.24, y2=0.26
            (490, 14, 90, 173, 0.39),
            # M2: cx~0.42, cy=0.14, h=0.27, y2=0.275
            (490, 4, 90, 194, 0.71),
            # M4: cx~0.43, cy=0.16, h=0.27, y2=0.295
            (500, 18, 92, 194, 0.39),
        ]
        for x, y, w, h, conf in cases_filtered:
            det = DnnDetection(bbox=(x, y, w, h), coco_id=0, coco_name="person", generic_class="PERSON_DETECTED", confidence=conf)
            m, reason = clf2.match_track_bbox_with_reason((x, y, w, h), [det], frame_wh=(1280, 720))
            self.assertIsNone(m)
            self.assertEqual(reason, "excluded_zone")

        cases_preserved = [
            # M3: door open, person stepping in (cy=0.23, h=0.40, y2=0.43)
            (500, 22, 95, 288, 0.83),
            # E1..E4: hallway interior (cy=0.66..0.79, h=0.42..0.63)
            (460, 417, 180, 302, 0.94),
            (430, 360, 200, 353, 0.94),
            (410, 345, 210, 374, 0.94),
            (430, 248, 220, 454, 0.94),
        ]
        for x, y, w, h, conf in cases_preserved:
            det = DnnDetection(bbox=(x, y, w, h), coco_id=0, coco_name="person", generic_class="PERSON_DETECTED", confidence=conf)
            m, reason = clf2.match_track_bbox_with_reason((x, y, w, h), [det], frame_wh=(1280, 720))
            self.assertIsNotNone(m)
            self.assertIsNone(reason)

        # Disabling exclude_det_zones_norm preserves all detections
        clf_open = YoloxStage15bClassifier(Stage15bConfig(enabled=True, model_path="/nonexistent/none.onnx", exclude_det_zones_norm=()))
        det_m1 = DnnDetection(bbox=(490, 14, 90, 173), coco_id=0, coco_name="person", generic_class="PERSON_DETECTED", confidence=0.71)
        m_open, _ = clf_open.match_track_bbox_with_reason((490, 14, 90, 173), [det_m1], frame_wh=(1280, 720))
        self.assertIsNotNone(m_open)

        # 2. Out-of-order concurrent track finalization (#03/#04 root cause fix)
        cache = DnnSpatialDedupCache(iou_threshold=0.50, window_s=2.0, stationary_vehicle_window_s=90.0)
        box_a = (197, 1, 278, 171)
        box_b = (196, 1, 275, 169)
        d0, _ = cache.check_and_record_with_reason(1, "VEHICLE_DETECTED", 10_000, box_a)
        self.assertFalse(d0)
        # Track B started earlier (8_400) and closed later -> ts - t0 = -1600 ms -> MUST be suppressed
        d1, _ = cache.check_and_record_with_reason(1, "VEHICLE_DETECTED", 8_400, box_b)
        self.assertTrue(d1)

        # 3. EventRunnerConfig.indoor_residential(2) preset enables 7-tuple + noise exclusion + glass guard
        rcfg2 = EventRunnerConfig.indoor_residential(2)
        self.assertTrue(rcfg2.use_multiday_context_keys)
        self.assertTrue(rcfg2.use_semantic_class_in_novelty)
        self.assertTrue(rcfg2.exclude_noise_from_novelty)
        self.assertEqual(len(rcfg2.dnn_config.exclude_det_zones_norm), 1)


if __name__ == "__main__":
    unittest.main()
