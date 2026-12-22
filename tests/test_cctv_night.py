#!/usr/bin/env python3
"""Unit tests for `optic_nerve.cctv_night` and per-class guards in `SpatialRaySolver`."""
from __future__ import annotations

import unittest

import cv2
import numpy as np

from optic_nerve.cctv_night import (
    AsyncSlmQueue,
    CctvNightConfig,
    LightIrGate,
    NightCctvPipeline,
    TrackSlmGate,
    merge_vertical_person_boxes,
    prefilter_nocturnal_roi,
)
from optic_nerve.spatial_ray_solver import SpatialRaySolver
from tests.test_spatial_ray_solver import _render_ray_silhouette


class TestCctvNightProfile(unittest.TestCase):
    def test_prefilter_anti_glare_rules(self) -> None:
        cfg = CctvNightConfig()
        normal_gray = np.full(1000, 140, dtype=np.uint8)
        sat_gray = np.full(1000, 252, dtype=np.uint8)

        # Valid pedestrian-sized ROI passes
        self.assertIsNone(prefilter_nocturnal_roi(1800, (100, 100, 40, 80), normal_gray, cfg))
        # Massive headlight glare splash (> 25,000 px) rejected
        self.assertEqual(
            prefilter_nocturnal_roi(42000, (100, 100, 220, 280), normal_gray, cfg),
            "area_glare",
        )
        # Tiny noise (< 250 px) rejected
        self.assertEqual(
            prefilter_nocturnal_roi(120, (100, 100, 20, 20), normal_gray, cfg),
            "area_glare",
        )
        # Hollow scattered noise (fill < 0.18) or solid block (fill > 0.92) rejected
        self.assertEqual(
            prefilter_nocturnal_roi(500, (100, 100, 80, 80), normal_gray, cfg),
            "fill_ratio",
        )
        self.assertEqual(
            prefilter_nocturnal_roi(980, (100, 100, 32, 32), normal_gray, cfg),
            "fill_ratio",
        )
        # Saturated glare (>= 45% px >= 245) rejected
        self.assertEqual(
            prefilter_nocturnal_roi(1800, (100, 100, 40, 80), sat_gray, cfg),
            "saturated_glare",
        )

    def test_track_slm_gate_cooldown_lock_and_reset(self) -> None:
        # Backward compatibility: min_hits=1 preserves immediate dispatch on frame 0 and 25
        gate = TrackSlmGate(min_hits=1, cooldown_frames=25, max_dist_px=50.0, max_missed=5)
        dispatched_frames = []
        # 30 consecutive gray-zone frames of the same gently drifting target
        for f in range(30):
            evts = gate.update(
                [((200 + f, 150, 40, 80), "GRAY_ZONE_SLM", 2, 640, 0.12, 1600)],
                frame_idx=f,
            )
            if evts:
                dispatched_frames.append(f)

        # Must dispatch only at frame 0 and frame 25 (cooldown = 25)
        self.assertEqual(dispatched_frames, [0, 25])
        self.assertEqual(gate.total_raw_gray, 30)
        self.assertEqual(gate.total_dispatched_slm, 2)
        self.assertEqual(len(gate.unique_gray_tracks), 1)

        # Locking on FAST_IDENTIFIED suppresses future SLM dispatches on that track
        gate.update([((230, 150, 40, 80), "FAST_IDENTIFIED", 2, 410, 0.35, 1600)], frame_idx=30)
        evts_after_lock = gate.update(
            [((231, 150, 40, 80), "GRAY_ZONE_SLM", 2, 650, 0.10, 1600)],
            frame_idx=70,
        )
        self.assertEqual(len(evts_after_lock), 0)

        # reset_segment clears active tracks so a new segment starts fresh
        gate.reset_segment()
        evts_new_seg = gate.update(
            [((231, 150, 40, 80), "GRAY_ZONE_SLM", 2, 650, 0.10, 1600)],
            frame_idx=71,
        )
        self.assertEqual(len(evts_new_seg), 1)

    def test_track_slm_gate_min_hits_5_and_cooldown_75(self) -> None:
        gate = TrackSlmGate()  # defaults: min_hits=5, cooldown_frames=75
        self.assertEqual(gate.min_hits, 5)
        self.assertEqual(gate.cooldown_frames, 75)
        dispatched = []
        for f in range(90):
            evts = gate.update(
                [((300 + (f % 4), 200, 44, 90), "GRAY_ZONE_SLM", 2, 660, 0.11, 2100, 185, 2.04, 0.53)],
                frame_idx=f,
            )
            if evts:
                dispatched.append((f, evts[0]))

        # Hits 1..4 (frames 0..3) blocked; 1st dispatch at frame 4 (5th hit); 2nd at frame 79 (4 + 75)
        self.assertEqual([f for f, _ in dispatched], [4, 79])
        ev0 = dispatched[0][1]
        self.assertEqual(ev0.hits, 5)
        self.assertEqual(ev0.structural_dist, 185)
        payload = ev0.to_stage2_payload()
        self.assertEqual(payload["hits"], 5)
        self.assertEqual(payload["d_top1"], 660)

    def test_async_slm_queue_nonblocking_and_drop_counters(self) -> None:
        import time

        def slow_consumer(item):
            time.sleep(0.05)
            return {"verdict": "IDENTIFIED", "id": item}

        q = AsyncSlmQueue(slow_consumer, maxsize=4, drop_policy="drop_oldest")
        try:
            t0 = time.perf_counter()
            for i in range(20):
                q.submit(i)
            submit_ms = (time.perf_counter() - t0) * 1000.0
            # Submitting 20 items to a 50ms consumer must never block the 25 fps main loop (< 15 ms total)
            self.assertLess(submit_ms, 15.0)
            time.sleep(0.18)
            st = q.stats()
            self.assertEqual(st["submitted"], 20)
            self.assertGreater(st["dropped"], 0)
            self.assertGreaterEqual(st["completed"], 1)
            results = q.poll_results()
            self.assertGreaterEqual(len(results), 1)
        finally:
            q.close(timeout_sec=1.0)

    def test_ray_class2_guard_rejects_compact_fragment_keeps_sedan_and_pedestrian(self) -> None:
        # 1) Full vehicle sedan (~8,500 px) -> class 2, must PASS
        m_sedan_full = _render_ray_silhouette(2, sector=4)
        # 2) Compact 600 px fragment resembling a small sedan -> class 2, must be REJECTED by area >= 1200
        m_frag_small = cv2.resize(m_sedan_full, (64, 64), interpolation=cv2.INTER_AREA)
        m_frag_small = ((m_frag_small > 127).astype(np.uint8)) * 255
        frag_area = int(np.count_nonzero(m_frag_small))
        self.assertGreater(frag_area, 250)
        self.assertLess(frag_area, 1100)
        # 3) Pedestrian (~6,000 px) -> class 1, must PASS
        m_ped = _render_ray_silhouette(1, sector=2)

        # Without class guard, compact fragment slips into class_2
        solver_unfiltered = SpatialRaySolver()
        sol_raw = solver_unfiltered.solve_frame(
            [((100, 100, 64, 64), m_frag_small)],
            frame_wh=(1280, 720),
            timestamp_ms=1000,
        )
        self.assertEqual(len(sol_raw.rays), 1)
        self.assertEqual(sol_raw.rays[0].class_id, 2)

        # With nocturnal class_2 guard ({2: 1200}, {2: 200}), compact fragment is rejected while
        # full sedan (>= 2500 px) and pedestrian (class 1) pass cleanly.
        solver_guarded = SpatialRaySolver(
            min_area_by_class={2: 1200},
            max_structural_dist_by_class={2: 200},
        )
        sol_g = solver_guarded.solve_frame(
            [
                ((100, 100, 64, 64), m_frag_small),       # NW compact fragment -> REJECTED
                ((900, 420, 256, 256), m_sedan_full),     # SE real sedan -> KEPT
                ((950, 120, 256, 256), m_ped),            # NE pedestrian -> KEPT
            ],
            frame_wh=(1280, 720),
            timestamp_ms=1040,
        )
        self.assertEqual(sol_g.rejected_rois, 1)
        self.assertEqual(sol_g.accepted_rois, 2)
        self.assertEqual({r.class_id for r in sol_g.rays}, {1, 2})

    def test_night_pipeline_reset_segment_and_e2e_frame(self) -> None:
        cfg = CctvNightConfig(warmup_frames=6)
        pipe = NightCctvPipeline(cfg)
        rng = np.random.default_rng(7)
        for i in range(6):
            bg = rng.integers(32, 39, size=(720, 1280, 3), dtype=np.uint8)
            r = pipe.process_frame(bg, timestamp_ms=i * 40)
            self.assertTrue(r.is_warmup)

        # Inject a moving upright pedestrian silhouette on frame 7
        frame = rng.integers(32, 39, size=(720, 1280, 3), dtype=np.uint8)
        ped = _render_ray_silhouette(1, sector=0)
        ped_small = cv2.resize(ped, (96, 128), interpolation=cv2.INTER_AREA)
        frame[260:388, 520:616][ped_small > 127] = (185, 185, 185)
        r_active = pipe.process_frame(frame, timestamp_ms=280)
        self.assertFalse(r_active.is_warmup)
        self.assertGreaterEqual(r_active.rois_evaluated, 1)
        self.assertGreater(r_active.bgsub_ms, 0.0)

        # reset_segment re-arms warmup cleanly
        pipe.reset_segment()
        r_after = pipe.process_frame(frame, timestamp_ms=5000)
        self.assertTrue(r_after.is_warmup)

    def test_light_ir_gate_triggers_and_suppresses_45_frames(self) -> None:
        gate = LightIrGate(luma_jump_pct=12.0, sat_jump=8.0, suppress_frames=45, suppress_ms=0)
        dark = np.full((180, 320, 3), 30, dtype=np.uint8)
        bright = np.full((180, 320, 3), 120, dtype=np.uint8)

        # Steady dark baseline -> no trigger, no suppression
        for i in range(5):
            trig, supp = gate.update(dark, timestamp_ms=i * 40)
            self.assertFalse(trig)
            self.assertFalse(supp)

        # Sudden light ON jump -> triggers once and suppresses for 45 subsequent frames
        trig, supp = gate.update(bright, timestamp_ms=200)
        self.assertTrue(trig)
        self.assertTrue(supp)
        self.assertEqual(gate.trigger_count, 1)

        # Advance 45 steady bright frames (note first 2 frames after jump stay within 3-frame ref window,
        # so feed steady bright and verify suppression lasts at least 45 frames and then clears cleanly)
        suppressed_count = 0
        cleared = False
        for k in range(1, 60):
            trig_k, supp_k = gate.update(bright, timestamp_ms=200 + k * 40)
            if supp_k:
                suppressed_count += 1
            else:
                cleared = True
                break
        self.assertGreaterEqual(suppressed_count, 45)
        self.assertTrue(cleared)

    def test_merge_vertical_person_boxes_head_to_feet_and_separation(self) -> None:
        # Person A split into torso + legs (overlapping X, small vertical gap 30px)
        torso_a = (200, 100, 80, 120)
        legs_a = (210, 250, 70, 130)
        # Person B standing 220px to the right (zero horizontal overlap)
        person_b = (500, 120, 80, 240)

        merged = merge_vertical_person_boxes(
            [torso_a, legs_a, person_b],
            max_v_gap_px=85,
            min_h_overlap_ratio=0.25,
        )
        self.assertEqual(len(merged), 2)
        merged_sorted = sorted(merged, key=lambda b: b[0])
        # Person A consolidated into one head-to-feet box: x=200..280, y=100..380
        self.assertEqual(merged_sorted[0], (200, 100, 80, 280))
        # Person B untouched
        self.assertEqual(merged_sorted[1], person_b)

    def test_freeze_bg_preserves_stationary_subject_over_10s(self) -> None:
        cfg = CctvNightConfig.indoor_residential(warmup_frames=8, ir_gate_enabled=False)
        pipe = NightCctvPipeline(cfg, freeze_bg_in_active_tracks=True)
        rng = np.random.default_rng(19)

        # 8 warmup frames on empty dark porch
        for i in range(8):
            bg = rng.integers(28, 35, size=(720, 1280, 3), dtype=np.uint8)
            r = pipe.process_frame(bg, timestamp_ms=i * 40)
            self.assertTrue(r.is_warmup)

        # Introduce a stationary upright person and hold completely still for 260 frames (10.4 s @ 25 fps)
        ped = _render_ray_silhouette(1, sector=0)
        ped_small = cv2.resize(ped, (110, 220), interpolation=cv2.INTER_AREA)
        ped_mask = ped_small > 127

        detected_late = 0
        for f in range(260):
            frame = rng.integers(28, 35, size=(720, 1280, 3), dtype=np.uint8)
            frame[220:440, 560:670][ped_mask] = (180, 180, 180)
            res = pipe.process_frame(frame, timestamp_ms=320 + f * 40)
            if f >= 240 and res.rois_evaluated >= 1:
                detected_late += 1
        # Must remain visible past 10 s (last 20 frames) without MOG2 background absorption
        self.assertGreaterEqual(detected_late, 18)

    def test_freeze_max_frames_ttl_releases_static_artifact(self) -> None:
        cfg = CctvNightConfig.indoor_residential(
            warmup_frames=6,
            ir_gate_enabled=False,
            freeze_bg_in_active_tracks=True,
            freeze_max_frames=20,
        )
        pipe = NightCctvPipeline(cfg)
        rng = np.random.default_rng(31)

        for i in range(6):
            bg = rng.integers(30, 36, size=(720, 1280, 3), dtype=np.uint8)
            pipe.process_frame(bg, timestamp_ms=i * 40)

        # Hold a static silhouette (fill ~ 0.65, passes prefilter) for 220 frames:
        # TTL=20 must expire and allow MOG2 to absorb it cleanly.
        ped = _render_ray_silhouette(1, sector=0)
        ped_small = cv2.resize(ped, (96, 160), interpolation=cv2.INTER_AREA)
        ped_mask = ped_small > 127
        late_hits = 0
        for f in range(220):
            frame = rng.integers(30, 36, size=(720, 1280, 3), dtype=np.uint8)
            frame[240:400, 560:656][ped_mask] = (175, 175, 175)
            res = pipe.process_frame(frame, timestamp_ms=240 + f * 40)
            if f >= 195 and res.rois_evaluated > 0:
                late_hits += 1

        self.assertGreaterEqual(pipe.freeze_ttl_expirations, 1)
        self.assertEqual(late_hits, 0, "Static artifact should be absorbed by MOG2 after freeze_max_frames TTL")

    def test_geo60_ffi_fca_intent_and_stats_get_monotonic(self) -> None:
        from optic_nerve import get_geo60_engine

        eng = get_geo60_engine()
        mask = _render_ray_silhouette(1, sector=0)
        intent = eng.extract_fca_intent_u64(mask)
        self.assertGreater(intent, 0)
        self.assertEqual(eng.extract_fca_intent_u64(np.zeros((0, 0), dtype=np.uint8)), 0)

        tot_before, esc_before = eng.eval_unified_stats_get()
        eng.eval_unified(mask, bank="optic")
        tot_after, esc_after = eng.eval_unified_stats_get()
        self.assertGreaterEqual(tot_after, tot_before + 1)
        self.assertGreaterEqual(esc_after, esc_before)

    def test_freeze_growth_cap_prevents_adjacent_shadow_snowball(self) -> None:
        cfg = CctvNightConfig.indoor_residential(
            warmup_frames=6,
            ir_gate_enabled=False,
            freeze_bg_in_active_tracks=True,
            freeze_max_frames=300,
            freeze_max_area_px=18000,
            freeze_max_growth_ratio=1.8,
        )
        pipe = NightCctvPipeline(cfg)
        rng = np.random.default_rng(77)
        for i in range(6):
            bg = rng.integers(28, 34, size=(720, 1280, 3), dtype=np.uint8)
            pipe.process_frame(bg, timestamp_ms=i * 40)

        # Frame 7..10: seed small upright person (96x160 full -> 48x80 half = 3,840 px^2)
        ped = _render_ray_silhouette(1, sector=0)
        ped_small = cv2.resize(ped, (96, 160), interpolation=cv2.INTER_AREA)
        ped_mask = ped_small > 127
        for f in range(4):
            frame = rng.integers(28, 34, size=(720, 1280, 3), dtype=np.uint8)
            frame[240:400, 560:656][ped_mask] = (180, 180, 180)
            pipe.process_frame(frame, timestamp_ms=240 + f * 40)

        self.assertGreaterEqual(len(pipe._freeze_regions), 1)
        seed_box = pipe._freeze_regions[0]["seed_box"]

        # Frame 11..15: inject large diagonal shadow overlapping the seed (>2.5x area, fill ~ 0.55)
        for f in range(5):
            frame = rng.integers(28, 34, size=(720, 1280, 3), dtype=np.uint8)
            frame[240:400, 560:656][ped_mask] = (180, 180, 180)
            pts = np.array([[610, 310], [400, 480], [610, 490]], dtype=np.int32)
            cv2.fillPoly(frame, [pts], (130, 130, 130))
            pipe.process_frame(frame, timestamp_ms=400 + f * 40)

        self.assertGreaterEqual(pipe.freeze_growth_cap_clamps, 1)
        # Active frozen box must stay clamped to the original seed_box, not expand to the giant shadow
        if pipe._active_boxes_half:
            fb = pipe._active_boxes_half[0]
            fb_area = (fb[2] - fb[0]) * (fb[3] - fb[1])
            seed_area = (seed_box[2] - seed_box[0]) * (seed_box[3] - seed_box[1])
            self.assertLessEqual(fb_area, int(seed_area * 1.8) + 1)

    def test_freeze_initial_area_exceeding_cap_is_skipped(self) -> None:
        cfg = CctvNightConfig.indoor_residential(
            warmup_frames=6,
            ir_gate_enabled=False,
            freeze_bg_in_active_tracks=True,
            freeze_max_area_px=2000,  # tight cap in 640x360 px
        )
        pipe = NightCctvPipeline(cfg)
        rng = np.random.default_rng(88)
        for i in range(6):
            bg = rng.integers(28, 34, size=(720, 1280, 3), dtype=np.uint8)
            pipe.process_frame(bg, timestamp_ms=i * 40)

        # Inject a large silhouette (~200x320 full -> 100x160 = 16,000 half-res px^2 > 2000)
        ped = _render_ray_silhouette(1, sector=0)
        ped_big = cv2.resize(ped, (200, 320), interpolation=cv2.INTER_AREA)
        frame = rng.integers(28, 34, size=(720, 1280, 3), dtype=np.uint8)
        frame[180:500, 500:700][ped_big > 127] = (180, 180, 180)
        pipe.process_frame(frame, timestamp_ms=280)

        self.assertGreaterEqual(pipe.freeze_area_cap_skips, 1)
        self.assertEqual(len(pipe._active_boxes_half), 0)


if __name__ == "__main__":
    unittest.main()
