#!/usr/bin/env python3
"""Unit tests & multi-object benchmark for `optic_nerve.spatial_ray_solver`."""
from __future__ import annotations

import math
import statistics
import unittest

import cv2
import numpy as np

from optic_nerve import get_active_bank
from optic_nerve.spatial_ray_solver import (
    PLIMPTON_BISECTORS_Q0,
    PLIMPTON_SECTORS_60,
    SpatialRaySolver,
    angle_to_sector,
    exact_spread_rational,
    project_roi_to_ray,
    sector_delta_signed,
)


def _render_ray_silhouette(class_id: int, sector: int = 0) -> np.ndarray:
    """Render calibrated 256x256 urban silhouettes matching `ray_traffic.g60b` classes 1..3."""
    m = np.zeros((256, 256), dtype=np.uint8)
    ang = (2.0 * math.pi * (sector % 16)) / 16.0
    ca, sa = math.cos(ang), math.sin(ang)
    cx, cy = 128, 128

    if class_id == 1:  # pedestrian
        shoulder_hw = int(round(20 + 10 * abs(sa)))
        head_dx = int(round(3 * ca))
        stride_dx = int(round(22 * ca))
        hand_dx = int(round(16 * ca))
        cv2.circle(m, (cx + head_dx, 46), 14, 255, -1)
        cv2.rectangle(m, (cx - 6, 56), (cx + 6, 68), 255, -1)
        cv2.rectangle(m, (cx - shoulder_hw, 68), (cx + shoulder_hw, 140), 255, -1)
        cv2.line(m, (cx - shoulder_hw + 3, 74), (cx - shoulder_hw - max(2, hand_dx // 2), 132), 255, 11)
        cv2.line(m, (cx + shoulder_hw - 3, 74), (cx + shoulder_hw + max(2, abs(hand_dx) // 2), 128), 255, 11)
        cv2.line(m, (cx - 9, 138), (cx - 10 - stride_dx, 224), 255, 14)
        cv2.line(m, (cx + 9, 138), (cx + 10 + stride_dx, 222), 255, 14)
        return m

    if class_id == 2:  # vehicle_sedan
        half_len = 84.0
        half_w = 34.0
        proj_w = max(44, int(round(abs(ca) * half_len + abs(sa) * half_w)))
        cabin_shift = int(round(-10 * ca))
        cv2.rectangle(m, (cx - proj_w, 112), (cx + proj_w, 166), 255, -1)
        cab_w = max(28, int(round(proj_w * 0.62)))
        pts = np.array([
            [cx - cab_w + cabin_shift, 82],
            [cx + cab_w + cabin_shift, 82],
            [cx + int(round(proj_w * 0.85)), 114],
            [cx - int(round(proj_w * 0.85)), 114],
        ], dtype=np.int32)
        cv2.fillPoly(m, [pts], 255)
        w_off = max(16, int(round(proj_w * 0.58)))
        cv2.circle(m, (cx - w_off, 166), 14, 255, -1)
        cv2.circle(m, (cx + w_off, 166), 14, 255, -1)
        return m

    # class_id == 3: cyclist_moto
    wheelbase = max(14, int(round(56 * abs(ca) + 12 * abs(sa))))
    front_dir = 1 if ca >= 0 else -1
    cv2.circle(m, (cx - wheelbase, 174), 22, 255, 8)
    cv2.circle(m, (cx + wheelbase, 174), 22, 255, 8)
    cv2.line(m, (cx - wheelbase, 174), (cx, 134), 255, 10)
    cv2.line(m, (cx, 134), (cx + wheelbase, 174), 255, 10)
    cv2.line(m, (cx + front_dir * int(round(wheelbase * 0.65)), 116), (cx + front_dir * wheelbase, 174), 255, 10)
    lean = front_dir * max(6, int(round(18 * abs(ca))))
    cv2.line(m, (cx - lean // 2, 134), (cx + lean, 88), 255, 22)
    cv2.circle(m, (cx + lean + front_dir * 4, 68), 13, 255, -1)
    cv2.line(m, (cx + lean, 94), (cx + front_dir * int(round(wheelbase * 0.65)), 116), 255, 10)
    return m


def _render_ood_double_hole_bar() -> np.ndarray:
    m = np.zeros((96, 96), dtype=np.uint8)
    cv2.rectangle(m, (14, 24), (82, 72), 255, -1)
    for cx in (28, 48, 68):
        cv2.circle(m, (cx, 48), 7, 0, -1)
    return m


def _render_ood_comb() -> np.ndarray:
    m = np.zeros((96, 96), dtype=np.uint8)
    cv2.rectangle(m, (16, 20), (80, 38), 255, -1)
    for x in range(18, 76, 13):
        cv2.rectangle(m, (x, 38), (x + 6, 76), 255, -1)
    return m


class TestSpatialRaySolver(unittest.TestCase):
    def test_plimpton_60_triples_orthogonality_and_angle_to_sector(self) -> None:
        self.assertEqual(len(PLIMPTON_SECTORS_60), 60)
        self.assertEqual(len(PLIMPTON_BISECTORS_Q0), 15)

        for ray in PLIMPTON_SECTORS_60:
            # Exact Pythagorean identity a^2 + b^2 == c^2
            self.assertEqual(ray.a * ray.a + ray.b * ray.b, ray.c * ray.c)
            self.assertEqual(ray.quadrance, ray.c * ray.c)
            # Exact orthogonality with perpendicular vector (-b, a)
            px, py = ray.perp
            self.assertEqual(ray.a * px + ray.b * py, 0)
            # Pure-integer angle_to_sector maps every canonical ray back to its exact sector
            self.assertEqual(angle_to_sector(ray.a, ray.b), ray.sector)
            # 90-degree shift yields exact rational spread (1, 1); 180-degree shift yields (0, 1)
            self.assertEqual(exact_spread_rational(ray.sector, (ray.sector + 15) % 60), (1, 1))
            self.assertEqual(exact_spread_rational(ray.sector, (ray.sector + 30) % 60), (0, 1))

        # Cardinal axes & origin
        self.assertEqual(angle_to_sector(0, 0), 0)
        self.assertEqual(angle_to_sector(100, 0), 0)
        self.assertEqual(angle_to_sector(0, 100), 15)
        self.assertEqual(angle_to_sector(-100, 0), 30)
        self.assertEqual(angle_to_sector(0, -100), 45)

        # Signed wraparound modulo 60
        self.assertEqual(sector_delta_signed(59, 1), 2)
        self.assertEqual(sector_delta_signed(1, 59), -2)
        self.assertEqual(sector_delta_signed(0, 30), -30)

        # ROI projection pure-integer quadrance & range proxy
        proj = project_roi_to_ray((400, 200, 80, 120), (640, 480), contour_area=4800)
        # cx=440, cy=260; principal=(320, 240) -> dx=120, dy=20
        self.assertEqual((proj.dx, proj.dy), (120, 20))
        self.assertEqual(proj.radial_quadrance, 120 * 120 + 20 * 20)
        self.assertEqual(proj.sector_60, angle_to_sector(120, 20))
        self.assertGreater(proj.range_proxy_q8, 0)

    def test_ray_bank_classification_ood_rejection_and_collision_resolution(self) -> None:
        solver = SpatialRaySolver()
        self.assertEqual(get_active_bank(), "optic")

        m_ped = _render_ray_silhouette(1, sector=2)
        m_sedan = _render_ray_silhouette(2, sector=4)
        m_cyc = _render_ray_silhouette(3, sector=6)
        m_ood1 = _render_ood_double_hole_bar()
        m_ood2 = _render_ood_comb()

        # Place 3 valid objects on distinct rays + 1 weaker duplicate colliding on sedan's ray + 2 OOD shapes
        k3 = np.ones((3, 3), dtype=np.uint8)
        m_sedan_noisy = cv2.erode(m_sedan, k3, iterations=1)
        rois = [
            ((500, 220, 60, 120), m_ped),          # East (sector ~0)
            ((280, 380, 120, 60), m_sedan),        # South (sector ~15)
            ((280, 380, 120, 60), m_sedan_noisy),  # Same ray collision on South!
            ((60, 210, 80, 90), m_cyc),            # West (sector ~30)
            ((300, 40, 80, 60), m_ood1),           # North (OOD multi-hole bar -> rejected)
            ((460, 60, 80, 60), m_ood2),           # NE (OOD comb -> rejected)
        ]

        sol = solver.solve_frame(rois, frame_wh=(640, 480), timestamp_ms=1000)
        # Active bank must be restored cleanly to "optic"
        self.assertEqual(get_active_bank(), "optic")

        self.assertEqual(sol.evaluated_rois, 6)
        self.assertEqual(sol.rejected_rois, 2)
        self.assertEqual(sol.accepted_rois, 4)
        self.assertEqual(sol.collisions_resolved, 1)
        self.assertEqual(len(sol.rays), 3)
        self.assertEqual(sol.active_sectors_mask.bit_count(), 3)

        classes_found = {r.class_id for r in sol.rays}
        self.assertEqual(classes_found, {1, 2, 3})
        for r in sol.rays:
            self.assertTrue((sol.active_sectors_mask >> r.projection.sector_60) & 1)

    def test_continuous_trajectory_wraparound_angular_velocity_and_latency(self) -> None:
        solver = SpatialRaySolver(max_sector_gate=6, max_missed=2)
        m_sedan = _render_ray_silhouette(2, sector=0)
        m_ped = _render_ray_silhouette(1, sector=0)

        # Orbit a sedan smoothly across sectors 57 -> 59 -> 1 -> 3 -> 5 (+2 sectors/frame wraparound)
        # alongside a stationary pedestrian at sector 20
        fw, fh = 640, 480
        radius = 180
        sedan_sectors = [57, 59, 1, 3, 5, 7, 9, 11]
        latencies_us = []
        sedan_track_ids = set()
        observed_vels = []

        for step, sec in enumerate(sedan_sectors):
            ray_s = PLIMPTON_SECTORS_60[sec]
            sx = (fw // 2) + (ray_s.a * radius) // ray_s.c - 40
            sy = (fh // 2) + (ray_s.b * radius) // ray_s.c - 25

            ray_p = PLIMPTON_SECTORS_60[20]
            px = (fw // 2) + (ray_p.a * radius) // ray_p.c - 25
            py = (fh // 2) + (ray_p.b * radius) // ray_p.c - 50

            sol = solver.solve_frame(
                [((sx, sy, 80, 50), m_sedan), ((px, py, 50, 100), m_ped)],
                frame_wh=(fw, fh),
                timestamp_ms=1000 + step * 33,
            )
            latencies_us.append(sol.latency_us)
            self.assertEqual(len(sol.tracks), 2)
            sedan_tr = [t for t in sol.tracks if t.class_id == 2][0]
            sedan_track_ids.add(sedan_tr.track_id)
            if step >= 1:
                observed_vels.append(sedan_tr.angular_vel_sectors)

        # Single persistent track_id across wraparound 59 -> 1 with exact +2 sectors/frame velocity
        self.assertEqual(len(sedan_track_ids), 1)
        self.assertTrue(all(v == 2 for v in observed_vels), f"Expected +2 vel, got {observed_vels}")

        # Verify track expiration after max_missed empty frames
        for k in range(3):
            sol_empty = solver.solve_frame([], frame_wh=(fw, fh), timestamp_ms=2000 + k * 33)
        self.assertEqual(len(sol_empty.tracks), 0)

        p50_us = statistics.median(latencies_us)
        self.assertLess(p50_us, 15000, f"Unexpectedly slow frame latency: p50={p50_us} us")

    def test_allowed_classes_feet_xy_and_scene_profile(self) -> None:
        from optic_nerve import CameraSceneProfile, PortalZone

        m_ped = _render_ray_silhouette(1, sector=2)
        m_sedan = _render_ray_silhouette(2, sector=4)

        solver = SpatialRaySolver(allowed_classes={1})
        sol = solver.solve_frame(
            [
                ((120, 140, 90, 210), m_ped),
                ((800, 300, 220, 120), m_sedan),
            ],
            frame_wh=(1280, 720),
            timestamp_ms=5000,
        )
        self.assertEqual(sol.accepted_rois, 1)
        self.assertEqual(sol.rejected_rois, 1)
        self.assertEqual(len(sol.tracks), 1)
        tr = sol.tracks[0]
        self.assertEqual(tr.class_id, 1)
        self.assertEqual(tr.feet_xy, (165, 350))
        self.assertEqual(tr.bbox_h_px, 210)

        door = PortalZone(name="entry_door", bbox_xyxy=(100, 300, 250, 400), target_cam="CAM 2")
        prof = CameraSceneProfile(
            camera_id="CAM 1",
            roll_q8=0,
            mm_per_px_q8=int(round(4.52 * 256)),
            allowed_classes=frozenset({1}),
            portals=(door,),
        )
        self.assertEqual([p.name for p in prof.matching_portals(tr.feet_xy)], ["entry_door"])
        h_mm = prof.estimate_height_mm(tr.bbox_h_px)
        self.assertIsNotNone(h_mm)
        self.assertGreater(h_mm, 900)


if __name__ == "__main__":
    unittest.main()
