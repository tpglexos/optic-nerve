#!/usr/bin/env python3
"""
optic_nerve.spatial_ray_solver — Pure-Integer 60-Sector Plimpton 322 Spatial Ray Solver
powered by `Geo60.eval_unified(..., bank="ray")`.

Zero floating-point math (`atan2`, `sqrt`, `sin`, `cos`) in the geometric core:
  - 60 canonical sexagesimal Pythagorean triples `(a, b, c)` ported from `plimpton_discrete.rs`.
  - O(1) 4-step integer binary search (`angle_to_sector`) using exact rational bisectors.
  - Multi-ROI evaluation via `bank="ray"` (`192 B` + FCA/Bravais `u64` + Yoneda/Sheaf),
    same-ray collision arbitration, 60-bit active sector bitmask, and integer angular
    velocity tracking (`RayTrack`).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from optic_nerve._geo60_ffi import Geo60, Geo60EvalResult
from optic_nerve.geo60_adapter import get_geo60_engine

# Default Reflex Gate integer thresholds (matching slm_cortex.py)
DEFAULT_MAX_DIST_L1 = 620
DEFAULT_MIN_MARGIN_Q12 = 615  # 0.15 * 4096
DEFAULT_CONFIDENCE_SCALE = 1350
DEFAULT_MAX_SECTOR_GATE = 6   # ±36° max angular jump per frame
DEFAULT_MAX_MISSED_FRAMES = 5

RAY_CLASS_NAMES: Dict[int, str] = {
    1: "pedestrian",
    2: "vehicle_sedan",
    3: "cyclist_moto",
}


@dataclass(frozen=True)
class PlimptonRay60:
    """Canonical sexagesimal Pythagorean ray (sector 0..59, a^2 + b^2 == c^2)."""
    sector: int
    a: int
    b: int
    c: int

    @property
    def quadrance(self) -> int:
        return self.c * self.c

    @property
    def perp(self) -> Tuple[int, int]:
        return (-self.b, self.a)


# Exact 60 canonical Plimpton 322 triples ported from plimpton_discrete.rs
_RAW_TRIPLES_60: Tuple[Tuple[int, int, int], ...] = (
    (1, 0, 1),             # 0
    (180, 19, 181),        # 1
    (16200, 3439, 16561),  # 2
    (609, 200, 641),       # 3
    (5369, 2400, 5881),    # 4
    (18000, 10441, 20809), # 5
    (16000, 11529, 19721), # 6
    (13321, 12000, 17929), # 7
    (12000, 13321, 17929), # 8
    (11529, 16000, 19721), # 9
    (10441, 18000, 20809), # 10
    (2400, 5369, 5881),    # 11
    (200, 609, 641),       # 12
    (3439, 16200, 16561),  # 13
    (19, 180, 181),        # 14
    (0, 1, 1),             # 15
    (-19, 180, 181),       # 16
    (-3439, 16200, 16561), # 17
    (-200, 609, 641),      # 18
    (-2400, 5369, 5881),   # 19
    (-10441, 18000, 20809),# 20
    (-11529, 16000, 19721),# 21
    (-12000, 13321, 17929),# 22
    (-13321, 12000, 17929),# 23
    (-16000, 11529, 19721),# 24
    (-18000, 10441, 20809),# 25
    (-5369, 2400, 5881),   # 26
    (-609, 200, 641),      # 27
    (-16200, 3439, 16561), # 28
    (-180, 19, 181),       # 29
    (-1, 0, 1),            # 30
    (-180, -19, 181),      # 31
    (-16200, -3439, 16561),# 32
    (-609, -200, 641),     # 33
    (-5369, -2400, 5881),  # 34
    (-18000, -10441, 20809),# 35
    (-16000, -11529, 19721),# 36
    (-13321, -12000, 17929),# 37
    (-12000, -13321, 17929),# 38
    (-11529, -16000, 19721),# 39
    (-10441, -18000, 20809),# 40
    (-2400, -5369, 5881),  # 41
    (-200, -609, 641),     # 42
    (-3439, -16200, 16561),# 43
    (-19, -180, 181),      # 44
    (0, -1, 1),            # 45
    (19, -180, 181),       # 46
    (3439, -16200, 16561), # 47
    (200, -609, 641),      # 48
    (2400, -5369, 5881),   # 49
    (10441, -18000, 20809),# 50
    (11529, -16000, 19721),# 51
    (12000, -13321, 17929),# 52
    (13321, -12000, 17929),# 53
    (16000, -11529, 19721),# 54
    (18000, -10441, 20809),# 55
    (5369, -2400, 5881),   # 56
    (609, -200, 641),      # 57
    (16200, -3439, 16561), # 58
    (180, -19, 181),       # 59
)

PLIMPTON_SECTORS_60: Tuple[PlimptonRay60, ...] = tuple(
    PlimptonRay60(sector=i, a=a, b=b, c=c) for i, (a, b, c) in enumerate(_RAW_TRIPLES_60)
)


def _build_exact_integer_bisectors_q0() -> Tuple[Tuple[int, int], ...]:
    """Build exact integer angular bisectors B_k = Ray_k/c_k + Ray_{k+1}/c_{k+1} in Q0."""
    bisectors: List[Tuple[int, int]] = []
    for k in range(15):
        r0 = PLIMPTON_SECTORS_60[k]
        r1 = PLIMPTON_SECTORS_60[k + 1]
        bx = r0.a * r1.c + r1.a * r0.c
        by = r0.b * r1.c + r1.b * r0.c
        g = math.gcd(bx, by)
        bisectors.append((bx // g, by // g))
    return tuple(bisectors)


PLIMPTON_BISECTORS_Q0: Tuple[Tuple[int, int], ...] = _build_exact_integer_bisectors_q0()


def get_canonical_ray(sector: int) -> PlimptonRay60:
    """Return canonical Plimpton 322 ray in O(1)."""
    return PLIMPTON_SECTORS_60[sector % 60]


def angle_to_sector(dx: int, dy: int) -> int:
    """
    Map any integer 2D displacement `(dx, dy)` to its canonical sexagesimal sector `0..59`
    (`6°` per ray) in O(1) using 4 integer cross-product comparisons.
    Zero `atan2`, zero `sqrt`, zero floating point.
    """
    if dx == 0 and dy == 0:
        return 0
    ax = -dx if dx < 0 else dx
    ay = -dy if dy < 0 else dy

    low = 0
    high = 15
    while low < high:
        mid = (low + high) >> 1
        bx, by = PLIMPTON_BISECTORS_Q0[mid]
        if ay * bx > ax * by:
            low = mid + 1
        else:
            high = mid
    k = low

    if dx >= 0 and dy >= 0:
        return k
    if dx < 0 and dy >= 0:
        return 30 - k
    if dx <= 0 and dy < 0:
        return 30 + k
    return (60 - k) % 60


def sector_delta_signed(prev_sector: int, curr_sector: int) -> int:
    """Return shortest signed angular displacement in `[-30, +29]` modulo 60."""
    diff = (curr_sector - prev_sector) % 60
    return diff - 60 if diff >= 30 else diff


def exact_spread_rational(sector1: int, sector2: int) -> Tuple[int, int]:
    """Return exact rational spread `(num, den)` = `sin^2(theta)` between two canonical rays."""
    r1 = PLIMPTON_SECTORS_60[sector1 % 60]
    r2 = PLIMPTON_SECTORS_60[sector2 % 60]
    cross = r1.a * r2.b - r2.a * r1.b
    num = cross * cross
    den = (r1.c * r1.c) * (r2.c * r2.c)
    g = math.gcd(num, den)
    return (num // g, den // g) if g > 0 else (0, 1)


@dataclass(frozen=True)
class RayProjection:
    """Pure-integer geometric projection of an ROI onto a canonical Plimpton 322 ray."""
    sector_60: int
    ray: PlimptonRay60
    dx: int
    dy: int
    radial_quadrance: int
    contour_area: int
    range_proxy_q8: int
    feet_xy: Tuple[int, int] = (0, 0)
    bbox_h_px: int = 0


def project_roi_to_ray(
    bbox: Tuple[int, int, int, int],
    frame_wh: Tuple[int, int],
    contour_area: Optional[int] = None,
) -> RayProjection:
    """
    Project ROI bounding box `(x, y, w, h)` relative to camera principal point `(fw // 2, fh // 2)`
    onto its canonical Plimpton 322 ray `0..59`, exact integer quadrance `dx^2 + dy^2`,
    integer inverse-area range proxy (`range_proxy_q8`: higher = farther), and ground contact
    anchor `feet_xy = (cx, y + h)` + `bbox_h_px = h`.
    """
    x, y, bw, bh = int(bbox[0]), int(bbox[1]), max(1, int(bbox[2])), max(1, int(bbox[3]))
    fw, fh = max(1, int(frame_wh[0])), max(1, int(frame_wh[1]))
    cx = x + (bw >> 1)
    cy = y + (bh >> 1)
    dx = cx - (fw >> 1)
    dy = cy - (fh >> 1)
    sec = angle_to_sector(dx, dy)
    ray = PLIMPTON_SECTORS_60[sec]
    quad = dx * dx + dy * dy
    area = int(contour_area) if contour_area is not None and contour_area > 0 else (bw * bh)
    frame_area = fw * fh
    range_proxy_q8 = min(65535, (frame_area * 256) // max(1, area))
    return RayProjection(
        sector_60=sec,
        ray=ray,
        dx=dx,
        dy=dy,
        radial_quadrance=quad,
        contour_area=area,
        range_proxy_q8=range_proxy_q8,
        feet_xy=(cx, y + bh),
        bbox_h_px=bh,
    )


@dataclass(frozen=True)
class PortalZone:
    """Pure-integer 2D portal / transition zone in camera image coordinates `(x1, y1, x2, y2)`."""
    name: str
    bbox_xyxy: Tuple[int, int, int, int]
    target_cam: str = ""
    kind: str = "doorway"

    def contains_point(self, pt: Tuple[int, int]) -> bool:
        x, y = int(pt[0]), int(pt[1])
        x1, y1, x2, y2 = self.bbox_xyxy
        return x1 <= x <= x2 and y1 <= y <= y2


@dataclass(frozen=True)
class CameraSceneProfile:
    """
    Pure-integer/fixed-point camera scene profile ready for physical tape calibration
    without forcing a noisy ground-plane homography.
    - `roll_q8` / `pitch_q8`: camera orientation in degrees * 256 (signed Q8).
    - `f_px_q4`: approximate focal length in pixels * 16 (Q4, 0 if uncalibrated).
    - `mm_per_px_q8`: nominal floor/stair metric scale in mm/px * 256 (Q8, 0 if uncalibrated).
    """
    camera_id: str
    frame_wh: Tuple[int, int] = (1280, 720)
    roll_q8: int = 0
    pitch_q8: int = 0
    f_px_q4: int = 0
    mm_per_px_q8: int = 0
    allowed_classes: Optional[FrozenSet[int]] = None
    portals: Tuple[PortalZone, ...] = ()
    notes: str = ""

    def matching_portals(self, feet_xy: Tuple[int, int]) -> List[PortalZone]:
        return [p for p in self.portals if p.contains_point(feet_xy)]

    def estimate_height_mm(self, bbox_h_px: int) -> Optional[int]:
        if self.mm_per_px_q8 <= 0 or bbox_h_px <= 0:
            return None
        return (int(bbox_h_px) * int(self.mm_per_px_q8)) >> 8


@dataclass(frozen=True)
class RayDetection:
    """Verified ROI detection anchored to a canonical Plimpton 322 ray."""
    projection: RayProjection
    bbox: Tuple[int, int, int, int]
    class_id: int
    class_name: str
    top1_proto_id: int
    dist_l1: int
    margin_1_2_q12: int
    structural_dist: int
    confidence_q12: int
    orientation_sector: int


@dataclass
class RayTrack:
    """Persistent angular target track updated strictly in integer arithmetic."""
    track_id: int
    class_id: int
    class_name: str
    sector_60: int
    angular_vel_sectors: int
    hits: int
    age: int
    missed: int
    confidence_q12: int
    last_dist_l1: int
    range_proxy_q8: int
    last_timestamp_ms: int
    feet_xy: Tuple[int, int] = (0, 0)
    bbox_h_px: int = 0


@dataclass(frozen=True)
class RayFrameSolution:
    """Resolved canonical ray fan and active temporal tracks for a single frame."""
    timestamp_ms: int
    rays: List[RayDetection]
    tracks: List[RayTrack]
    active_sectors_mask: int
    evaluated_rois: int
    accepted_rois: int
    rejected_rois: int
    collisions_resolved: int
    latency_us: int


class SpatialRaySolver:
    """
    Multi-ROI spatial ray solver and temporal tracker powered by `Geo60.eval_unified(..., bank="ray")`
    and pure-integer 60-sector Plimpton 322 geometry.
    """

    def __init__(
        self,
        *,
        engine: Optional[Geo60] = None,
        max_dist_l1: int = DEFAULT_MAX_DIST_L1,
        min_margin_q12: int = DEFAULT_MIN_MARGIN_Q12,
        confidence_scale: int = DEFAULT_CONFIDENCE_SCALE,
        max_sector_gate: int = DEFAULT_MAX_SECTOR_GATE,
        max_missed: int = DEFAULT_MAX_MISSED_FRAMES,
        min_area_by_class: Optional[Dict[int, int]] = None,
        max_structural_dist_by_class: Optional[Dict[int, int]] = None,
        allowed_classes: Optional[Iterable[int]] = None,
    ) -> None:
        self._engine: Geo60 = engine if engine is not None else get_geo60_engine()
        if "ray" not in self._engine.available_banks():
            raise RuntimeError(
                f"SpatialRaySolver requires 'ray' domain bank; available={self._engine.available_banks()}"
            )
        self.max_dist_l1 = int(max_dist_l1)
        self.min_margin_q12 = int(min_margin_q12)
        self.confidence_scale = max(1, int(confidence_scale))
        self.max_sector_gate = max(1, int(max_sector_gate))
        self.max_missed = max(0, int(max_missed))
        self.min_area_by_class: Dict[int, int] = (
            {int(k): int(v) for k, v in min_area_by_class.items()} if min_area_by_class else {}
        )
        self.max_structural_dist_by_class: Dict[int, int] = (
            {int(k): int(v) for k, v in max_structural_dist_by_class.items()}
            if max_structural_dist_by_class
            else {}
        )
        self.allowed_classes: Optional[FrozenSet[int]] = (
            frozenset(int(c) for c in allowed_classes) if allowed_classes is not None else None
        )
        self._tracks: Dict[int, RayTrack] = {}
        self._next_track_id: int = 1

    def reset(self) -> None:
        self._tracks.clear()
        self._next_track_id = 1

    def _dist_to_confidence_q12(self, dist_l1: int) -> int:
        if dist_l1 <= 0:
            return 4096
        if dist_l1 >= self.confidence_scale:
            return 0
        return ((self.confidence_scale - dist_l1) * 4096) // self.confidence_scale

    def _is_valid_detection(self, res: Geo60EvalResult, area: int = 0) -> bool:
        cid = int(res.top1_class_id)
        if cid <= 0:
            return False
        if self.allowed_classes is not None and cid not in self.allowed_classes:
            return False
        if int(res.dist_l1) >= self.max_dist_l1 or int(res.margin_1_2) < self.min_margin_q12:
            return False
        min_area = self.min_area_by_class.get(cid)
        if min_area is not None and area < min_area:
            return False
        max_sdist = self.max_structural_dist_by_class.get(cid)
        if max_sdist is not None and int(res.structural_dist) > max_sdist:
            return False
        return True

    def _update_tracks(self, rays: List[RayDetection], timestamp_ms: int) -> List[RayTrack]:
        # Age all existing tracks and increment missed counter before matching
        for tr in self._tracks.values():
            tr.age += 1
            tr.missed += 1

        matched_tracks: set[int] = set()
        matched_rays: set[int] = set()

        # Build candidate (angular_cost, dist_l1, track_id, ray_idx) pairs using integer kinematic prediction
        pairs: List[Tuple[int, int, int, int]] = []
        for tid, tr in self._tracks.items():
            pred_sec = (tr.sector_60 + tr.angular_vel_sectors) % 60
            for r_idx, det in enumerate(rays):
                if det.class_id != tr.class_id:
                    continue
                step = abs(sector_delta_signed(pred_sec, det.projection.sector_60))
                if step <= self.max_sector_gate:
                    pairs.append((step, det.dist_l1, tid, r_idx))

        pairs.sort(key=lambda item: (item[0], item[1], item[2]))
        for _step, _dist, tid, r_idx in pairs:
            if tid in matched_tracks or r_idx in matched_rays:
                continue
            tr = self._tracks[tid]
            det = rays[r_idx]
            vel = sector_delta_signed(tr.sector_60, det.projection.sector_60)
            tr.sector_60 = det.projection.sector_60
            tr.angular_vel_sectors = vel
            tr.hits += 1
            tr.missed = 0
            tr.confidence_q12 = det.confidence_q12
            tr.last_dist_l1 = det.dist_l1
            tr.range_proxy_q8 = det.projection.range_proxy_q8
            tr.last_timestamp_ms = int(timestamp_ms)
            tr.feet_xy = det.projection.feet_xy
            tr.bbox_h_px = det.projection.bbox_h_px
            matched_tracks.add(tid)
            matched_rays.add(r_idx)

        # Spawn new tracks for unmatched rays
        for r_idx, det in enumerate(rays):
            if r_idx in matched_rays:
                continue
            tid = self._next_track_id
            self._next_track_id += 1
            self._tracks[tid] = RayTrack(
                track_id=tid,
                class_id=det.class_id,
                class_name=det.class_name,
                sector_60=det.projection.sector_60,
                angular_vel_sectors=0,
                hits=1,
                age=1,
                missed=0,
                confidence_q12=det.confidence_q12,
                last_dist_l1=det.dist_l1,
                range_proxy_q8=det.projection.range_proxy_q8,
                last_timestamp_ms=int(timestamp_ms),
                feet_xy=det.projection.feet_xy,
                bbox_h_px=det.projection.bbox_h_px,
            )

        # Prune expired tracks
        expired = [tid for tid, tr in self._tracks.items() if tr.missed > self.max_missed]
        for tid in expired:
            del self._tracks[tid]

        return sorted(self._tracks.values(), key=lambda t: t.track_id)

    def solve_frame(
        self,
        rois: Sequence[Tuple[Tuple[int, int, int, int], np.ndarray]],
        frame_wh: Tuple[int, int],
        timestamp_ms: int,
    ) -> RayFrameSolution:
        """
        Evaluate a batch of `(bbox, roi_mask)` pairs against `bank="ray"`, filter OOD/low-signal
        candidates, resolve same-ray collisions, and update persistent angular tracks.
        """
        t0 = time.perf_counter_ns()
        evaluated = len(rois)
        accepted = 0
        rejected = 0
        per_sector: Dict[int, List[RayDetection]] = {}

        # Switch once to "ray" for the whole frame batch and restore afterward in finally
        prev_bank = self._engine.get_active_bank()
        switched = prev_bank != "ray"
        if switched:
            self._engine.set_active_bank("ray")

        try:
            for bbox, mask in rois:
                res, _ = self._engine.eval_unified(mask)
                area = int(res.raw_area) if int(res.raw_area) > 0 else int(np.count_nonzero(mask))
                if not self._is_valid_detection(res, area=area):
                    rejected += 1
                    continue
                accepted += 1
                proj = project_roi_to_ray(bbox, frame_wh, contour_area=area)
                cid = int(res.top1_class_id)
                det = RayDetection(
                    projection=proj,
                    bbox=(int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])),
                    class_id=cid,
                    class_name=RAY_CLASS_NAMES.get(cid, f"class_{cid}"),
                    top1_proto_id=int(res.top1_proto_id),
                    dist_l1=int(res.dist_l1),
                    margin_1_2_q12=int(res.margin_1_2),
                    structural_dist=int(res.structural_dist),
                    confidence_q12=self._dist_to_confidence_q12(int(res.dist_l1)),
                    orientation_sector=int(res.orientation_sector),
                )
                per_sector.setdefault(proj.sector_60, []).append(det)
        finally:
            if switched:
                self._engine.set_active_bank(prev_bank)

        # Resolve same-ray collisions: lowest dist_l1 -> highest confidence_q12 -> closest range_proxy_q8
        resolved_rays: List[RayDetection] = []
        collisions_resolved = 0
        active_mask = 0
        for sec in sorted(per_sector.keys()):
            bucket = per_sector[sec]
            if len(bucket) > 1:
                bucket.sort(key=lambda d: (d.dist_l1, -d.confidence_q12, d.projection.range_proxy_q8))
                collisions_resolved += len(bucket) - 1
            resolved_rays.append(bucket[0])
            active_mask |= 1 << sec

        tracks = self._update_tracks(resolved_rays, int(timestamp_ms))
        latency_us = (time.perf_counter_ns() - t0) // 1000
        return RayFrameSolution(
            timestamp_ms=int(timestamp_ms),
            rays=resolved_rays,
            tracks=tracks,
            active_sectors_mask=active_mask,
            evaluated_rois=evaluated,
            accepted_rois=accepted,
            rejected_rois=rejected,
            collisions_resolved=collisions_resolved,
            latency_us=int(latency_us),
        )
