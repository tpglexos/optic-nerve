#!/usr/bin/env python3
"""
optic_nerve.cctv_night — Calibrated Nocturnal CCTV Profile for Optic Nerve v1.1.

Combines the field-validated nocturnal recalibration stack:
  1. `MOG2` background subtraction at `640x360` (`INTER_AREA` downscale + `2x` `INTER_NEAREST`
     component mask upscale), cutting background subtraction latency ~50% while denoising HEVC.
  2. Pre-FFI anti-glare filter (`250 <= area <= 25,000`, `0.18 <= fill_ratio <= 0.92`,
     saturated-pixel fraction `< 0.45` at gray `>= 245`).
  3. Hardened `optic` gate (`structural_dist <= 230` & `h / w >= optic_min_hw`).
  4. `TrackSlmGate` per-track deduplication with configurable frame cooldown (`25` frames).
  5. Per-class guards in `SpatialRaySolver` (`ray/class_2` `area >= 1,200`, `structural_dist <= 200`)
     preventing compact nocturnal fragments (`300-900 px`) from collapsing into `vehicle_sedan`.
"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from optic_nerve._geo60_ffi import Geo60
from optic_nerve.geo60_adapter import get_geo60_engine
from optic_nerve.slm_cortex import OllamaSLMCortex
from optic_nerve.spatial_ray_solver import RayFrameSolution, SpatialRaySolver


@dataclass(frozen=True)
class CctvNightConfig:
    """Validated nocturnal CCTV configuration for 1280x720 HEVC DVR streams."""
    mog2_wh: Tuple[int, int] = (640, 360)
    frame_wh: Tuple[int, int] = (1280, 720)
    mog2_history: int = 200
    mog2_var_threshold: float = 36.0
    warmup_frames: int = 12
    osd_rects_full: Tuple[Tuple[int, int, int, int], ...] = (
        (930, 14, 1272, 62),
        (20, 646, 210, 704),
    )
    min_area_full: int = 250
    max_area_full: int = 25_000
    max_rois_per_frame: int = 8
    fill_min: float = 0.18
    fill_max: float = 0.92
    sat_level: int = 245
    sat_max_frac: float = 0.45
    optic_max_structural_dist: int = 230
    optic_min_hw: float = 1.05
    slm_min_hits: int = 5
    slm_track_cooldown_frames: int = 75
    slm_track_max_dist_px: float = 65.0
    slm_track_max_missed: int = 10
    ray_min_area_by_class: Dict[int, int] = field(default_factory=lambda: {2: 1200})
    ray_max_structural_dist_by_class: Dict[int, int] = field(default_factory=lambda: {2: 200})
    allowed_classes: Optional[FrozenSet[int]] = None
    ir_gate_enabled: bool = True
    ir_luma_jump_pct: float = 12.0
    ir_sat_jump: float = 8.0
    ir_suppress_frames: int = 45
    ir_suppress_ms: int = 1800
    merge_vertical_boxes: bool = False
    merge_max_v_gap_px: int = 85
    merge_min_h_overlap_ratio: float = 0.25
    freeze_bg_in_active_tracks: bool = True
    freeze_max_frames: Optional[int] = 375   # ~15s @ 25fps default (use 200-250 for noisy outdoor cams)
    freeze_max_area_px: int = 18000          # max frozen box area in `mog2_wh` (640x360) px (~72,000 px^2 @ 1280x720)
    freeze_max_growth_ratio: float = 2.0     # cap freeze expansion to <= 2.0x seed_area; keep seed_box frozen otherwise
    source_fps: float = 25.0                 # nominal stream fps for seconds->frames conversion
    ir_gate_suppress_s: Optional[float] = None
    slm_cooldown_s: Optional[float] = None
    freeze_max_s: Optional[float] = None

    @property
    def effective_ir_suppress_frames(self) -> int:
        if self.ir_gate_suppress_s is not None:
            return max(1, int(round(float(self.ir_gate_suppress_s) * max(1.0, float(self.source_fps)))))
        return max(1, int(self.ir_suppress_frames))

    @property
    def effective_ir_suppress_ms(self) -> int:
        if self.ir_gate_suppress_s is not None:
            return max(0, int(round(float(self.ir_gate_suppress_s) * 1000.0)))
        return max(0, int(self.ir_suppress_ms))

    @property
    def effective_slm_cooldown_frames(self) -> int:
        if self.slm_cooldown_s is not None:
            return max(1, int(round(float(self.slm_cooldown_s) * max(1.0, float(self.source_fps)))))
        return max(1, int(self.slm_track_cooldown_frames))

    @property
    def effective_freeze_max_frames(self) -> int:
        if self.freeze_max_s is not None:
            if float(self.freeze_max_s) <= 0.0:
                return 0
            return max(1, int(round(float(self.freeze_max_s) * max(1.0, float(self.source_fps)))))
        return int(self.freeze_max_frames) if self.freeze_max_frames is not None else 0

    @classmethod
    def indoor_residential(cls, **overrides: Any) -> "CctvNightConfig":
        """
        Pre-calibrated indoor residential CCTV profile:
        - `allowed_classes=frozenset({1})` (pedestrian only; disables vehicle/moto classes).
        - `ir_gate_enabled=True` (1.8 s / 45-frame light/IR switch suppression).
        - `merge_vertical_boxes=True` (head-to-feet vertical blob consolidation).
        - `freeze_bg_in_active_tracks=True` with `freeze_max_frames=375` (~15 s @ 25 fps TTL;
          pass `freeze_max_frames=200..250` for noisy outdoor porches), `freeze_max_area_px=18000`
          (in `mog2_wh` 640x360 px), and `freeze_max_growth_ratio=2.0` to prevent snowball expansion.
        - Expanded `max_area_full=220_000` for close-range staircase/hallway subjects.
        """
        defaults: Dict[str, Any] = {
            "mog2_var_threshold": 24.0,
            "min_area_full": 450,
            "max_area_full": 220_000,
            "fill_min": 0.14,
            "fill_max": 0.95,
            "allowed_classes": frozenset({1}),
            "ir_gate_enabled": True,
            "ir_luma_jump_pct": 12.0,
            "ir_sat_jump": 8.0,
            "ir_suppress_frames": 45,
            "ir_suppress_ms": 1800,
            "merge_vertical_boxes": True,
            "merge_max_v_gap_px": 90,
            "merge_min_h_overlap_ratio": 0.22,
            "freeze_bg_in_active_tracks": True,
            "freeze_max_frames": 375,
            "freeze_max_area_px": 18000,
            "freeze_max_growth_ratio": 2.0,
        }
        defaults.update(overrides)
        return cls(**defaults)


class LightIrGate:
    """
    Global illumination / IR-cut switch detector (`160x90` fast probe).
    Fires when `|Δluma_pct| >= luma_jump_pct` (default `12%`) or `|Δsat| >= sat_jump` (`8.0`),
    suppressing detections for `suppress_frames` (default `45`) and/or `suppress_ms` (`1800 ms`).
    """

    def __init__(
        self,
        *,
        luma_jump_pct: float = 12.0,
        sat_jump: float = 8.0,
        suppress_frames: int = 45,
        suppress_ms: int = 1800,
    ) -> None:
        self.luma_jump_pct = float(luma_jump_pct)
        self.sat_jump = float(sat_jump)
        self.suppress_frames = max(1, int(suppress_frames))
        self.suppress_ms = max(0, int(suppress_ms))
        self._luma_hist: List[float] = []
        self._sat_hist: List[float] = []
        self._suppress_left: int = 0
        self._suppress_until_ms: int = -1
        self.trigger_count: int = 0
        self.last_luma: float = 0.0
        self.last_sat: float = 0.0

    def reset(self) -> None:
        self._luma_hist.clear()
        self._sat_hist.clear()
        self._suppress_left = 0
        self._suppress_until_ms = -1

    def update(self, frame: np.ndarray, timestamp_ms: int = 0) -> Tuple[bool, bool]:
        """
        Inspect frame and return `(triggered_now, is_suppressed)`.
        `triggered_now=True` signals the caller to reset `MOG2` and track gates.
        """
        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        if small.ndim == 3:
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            luma = float(np.mean(hsv[:, :, 2]))
            sat = float(np.mean(hsv[:, :, 1]))
        else:
            luma = float(np.mean(small))
            sat = 0.0
        self.last_luma = luma
        self.last_sat = sat

        triggered = False
        if self._luma_hist:
            ref_idx = max(0, len(self._luma_hist) - 3)
            ref_l = self._luma_hist[ref_idx]
            ref_s = self._sat_hist[ref_idx]
            dl_pct = 100.0 * (luma - ref_l) / max(ref_l, 12.0)
            ds = sat - ref_s
            if abs(dl_pct) >= self.luma_jump_pct or abs(ds) >= self.sat_jump:
                triggered = True
                self.trigger_count += 1
                self._suppress_left = self.suppress_frames
                if timestamp_ms > 0 and self.suppress_ms > 0:
                    self._suppress_until_ms = max(self._suppress_until_ms, int(timestamp_ms) + self.suppress_ms)

        self._luma_hist.append(luma)
        self._sat_hist.append(sat)
        if len(self._luma_hist) > 8:
            self._luma_hist.pop(0)
            self._sat_hist.pop(0)

        if triggered:
            return True, True

        time_suppressed = (
            self._suppress_until_ms > 0
            and timestamp_ms > 0
            and int(timestamp_ms) < self._suppress_until_ms
        )
        if self._suppress_left > 0:
            self._suppress_left -= 1
            return False, True
        if time_suppressed:
            return False, True
        return False, False


def merge_vertical_person_boxes(
    boxes: Sequence[Tuple[int, int, int, int]],
    *,
    max_v_gap_px: int = 85,
    min_h_overlap_ratio: float = 0.25,
    max_merged_area: Optional[int] = None,
) -> List[Tuple[int, int, int, int]]:
    """
    Merge vertically aligned foreground blobs `(x, y, w, h)` belonging to the same person
    (e.g. head/torso + legs/lower body) before binary mask extraction.
    Two boxes merge iff:
      - vertical gap `<= max_v_gap_px`, AND
      - horizontal overlap / `min(w1, w2)` `>= min_h_overlap_ratio`.
    Side-by-side people with negligible horizontal overlap are kept separate.
    """
    if not boxes:
        return []
    rects: List[Optional[List[int]]] = [
        [int(x), int(y), int(x) + max(1, int(w)), int(y) + max(1, int(h))]
        for (x, y, w, h) in boxes
    ]
    changed = True
    while changed:
        changed = False
        n = len(rects)
        for i in range(n):
            ri = rects[i]
            if ri is None:
                continue
            ax1, ay1, ax2, ay2 = ri
            aw = max(1, ax2 - ax1)
            for j in range(i + 1, n):
                rj = rects[j]
                if rj is None:
                    continue
                bx1, by1, bx2, by2 = rj
                bw = max(1, bx2 - bx1)
                v_gap = max(0, max(ay1, by1) - min(ay2, by2))
                if v_gap > max_v_gap_px:
                    continue
                h_ov = max(0, min(ax2, bx2) - max(ax1, bx1))
                ov_ratio = float(h_ov) / float(min(aw, bw))
                if ov_ratio < min_h_overlap_ratio:
                    continue
                ux1, uy1 = min(ax1, bx1), min(ay1, by1)
                ux2, uy2 = max(ax2, bx2), max(ay2, by2)
                if max_merged_area is not None and (ux2 - ux1) * (uy2 - uy1) > max_merged_area:
                    continue
                rects[i] = [ux1, uy1, ux2, uy2]
                rects[j] = None
                ax1, ay1, ax2, ay2 = ux1, uy1, ux2, uy2
                aw = max(1, ax2 - ax1)
                changed = True
        rects = [r for r in rects if r is not None]
    return [(r[0], r[1], r[2] - r[0], r[3] - r[1]) for r in rects if r is not None]


@dataclass(frozen=True)
class SlmDispatchEvent:
    """Deduplicated track-level SLM gray-zone dispatch event with geometric & temporal evidence."""
    track_id: int
    bbox: Tuple[int, int, int, int]
    class_id: int
    dist_l1: int
    margin_1_2: float
    area: int
    structural_dist: int = 0
    hw_ratio: float = 0.0
    fill_ratio: float = 0.0
    hits: int = 1
    age_frames: int = 1
    active_rois_in_frame: int = 1

    @property
    def track_stability(self) -> float:
        return round(float(self.hits) / float(max(1, self.age_frames)), 3)

    def to_stage2_payload(self, frame_area: int = 1280 * 720) -> Dict[str, Any]:
        return {
            "candidate_id": int(self.track_id),
            "area_px": int(self.area),
            "area_ratio": round(float(self.area) / float(max(1, frame_area)), 5),
            "d_top1": int(self.dist_l1),
            "margin_1_2": round(float(self.margin_1_2), 4),
            "structural_dist": int(self.structural_dist),
            "hw_ratio": round(float(self.hw_ratio), 3),
            "fill_ratio": round(float(self.fill_ratio), 3),
            "hits": int(self.hits),
            "age_frames": int(self.age_frames),
            "track_stability": self.track_stability,
            "active_rois_in_frame": int(self.active_rois_in_frame),
            "top_3": [{"class": f"posture_{int(self.class_id)}", "dist_l1": int(self.dist_l1)}],
        }


class TrackSlmGate:
    """
    Lightweight centroid track consolidator that deduplicates per-frame `GRAY_ZONE_SLM`
    triggers: requires `min_hits` (default `5`) before first dispatch, enforces
    `cooldown_frames` (default `75`) between subsequent dispatches on the same track,
    and suppresses SLM calls once a track locks on `FAST_IDENTIFIED`.
    """

    def __init__(
        self,
        *,
        min_hits: int = 5,
        cooldown_frames: int = 75,
        max_dist_px: float = 65.0,
        max_missed: int = 10,
    ) -> None:
        self.min_hits = max(1, int(min_hits))
        self.cooldown_frames = max(1, int(cooldown_frames))
        self.max_dist_sq = float(max_dist_px) ** 2
        self.max_missed = max(0, int(max_missed))
        self._tracks: Dict[int, Dict[str, float | int | bool]] = {}
        self._next_id: int = 1
        self.unique_gray_tracks: set[int] = set()
        self.total_raw_gray: int = 0
        self.total_dispatched_slm: int = 0

    def reset_segment(self) -> None:
        """Reset active track state on DVR motion-segment timestamp discontinuities."""
        self._tracks.clear()

    def reset_all(self) -> None:
        self._tracks.clear()
        self._next_id = 1
        self.unique_gray_tracks.clear()
        self.total_raw_gray = 0
        self.total_dispatched_slm = 0

    def update(
        self,
        dets: List[Tuple[Any, ...]],
        frame_idx: int,
    ) -> List[SlmDispatchEvent]:
        """
        Update active tracks with `(bbox, verdict, class_id, dist_l1, margin, area[, structural_dist, hw_ratio, fill_ratio])`.
        Returns only the deduplicated `SlmDispatchEvent`s that should be sent to a local SLM/VLM.
        """
        for tr in self._tracks.values():
            tr["missed"] = int(tr["missed"]) + 1

        used_t: set[int] = set()
        dispatched: List[SlmDispatchEvent] = []
        active_rois = len(dets)

        for item in dets:
            bbox, verdict, cid, d1, margin, area = item[:6]
            sdist = int(item[6]) if len(item) > 6 else 0
            x, y, w, h = bbox
            hw = float(item[7]) if len(item) > 7 else (float(h) / max(1.0, float(w)))
            fill = float(item[8]) if len(item) > 8 else (float(area) / max(1.0, float(w * h)))

            cx = x + w * 0.5
            cy = y + h * 0.5
            best_tid: Optional[int] = None
            best_d2 = self.max_dist_sq
            for tid, tr in self._tracks.items():
                if tid in used_t:
                    continue
                d2 = (cx - float(tr["cx"])) ** 2 + (cy - float(tr["cy"])) ** 2
                if d2 <= best_d2:
                    best_d2 = d2
                    best_tid = tid

            if best_tid is None:
                best_tid = self._next_id
                self._next_id += 1
                self._tracks[best_tid] = {
                    "cx": cx,
                    "cy": cy,
                    "missed": 0,
                    "hits": 1,
                    "gray_hits": 0,
                    "first_frame": int(frame_idx),
                    "last_slm_frame": -10_000,
                    "locked": False,
                }
            else:
                tr = self._tracks[best_tid]
                tr["cx"] = cx
                tr["cy"] = cy
                tr["missed"] = 0
                tr["hits"] = int(tr["hits"]) + 1
            used_t.add(best_tid)

            tr = self._tracks[best_tid]
            if verdict == "FAST_IDENTIFIED":
                tr["locked"] = True
            elif verdict == "GRAY_ZONE_SLM":
                self.total_raw_gray += 1
                tr["gray_hits"] = int(tr["gray_hits"]) + 1
                if not bool(tr["locked"]) and int(tr["gray_hits"]) >= self.min_hits:
                    self.unique_gray_tracks.add(best_tid)
                    if int(frame_idx) - int(tr["last_slm_frame"]) >= self.cooldown_frames:
                        tr["last_slm_frame"] = int(frame_idx)
                        self.total_dispatched_slm += 1
                        age_frames = max(1, int(frame_idx) - int(tr["first_frame"]) + 1)
                        dispatched.append(
                            SlmDispatchEvent(
                                track_id=best_tid,
                                bbox=bbox,
                                class_id=int(cid),
                                dist_l1=int(d1),
                                margin_1_2=float(margin),
                                area=int(area),
                                structural_dist=sdist,
                                hw_ratio=hw,
                                fill_ratio=fill,
                                hits=int(tr["hits"]),
                                age_frames=age_frames,
                                active_rois_in_frame=active_rois,
                            )
                        )

        expired = [tid for tid, tr in self._tracks.items() if int(tr["missed"]) > self.max_missed]
        for tid in expired:
            del self._tracks[tid]

        return dispatched


class AsyncSlmQueue:
    """
    Bounded, non-blocking single-worker daemon queue decoupling Stage-2 SLM/VLM inference
    from the 25 fps perception loop.
    Supports `drop_policy='drop_oldest'` or `'drop_newest'`.
    """

    def __init__(
        self,
        consumer: Callable[[Any], Dict[str, Any]],
        *,
        maxsize: int = 16,
        drop_policy: str = "drop_oldest",
    ) -> None:
        if drop_policy not in ("drop_oldest", "drop_newest"):
            raise ValueError(f"Unsupported drop_policy={drop_policy!r}; use 'drop_oldest' or 'drop_newest'")
        self._consumer = consumer
        self.maxsize = max(1, int(maxsize))
        self.drop_policy = drop_policy
        self._queue: queue.Queue[Optional[Any]] = queue.Queue(maxsize=self.maxsize)
        self._results: queue.Queue[Dict[str, Any]] = queue.Queue()
        self._lock = threading.Lock()
        self._closed = False
        self.submitted: int = 0
        self.completed: int = 0
        self.dropped: int = 0
        self.last_latency_ms: float = 0.0
        self._worker = threading.Thread(target=self._run, name="optic-nerve-async-slm", daemon=True)
        self._worker.start()

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            t0 = time.perf_counter()
            try:
                res = self._consumer(item)
                lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                self._results.put({"item": item, "result": res, "latency_ms": lat_ms})
                with self._lock:
                    self.completed += 1
                    self.last_latency_ms = lat_ms
            except Exception as exc:
                lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                self._results.put({"item": item, "result": {"verdict": "UNCERTAIN", "error": str(exc)}, "latency_ms": lat_ms})
                with self._lock:
                    self.completed += 1
                    self.last_latency_ms = lat_ms
            finally:
                self._queue.task_done()

    def submit(self, item: Any) -> bool:
        """Non-blocking enqueue; never stalls the caller even when the consumer is slow."""
        with self._lock:
            if self._closed:
                self.dropped += 1
                return False
            self.submitted += 1
        try:
            self._queue.put_nowait(item)
            return True
        except queue.Full:
            if self.drop_policy == "drop_oldest":
                try:
                    _ = self._queue.get_nowait()
                    self._queue.task_done()
                except queue.Empty:
                    pass
                with self._lock:
                    self.dropped += 1
                try:
                    self._queue.put_nowait(item)
                    return True
                except queue.Full:
                    return False
            else:
                with self._lock:
                    self.dropped += 1
                return False

    def poll_results(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        while True:
            try:
                out.append(self._results.get_nowait())
            except queue.Empty:
                break
        return out

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "submitted": self.submitted,
                "completed": self.completed,
                "dropped": self.dropped,
                "pending": self._queue.qsize(),
                "last_latency_ms": self.last_latency_ms,
                "drop_policy": self.drop_policy,
            }

    def close(self, timeout_sec: float = 2.0) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        # Drain pending items so sentinel can be enqueued immediately
        while True:
            try:
                _ = self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                break
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._worker.join(timeout=timeout_sec)


@dataclass(frozen=True)
class NightRoiEval:
    """Per-ROI `optic` evaluation result under the nocturnal profile."""
    bbox: Tuple[int, int, int, int]
    area: int
    class_id: int
    dist_l1: int
    margin_1_2: float
    structural_dist: int
    hw_ratio: float
    raw_verdict: str
    hardened_verdict: str
    feet_xy: Tuple[int, int] = (0, 0)
    bbox_h_px: int = 0


@dataclass(frozen=True)
class NightFrameResult:
    """Full structured output of `NightCctvPipeline.process_frame`."""
    timestamp_ms: int
    is_warmup: bool
    rois_raw: int
    rois_evaluated: int
    prefilter_drops: Dict[str, int]
    optic_evals: List[NightRoiEval]
    slm_dispatches: List[SlmDispatchEvent]
    ray_solution: Optional[RayFrameSolution]
    bgsub_ms: float
    motor_us: float
    ir_suppressed: bool = False


def prefilter_nocturnal_roi(
    area_full: int,
    bbox: Tuple[int, int, int, int],
    fg_gray_vals: Optional[np.ndarray],
    cfg: CctvNightConfig,
) -> Optional[str]:
    """
    Anti-glare pre-filter run before FFI (`libgeo60.so`).
    Returns `None` if ROI passes, or a string drop reason (`area_glare`, `fill_ratio`, `saturated_glare`).
    """
    if area_full < cfg.min_area_full or area_full > cfg.max_area_full:
        return "area_glare"
    w = max(1, int(bbox[2]))
    h = max(1, int(bbox[3]))
    fill_ratio = float(area_full) / float(w * h)
    if fill_ratio < cfg.fill_min or fill_ratio > cfg.fill_max:
        return "fill_ratio"
    if fg_gray_vals is not None and fg_gray_vals.size > 0:
        sat_frac = float(np.mean(fg_gray_vals >= cfg.sat_level))
        if sat_frac >= cfg.sat_max_frac:
            return "saturated_glare"
    return None


class NightCctvPipeline:
    """
    End-to-end nocturnal CCTV pipeline (`MOG2 640x360` + Anti-Glare + `optic` + `TrackSlmGate` +
    class-guarded `SpatialRaySolver`).
    """

    def __init__(
        self,
        config: Optional[CctvNightConfig] = None,
        *,
        engine: Optional[Geo60] = None,
        freeze_bg_in_active_tracks: Optional[bool] = None,
    ) -> None:
        self.cfg = config if config is not None else CctvNightConfig()
        self._engine = engine if engine is not None else get_geo60_engine()
        self._cortex = OllamaSLMCortex(timeout_sec=1.0)
        self.freeze_bg_in_active_tracks: bool = (
            bool(freeze_bg_in_active_tracks)
            if freeze_bg_in_active_tracks is not None
            else bool(self.cfg.freeze_bg_in_active_tracks)
        )
        self.ray_solver = SpatialRaySolver(
            engine=self._engine,
            max_sector_gate=6,
            max_missed=8,
            min_area_by_class=self.cfg.ray_min_area_by_class,
            max_structural_dist_by_class=self.cfg.ray_max_structural_dist_by_class,
            allowed_classes=self.cfg.allowed_classes,
        )
        self.slm_gate = TrackSlmGate(
            min_hits=self.cfg.slm_min_hits,
            cooldown_frames=self.cfg.effective_slm_cooldown_frames,
            max_dist_px=self.cfg.slm_track_max_dist_px,
            max_missed=self.cfg.slm_track_max_missed,
        )
        self.ir_gate = LightIrGate(
            luma_jump_pct=self.cfg.ir_luma_jump_pct,
            sat_jump=self.cfg.ir_sat_jump,
            suppress_frames=self.cfg.effective_ir_suppress_frames,
            suppress_ms=self.cfg.effective_ir_suppress_ms,
        )
        self._k3 = np.ones((3, 3), dtype=np.uint8)
        self._frame_counter = 0
        self._mog2 = None
        self._warmup_left = 0
        self._active_boxes_half: List[Tuple[int, int, int, int]] = []
        self._freeze_regions: List[Dict[str, Any]] = []
        self.last_expired_freeze_boxes_full: List[Tuple[int, int, int, int]] = []
        self.freeze_ttl_expirations: int = 0
        self.freeze_area_cap_skips: int = 0
        self.freeze_growth_cap_clamps: int = 0
        self.reset_segment()

    def reset_segment(self, *, reset_ir_gate: bool = True) -> None:
        """Reset MOG2 background model, ray tracks, and SLM tracks on segment discontinuities."""
        self._mog2 = cv2.createBackgroundSubtractorMOG2(
            history=self.cfg.mog2_history,
            varThreshold=self.cfg.mog2_var_threshold,
            detectShadows=True,
        )
        self.ray_solver.reset()
        self.slm_gate.reset_segment()
        if reset_ir_gate:
            self.ir_gate.reset()
        self._active_boxes_half.clear()
        self._freeze_regions.clear()
        self._warmup_left = int(self.cfg.warmup_frames)

    def _scaled_osd_rects(self, fw: int, fh: int) -> List[Tuple[int, int, int, int]]:
        mw, mh = self.cfg.mog2_wh
        sx = float(mw) / max(1.0, float(fw))
        sy = float(mh) / max(1.0, float(fh))
        return [
            (int(round(x0 * sx)), int(round(y0 * sy)), int(round(x1 * sx)), int(round(y1 * sy)))
            for (x0, y0, x1, y1) in self.cfg.osd_rects_full
        ]

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp_ms: int,
    ) -> NightFrameResult:
        """Process a single BGR or grayscale frame through the calibrated nocturnal pipeline."""
        self._frame_counter += 1
        tb0 = time.perf_counter_ns()

        gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        fh, fw = gray_full.shape[:2]
        mw, mh = self.cfg.mog2_wh
        scale_x = float(fw) / float(mw)
        scale_y = float(fh) / float(mh)
        area_scale = scale_x * scale_y

        # 1) Global Light / IR jump gate
        if self.cfg.ir_gate_enabled:
            triggered_ir, suppressed_ir = self.ir_gate.update(frame, int(timestamp_ms))
            if triggered_ir:
                self.reset_segment(reset_ir_gate=False)
            if suppressed_ir:
                gray_half = cv2.resize(gray_full, (mw, mh), interpolation=cv2.INTER_AREA)
                self._mog2.apply(gray_half)
                if self._warmup_left > 0:
                    self._warmup_left -= 1
                bgsub_ms = (time.perf_counter_ns() - tb0) / 1e6
                return NightFrameResult(
                    timestamp_ms=int(timestamp_ms),
                    is_warmup=False,
                    rois_raw=0,
                    rois_evaluated=0,
                    prefilter_drops={},
                    optic_evals=[],
                    slm_dispatches=[],
                    ray_solution=None,
                    bgsub_ms=bgsub_ms,
                    motor_us=0.0,
                    ir_suppressed=True,
                )

        gray_half = cv2.resize(gray_full, (mw, mh), interpolation=cv2.INTER_AREA)
        if self._warmup_left > 0:
            self._mog2.apply(gray_half)
            self._warmup_left -= 1
            bgsub_ms = (time.perf_counter_ns() - tb0) / 1e6
            return NightFrameResult(
                timestamp_ms=int(timestamp_ms),
                is_warmup=True,
                rois_raw=0,
                rois_evaluated=0,
                prefilter_drops={},
                optic_evals=[],
                slm_dispatches=[],
                ray_solution=None,
                bgsub_ms=bgsub_ms,
                motor_us=0.0,
            )

        # 2) Selective-update MOG2: extract foreground with lr=0 so stationary tracked subjects
        # are never absorbed, then update background outside active ROI footprints.
        if self.freeze_bg_in_active_tracks:
            fg = self._mog2.apply(gray_half, learningRate=0.0)
        else:
            fg = self._mog2.apply(gray_half)

        bw = (fg == 255).astype(np.uint8) * 255
        for x0, y0, x1, y1 in self._scaled_osd_rects(fw, fh):
            bw[y0:y1, x0:x1] = 0
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, self._k3)
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, self._k3)

        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
        rois: List[Tuple[Tuple[int, int, int, int], np.ndarray, int]] = []
        drops: Dict[str, int] = {}
        rois_raw = 0
        next_active_half: List[Tuple[int, int, int, int]] = []

        if n_lbl > 1:
            areas_h = stats[1:, cv2.CC_STAT_AREA]
            # Allow slightly smaller fragments before vertical head-to-feet merge
            base_min = self.cfg.min_area_full // 2 if self.cfg.merge_vertical_boxes else self.cfg.min_area_full
            min_h = max(1, int(base_min / max(1.0, area_scale)))
            cand_ids = np.where(areas_h >= min_h)[0] + 1
            if len(cand_ids) > self.cfg.max_rois_per_frame * 3:
                cand_ids = cand_ids[
                    np.argsort(-stats[cand_ids, cv2.CC_STAT_AREA])[: self.cfg.max_rois_per_frame * 3]
                ]

            if self.cfg.merge_vertical_boxes:
                raw_boxes_full: List[Tuple[int, int, int, int]] = []
                for lbl in cand_ids:
                    xh = int(stats[lbl, cv2.CC_STAT_LEFT])
                    yh = int(stats[lbl, cv2.CC_STAT_TOP])
                    wh = int(stats[lbl, cv2.CC_STAT_WIDTH])
                    hh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                    raw_boxes_full.append((
                        int(round(xh * scale_x)),
                        int(round(yh * scale_y)),
                        max(1, int(round(wh * scale_x))),
                        max(1, int(round(hh * scale_y))),
                    ))
                merged_boxes = merge_vertical_person_boxes(
                    raw_boxes_full,
                    max_v_gap_px=self.cfg.merge_max_v_gap_px,
                    min_h_overlap_ratio=self.cfg.merge_min_h_overlap_ratio,
                    max_merged_area=int(0.45 * fw * fh),
                )
                for bbox in merged_boxes:
                    bx, by, bw_f, bh_f = bbox
                    xh0 = max(0, int(round(bx / scale_x)))
                    yh0 = max(0, int(round(by / scale_y)))
                    xh1 = min(mw, max(xh0 + 1, int(round((bx + bw_f) / scale_x))))
                    yh1 = min(mh, max(yh0 + 1, int(round((by + bh_f) / scale_y))))
                    patch_bw = bw[yh0:yh1, xh0:xh1]
                    comp_h = patch_bw > 0
                    area_h_px = int(np.count_nonzero(comp_h))
                    area_full = int(round(float(area_h_px) * area_scale))
                    rois_raw += 1
                    fg_vals = gray_half[yh0:yh1, xh0:xh1][comp_h]
                    reason = prefilter_nocturnal_roi(area_full, bbox, fg_vals, self.cfg)
                    if reason is not None:
                        drops[reason] = drops.get(reason, 0) + 1
                        continue
                    crop_h_u8 = comp_h.astype(np.uint8) * 255
                    up_w = max(1, int(round(crop_h_u8.shape[1] * scale_x)))
                    up_h = max(1, int(round(crop_h_u8.shape[0] * scale_y)))
                    crop_u8 = np.ascontiguousarray(
                        cv2.resize(crop_h_u8, (up_w, up_h), interpolation=cv2.INTER_NEAREST)
                    )
                    rois.append((bbox, crop_u8, area_full))
                    next_active_half.append((xh0, yh0, xh1, yh1))
                    if len(rois) >= self.cfg.max_rois_per_frame:
                        break
            else:
                for lbl in cand_ids:
                    xh = int(stats[lbl, cv2.CC_STAT_LEFT])
                    yh = int(stats[lbl, cv2.CC_STAT_TOP])
                    wh = int(stats[lbl, cv2.CC_STAT_WIDTH])
                    hh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                    area_full = int(round(float(stats[lbl, cv2.CC_STAT_AREA]) * area_scale))
                    rois_raw += 1

                    bbox = (
                        int(round(xh * scale_x)),
                        int(round(yh * scale_y)),
                        max(1, int(round(wh * scale_x))),
                        max(1, int(round(hh * scale_y))),
                    )
                    x0h, y0h = max(0, xh - 2), max(0, yh - 2)
                    x1h, y1h = min(mw, xh + wh + 2), min(mh, yh + hh + 2)
                    comp_h = labels[y0h:y1h, x0h:x1h] == lbl
                    fg_vals = gray_half[y0h:y1h, x0h:x1h][comp_h]

                    reason = prefilter_nocturnal_roi(area_full, bbox, fg_vals, self.cfg)
                    if reason is not None:
                        drops[reason] = drops.get(reason, 0) + 1
                        continue

                    crop_h_u8 = comp_h.astype(np.uint8) * 255
                    up_w = max(1, int(round(crop_h_u8.shape[1] * scale_x)))
                    up_h = max(1, int(round(crop_h_u8.shape[0] * scale_y)))
                    crop_u8 = np.ascontiguousarray(
                        cv2.resize(crop_h_u8, (up_w, up_h), interpolation=cv2.INTER_NEAREST)
                    )
                    rois.append((bbox, crop_u8, area_full))
                    next_active_half.append((x0h, y0h, x1h, y1h))
                    if len(rois) >= self.cfg.max_rois_per_frame:
                        break

        # Complete selective MOG2 update outside active ROI footprints (with area/growth caps + TTL)
        self.last_expired_freeze_boxes_full = []
        if self.freeze_bg_in_active_tracks:
            ttl = self.cfg.effective_freeze_max_frames
            max_area_h = max(0, int(self.cfg.freeze_max_area_px))
            max_growth = float(self.cfg.freeze_max_growth_ratio)
            for reg in self._freeze_regions:
                reg["missed"] += 1
            used_reg: set[int] = set()
            eligible_freeze_boxes: List[Tuple[int, int, int, int]] = []

            for box_h in next_active_half:
                x0h, y0h, x1h, y1h = box_h
                box_area_h = max(1, (x1h - x0h) * (y1h - y0h))
                cx_h = (x0h + x1h) * 0.5
                cy_h = (y0h + y1h) * 0.5
                best_idx: Optional[int] = None
                best_d2 = 42.0 ** 2
                for idx, reg in enumerate(self._freeze_regions):
                    if idx in used_reg:
                        continue
                    sb = reg["seed_box"]
                    overlaps_seed = (x0h < sb[2] and x1h > sb[0] and y0h < sb[3] and y1h > sb[1])
                    d2 = (cx_h - reg["cx"]) ** 2 + (cy_h - reg["cy"]) ** 2
                    if overlaps_seed or d2 <= best_d2:
                        if overlaps_seed:
                            best_idx = idx
                            break
                        best_d2 = d2
                        best_idx = idx
                if best_idx is None:
                    # Do not freeze regions whose initial seed already exceeds freeze_max_area_px
                    if max_area_h > 0 and box_area_h > max_area_h:
                        self.freeze_area_cap_skips += 1
                        continue
                    reg = {
                        "cx": cx_h,
                        "cy": cy_h,
                        "box": box_h,
                        "seed_box": box_h,
                        "seed_area": box_area_h,
                        "frozen_frames": 1,
                        "missed": 0,
                        "expired": False,
                    }
                    self._freeze_regions.append(reg)
                    used_reg.add(len(self._freeze_regions) - 1)
                    freeze_target_box = box_h
                else:
                    reg = self._freeze_regions[best_idx]
                    reg["missed"] = 0
                    reg["frozen_frames"] += 1
                    used_reg.add(best_idx)
                    exceeds_growth = max_growth > 0.0 and box_area_h > int(reg["seed_area"] * max_growth)
                    exceeds_abs = max_area_h > 0 and box_area_h > max_area_h
                    if exceeds_growth or exceeds_abs:
                        # Clamp freeze footprint to original seed_box so adjacent shadows are absorbed by MOG2
                        self.freeze_growth_cap_clamps += 1
                        freeze_target_box = reg["seed_box"]
                    else:
                        reg["cx"], reg["cy"], reg["box"] = cx_h, cy_h, box_h
                        freeze_target_box = box_h

                if ttl > 0 and reg["frozen_frames"] > ttl:
                    if not reg["expired"]:
                        reg["expired"] = True
                        self.freeze_ttl_expirations += 1
                        sb = reg["seed_box"]
                        self.last_expired_freeze_boxes_full.append((
                            int(round(sb[0] * scale_x)),
                            int(round(sb[1] * scale_y)),
                            max(1, int(round((sb[2] - sb[0]) * scale_x))),
                            max(1, int(round((sb[3] - sb[1]) * scale_y))),
                        ))
                if not reg["expired"]:
                    eligible_freeze_boxes.append(freeze_target_box)

            self._freeze_regions = [r for r in self._freeze_regions if r["missed"] <= 8]

            if eligible_freeze_boxes:
                bg_img = self._mog2.getBackgroundImage()
                if bg_img is not None:
                    upd = gray_half.copy()
                    for x0h, y0h, x1h, y1h in eligible_freeze_boxes:
                        px0, py0 = max(0, x0h - 2), max(0, y0h - 2)
                        px1, py1 = min(mw, x1h + 2), min(mh, y1h + 2)
                        upd[py0:py1, px0:px1] = bg_img[py0:py1, px0:px1]
                    self._mog2.apply(upd)
                else:
                    self._mog2.apply(gray_half)
            else:
                self._mog2.apply(gray_half)
            self._active_boxes_half = eligible_freeze_boxes

        bgsub_ms = (time.perf_counter_ns() - tb0) / 1e6
        if not rois:
            return NightFrameResult(
                timestamp_ms=int(timestamp_ms),
                is_warmup=False,
                rois_raw=rois_raw,
                rois_evaluated=0,
                prefilter_drops=drops,
                optic_evals=[],
                slm_dispatches=[],
                ray_solution=None,
                bgsub_ms=bgsub_ms,
                motor_us=0.0,
            )

        tm0 = time.perf_counter_ns()
        optic_evals: List[NightRoiEval] = []
        track_inputs: List[Tuple[Tuple[int, int, int, int], str, int, int, float, int]] = []
        frame_area = float(max(1, fw * fh))

        for bbox, crop, area in rois:
            res, _ = self._engine.eval_unified(crop, bank="optic")
            d1 = int(res.dist_l1)
            margin = float(res.margin_1_2) / 4096.0
            sdist = int(res.structural_dist)
            cid = int(res.top1_class_id)
            hw = float(bbox[3]) / max(1.0, float(bbox[2]))
            cand = {
                "candidate_id": 0,
                "area_ratio": float(area) / frame_area,
                "contrast_score": 1.0,
                "margin_1_2": margin,
                "top_3": [{"class": f"posture_{cid}", "dist_l1": d1}],
            }
            rx = self._cortex._evaluate_reflex_primary(cand, time.perf_counter())
            raw_verdict = rx["verdict"] if rx is not None else "GRAY_ZONE_SLM"
            hardened_verdict = raw_verdict
            if raw_verdict == "FAST_IDENTIFIED":
                if sdist > self.cfg.optic_max_structural_dist or hw < self.cfg.optic_min_hw:
                    hardened_verdict = "GRAY_ZONE_SLM"

            feet_xy = (int(bbox[0]) + (int(bbox[2]) >> 1), int(bbox[1]) + int(bbox[3]))
            optic_evals.append(
                NightRoiEval(
                    bbox=bbox,
                    area=area,
                    class_id=cid,
                    dist_l1=d1,
                    margin_1_2=margin,
                    structural_dist=sdist,
                    hw_ratio=hw,
                    raw_verdict=raw_verdict,
                    hardened_verdict=hardened_verdict,
                    feet_xy=feet_xy,
                    bbox_h_px=int(bbox[3]),
                )
            )
            fill = float(area) / max(1.0, float(bbox[2] * bbox[3]))
            track_inputs.append((bbox, hardened_verdict, cid, d1, margin, area, sdist, hw, fill))

        slm_dispatches = self.slm_gate.update(track_inputs, self._frame_counter)
        ray_sol = self.ray_solver.solve_frame(
            [(b, c) for b, c, _ in rois],
            (fw, fh),
            int(timestamp_ms),
        )
        motor_us = (time.perf_counter_ns() - tm0) / 1e3

        return NightFrameResult(
            timestamp_ms=int(timestamp_ms),
            is_warmup=False,
            rois_raw=rois_raw,
            rois_evaluated=len(rois),
            prefilter_drops=drops,
            optic_evals=optic_evals,
            slm_dispatches=slm_dispatches,
            ray_solution=ray_sol,
            bgsub_ms=bgsub_ms,
            motor_us=motor_us,
        )
