#!/usr/bin/env python3
"""
optic_nerve.temporal_tracker — Lightweight centroid + bbox-IoU temporal tracker
with inverse-distance weighted majority voting (window N=7) and a once-per-track
reflex / optional SLM event gate.
"""
from __future__ import annotations

import math
import statistics
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from optic_nerve._geo60_ffi import PruneMode

from optic_nerve.event_emitter import EventEmitter
from optic_nerve.geo60_adapter import (
    DEFAULT_MAX_TOPK_ENTROPY,
    DEFAULT_MIN_CONFIDENCE,
    DIST_LOW_SIGNAL_MIN,
    UNCLASSIFIED_LABEL,
    UNKNOWN_LABEL,
    dist_l1_to_confidence,
)
from optic_nerve.slm_cortex import (
    DIST_REJECT_MIN,
    DIST_STRONG_MAX,
    MARGIN_AMBIGUOUS_MAX,
    MARGIN_STRONG_MIN,
    OllamaSLMCortex,
)

ENTROPY_SPIKE_ENTER = 0.70
ENTROPY_SPIKE_EXIT = 0.45
DEFAULT_HFOV_DEG = 70.0
MORPH_GATE_ACCEPT_MAX = 220
MORPH_GATE_REJECT_MIN = 300


def project_bbox_to_ray(
    bbox: Tuple[float, float, float, float],
    *,
    hfov_deg: float = DEFAULT_HFOV_DEG,
    frame_width: int = 640,
    frame_height: int = 480,
) -> Tuple[float, float]:
    """
    Pinhole optical ray projection from a normalized bounding box `(x, y, w, h)`.
    Returns `(ray_azimuth_deg, ray_elevation_deg)`:
      - `ray_azimuth_deg`   > 0 to the right of optical center (`cx > 0.5`)
      - `ray_elevation_deg` > 0 above optical center (`cy < 0.5`)
    """
    cx = float(bbox[0]) + 0.5 * float(bbox[2])
    cy = float(bbox[1]) + 0.5 * float(bbox[3])
    hfov = max(1.0, min(179.0, float(hfov_deg)))
    w = max(1, int(frame_width))
    h = max(1, int(frame_height))

    tan_half_h = math.tan(math.radians(hfov / 2.0))
    vfov_deg = 2.0 * math.degrees(math.atan(tan_half_h * (float(h) / float(w))))
    tan_half_v = math.tan(math.radians(vfov_deg / 2.0))

    az_deg = math.degrees(math.atan((cx - 0.5) * 2.0 * tan_half_h))
    el_deg = math.degrees(math.atan((0.5 - cy) * 2.0 * tan_half_v))
    return round(az_deg, 4), round(el_deg, 4)


def compute_label_shannon_entropy(labels: List[str] | Deque[str]) -> float:
    """
    Compute normalized Shannon entropy H_track in [0.0, 1.0] over a sliding window
    of track labels (N=7): H = -sum(p_k * ln(p_k)) / ln(K).
    Returns 0.0 when all labels agree (K <= 1).
    """
    n = len(labels)
    if n <= 1:
        return 0.0
    counts: Dict[str, int] = {}
    for lbl in labels:
        counts[lbl] = counts.get(lbl, 0) + 1
    k = len(counts)
    if k <= 1:
        return 0.0
    h = 0.0
    inv_n = 1.0 / float(n)
    for c in counts.values():
        p = c * inv_n
        if p > 1e-12:
            h -= p * math.log(p)
    return round(max(0.0, min(1.0, h / math.log(float(k)))), 4)


def _bbox_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return (inter / union) if union > 1e-9 else 0.0


def _centroid_dist(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    return math.hypot((a[0] + 0.5 * a[2]) - (b[0] + 0.5 * b[2]), (a[1] + 0.5 * a[3]) - (b[1] + 0.5 * b[3]))


@dataclass
class TrackState:
    track_id: int
    bbox: Tuple[float, float, float, float]
    first_frame: int
    last_frame: int
    age: int = 1
    missed: int = 0
    window_size: int = 7
    history: Deque[Dict[str, Any]] = field(default_factory=deque)
    last_raw_label: Optional[str] = None
    last_stable_label: Optional[str] = None
    raw_transitions: int = 0
    raw_switches: int = 0
    stable_transitions: int = 0
    stable_switches: int = 0
    event_resolved: bool = False
    event_verdict: str = "PENDING"
    event_provider: str = "pending"
    event_label: str = "unknown"
    event_frame: Optional[int] = None
    event_slm_ms: float = 0.0
    event_reasoning: str = ""
    total_detections: int = 0
    last_emitted_class: Optional[str] = None
    last_emitted_tier: Optional[str] = None
    first_bbox: Optional[Tuple[float, float, float, float]] = None
    max_travel_dist: float = 0.0
    net_displacement: float = 0.0
    static_low_motion_frames: int = 0
    is_ghost: bool = False
    locked_label: Optional[str] = None
    vote_counts: Dict[str, int] = field(default_factory=dict)
    last_encoded_frame: int = -10**9
    last_dist_l1: int = -1
    last_confidence: float = 0.0
    raw_label_window: Deque[str] = field(default_factory=deque)
    track_entropy: float = 0.0
    entropy_hold: bool = False
    held_label: Optional[str] = None
    ray_azimuth_deg: float = 0.0
    ray_elevation_deg: float = 0.0
    angular_vel_deg_s: Tuple[float, float] = (0.0, 0.0)
    _has_ray: bool = False
    vx: float = 0.0
    vy: float = 0.0
    last_bytecode: Optional[np.ndarray] = None
    last_mask_256: Optional[np.ndarray] = None
    last_morph_score: Optional[int] = None
    slm_pending: bool = False

    def __post_init__(self) -> None:
        if self.first_bbox is None:
            self.first_bbox = tuple(self.bbox)  # type: ignore[assignment]

    def predicted_bbox(self, frame_idx: int) -> Tuple[float, float, float, float]:
        """Linearly extrapolate normalized bbox center using tracked velocity."""
        dt = max(1, min(4, int(frame_idx) - int(self.last_frame)))
        x, y, w, h = self.bbox
        return (x + self.vx * dt, y + self.vy * dt, w, h)

    def update_ray_kinematics(
        self,
        frame_idx: int,
        prev_frame_idx: Optional[int],
        *,
        hfov_deg: float = DEFAULT_HFOV_DEG,
        frame_width: int = 640,
        frame_height: int = 480,
        fps: float = 10.0,
        dt_s: Optional[float] = None,
    ) -> Tuple[float, float, Tuple[float, float]]:
        """Update pinhole ray angles and angular velocity (deg/s) for this track."""
        az, el = project_bbox_to_ray(
            self.bbox,
            hfov_deg=hfov_deg,
            frame_width=frame_width,
            frame_height=frame_height,
        )
        if not self._has_ray or prev_frame_idx is None:
            vel = (0.0, 0.0)
            self._has_ray = True
        else:
            dt = float(dt_s) if (dt_s is not None and dt_s > 0.0) else (max(1, frame_idx - prev_frame_idx) / max(1e-6, float(fps)))
            vel = (
                round((az - self.ray_azimuth_deg) / dt, 4),
                round((el - self.ray_elevation_deg) / dt, 4),
            )
        self.ray_azimuth_deg = az
        self.ray_elevation_deg = el
        self.angular_vel_deg_s = vel
        return az, el, vel

    def add_observation(
        self,
        frame_idx: int,
        obs: Dict[str, Any],
        *,
        lock_votes: int = 3,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        max_topk_entropy: float = DEFAULT_MAX_TOPK_ENTROPY,
    ) -> Tuple[str, str]:
        prev_bbox = self.bbox
        prev_frame = self.last_frame
        self.bbox = tuple(obs["bbox"])  # type: ignore[assignment]
        self.last_frame = frame_idx
        self.missed = 0
        self.total_detections += 1

        if self.total_detections >= 2 and frame_idx > prev_frame:
            dt_f = float(frame_idx - prev_frame)
            if dt_f <= 4.0:
                pcx = prev_bbox[0] + 0.5 * prev_bbox[2]
                pcy = prev_bbox[1] + 0.5 * prev_bbox[3]
                ccx = self.bbox[0] + 0.5 * self.bbox[2]
                ccy = self.bbox[1] + 0.5 * self.bbox[3]
                inst_vx = (ccx - pcx) / dt_f
                inst_vy = (ccy - pcy) / dt_f
                if self.total_detections == 2:
                    self.vx = inst_vx
                    self.vy = inst_vy
                else:
                    self.vx = 0.65 * inst_vx + 0.35 * self.vx
                    self.vy = 0.65 * inst_vy + 0.35 * self.vy

        m256_raw = obs.get("mask_256")
        if m256_raw is not None:
            self.last_mask_256 = m256_raw

        bc_raw = obs.get("bytecode_128")
        if bc_raw is not None:
            self.last_bytecode = np.asarray(bc_raw, dtype=np.uint8).ravel()[:128].copy()

        skipped = bool(obs.get("classification_skipped", False))
        if skipped and self.locked_label is not None:
            # Classification intentionally skipped on locked track; keep stable label intact
            return self.locked_label, self.locked_label

        self.last_encoded_frame = frame_idx
        top3 = obs.get("top_3", [])
        d1 = int(top3[0]["dist_l1"]) if top3 else -1
        conf = float(obs["confidence"]) if "confidence" in obs and obs["confidence"] is not None else dist_l1_to_confidence(d1)
        topk_ent = float(obs["topk_entropy"]) if "topk_entropy" in obs and obs["topk_entropy"] is not None else 0.0
        self.last_dist_l1 = d1
        self.last_confidence = conf

        explicit_lbl = obs.get("label")
        below_gate = (
            bool(obs.get("below_min_confidence", False))
            or bool(obs.get("above_max_entropy", False))
            or (d1 >= 0 and conf < float(min_confidence))
            or (topk_ent > float(max_topk_entropy))
        )
        if below_gate or explicit_lbl == UNKNOWN_LABEL:
            raw_top1 = UNKNOWN_LABEL
        elif explicit_lbl == UNCLASSIFIED_LABEL:
            raw_top1 = UNCLASSIFIED_LABEL
        elif top3:
            raw_top1 = str(top3[0]["class"])
        else:
            raw_top1 = UNKNOWN_LABEL

        # Temporal Track Entropy (H_track over sliding window N=window_size)
        if raw_top1 != UNCLASSIFIED_LABEL:
            self.raw_label_window.append(raw_top1)
            while len(self.raw_label_window) > self.window_size:
                self.raw_label_window.popleft()
            self.track_entropy = compute_label_shannon_entropy(self.raw_label_window)

            if not self.entropy_hold:
                if len(self.raw_label_window) >= 3 and self.track_entropy > ENTROPY_SPIKE_ENTER:
                    self.entropy_hold = True
                    self.held_label = (
                        self.locked_label
                        or self.last_stable_label
                        or self.compute_stable_label(min_confidence=min_confidence)
                    )
            else:
                if self.track_entropy < ENTROPY_SPIKE_EXIT:
                    self.entropy_hold = False
                    self.held_label = None

        if not below_gate and raw_top1 not in (UNKNOWN_LABEL, UNCLASSIFIED_LABEL, ""):
            if "bytecode_128" in obs or "mask_256" in obs:
                obs_hist = {k: v for k, v in obs.items() if k not in ("bytecode_128", "mask_256")}
            else:
                obs_hist = obs
            self.history.append(obs_hist)
            while len(self.history) > self.window_size:
                self.history.popleft()
            if self.locked_label is None and not self.entropy_hold:
                self.vote_counts[raw_top1] = self.vote_counts.get(raw_top1, 0) + 1
                if lock_votes > 0 and self.vote_counts[raw_top1] >= lock_votes:
                    self.locked_label = raw_top1

        if raw_top1 == UNCLASSIFIED_LABEL:
            stable_label = UNCLASSIFIED_LABEL
        elif self.entropy_hold and self.held_label is not None:
            stable_label = self.held_label
        else:
            stable_label = self.locked_label if self.locked_label is not None else self.compute_stable_label(min_confidence=min_confidence)

        if self.last_raw_label is not None:
            self.raw_transitions += 1
            if raw_top1 != self.last_raw_label:
                self.raw_switches += 1
        self.last_raw_label = raw_top1

        if self.last_stable_label is not None:
            self.stable_transitions += 1
            if stable_label != self.last_stable_label:
                self.stable_switches += 1
        self.last_stable_label = stable_label
        return raw_top1, stable_label

    def compute_stable_label(self, min_confidence: float = 0.0) -> str:
        if self.locked_label is not None:
            return self.locked_label
        weights: Dict[str, float] = {}
        for h in self.history:
            top3 = h.get("top_3", [])
            if not top3:
                continue
            cls = str(top3[0]["class"])
            if cls in (UNKNOWN_LABEL, UNCLASSIFIED_LABEL, ""):
                continue
            d1_int = int(top3[0]["dist_l1"])
            conf = float(h["confidence"]) if "confidence" in h and h["confidence"] is not None else dist_l1_to_confidence(d1_int)
            if h.get("below_min_confidence") or (d1_int >= 0 and conf < float(min_confidence)):
                continue
            d1 = max(25.0, float(d1_int))
            weights[cls] = weights.get(cls, 0.0) + (250.0 / d1)
        return max(weights.items(), key=lambda kv: kv[1])[0] if weights else UNKNOWN_LABEL

    def summary_dict(self) -> Dict[str, Any]:
        dists = [int(h["top_3"][0]["dist_l1"]) for h in self.history if h.get("top_3")]
        margins = [float(h.get("margin_1_2", 0.0)) for h in self.history]
        return {
            "track_id": self.track_id,
            "first_frame": self.first_frame,
            "last_frame": self.last_frame,
            "age_frames": self.age,
            "stable_label": self.locked_label or self.last_stable_label or UNKNOWN_LABEL,
            "locked_label": self.locked_label,
            "median_dist_l1": round(statistics.median(dists), 1) if dists else -1,
            "median_margin": round(statistics.median(margins), 4) if margins else 0.0,
            "raw_switches": self.raw_switches,
            "stable_switches": self.stable_switches,
            "event_verdict": self.event_verdict,
            "event_provider": self.event_provider,
            "event_slm_ms": round(self.event_slm_ms, 2),
            "is_ghost": self.is_ghost,
        }


class TemporalTracker:
    def __init__(
        self,
        window_size: int = 7,
        mature_frames: int = 5,
        max_missed: int = 6,
        max_centroid_dist: float = 0.14,
        min_iou_or_dist_ok: float = 0.05,
        tracking_only: bool = False,
        ghost_static_frames: int = 16,
        ghost_disp_thresh: float = 0.015,
        ghost_motion_thresh: float = 2.0,
        ghost_travel_thresh: float = 0.05,
        sway_static_frames: int = 22,
        sway_max_travel_thresh: float = 0.028,
        lock_votes: int = 3,
        recheck_interval: int = 12,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        max_topk_entropy: float = DEFAULT_MAX_TOPK_ENTROPY,
        hfov_deg: float = DEFAULT_HFOV_DEG,
        frame_width: int = 640,
        frame_height: int = 480,
        fps: float = 10.0,
        max_finished_tracks: int = 256,
        geo60_engine: Optional[Any] = None,
    ) -> None:
        self.window_size = window_size
        self.mature_frames = mature_frames
        self.max_missed = max_missed
        self.max_centroid_dist = max_centroid_dist
        self.min_iou_or_dist_ok = min_iou_or_dist_ok
        self.tracking_only = bool(tracking_only)
        self.ghost_static_frames = max(0, int(ghost_static_frames))
        self.ghost_disp_thresh = float(ghost_disp_thresh)
        self.ghost_motion_thresh = float(ghost_motion_thresh)
        self.ghost_travel_thresh = float(ghost_travel_thresh)
        self.sway_static_frames = max(0, int(sway_static_frames))
        self.sway_max_travel_thresh = float(sway_max_travel_thresh)
        self.lock_votes = max(0, int(lock_votes))
        self.recheck_interval = max(1, int(recheck_interval))
        self.min_confidence = max(0.0, min(1.0, float(min_confidence)))
        self.max_topk_entropy = max(0.0, min(1.0, float(max_topk_entropy)))
        self.hfov_deg = max(1.0, min(179.0, float(hfov_deg)))
        self.frame_width = max(1, int(frame_width))
        self.frame_height = max(1, int(frame_height))
        self.fps = max(1e-3, float(fps))
        self.max_finished_tracks = max(1, int(max_finished_tracks))
        self.geo60_engine = geo60_engine
        self._next_id = 1
        self.active_tracks: Dict[int, TrackState] = {}
        self.finished_tracks: Deque[TrackState] = deque(maxlen=self.max_finished_tracks)
        self._retired_tracks_total = 0
        self._retired_matured_total = 0
        self._retired_raw_switches = 0
        self._retired_raw_transitions = 0
        self._retired_stable_switches = 0
        self._retired_stable_transitions = 0
        self._retired_locked_total = 0
        self.slm_calls_total = 0
        self.slm_ms_total = 0.0
        self.ghosts_expired_total = 0
        self.sway_ghosts_expired_total = 0
        self.ghost_bboxes_this_frame: List[Tuple[float, float, float, float]] = []

    def _retire_track(self, tid: int) -> TrackState:
        tr = self.active_tracks.pop(tid)
        tr.last_mask_256 = None
        self._retired_tracks_total += 1
        if tr.age >= self.mature_frames:
            self._retired_matured_total += 1
        self._retired_raw_switches += tr.raw_switches
        self._retired_raw_transitions += tr.raw_transitions
        self._retired_stable_switches += tr.stable_switches
        self._retired_stable_transitions += tr.stable_transitions
        if tr.locked_label is not None:
            self._retired_locked_total += 1
        self.finished_tracks.append(tr)
        return tr

    def _appearance_distance_128(self, a: np.ndarray, b: np.ndarray) -> int:
        if self.geo60_engine is not None:
            return int(self.geo60_engine.distance_128(a, b, PruneMode.OFF))
        return int(np.abs(a.astype(np.int16) - b.astype(np.int16)).sum())

    def should_classify_bbox(
        self,
        frame_idx: int,
        bbox: Tuple[float, float, float, float],
    ) -> Tuple[bool, Optional[TrackState]]:
        """
        Lightweight geometry pre-check before invoking Geo60-128B encoder.
        Returns `(needs_encode, matched_track)`.
        Never skips encoding when >=2 active tracks are within crossing proximity
        so 128B appearance tie-breaking has fresh descriptors during crossings.
        """
        best_score = -1.0
        best_tr: Optional[TrackState] = None
        nearby_tracks = 0
        prox_limit = 1.6 * self.max_centroid_dist
        for tr in self.active_tracks.values():
            pred = tr.predicted_bbox(frame_idx)
            cdist = min(_centroid_dist(pred, bbox), _centroid_dist(tr.bbox, bbox))
            iou = max(_bbox_iou(pred, bbox), _bbox_iou(tr.bbox, bbox))
            if cdist <= prox_limit or iou >= self.min_iou_or_dist_ok:
                nearby_tracks += 1
            if cdist <= self.max_centroid_dist or iou >= self.min_iou_or_dist_ok:
                score = (2.0 * iou) + max(0.0, 1.0 - cdist / self.max_centroid_dist)
                if score > best_score:
                    best_score = score
                    best_tr = tr

        if (
            nearby_tracks < 2
            and best_tr is not None
            and not self.tracking_only
            and best_tr.locked_label is not None
            and (frame_idx - best_tr.last_encoded_frame) < self.recheck_interval
        ):
            return False, best_tr
        return True, best_tr

    def protected_bboxes(self) -> List[Tuple[float, float, float, float]]:
        """
        Return bboxes of active tracks that represent real moving or paused
        foreground objects (excluding static/swaying ghost candidates) so the
        background model does not absorb them while they pause.
        """
        half_ghost = max(4, self.ghost_static_frames // 2) if self.ghost_static_frames > 0 else 999999
        half_sway = max(6, self.sway_static_frames // 2) if self.sway_static_frames > 0 else 999999
        return [
            tr.bbox
            for tr in self.active_tracks.values()
            if not tr.is_ghost
            and (
                tr.max_travel_dist >= self.ghost_travel_thresh
                or (
                    tr.static_low_motion_frames < half_ghost
                    and (tr.age < half_sway or tr.max_travel_dist >= self.sway_max_travel_thresh)
                )
            )
        ]

    def _apply_async_slm_results(
        self,
        frame_idx: int,
        cortex: Optional[OllamaSLMCortex],
        emitter: Optional[EventEmitter],
    ) -> None:
        if cortex is None or not hasattr(cortex, "poll_completed"):
            return
        mode_tag = "tracking_only" if self.tracking_only else None
        for item in cortex.poll_completed():
            tid = int(item.get("track_id", -1))
            tr = self.active_tracks.get(tid)
            if tr is None or tr.is_ghost:
                continue
            slm_res = item.get("result", {})
            tr.slm_pending = False
            tr.event_resolved = True
            tr.event_frame = frame_idx
            tr.event_verdict = str(slm_res.get("verdict", "AMBIGUOUS"))
            tr.event_provider = str(slm_res.get("provider", "unknown"))
            tr.event_slm_ms = float(slm_res.get("latency_ms", 0.0))
            tr.event_reasoning = str(slm_res.get("reasoning", ""))

            scene_objs = slm_res.get("scene_objects") or []
            if scene_objs and isinstance(scene_objs[0], dict) and scene_objs[0].get("label"):
                slm_label = str(scene_objs[0]["label"])
                tr.event_label = slm_label
            else:
                slm_label = tr.last_stable_label or tr.event_label or UNKNOWN_LABEL
                tr.event_label = slm_label

            if slm_res.get("slm_attempted", False):
                self.slm_calls_total += 1
                self.slm_ms_total += tr.event_slm_ms

            if emitter is not None and not tr.entropy_hold and not self.tracking_only:
                if tr.event_label != tr.last_emitted_class or tr.event_verdict != tr.last_emitted_tier:
                    slm_used = tr.event_provider.startswith("ollama:")
                    emitter.emit_track_classified(
                        frame_idx=frame_idx,
                        track_id=tid,
                        cls=tr.event_label,
                        confidence_tier=tr.event_verdict,
                        dist_l1=tr.last_dist_l1,
                        geo60_margin=float(tr.history[-1].get("margin_1_2", 0.0)) if tr.history else 0.0,
                        bbox=tr.bbox,
                        slm_invoked=bool(slm_used),
                        latency_ms=tr.event_slm_ms,
                        confidence=tr.last_confidence,
                        mode=mode_tag,
                        ray_azimuth_deg=tr.ray_azimuth_deg,
                        ray_elevation_deg=tr.ray_elevation_deg,
                        angular_vel_deg_s=tr.angular_vel_deg_s,
                        entropy_spike=False,
                    )
                    tr.last_emitted_class = tr.event_label
                    tr.last_emitted_tier = tr.event_verdict

    def update(
        self,
        frame_idx: int,
        detections: List[Dict[str, Any]],
        cortex: Optional[OllamaSLMCortex] = None,
        emitter: Optional[EventEmitter] = None,
        vision_ms: float = 0.0,
        dt_s: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        self._apply_async_slm_results(frame_idx, cortex, emitter)
        self.ghost_bboxes_this_frame = []
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        pairs: List[Tuple[float, int, int]] = []

        use_appearance = len(self.active_tracks) >= 2 or len(detections) >= 2
        for tid, tr in self.active_tracks.items():
            pred_bbox = tr.predicted_bbox(frame_idx)
            for di, det in enumerate(detections):
                dbbox = tuple(det["bbox"])
                cdist_pred = _centroid_dist(pred_bbox, dbbox)  # type: ignore[arg-type]
                iou_pred = _bbox_iou(pred_bbox, dbbox)  # type: ignore[arg-type]
                cdist_raw = _centroid_dist(tr.bbox, dbbox)  # type: ignore[arg-type]
                iou_raw = _bbox_iou(tr.bbox, dbbox)  # type: ignore[arg-type]
                if (
                    cdist_pred <= self.max_centroid_dist
                    or cdist_raw <= self.max_centroid_dist
                    or iou_pred >= self.min_iou_or_dist_ok
                    or iou_raw >= self.min_iou_or_dist_ok
                ):
                    score = (2.0 * iou_pred) + max(0.0, 1.0 - cdist_pred / self.max_centroid_dist)
                    det_bc = det.get("bytecode_128")
                    if use_appearance and tr.last_bytecode is not None and det_bc is not None:
                        bc_arr = np.asarray(det_bc, dtype=np.uint8).ravel()[:128]
                        d_app = self._appearance_distance_128(tr.last_bytecode, bc_arr)
                        score += max(-1.2, min(1.2, (550.0 - float(d_app)) / 450.0))
                    pairs.append((score, tid, di))

        pairs.sort(key=lambda t: t[0], reverse=True)
        assignments: List[Tuple[int, int]] = []
        for _score, tid, di in pairs:
            if tid not in matched_tracks and di not in matched_dets:
                matched_tracks.add(tid)
                matched_dets.add(di)
                assignments.append((tid, di))

        frame_outputs: List[Dict[str, Any]] = []
        mode_tag = "tracking_only" if self.tracking_only else None
        for tid, di in assignments:
            tr = self.active_tracks[tid]
            prev_bbox = tr.bbox
            prev_frame_idx = tr.last_frame
            prev_entropy_hold = tr.entropy_hold
            tr.age += 1
            raw_lbl, stable_lbl = tr.add_observation(
                frame_idx,
                detections[di],
                lock_votes=0 if self.tracking_only else self.lock_votes,
                min_confidence=0.0 if self.tracking_only else self.min_confidence,
                max_topk_entropy=1.0 if self.tracking_only else self.max_topk_entropy,
            )
            tr.update_ray_kinematics(
                frame_idx,
                prev_frame_idx,
                hfov_deg=self.hfov_deg,
                frame_width=self.frame_width,
                frame_height=self.frame_height,
                fps=self.fps,
                dt_s=dt_s,
            )
            is_spike = bool(tr.entropy_hold or tr.track_entropy > ENTROPY_SPIKE_ENTER)

            # Net-translation & inter-frame delta anti-ghost checks:
            # 1) GHOST_EXPIRED: static newly uncovered region with near-zero internal motion
            # 2) STATIC_SWAY_GHOST: oscillating foliage/grass with high motion_energy but zero net translation
            step_disp = _centroid_dist(prev_bbox, tr.bbox)
            travel_dist = _centroid_dist(tr.first_bbox or prev_bbox, tr.bbox)
            tr.net_displacement = travel_dist
            if travel_dist > tr.max_travel_dist:
                tr.max_travel_dist = travel_dist

            ghost_verdict: Optional[str] = None
            motion_energy_raw = detections[di].get("motion_energy")
            if motion_energy_raw is not None and self.ghost_static_frames > 0:
                m_energy = float(motion_energy_raw)
                if step_disp < self.ghost_disp_thresh and m_energy < self.ghost_motion_thresh:
                    tr.static_low_motion_frames += 1
                else:
                    tr.static_low_motion_frames = 0

                if (
                    tr.max_travel_dist < self.ghost_travel_thresh
                    and tr.static_low_motion_frames >= self.ghost_static_frames
                ):
                    ghost_verdict = "GHOST_EXPIRED"

            if (
                ghost_verdict is None
                and self.sway_static_frames > 0
                and tr.age >= self.sway_static_frames
                and tr.max_travel_dist < self.sway_max_travel_thresh
                and tr.net_displacement < self.sway_max_travel_thresh
            ):
                ghost_verdict = "STATIC_SWAY_GHOST"

            if ghost_verdict is not None:
                tr.is_ghost = True
                tr.event_verdict = ghost_verdict
                expired_ghost = self._retire_track(tid)
                self.ghosts_expired_total += 1
                if ghost_verdict == "STATIC_SWAY_GHOST":
                    self.sway_ghosts_expired_total += 1
                self.ghost_bboxes_this_frame.append(expired_ghost.bbox)
                if emitter is not None:
                    emitter.emit_track_lost(
                        frame_idx=frame_idx,
                        track_id=expired_ghost.track_id,
                        final_class="unclassified" if self.tracking_only else (expired_ghost.locked_label or expired_ghost.last_stable_label or UNKNOWN_LABEL),
                        duration_frames=max(1, expired_ghost.last_frame - expired_ghost.first_frame + 1),
                        total_detections=expired_ghost.total_detections,
                        mode=mode_tag,
                        ray_azimuth_deg=expired_ghost.ray_azimuth_deg,
                        ray_elevation_deg=expired_ghost.ray_elevation_deg,
                        angular_vel_deg_s=expired_ghost.angular_vel_deg_s,
                        entropy_spike=is_spike,
                    )
                frame_outputs.append({
                    "track_id": tid,
                    "age": tr.age,
                    "raw_label": "unclassified" if self.tracking_only else raw_lbl,
                    "stable_label": "unclassified" if self.tracking_only else stable_lbl,
                    "locked_label": tr.locked_label,
                    "track_entropy": tr.track_entropy,
                    "entropy_hold": tr.entropy_hold,
                    "entropy_spike": is_spike,
                    "ray_azimuth_deg": tr.ray_azimuth_deg,
                    "ray_elevation_deg": tr.ray_elevation_deg,
                    "angular_vel_deg_s": list(tr.angular_vel_deg_s),
                    "event_verdict": tr.event_verdict,
                    "bbox": tr.bbox,
                    "is_ghost": True,
                })
                continue

            if self.tracking_only:
                raw_lbl = UNCLASSIFIED_LABEL
                stable_lbl = UNCLASSIFIED_LABEL
                tr.last_raw_label = UNCLASSIFIED_LABEL
                tr.last_stable_label = UNCLASSIFIED_LABEL
                tr.locked_label = None
            just_resolved = self._maybe_resolve_track_event(tr, frame_idx, cortex)
            if tr.event_verdict == "MORPH_REJECTED":
                stable_lbl = UNKNOWN_LABEL
            just_entered_spike = (not prev_entropy_hold) and tr.entropy_hold and (not self.tracking_only)
            if emitter is not None and just_entered_spike:
                cur_d1 = int(detections[di]["top_3"][0]["dist_l1"]) if detections[di].get("top_3") else tr.last_dist_l1
                cur_m = float(detections[di].get("margin_1_2", 0.0))
                conf_override = float(detections[di].get("confidence", tr.last_confidence))
                emitter.emit_track_classified(
                    frame_idx=frame_idx,
                    track_id=tid,
                    cls=stable_lbl,
                    confidence_tier="ENTROPY_SPIKE",
                    dist_l1=cur_d1,
                    geo60_margin=cur_m,
                    bbox=tr.bbox,
                    slm_invoked=False,
                    latency_ms=vision_ms,
                    confidence=conf_override,
                    mode=mode_tag,
                    ray_azimuth_deg=tr.ray_azimuth_deg,
                    ray_elevation_deg=tr.ray_elevation_deg,
                    angular_vel_deg_s=tr.angular_vel_deg_s,
                    entropy_spike=True,
                )
                tr.last_emitted_class = stable_lbl
                tr.last_emitted_tier = "ENTROPY_SPIKE"
            elif emitter is not None and tr.event_resolved and not tr.entropy_hold:
                if self.tracking_only:
                    cur_d1 = -1
                    cur_m = 0.0
                    cur_tier = "TRACKING_ONLY"
                    conf_override = 0.0
                else:
                    cur_d1 = int(detections[di]["top_3"][0]["dist_l1"]) if detections[di].get("top_3") else tr.last_dist_l1
                    cur_m = float(detections[di].get("margin_1_2", 0.0))
                    emit_cls = tr.event_label if tr.event_verdict in ("MORPH_CONFIRMED", "MORPH_REJECTED") else stable_lbl
                    if tr.event_verdict == "MORPH_REJECTED":
                        cur_tier = "MORPH_REJECTED"
                    elif cur_d1 > DIST_LOW_SIGNAL_MIN or emit_cls == UNKNOWN_LABEL:
                        cur_tier = "LOW_SIGNAL"
                    else:
                        cur_tier = tr.event_verdict
                    conf_override = float(detections[di].get("confidence", tr.last_confidence))
                else_emit_cls = UNCLASSIFIED_LABEL if self.tracking_only else emit_cls
                if just_resolved or else_emit_cls != tr.last_emitted_class or cur_tier != tr.last_emitted_tier:
                    slm_used = (not self.tracking_only) and tr.event_provider.startswith("ollama:")
                    lat = (tr.event_slm_ms + vision_ms) if (just_resolved and slm_used) else vision_ms
                    emitter.emit_track_classified(
                        frame_idx=frame_idx,
                        track_id=tid,
                        cls=else_emit_cls,
                        confidence_tier=cur_tier,
                        dist_l1=cur_d1,
                        geo60_margin=cur_m,
                        bbox=tr.bbox,
                        slm_invoked=bool(just_resolved and slm_used),
                        latency_ms=lat,
                        confidence=conf_override,
                        mode=mode_tag,
                        ray_azimuth_deg=tr.ray_azimuth_deg,
                        ray_elevation_deg=tr.ray_elevation_deg,
                        angular_vel_deg_s=tr.angular_vel_deg_s,
                        entropy_spike=False,
                    )
                    tr.last_emitted_class = else_emit_cls
                    tr.last_emitted_tier = cur_tier
            frame_outputs.append({
                "track_id": tid,
                "age": tr.age,
                "raw_label": raw_lbl,
                "stable_label": stable_lbl,
                "locked_label": tr.locked_label,
                "track_entropy": tr.track_entropy,
                "entropy_hold": tr.entropy_hold,
                "entropy_spike": is_spike,
                "ray_azimuth_deg": tr.ray_azimuth_deg,
                "ray_elevation_deg": tr.ray_elevation_deg,
                "angular_vel_deg_s": list(tr.angular_vel_deg_s),
                "event_verdict": "ENTROPY_SPIKE" if tr.entropy_hold else tr.event_verdict,
                "bbox": tr.bbox,
                "is_ghost": False,
            })

        for di, det in enumerate(detections):
            if di in matched_dets:
                continue
            tid = self._next_id
            self._next_id += 1
            tr = TrackState(
                track_id=tid,
                bbox=tuple(det["bbox"]),  # type: ignore[assignment]
                first_frame=frame_idx,
                last_frame=frame_idx,
                age=1,
                window_size=self.window_size,
            )
            raw_lbl, stable_lbl = tr.add_observation(
                frame_idx,
                det,
                lock_votes=0 if self.tracking_only else self.lock_votes,
                min_confidence=0.0 if self.tracking_only else self.min_confidence,
                max_topk_entropy=1.0 if self.tracking_only else self.max_topk_entropy,
            )
            tr.update_ray_kinematics(
                frame_idx,
                None,
                hfov_deg=self.hfov_deg,
                frame_width=self.frame_width,
                frame_height=self.frame_height,
                fps=self.fps,
            )
            if self.tracking_only:
                raw_lbl = UNCLASSIFIED_LABEL
                stable_lbl = UNCLASSIFIED_LABEL
                tr.last_raw_label = UNCLASSIFIED_LABEL
                tr.last_stable_label = UNCLASSIFIED_LABEL
                tr.event_label = UNCLASSIFIED_LABEL
                tr.locked_label = None
            self.active_tracks[tid] = tr
            if emitter is not None:
                emitter.emit_track_created(
                    frame_idx=frame_idx,
                    track_id=tid,
                    bbox=tr.bbox,
                    area_ratio=float(det.get("area_ratio", 0.0)),
                    label=UNCLASSIFIED_LABEL if self.tracking_only else None,
                    confidence=0.0 if self.tracking_only else None,
                    mode=mode_tag,
                    ray_azimuth_deg=tr.ray_azimuth_deg,
                    ray_elevation_deg=tr.ray_elevation_deg,
                    angular_vel_deg_s=tr.angular_vel_deg_s,
                    entropy_spike=False,
                )
            frame_outputs.append({
                "track_id": tid,
                "age": tr.age,
                "raw_label": raw_lbl,
                "stable_label": stable_lbl,
                "locked_label": tr.locked_label,
                "track_entropy": tr.track_entropy,
                "entropy_hold": tr.entropy_hold,
                "entropy_spike": False,
                "ray_azimuth_deg": tr.ray_azimuth_deg,
                "ray_elevation_deg": tr.ray_elevation_deg,
                "angular_vel_deg_s": list(tr.angular_vel_deg_s),
                "event_verdict": tr.event_verdict,
                "bbox": tr.bbox,
                "is_ghost": False,
            })

        for tid in [t for t, tr in self.active_tracks.items() if t not in matched_tracks and tr.last_frame != frame_idx]:
            self.active_tracks[tid].missed += 1
            if self.active_tracks[tid].missed > self.max_missed:
                expired = self._retire_track(tid)
                if emitter is not None:
                    emitter.emit_track_lost(
                        frame_idx=frame_idx,
                        track_id=expired.track_id,
                        final_class="unclassified" if self.tracking_only else (expired.last_stable_label or "unknown"),
                        duration_frames=max(1, expired.last_frame - expired.first_frame + 1),
                        total_detections=expired.total_detections,
                        mode=mode_tag,
                        ray_azimuth_deg=expired.ray_azimuth_deg,
                        ray_elevation_deg=expired.ray_elevation_deg,
                        angular_vel_deg_s=expired.angular_vel_deg_s,
                        entropy_spike=bool(expired.entropy_hold or expired.track_entropy > ENTROPY_SPIKE_ENTER),
                    )

        return frame_outputs

    def _maybe_resolve_track_event(
        self,
        tr: TrackState,
        frame_idx: int,
        cortex: Optional[OllamaSLMCortex],
    ) -> bool:
        if tr.event_resolved or tr.age < self.mature_frames or tr.is_ghost or tr.entropy_hold:
            return False
        # Hold off classification/SLM on unmoved near-zero-motion suspect ghosts
        if (
            self.ghost_static_frames > 0
            and tr.max_travel_dist < self.ghost_travel_thresh
            and tr.static_low_motion_frames >= 3
        ):
            return False
        if self.tracking_only:
            tr.event_resolved = True
            tr.event_verdict = "TRACKING_ONLY"
            tr.event_provider = "tracking_only"
            tr.event_label = "unclassified"
            tr.event_frame = frame_idx
            return True
        dists = [int(h["top_3"][0]["dist_l1"]) for h in tr.history if h.get("top_3")]
        margins = [float(h.get("margin_1_2", 0.0)) for h in tr.history]
        if not dists:
            return False

        med_d = int(round(statistics.median(dists)))
        med_m = float(statistics.median(margins))
        stable_lbl = tr.compute_stable_label()

        if med_d < DIST_STRONG_MAX and med_m >= MARGIN_STRONG_MIN:
            tr.event_resolved = True
            tr.event_verdict = "FAST_IDENTIFIED"
            tr.event_provider = "reflex_gate"
            tr.event_label = stable_lbl
            tr.event_frame = frame_idx
            return True

        if med_d > DIST_REJECT_MIN:
            tr.event_resolved = True
            tr.event_verdict = "FAST_LOW_SIGNAL"
            tr.event_provider = "reflex_gate"
            tr.event_label = stable_lbl
            tr.event_frame = frame_idx
            return True

        if med_m < MARGIN_AMBIGUOUS_MAX:
            tr.event_resolved = True
            tr.event_verdict = "FAST_AMBIGUOUS"
            tr.event_provider = "reflex_gate"
            tr.event_label = stable_lbl
            tr.event_frame = frame_idx
            tr.last_mask_256 = None
            return True

        # Native morphological structural gate in gray zone:
        # med_m >= 0.04 and (620 <= med_d <= 820 or med_m < 0.15)
        if (
            not tr.slm_pending
            and med_m >= MARGIN_AMBIGUOUS_MAX
            and med_d <= DIST_REJECT_MIN
            and (med_d >= DIST_STRONG_MAX or med_m < MARGIN_STRONG_MIN)
            and tr.last_mask_256 is not None
            and self.geo60_engine is not None
            and hasattr(self.geo60_engine, "morph_gate_score")
        ):
            latest_top3 = tr.history[-1].get("top_3", []) if tr.history else []
            top1_cls = str(latest_top3[0]["class"]) if latest_top3 else stable_lbl
            if top1_cls == "pedestrian":
                d_morph = int(self.geo60_engine.morph_gate_score(tr.last_mask_256))
                tr.last_morph_score = d_morph
                if d_morph <= MORPH_GATE_ACCEPT_MAX:
                    tr.event_resolved = True
                    tr.event_frame = frame_idx
                    tr.event_verdict = "MORPH_CONFIRMED"
                    tr.event_provider = "geo60:morph_gate"
                    tr.event_label = "pedestrian"
                    tr.event_reasoning = f"Morphological gate confirmation (d_morph={d_morph} <= {MORPH_GATE_ACCEPT_MAX})"
                    tr.last_mask_256 = None
                    return True
                if d_morph >= MORPH_GATE_REJECT_MIN:
                    tr.event_resolved = True
                    tr.event_frame = frame_idx
                    tr.event_verdict = "MORPH_REJECTED"
                    tr.event_provider = "geo60:morph_gate"
                    tr.event_label = UNKNOWN_LABEL
                    tr.locked_label = None
                    tr.last_stable_label = UNKNOWN_LABEL
                    tr.event_reasoning = f"Morphological gate rejection (d_morph={d_morph} >= {MORPH_GATE_REJECT_MIN})"
                    tr.last_mask_256 = None
                    return True

        if cortex is None:
            tr.event_resolved = True
            tr.event_frame = frame_idx
            tr.event_verdict = "GRAY_ZONE"
            tr.event_provider = "no_slm"
            tr.event_label = stable_lbl
            return True

        if hasattr(cortex, "submit_async"):
            if tr.slm_pending:
                return False
            latest = {k: v for k, v in tr.history[-1].items() if k != "bytecode_128"}
            latest["candidate_id"] = tr.track_id
            latest["margin_1_2"] = round(med_m, 4)
            slm_res = cortex.submit_async(tr.track_id, latest, frame_idx)
            if slm_res.get("async_pending", False):
                tr.slm_pending = True
                tr.event_verdict = "PENDING_SLM"
                tr.event_provider = str(slm_res.get("provider", "async_queue"))
                return False
            tr.event_resolved = True
            tr.event_frame = frame_idx
            tr.event_verdict = str(slm_res.get("verdict", "AMBIGUOUS"))
            tr.event_provider = str(slm_res.get("provider", "async_queue_full"))
            tr.event_label = stable_lbl
            return True

        tr.event_resolved = True
        tr.event_frame = frame_idx
        latest = {k: v for k, v in tr.history[-1].items() if k != "bytecode_128"}
        latest["candidate_id"] = tr.track_id
        latest["margin_1_2"] = round(med_m, 4)
        slm_res = cortex.evaluate_scene({"image_id": f"track_{tr.track_id}_f{frame_idx}", "num_candidates": 1, "candidates": [latest]})
        tr.event_verdict = str(slm_res.get("verdict", "AMBIGUOUS"))
        tr.event_provider = str(slm_res.get("provider", "unknown"))
        tr.event_slm_ms = float(slm_res.get("latency_ms", 0.0))
        if slm_res.get("slm_attempted", False):
            self.slm_calls_total += 1
            self.slm_ms_total += tr.event_slm_ms
        return True

    def all_tracks(self) -> List[TrackState]:
        return sorted(list(self.finished_tracks) + list(self.active_tracks.values()), key=lambda t: t.track_id)

    def jitter_summary(self) -> Dict[str, Any]:
        active = list(self.active_tracks.values())
        raw_sw = self._retired_raw_switches + sum(t.raw_switches for t in active)
        raw_tr = self._retired_raw_transitions + sum(t.raw_transitions for t in active)
        st_sw = self._retired_stable_switches + sum(t.stable_switches for t in active)
        st_tr = self._retired_stable_transitions + sum(t.stable_transitions for t in active)
        raw_rate = (raw_sw / raw_tr) if raw_tr > 0 else 0.0
        st_rate = (st_sw / st_tr) if st_tr > 0 else 0.0
        reduction = ((raw_rate - st_rate) / raw_rate * 100.0) if raw_rate > 0 else 0.0
        return {
            "total_tracks": self._retired_tracks_total + len(active),
            "finished_tracks_retained": len(self.finished_tracks),
            "matured_tracks": self._retired_matured_total + sum(1 for t in active if t.age >= self.mature_frames),
            "raw_jitter_rate": round(raw_rate, 4),
            "stable_jitter_rate": round(st_rate, 4),
            "jitter_reduction_pct": round(reduction, 1),
            "slm_calls_total": self.slm_calls_total,
            "slm_ms_total": round(self.slm_ms_total, 2),
            "ghosts_expired_total": self.ghosts_expired_total,
            "sway_ghosts_expired_total": self.sway_ghosts_expired_total,
            "locked_tracks": self._retired_locked_total + sum(1 for t in active if t.locked_label is not None),
        }
