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

from optic_nerve.event_emitter import EventEmitter
from optic_nerve.slm_cortex import (
    DIST_REJECT_MIN,
    DIST_STRONG_MAX,
    MARGIN_AMBIGUOUS_MAX,
    MARGIN_STRONG_MIN,
    OllamaSLMCortex,
)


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
    static_low_motion_frames: int = 0
    is_ghost: bool = False

    def __post_init__(self) -> None:
        if self.first_bbox is None:
            self.first_bbox = tuple(self.bbox)  # type: ignore[assignment]

    def add_observation(self, frame_idx: int, obs: Dict[str, Any]) -> Tuple[str, str]:
        self.bbox = tuple(obs["bbox"])  # type: ignore[assignment]
        self.last_frame = frame_idx
        self.missed = 0
        self.total_detections += 1
        self.history.append(obs)
        while len(self.history) > self.window_size:
            self.history.popleft()

        raw_top1 = str(obs["top_3"][0]["class"]) if obs.get("top_3") else "unknown"
        stable_label = self.compute_stable_label()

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

    def compute_stable_label(self) -> str:
        weights: Dict[str, float] = {}
        for h in self.history:
            top3 = h.get("top_3", [])
            if not top3:
                continue
            cls = str(top3[0]["class"])
            d1 = max(100.0, float(top3[0]["dist_l1"]))
            weights[cls] = weights.get(cls, 0.0) + (1000.0 / d1)
        return max(weights.items(), key=lambda kv: kv[1])[0] if weights else "unknown"

    def summary_dict(self) -> Dict[str, Any]:
        dists = [int(h["top_3"][0]["dist_l1"]) for h in self.history if h.get("top_3")]
        margins = [float(h.get("margin_1_2", 0.0)) for h in self.history]
        return {
            "track_id": self.track_id,
            "first_frame": self.first_frame,
            "last_frame": self.last_frame,
            "age_frames": self.age,
            "stable_label": self.last_stable_label or "unknown",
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
        ghost_travel_thresh: float = 0.06,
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
        self._next_id = 1
        self.active_tracks: Dict[int, TrackState] = {}
        self.finished_tracks: List[TrackState] = []
        self.slm_calls_total = 0
        self.slm_ms_total = 0.0
        self.ghosts_expired_total = 0
        self.ghost_bboxes_this_frame: List[Tuple[float, float, float, float]] = []

    def protected_bboxes(self) -> List[Tuple[float, float, float, float]]:
        """
        Return bboxes of active tracks that represent real moving or paused
        foreground objects (excluding static unmoved ghost candidates) so the
        background model does not absorb them while they pause.
        """
        half_ghost = max(4, self.ghost_static_frames // 2) if self.ghost_static_frames > 0 else 999999
        return [
            tr.bbox
            for tr in self.active_tracks.values()
            if not tr.is_ghost
            and (
                tr.max_travel_dist >= self.ghost_travel_thresh
                or tr.static_low_motion_frames < half_ghost
            )
        ]

    def update(
        self,
        frame_idx: int,
        detections: List[Dict[str, Any]],
        cortex: Optional[OllamaSLMCortex] = None,
        emitter: Optional[EventEmitter] = None,
        vision_ms: float = 0.0,
    ) -> List[Dict[str, Any]]:
        self.ghost_bboxes_this_frame = []
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        pairs: List[Tuple[float, int, int]] = []

        for tid, tr in self.active_tracks.items():
            for di, det in enumerate(detections):
                dbbox = tuple(det["bbox"])
                cdist = _centroid_dist(tr.bbox, dbbox)  # type: ignore[arg-type]
                iou = _bbox_iou(tr.bbox, dbbox)  # type: ignore[arg-type]
                if cdist <= self.max_centroid_dist or iou >= self.min_iou_or_dist_ok:
                    pairs.append(((2.0 * iou) + max(0.0, 1.0 - cdist / self.max_centroid_dist), tid, di))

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
            tr.age += 1
            raw_lbl, stable_lbl = tr.add_observation(frame_idx, detections[di])

            # Inter-frame delta anti-ghost check: expires newly uncovered static
            # regions with near-zero internal motion without killing paused objects
            # that actually entered/traveled into the scene.
            step_disp = _centroid_dist(prev_bbox, tr.bbox)
            travel_dist = _centroid_dist(tr.first_bbox or prev_bbox, tr.bbox)
            if travel_dist > tr.max_travel_dist:
                tr.max_travel_dist = travel_dist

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
                    tr.is_ghost = True
                    tr.event_verdict = "GHOST_EXPIRED"
                    expired_ghost = self.active_tracks.pop(tid)
                    self.finished_tracks.append(expired_ghost)
                    self.ghosts_expired_total += 1
                    self.ghost_bboxes_this_frame.append(expired_ghost.bbox)
                    if emitter is not None:
                        emitter.emit_track_lost(
                            frame_idx=frame_idx,
                            track_id=expired_ghost.track_id,
                            final_class="unclassified" if self.tracking_only else (expired_ghost.last_stable_label or "unknown"),
                            duration_frames=max(1, expired_ghost.last_frame - expired_ghost.first_frame + 1),
                            total_detections=expired_ghost.total_detections,
                            mode=mode_tag,
                        )
                    frame_outputs.append({
                        "track_id": tid,
                        "age": tr.age,
                        "raw_label": "unclassified" if self.tracking_only else raw_lbl,
                        "stable_label": "unclassified" if self.tracking_only else stable_lbl,
                        "event_verdict": tr.event_verdict,
                        "bbox": tr.bbox,
                        "is_ghost": True,
                    })
                    continue

            if self.tracking_only:
                raw_lbl = "unclassified"
                stable_lbl = "unclassified"
                tr.last_raw_label = "unclassified"
                tr.last_stable_label = "unclassified"
            just_resolved = self._maybe_resolve_track_event(tr, frame_idx, cortex)
            if emitter is not None and tr.event_resolved:
                if self.tracking_only:
                    cur_d1 = -1
                    cur_m = 0.0
                    cur_tier = "TRACKING_ONLY"
                    conf_override: Optional[float] = 0.0
                else:
                    cur_d1 = int(detections[di]["top_3"][0]["dist_l1"]) if detections[di].get("top_3") else -1
                    cur_m = float(detections[di].get("margin_1_2", 0.0))
                    cur_tier = "LOW_SIGNAL" if cur_d1 > 4000 else tr.event_verdict
                    conf_override = None
                if just_resolved or stable_lbl != tr.last_emitted_class or cur_tier != tr.last_emitted_tier:
                    slm_used = (not self.tracking_only) and tr.event_provider.startswith("ollama:")
                    lat = (tr.event_slm_ms + vision_ms) if (just_resolved and slm_used) else vision_ms
                    emitter.emit_track_classified(
                        frame_idx=frame_idx,
                        track_id=tid,
                        cls=stable_lbl,
                        confidence_tier=cur_tier,
                        dist_l1=cur_d1,
                        geo60_margin=cur_m,
                        bbox=tr.bbox,
                        slm_invoked=bool(just_resolved and slm_used),
                        latency_ms=lat,
                        confidence=conf_override,
                        mode=mode_tag,
                    )
                    tr.last_emitted_class = stable_lbl
                    tr.last_emitted_tier = cur_tier
            frame_outputs.append({
                "track_id": tid,
                "age": tr.age,
                "raw_label": raw_lbl,
                "stable_label": stable_lbl,
                "event_verdict": tr.event_verdict,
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
            raw_lbl, stable_lbl = tr.add_observation(frame_idx, det)
            if self.tracking_only:
                raw_lbl = "unclassified"
                stable_lbl = "unclassified"
                tr.last_raw_label = "unclassified"
                tr.last_stable_label = "unclassified"
                tr.event_label = "unclassified"
            self.active_tracks[tid] = tr
            if emitter is not None:
                emitter.emit_track_created(
                    frame_idx=frame_idx,
                    track_id=tid,
                    bbox=tr.bbox,
                    area_ratio=float(det.get("area_ratio", 0.0)),
                    label="unclassified" if self.tracking_only else None,
                    confidence=0.0 if self.tracking_only else None,
                    mode=mode_tag,
                )
            frame_outputs.append({
                "track_id": tid,
                "age": tr.age,
                "raw_label": raw_lbl,
                "stable_label": stable_lbl,
                "event_verdict": tr.event_verdict,
                "bbox": tr.bbox,
                "is_ghost": False,
            })

        for tid in [t for t, tr in self.active_tracks.items() if t not in matched_tracks and tr.last_frame != frame_idx]:
            self.active_tracks[tid].missed += 1
            if self.active_tracks[tid].missed > self.max_missed:
                expired = self.active_tracks.pop(tid)
                self.finished_tracks.append(expired)
                if emitter is not None:
                    emitter.emit_track_lost(
                        frame_idx=frame_idx,
                        track_id=expired.track_id,
                        final_class="unclassified" if self.tracking_only else (expired.last_stable_label or "unknown"),
                        duration_frames=max(1, expired.last_frame - expired.first_frame + 1),
                        total_detections=expired.total_detections,
                        mode=mode_tag,
                    )

        return frame_outputs

    def _maybe_resolve_track_event(
        self,
        tr: TrackState,
        frame_idx: int,
        cortex: Optional[OllamaSLMCortex],
    ) -> bool:
        if tr.event_resolved or tr.age < self.mature_frames or tr.is_ghost:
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
            return True

        tr.event_resolved = True
        tr.event_frame = frame_idx
        if cortex is None:
            tr.event_verdict = "GRAY_ZONE"
            tr.event_provider = "no_slm"
            tr.event_label = stable_lbl
            return True

        latest = dict(tr.history[-1])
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
        return sorted(self.finished_tracks + list(self.active_tracks.values()), key=lambda t: t.track_id)

    def jitter_summary(self) -> Dict[str, Any]:
        tracks = self.all_tracks()
        raw_sw = sum(t.raw_switches for t in tracks)
        raw_tr = sum(t.raw_transitions for t in tracks)
        st_sw = sum(t.stable_switches for t in tracks)
        st_tr = sum(t.stable_transitions for t in tracks)
        raw_rate = (raw_sw / raw_tr) if raw_tr > 0 else 0.0
        st_rate = (st_sw / st_tr) if st_tr > 0 else 0.0
        reduction = ((raw_rate - st_rate) / raw_rate * 100.0) if raw_rate > 0 else 0.0
        return {
            "total_tracks": len(tracks),
            "matured_tracks": sum(1 for t in tracks if t.age >= self.mature_frames),
            "raw_jitter_rate": round(raw_rate, 4),
            "stable_jitter_rate": round(st_rate, 4),
            "jitter_reduction_pct": round(reduction, 1),
            "slm_calls_total": self.slm_calls_total,
            "slm_ms_total": round(self.slm_ms_total, 2),
            "ghosts_expired_total": self.ghosts_expired_total,
        }
