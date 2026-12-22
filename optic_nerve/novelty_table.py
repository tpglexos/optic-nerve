#!/usr/bin/env python3
"""
optic_nerve.novelty_table — Pure-Integer Spatiotemporal Frequency & Novelty Table
with strict `schema_version = "1.0"` JSONL event serialization compatible with `LexStateStore`.
"""
from __future__ import annotations

import datetime
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

SCHEMA_VERSION = "1.0"

# Noise semantic classes that can optionally be excluded from mutating security novelty baselines.
NOISE_SEMANTIC_CLASSES = frozenset({"SHADOW_OR_GLARE", "STATIC_ARTIFACT"})

# Deterministic pure-integer class IDs for 7-tuple multiday novelty keys.
SEMANTIC_CLASS_TO_ID: Dict[str, int] = {
    "PERSON_DETECTED": 1,
    "VEHICLE_DETECTED": 2,
    "ANIMAL_DETECTED": 3,
    "OBJECT_DETECTED": 4,
    "UNVERIFIED_MOTION": 5,
    "AMBIGUOUS_MOTION": 5,
    "SHADOW_OR_GLARE": 6,
    "STATIC_ARTIFACT": 7,
    "LIGHT_TRANSITION": 8,
    "HUMAN_SILHOUETTE": 9,
}


def encode_semantic_class_id(semantic_class: Optional[str]) -> int:
    """Encode a generic semantic class string into a deterministic integer ID (0 if unknown/None)."""
    if not semantic_class:
        return 0
    return int(SEMANTIC_CLASS_TO_ID.get(str(semantic_class), 0))


def compute_hour_bucket(timestamp_ms: Optional[int], num_hour_buckets: int = 6) -> int:
    """
    Map an epoch millisecond timestamp into `0..(num_hour_buckets - 1)` (default 6 x 4-hour blocks).
    Returns `-1` if `timestamp_ms` is None or not a wall-clock epoch timestamp (< 1e11).
    """
    if timestamp_ms is None or int(timestamp_ms) < 100_000_000_000:
        return -1
    nb = max(1, min(24, int(num_hour_buckets)))
    hr = datetime.datetime.fromtimestamp(int(timestamp_ms) / 1000.0).hour
    return (hr * nb) // 24


def estimate_is_ir_mode(
    frame: Optional[np.ndarray],
    *,
    sat_thresh: float = 10.0,
    rgb_diff_thresh: float = 4.5,
) -> bool:
    """
    Fast monochrome/IR vs. visible-color detector on a BGR/gray frame (downsampled to 160x90).
    Returns `True` for monochrome IR night mode (minimal RGB channel spread or low HSV saturation).
    """
    if frame is None or frame.size == 0:
        return False
    if frame.ndim == 2:
        return True
    small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
    ch_max = np.max(small, axis=2)
    ch_min = np.min(small, axis=2)
    mean_spread = float(np.mean(ch_max.astype(np.float32) - ch_min.astype(np.float32)))
    if mean_spread <= float(rgb_diff_thresh):
        return True
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    return float(np.mean(hsv[:, :, 1])) <= float(sat_thresh)


@dataclass(frozen=True)
class NoveltyResult:
    """Pure-integer spatiotemporal novelty classification for a consolidated track."""
    novelty_bucket: str       # "WARMUP" | "ROUTINE" | "UNCOMMON" | "NOVEL"
    novelty_score_q8: int     # 0 (warmup/routine) .. 255 (completely novel)
    cell_count: int           # integer count observed before this update
    cell_key: Tuple[int, ...]


class SpatialTemporalNoveltyTable:
    """
    Pure-integer fixed-point Q4 frequency table indexed by:
      - 4-tuple (legacy): `(cam_id, sector_bin, h_bucket, dur_bucket)`
      - 6-tuple (multiday): `(cam_id, sector_bin, h_bucket, dur_bucket, hour_bucket, is_ir_mode)`
      - 7-tuple (v1.3+): `(cam_id, sector_bin, h_bucket, dur_bucket, hour_bucket, is_ir_mode, semantic_class_id)`
    - `num_sectors`: angular bin granularity (default `12` = 30°/bin).
    - `min_freq_routine`: minimum prior visits to classify as `ROUTINE` (default `2`).
    - `warmup_min_events`: minimum events recorded per camera before leaving `WARMUP`
      when `baseline_loaded` is False (default `30`; pass `0` to disable warmup).
    - `exclude_noise_classes`: when `True`, `SHADOW_OR_GLARE` and `STATIC_ARTIFACT` are scored
      without mutating `_counts_q4` so noise bursts cannot pollute security baselines for
      `PERSON_DETECTED` / `VEHICLE_DETECTED`.
    - `decay_shift(shift)`: integer right-shift decay `v = (v * ((1 << shift) - 1)) >> shift`.
    """

    def __init__(
        self,
        *,
        num_sectors: int = 12,
        min_freq_routine: int = 2,
        auto_decay_every: int = 0,
        decay_shift_bits: int = 8,
        source_fps: float = 25.0,
        warmup_min_events: int = 30,
        baseline_loaded: bool = False,
        num_hour_buckets: int = 6,
        exclude_noise_classes: bool = False,
    ) -> None:
        self.num_sectors = max(1, min(60, int(num_sectors)))
        self.min_freq_routine = max(1, int(min_freq_routine))
        self.auto_decay_every = max(0, int(auto_decay_every))
        self.decay_shift_bits = max(2, min(12, int(decay_shift_bits)))
        self.source_fps = max(1.0, float(source_fps))
        self.warmup_min_events = max(0, int(warmup_min_events))
        self.baseline_loaded = bool(baseline_loaded)
        self.num_hour_buckets = max(1, min(24, int(num_hour_buckets)))
        self.exclude_noise_classes = bool(exclude_noise_classes)
        self._counts_q4: Dict[Tuple[int, ...], int] = {}
        self._cam_event_counts: Dict[int, int] = {}
        self.total_recorded: int = 0

    def is_in_warmup(self, cam_id: int) -> bool:
        """Return True if camera has not yet reached `warmup_min_events` and no baseline was loaded."""
        if self.baseline_loaded or self.warmup_min_events <= 0:
            return False
        return self._cam_event_counts.get(int(cam_id), 0) < self.warmup_min_events

    def make_key(
        self,
        cam_id: int,
        sector_60: int,
        bbox_h_px: int,
        duration_frames: int,
        *,
        duration_s: Optional[float] = None,
        source_fps: Optional[float] = None,
        hour_bucket: int = -1,
        is_ir_mode: Optional[bool] = None,
        semantic_class: Optional[str] = None,
    ) -> Tuple[int, ...]:
        s_bin = ((int(sector_60) % 60) * self.num_sectors) // 60
        h = int(bbox_h_px)
        h_b = 0 if h < 120 else (1 if h < 260 else 2)
        if duration_s is not None:
            dur_sec = float(duration_s)
        else:
            fps = max(1.0, float(source_fps) if source_fps is not None else self.source_fps)
            dur_sec = float(duration_frames) / fps
        # Equivalent to <20f (<0.8s) / <100f (<4.0s) at 25 fps, normalized across 15 vs 25 fps
        d_b = 0 if dur_sec < 0.8 else (1 if dur_sec < 4.0 else 2)
        hb = int(hour_bucket)
        if hb < 0 and is_ir_mode is None and semantic_class is None:
            return (int(cam_id), s_bin, h_b, d_b)
        ir_k = -1 if is_ir_mode is None else (1 if is_ir_mode else 0)
        hb_clamped = -1 if hb < 0 else (hb % self.num_hour_buckets)
        if semantic_class is None:
            return (int(cam_id), s_bin, h_b, d_b, hb_clamped, ir_k)
        cls_id = encode_semantic_class_id(semantic_class)
        return (int(cam_id), s_bin, h_b, d_b, hb_clamped, ir_k, cls_id)

    def decay_shift(self, shift: Optional[int] = None) -> None:
        """Apply pure-integer exponential decay to all cells and prune zeroes."""
        sh = self.decay_shift_bits if shift is None else max(1, int(shift))
        num = (1 << sh) - 1
        dead = []
        for k, v in self._counts_q4.items():
            nv = (v * num) >> sh
            if nv <= 0:
                dead.append(k)
            else:
                self._counts_q4[k] = nv
        for k in dead:
            del self._counts_q4[k]

    def score_only(
        self,
        cam_id: int,
        sector_60: int,
        bbox_h_px: int,
        duration_frames: int,
        *,
        duration_s: Optional[float] = None,
        source_fps: Optional[float] = None,
        hour_bucket: int = -1,
        is_ir_mode: Optional[bool] = None,
        semantic_class: Optional[str] = None,
    ) -> NoveltyResult:
        """Evaluate novelty of a track against current counts without mutating the table."""
        key = self.make_key(
            cam_id,
            sector_60,
            bbox_h_px,
            duration_frames,
            duration_s=duration_s,
            source_fps=source_fps,
            hour_bucket=hour_bucket,
            is_ir_mode=is_ir_mode,
            semantic_class=semantic_class,
        )
        if self.exclude_noise_classes and semantic_class in NOISE_SEMANTIC_CLASSES:
            return NoveltyResult(
                novelty_bucket="EXCLUDED",
                novelty_score_q8=0,
                cell_count=0,
                cell_key=key,
            )
        fq = self._counts_q4.get(key, 0)
        # Backward-compatible lookup when querying a 7-tuple against a legacy 6-tuple seed table
        if fq == 0 and len(key) == 7:
            fq = self._counts_q4.get(key[:6], 0)
        if self.is_in_warmup(cam_id):
            return NoveltyResult(
                novelty_bucket="WARMUP",
                novelty_score_q8=0,
                cell_count=fq >> 4,
                cell_key=key,
            )
        thr_q4 = self.min_freq_routine * 16
        if fq >= thr_q4:
            bucket = "ROUTINE"
        elif fq >= 8:
            bucket = "UNCOMMON"
        else:
            bucket = "NOVEL"
        nov_q8 = max(0, min(255, 255 - min(255, (fq * 255) // max(1, thr_q4))))
        return NoveltyResult(
            novelty_bucket=bucket,
            novelty_score_q8=int(nov_q8),
            cell_count=fq >> 4,
            cell_key=key,
        )

    def score_and_record(
        self,
        cam_id: int,
        sector_60: int,
        bbox_h_px: int,
        duration_frames: int,
        *,
        duration_s: Optional[float] = None,
        source_fps: Optional[float] = None,
        hour_bucket: int = -1,
        is_ir_mode: Optional[bool] = None,
        semantic_class: Optional[str] = None,
    ) -> NoveltyResult:
        """Score a track against prior history, then record it into the integer table."""
        res = self.score_only(
            cam_id,
            sector_60,
            bbox_h_px,
            duration_frames,
            duration_s=duration_s,
            source_fps=source_fps,
            hour_bucket=hour_bucket,
            is_ir_mode=is_ir_mode,
            semantic_class=semantic_class,
        )
        if self.exclude_noise_classes and semantic_class in NOISE_SEMANTIC_CLASSES:
            return res
        self._counts_q4[res.cell_key] = self._counts_q4.get(res.cell_key, 0) + 16
        cid = int(cam_id)
        self._cam_event_counts[cid] = self._cam_event_counts.get(cid, 0) + 1
        self.total_recorded += 1
        if self.auto_decay_every > 0 and (self.total_recorded % self.auto_decay_every == 0):
            self.decay_shift()
        return res

    def save_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "num_sectors": self.num_sectors,
            "min_freq_routine": self.min_freq_routine,
            "auto_decay_every": self.auto_decay_every,
            "decay_shift_bits": self.decay_shift_bits,
            "source_fps": self.source_fps,
            "num_hour_buckets": self.num_hour_buckets,
            "warmup_min_events": self.warmup_min_events,
            "baseline_loaded": self.baseline_loaded,
            "exclude_noise_classes": self.exclude_noise_classes,
            "camera_event_counts": {str(k): int(v) for k, v in self._cam_event_counts.items()},
            "total_recorded": self.total_recorded,
            "cells": {":".join(str(x) for x in k): v for k, v in self._counts_q4.items()},
        }
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> "SpatialTemporalNoveltyTable":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        wmin = int(data.get("warmup_min_events", 30))
        total_rec = int(data.get("total_recorded", 0))
        raw_cam_counts = data.get("camera_event_counts") or {}
        cam_counts = {int(k): int(v) for k, v in raw_cam_counts.items()}
        has_enough_history = (total_rec >= wmin) or any(v >= wmin for v in cam_counts.values())
        bl_loaded = bool(data.get("baseline_loaded", False)) or (wmin > 0 and has_enough_history)
        tbl = cls(
            num_sectors=int(data.get("num_sectors", 12)),
            min_freq_routine=int(data.get("min_freq_routine", 2)),
            auto_decay_every=int(data.get("auto_decay_every", 0)),
            decay_shift_bits=int(data.get("decay_shift_bits", 8)),
            source_fps=float(data.get("source_fps", 25.0)),
            warmup_min_events=wmin,
            baseline_loaded=bl_loaded,
            num_hour_buckets=int(data.get("num_hour_buckets", 6)),
            exclude_noise_classes=bool(data.get("exclude_noise_classes", False)),
        )
        tbl.total_recorded = total_rec
        tbl._cam_event_counts = cam_counts
        for k_str, v in data.get("cells", {}).items():
            parts = tuple(int(x) for x in k_str.split(":"))
            if len(parts) in (4, 6, 7):
                tbl._counts_q4[parts] = int(v)
        return tbl


def build_event_jsonl_v1_0(
    *,
    node_id: str,
    camera_id: str,
    frame_idx: int,
    track_id: int,
    bbox_norm: Sequence[float],
    semantic_category: str,
    novelty: NoveltyResult,
    dist_l1: int = 0,
    geo60_margin: float = 0.0,
    sector_60: int = 0,
    feet_xy: Tuple[int, int] = (0, 0),
    bbox_h_px: int = 0,
    slm_invoked: bool = False,
    latency_ms: float = 0.0,
    timestamp_ms: Optional[int] = None,
    hour_bucket: Optional[int] = None,
    is_ir_mode: Optional[bool] = None,
    extra_payload: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Serialize a strict `schema_version = "1.0"` JSONL event line (`track_classified`)
    carrying `semantic_category` and `novelty_score_q8` inside `payload`,
    100% compatible with `LexStateStore.ingest_jsonl_line()`.
    """
    ts = int(time.time() * 1000) if timestamp_ms is None else int(timestamp_ms)
    payload: Dict[str, Any] = {
        "track_id": int(track_id),
        "class": str(semantic_category),
        "label": str(semantic_category),
        "confidence_tier": str(novelty.novelty_bucket),
        "dist_l1": int(dist_l1),
        "geo60_margin": round(float(geo60_margin), 4),
        "bbox": [round(float(v), 4) for v in bbox_norm],
        "slm_invoked": bool(slm_invoked),
        "latency_ms": round(float(latency_ms), 3),
        "camera_id": str(camera_id),
        "sector_60": int(sector_60) % 60,
        "feet_xy": [int(feet_xy[0]), int(feet_xy[1])],
        "bbox_h_px": int(bbox_h_px),
        "semantic_category": str(semantic_category),
        "novelty_score_q8": int(novelty.novelty_score_q8),
        "novelty_bucket": str(novelty.novelty_bucket),
        "cell_count": int(novelty.cell_count),
        "hour_bucket": int(hour_bucket) if hour_bucket is not None else compute_hour_bucket(ts),
        "is_ir_mode": is_ir_mode,
    }
    if extra_payload:
        payload.update(extra_payload)
    envelope = {
        "schema_version": SCHEMA_VERSION,
        "node_id": str(node_id),
        "event_type": "track_classified",
        "timestamp_ms": ts,
        "frame_idx": int(frame_idx),
        "payload": payload,
    }
    return json.dumps(envelope, separators=(",", ":"), ensure_ascii=False)
