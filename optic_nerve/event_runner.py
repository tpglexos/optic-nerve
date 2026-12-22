#!/usr/bin/env python3
"""
optic_nerve.event_runner — Unified Stage 0 -> 2 Scene Event Runner & CLI.

Orchestrates:
  Stage 0: `NightCctvPipeline(CctvNightConfig.indoor_residential(...))` (MOG2 640x360, LightIrGate,
           head-to-feet vertical merge, bounded freeze_bg with TTL & area/growth caps).
  Stage 1: `libgeo60.so` + Plimpton-322 `sector_60` + track consolidation (`hits >= 5`).
  Stage 1.5: `stage15_ir` (4 fast monochrome IR-safe features, `enable_autocorr=False`) into
             5 generic scene categories (`HUMAN_SILHOUETTE`, `SHADOW_OR_GLARE`, `LIGHT_TRANSITION`,
             `STATIC_ARTIFACT`, `UNUSUAL_PATTERN`) + post-TTL `CooldownCache` deduplication.
  Stage 2: `SpatialTemporalNoveltyTable` (12 sectors, integer Q4) -> optional `AsyncSlmQueue`
           (routed strictly for `UNUSUAL_PATTERN` or `UNUSUAL_PATTERN + NOVEL`, never glare/static
           or `ttl_continuation`) -> strict `JSONL v1.0` compatible with `LexStateStore`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from optic_nerve._geo60_ffi import Geo60
from optic_nerve.cctv_night import AsyncSlmQueue, CctvNightConfig, NightCctvPipeline
from optic_nerve.geo60_adapter import get_geo60_engine
from optic_nerve.novelty_table import (
    NoveltyResult,
    SpatialTemporalNoveltyTable,
    build_event_jsonl_v1_0,
    compute_hour_bucket,
    estimate_is_ir_mode,
)
from optic_nerve.slm_cortex import OllamaSLMCortex
from optic_nerve.spatial_ray_solver import project_roi_to_ray
from optic_nerve.stage15_ir import classify_stage15_semantic, extract_ir_bitmap_features
from optic_nerve.stage15b_dnn import (
    AsyncDnnWorker,
    DnnSpatialDedupCache,
    Stage15bConfig,
    Stage15bResult,
    YoloxStage15bClassifier,
)


class CooldownCache:
    """
    Post-TTL track re-opening deduplicator keyed by `(cam_id, sector_bin, semantic_category)`.
    If a new track spawns in the same `(cam_id, sector_bin, semantic_category)` within
    `cooldown_frames` (default `75`) or `cooldown_ms` (`3000 ms`) of a prior track's expiry
    (and within spatial proximity if bbox is provided), it is flagged as `ttl_continuation=True`
    so it does not double-count in `SpatialTemporalNoveltyTable` or re-enqueue in `AsyncSlmQueue`.
    """

    def __init__(
        self,
        *,
        cooldown_frames: int = 75,
        cooldown_ms: int = 3000,
        max_center_dist_px: float = 180.0,
    ) -> None:
        self.cooldown_frames = max(1, int(cooldown_frames))
        self.cooldown_ms = max(0, int(cooldown_ms))
        self.max_center_dist_sq = float(max_center_dist_px) ** 2
        self._entries: Dict[Tuple[int, int, str], Tuple[int, int, Tuple[int, int, int, int]]] = {}

    def clear(self) -> None:
        self._entries.clear()

    def record_expiry(
        self,
        cam_id: int,
        sector_bin: int,
        semantic_category: str,
        frame_idx: int,
        timestamp_ms: int,
        bbox: Tuple[int, int, int, int],
    ) -> None:
        key = (int(cam_id), int(sector_bin), str(semantic_category))
        self._entries[key] = (int(frame_idx), int(timestamp_ms), (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])))
        # Bounded cleanup of stale entries
        if len(self._entries) > 256:
            stale = [
                k for k, (f0, t0, _b) in self._entries.items()
                if (frame_idx - f0) > self.cooldown_frames * 2
                and (self.cooldown_ms <= 0 or (timestamp_ms - t0) > self.cooldown_ms * 2)
            ]
            for k in stale:
                del self._entries[k]

    def is_ttl_continuation(
        self,
        cam_id: int,
        sector_bin: int,
        semantic_category: str,
        frame_idx: int,
        timestamp_ms: int,
        bbox: Tuple[int, int, int, int],
    ) -> bool:
        # Match either exact semantic_category or wildcard "*" recorded directly from a freeze TTL box
        prev = self._entries.get((int(cam_id), int(sector_bin), str(semantic_category)))
        if prev is None:
            prev = self._entries.get((int(cam_id), int(sector_bin), "*"))
        if prev is None:
            return False
        prev_f, prev_ts, prev_box = prev
        df = int(frame_idx) - prev_f
        dt_ms = int(timestamp_ms) - prev_ts
        within_frames = 0 <= df <= self.cooldown_frames
        within_ms = self.cooldown_ms > 0 and 0 <= dt_ms <= self.cooldown_ms
        if not (within_frames or within_ms):
            return False
        # Require spatial overlap (IoU > 0) or tight center proximity with the TTL-expired box
        x1, y1, w1, h1 = bbox
        x0, y0, w0, h0 = prev_box
        inter_x = max(0, min(x1 + w1, x0 + w0) - max(x1, x0))
        inter_y = max(0, min(y1 + h1, y0 + h0) - max(y1, y0))
        if inter_x > 0 and inter_y > 0:
            return True
        cx1, cy1 = x1 + w1 * 0.5, y1 + h1 * 0.5
        cx0, cy0 = x0 + w0 * 0.5, y0 + h0 * 0.5
        return ((cx1 - cx0) ** 2 + (cy1 - cy0) ** 2) <= self.max_center_dist_sq


@dataclass(frozen=True)
class EventRunnerConfig:
    """Configuration for the unified Stage 0 -> 2 `SceneEventRunner`."""
    node_id: str = "optic-node-v1-1"
    cam_id: int = 1
    camera_id_str: Optional[str] = None
    source_fps: float = 25.0
    min_track_hits: int = 5
    max_track_dist_px: float = 110.0
    max_track_missed: int = 12
    num_sectors: int = 12
    min_freq_routine: int = 2
    auto_decay_every: int = 16
    decay_shift_bits: int = 8
    warmup_min_events: int = 30
    ttl_cooldown_frames: int = 75
    ttl_cooldown_ms: int = 3000
    ttl_cooldown_s: Optional[float] = None
    enable_slm: bool = False
    slm_mode: str = "advisory_text_only"  # "off" | "advisory_text_only"
    slm_route_policy: str = "ambiguous_only"  # "ambiguous_only" | "ambiguous_or_novel" | "none" (legacy "unusual_*" accepted)
    slm_queue_maxsize: int = 16
    slm_drop_policy: str = "drop_oldest"
    slm_model: str = "qwen2.5:1.5b"
    ollama_keep_alive: str | int = "30m"
    enable_stage15b_dnn: bool = False
    dnn_async: bool = True
    dnn_queue_maxsize: int = 16
    dnn_config: Optional[Stage15bConfig] = None
    use_multiday_context_keys: bool = False
    use_semantic_class_in_novelty: bool = True
    exclude_noise_from_novelty: bool = False
    night_config: Optional[CctvNightConfig] = None

    @property
    def effective_ttl_cooldown_frames(self) -> int:
        if self.ttl_cooldown_s is not None:
            return max(1, int(round(float(self.ttl_cooldown_s) * max(1.0, float(self.source_fps)))))
        return max(1, int(self.ttl_cooldown_frames))

    @property
    def effective_ttl_cooldown_ms(self) -> int:
        if self.ttl_cooldown_s is not None:
            return max(0, int(round(float(self.ttl_cooldown_s) * 1000.0)))
        return max(0, int(self.ttl_cooldown_ms))

    @classmethod
    def indoor_residential(cls, cam_id: int, source_fps: Optional[float] = None, **overrides: Any) -> "EventRunnerConfig":
        """Recommended residential v1.3.0 preset (`7`-tuple novelty, noise excluded, CAM 2 upper-glass guard)."""
        cid = int(cam_id)
        fps = float(source_fps) if source_fps is not None else (25.0 if cid == 1 else 15.0)
        base: Dict[str, Any] = {
            "cam_id": cid,
            "source_fps": fps,
            "enable_slm": False,
            "slm_mode": "off",
            "slm_route_policy": "none",
            "enable_stage15b_dnn": True,
            "use_multiday_context_keys": True,
            "use_semantic_class_in_novelty": True,
            "exclude_noise_from_novelty": True,
            "dnn_config": Stage15bConfig.residential_cam(cid),
            "night_config": CctvNightConfig.indoor_residential(source_fps=fps),
        }
        base.update(overrides)
        return cls(**base)


class SceneEventRunner:
    """
    End-to-end Stage 0 -> 2 scene perception runner emitting strict `JSONL v1.0` events
    with post-TTL continuation deduplication and optional non-blocking `AsyncSlmQueue`.
    """

    def __init__(
        self,
        config: Optional[EventRunnerConfig] = None,
        *,
        engine: Optional[Geo60] = None,
        novelty_table: Optional[SpatialTemporalNoveltyTable] = None,
        slm_consumer: Optional[Callable[[Any], Dict[str, Any]]] = None,
        dnn_classifier: Optional[YoloxStage15bClassifier] = None,
    ) -> None:
        self.cfg = config if config is not None else EventRunnerConfig()
        self.camera_id_str = self.cfg.camera_id_str or f"cam-{self.cfg.cam_id:02d}"
        self._engine = engine if engine is not None else get_geo60_engine()
        ncfg = self.cfg.night_config if self.cfg.night_config is not None else CctvNightConfig.indoor_residential()
        self.pipeline = NightCctvPipeline(ncfg, engine=self._engine)
        self.novelty_table = (
            novelty_table
            if novelty_table is not None
            else SpatialTemporalNoveltyTable(
                num_sectors=self.cfg.num_sectors,
                min_freq_routine=self.cfg.min_freq_routine,
                auto_decay_every=self.cfg.auto_decay_every,
                decay_shift_bits=self.cfg.decay_shift_bits,
                source_fps=self.cfg.source_fps,
                warmup_min_events=self.cfg.warmup_min_events,
                exclude_noise_classes=self.cfg.exclude_noise_from_novelty,
            )
        )
        self.cooldown_cache = CooldownCache(
            cooldown_frames=self.cfg.effective_ttl_cooldown_frames,
            cooldown_ms=self.cfg.effective_ttl_cooldown_ms,
        )

        self.slm_queue: Optional[AsyncSlmQueue] = None
        if self.cfg.enable_slm and self.cfg.slm_mode != "off" and self.cfg.slm_route_policy != "none":
            if slm_consumer is None:
                cortex = OllamaSLMCortex(model=self.cfg.slm_model, timeout_sec=15.0)
                keep_alive = self.cfg.ollama_keep_alive
                slm_consumer = lambda payload: cortex.evaluate_stage2(
                    payload, num_predict=64, keep_alive=keep_alive
                )
            self.slm_queue = AsyncSlmQueue(
                slm_consumer,
                maxsize=self.cfg.slm_queue_maxsize,
                drop_policy=self.cfg.slm_drop_policy,
            )

        self._active: Dict[int, Dict[str, Any]] = {}
        self._next_tid: int = self.cfg.cam_id * 10000 + 1
        self._max_dist_sq: float = float(self.cfg.max_track_dist_px) ** 2
        self._frame_idx: int = 0
        self._last_ts_ms: int = 0

        # Optional Stage 1.5b YOLOX-S DNN classifier + spatial dedup + non-blocking worker
        self.dnn_classifier: Optional[YoloxStage15bClassifier] = None
        self.dnn_dedup_cache: Optional[DnnSpatialDedupCache] = None
        self.dnn_worker: Optional[AsyncDnnWorker] = None
        self._dnn_emitted_lines: List[str] = []
        self._dnn_emit_lock = __import__("threading").Lock()
        if self.cfg.enable_stage15b_dnn or dnn_classifier is not None:
            dcfg = self.cfg.dnn_config if self.cfg.dnn_config is not None else Stage15bConfig(enabled=True)
            self.dnn_classifier = dnn_classifier if dnn_classifier is not None else YoloxStage15bClassifier(dcfg)
            self.dnn_dedup_cache = DnnSpatialDedupCache(
                iou_threshold=dcfg.dedup_iou_threshold,
                window_s=dcfg.dedup_window_s,
                stationary_vehicle_window_s=dcfg.stationary_vehicle_window_s,
                stationary_vehicle_iou_thr=dcfg.stationary_vehicle_iou_thr,
                stationary_vehicle_max_center_shift_ratio=dcfg.stationary_vehicle_max_center_shift_ratio,
            )
            if self.cfg.dnn_async and self.dnn_classifier.available:
                self.dnn_worker = AsyncDnnWorker(
                    self._consume_dnn_job,
                    maxsize=self.cfg.dnn_queue_maxsize,
                    drop_policy="drop_oldest",
                )

        # Telemetry counters
        self.events_emitted: int = 0
        self.ttl_continuations_suppressed: int = 0
        self.dnn_spatial_dups_suppressed: int = 0
        self.slm_routed_count: int = 0
        self.stage15_lats_ms: List[float] = []
        self.stage15b_lats_ms: List[float] = []
        self.stage15b_frames_evaluated: List[int] = []

    def reset_segment(self) -> List[str]:
        """Flush active tracks on segment discontinuity and reset MOG2."""
        lines = self._flush_active(record_cooldown=False)
        self.pipeline.reset_segment()
        return lines

    def _should_route_slm(
        self,
        semantic_category: str,
        novelty: NoveltyResult,
        is_continuation: bool,
        is_dnn_spatial_dup: bool = False,
    ) -> bool:
        if is_continuation or is_dnn_spatial_dup or self.cfg.slm_mode == "off" or self.cfg.slm_route_policy == "none":
            return False
        if semantic_category in ("SHADOW_OR_GLARE", "STATIC_ARTIFACT", "LIGHT_TRANSITION"):
            return False
        policy = self.cfg.slm_route_policy
        if policy in ("ambiguous_only", "unusual_only"):
            return semantic_category in ("AMBIGUOUS_MOTION", "UNVERIFIED_MOTION")
        if policy in ("ambiguous_or_novel", "unusual_or_novel"):
            return semantic_category in ("AMBIGUOUS_MOTION", "UNVERIFIED_MOTION") or novelty.novelty_bucket == "NOVEL"
        return False

    @staticmethod
    def _build_ordered_snaps(tr: Dict[str, Any]) -> List[Tuple[str, np.ndarray, Tuple[int, int, int, int]]]:
        """Build deduplicated snapshot list ordered [F2 (peak_area), F1 (entry), F3 (last)] for early-exit."""
        snaps = tr.get("snaps") or {}
        ordered: List[Tuple[str, np.ndarray, Tuple[int, int, int, int]]] = []
        seen_fi: set[int] = set()
        for slot_lbl, key in (("F2", "peak"), ("F1", "entry"), ("F3", "last")):
            item = snaps.get(key)
            if item is None:
                continue
            fi, fr, bx = item
            if fi in seen_fi or fr is None:
                continue
            seen_fi.add(fi)
            ordered.append((slot_lbl, fr, bx))
        return ordered

    def _consume_dnn_job(self, job: Tuple[Dict[str, Any], List[Tuple[str, np.ndarray, Tuple[int, int, int, int]]], bool]) -> Dict[str, Any]:
        tr, ordered_snaps, record_cooldown = job
        assert self.dnn_classifier is not None
        fallback_cat = tr["semantic_cat"] or "SHADOW_OR_GLARE"
        dnn_res = self.dnn_classifier.classify_track_frames(ordered_snaps, fallback_cat)
        # Release snapshot references immediately to keep RSS bounded
        ordered_snaps.clear()
        line = self._emit_finalized_track(tr, record_cooldown=record_cooldown, dnn_res=dnn_res)
        if line is not None:
            with self._dnn_emit_lock:
                self._dnn_emitted_lines.append(line)
        return {"frames_evaluated": dnn_res.frames_evaluated, "latency_ms": dnn_res.latency_ms}

    def _drain_async_dnn_lines(self) -> List[str]:
        with self._dnn_emit_lock:
            if not self._dnn_emitted_lines:
                return []
            out = list(self._dnn_emitted_lines)
            self._dnn_emitted_lines.clear()
            return out

    def _finalize_track(self, tr: Dict[str, Any], *, record_cooldown: bool = False) -> Optional[str]:
        if tr["hits"] < self.cfg.min_track_hits:
            if "snaps" in tr:
                tr["snaps"].clear()
            return None

        ordered_snaps = self._build_ordered_snaps(tr)
        if "snaps" in tr:
            tr["snaps"].clear()

        if self.dnn_classifier is not None and self.dnn_classifier.available and ordered_snaps:
            if self.dnn_worker is not None:
                ok = self.dnn_worker.submit((tr, ordered_snaps, record_cooldown))
                if ok:
                    return None
                # Queue full fallback: emit synchronously without DNN
            else:
                fallback_cat = tr["semantic_cat"] or "SHADOW_OR_GLARE"
                dnn_res = self.dnn_classifier.classify_track_frames(ordered_snaps, fallback_cat)
                ordered_snaps.clear()
                return self._emit_finalized_track(tr, record_cooldown=record_cooldown, dnn_res=dnn_res)

        ordered_snaps.clear()
        return self._emit_finalized_track(tr, record_cooldown=record_cooldown, dnn_res=None)

    def _emit_finalized_track(
        self,
        tr: Dict[str, Any],
        *,
        record_cooldown: bool = False,
        dnn_res: Optional[Stage15bResult] = None,
    ) -> Optional[str]:
        dur_f = max(1, tr["last_frame"] - tr["first_frame"] + 1)
        dur_s = max(0.0, (tr["last_ts_ms"] - tr["first_ts_ms"]) / 1000.0)
        if dur_s <= 0.0:
            dur_s = float(dur_f) / max(1.0, float(self.cfg.source_fps))
        sec60 = int(round(float(np.median(tr["sectors"])))) % 60
        s_bin = (sec60 * self.novelty_table.num_sectors) // 60
        h_px = int(round(float(np.median(tr["h_pxs"]))))
        sem_cat = tr["semantic_cat"] or "SHADOW_OR_GLARE"
        first_box = tr["first_bbox"]
        last_box = tr["last_bbox"]

        dnn_used = False
        dnn_model = self.dnn_classifier.cfg.model_tag if self.dnn_classifier is not None else "none"
        dnn_conf = 0.0
        dnn_frame_slot: Optional[str] = None
        dnn_raw_class: Optional[str] = None
        dnn_filtered_reason: Optional[str] = None
        dnn_spatial_dup = False
        det_bbox_out: Optional[List[int]] = None
        dnn_frame_idx_out: Optional[int] = None
        dnn_ts_ms_out: Optional[int] = None

        if dnn_res is not None:
            sem_cat = dnn_res.semantic_category
            dnn_used = bool(dnn_res.dnn_used)
            dnn_model = dnn_res.dnn_model
            dnn_conf = float(dnn_res.dnn_conf)
            dnn_frame_slot = dnn_res.dnn_frame_slot
            dnn_raw_class = dnn_res.dnn_raw_class
            dnn_filtered_reason = dnn_res.dnn_filtered_reason
            if dnn_res.det_bbox is not None:
                det_bbox_out = [int(v) for v in dnn_res.det_bbox]
            if dnn_frame_slot is not None:
                slot_key = {"F1": "entry", "F2": "peak", "F3": "last"}.get(dnn_frame_slot)
                snap_meta = (tr.get("snap_meta") or {}).get(slot_key) if slot_key else None
                if snap_meta is not None:
                    dnn_frame_idx_out = int(snap_meta[0])
                    dnn_ts_ms_out = int(snap_meta[1])
            if dnn_res.frames_evaluated > 0:
                self.stage15b_lats_ms.append(float(dnn_res.latency_ms))
                self.stage15b_frames_evaluated.append(int(dnn_res.frames_evaluated))
            if self.dnn_dedup_cache is not None and dnn_res.det_bbox is not None:
                dnn_spatial_dup, dedup_reason = self.dnn_dedup_cache.check_and_record_with_reason(
                    self.cfg.cam_id, sem_cat, tr["first_ts_ms"], dnn_res.det_bbox
                )
                if dedup_reason is not None and dnn_filtered_reason is None:
                    dnn_filtered_reason = dedup_reason
                if dnn_spatial_dup:
                    self.dnn_spatial_dups_suppressed += 1

        hb = compute_hour_bucket(tr["first_ts_ms"], self.novelty_table.num_hour_buckets)
        ir_mode: Optional[bool] = tr.get("is_ir_mode")
        nov_hb = hb if self.cfg.use_multiday_context_keys else -1
        nov_ir = ir_mode if self.cfg.use_multiday_context_keys else None
        nov_cls = (
            sem_cat
            if (self.cfg.use_multiday_context_keys and self.cfg.use_semantic_class_in_novelty)
            else None
        )

        is_cont = bool(tr.get("ttl_continuation", False))
        if is_cont or dnn_spatial_dup:
            if is_cont:
                self.ttl_continuations_suppressed += 1
            nov = self.novelty_table.score_only(
                self.cfg.cam_id,
                sec60,
                h_px,
                dur_f,
                duration_s=dur_s,
                hour_bucket=nov_hb,
                is_ir_mode=nov_ir,
                semantic_class=nov_cls,
            )
        else:
            nov = self.novelty_table.score_and_record(
                self.cfg.cam_id,
                sec60,
                h_px,
                dur_f,
                duration_s=dur_s,
                hour_bucket=nov_hb,
                is_ir_mode=nov_ir,
                semantic_class=nov_cls,
            )

        slm_enqueued = False
        if self._should_route_slm(sem_cat, nov, is_cont, is_dnn_spatial_dup=dnn_spatial_dup):
            self.slm_routed_count += 1
            if self.slm_queue is not None:
                slm_payload = {
                    "candidate_id": tr["track_id"],
                    "d_top1": int(round(float(np.median(tr["d1s"])))),
                    "margin_1_2": round(float(np.median(tr["margins"])), 4),
                    "structural_dist": int(round(float(np.median(tr["sdists"])))),
                    "hw_ratio": round(float(last_box[3]) / max(1.0, float(last_box[2])), 3),
                    "fill_ratio": round(float(tr["last_area"]) / max(1.0, float(last_box[2] * last_box[3])), 3),
                    "area_px": int(tr["last_area"]),
                    "hits": int(tr["hits"]),
                    "age_frames": int(dur_f),
                    "semantic_category": sem_cat,
                    "novelty_score_q8": nov.novelty_score_q8,
                    "top_3": [{"class": sem_cat, "dist_l1": int(round(float(np.median(tr["d1s"]))))}],
                }
                slm_enqueued = self.slm_queue.submit(slm_payload)

        # Only record into CooldownCache when explicitly marked as a TTL-triggered expiry
        if record_cooldown and bool(tr.get("ttl_expired", False)):
            self.cooldown_cache.record_expiry(
                self.cfg.cam_id, s_bin, sem_cat, tr["last_frame"], tr["last_ts_ms"], last_box
            )

        fw, fh = self.pipeline.cfg.frame_wh
        x, y, bw, bh = last_box
        feet_xy = (int(round(float(np.median(tr["feet_xs"])))), int(round(float(np.median(tr["feet_ys"])))))
        line = build_event_jsonl_v1_0(
            node_id=self.cfg.node_id,
            camera_id=self.camera_id_str,
            frame_idx=tr["last_frame"],
            track_id=tr["track_id"],
            bbox_norm=[x / float(fw), y / float(fh), bw / float(fw), bh / float(fh)],
            semantic_category=sem_cat,
            novelty=nov,
            dist_l1=int(round(float(np.median(tr["d1s"])))),
            geo60_margin=float(np.median(tr["margins"])),
            sector_60=sec60,
            feet_xy=feet_xy,
            bbox_h_px=h_px,
            slm_invoked=slm_enqueued,
            latency_ms=tr.get("stage15_ms", 0.0),
            timestamp_ms=tr["first_ts_ms"],
            hour_bucket=hb,
            is_ir_mode=ir_mode,
            extra_payload={
                "ttl_continuation": is_cont,
                "duration_frames": dur_f,
                "duration_s": round(dur_s, 2),
                "hits": int(tr["hits"]),
                "first_bbox": list(first_box),
                "stage15_reason_code": str(tr.get("reason_code", "")),
                "slm_role": str(self.cfg.slm_mode) if slm_enqueued else "none",
                "slm_hint": "advisory_pending" if slm_enqueued else "not_invoked",
                "dnn_used": dnn_used,
                "dnn_model": dnn_model if dnn_used else None,
                "dnn_conf": round(dnn_conf, 3),
                "dnn_frame_slot": dnn_frame_slot,
                "dnn_slot": dnn_frame_slot,
                "det_bbox": det_bbox_out,
                "dnn_frame_idx": dnn_frame_idx_out,
                "dnn_ts_ms": dnn_ts_ms_out,
                "dnn_spatial_dup": dnn_spatial_dup,
                "dnn_raw_class": dnn_raw_class,
                "dnn_filtered_reason": dnn_filtered_reason,
            },
        )
        self.events_emitted += 1
        return line

    def _flush_active(self, *, record_cooldown: bool = True) -> List[str]:
        lines: List[str] = []
        for tr in list(self._active.values()):
            ln = self._finalize_track(tr, record_cooldown=record_cooldown)
            if ln is not None:
                lines.append(ln)
        self._active.clear()
        return lines

    def process_frame(self, frame: np.ndarray, timestamp_ms: int) -> List[str]:
        """Process one BGR/gray frame through Stage 0 -> 2; return any newly finalized JSONL v1.0 lines."""
        self._frame_idx += 1
        self._last_ts_ms = int(timestamp_ms)
        emitted: List[str] = self._drain_async_dnn_lines()

        res = self.pipeline.process_frame(frame, int(timestamp_ms))
        fw, fh = frame.shape[1], frame.shape[0]
        # Feed CooldownCache STRICTLY from actual freeze TTL expirations on this frame
        for exp_box in self.pipeline.last_expired_freeze_boxes_full:
            exp_sec60 = int(project_roi_to_ray(exp_box, (fw, fh)).sector_60)
            exp_bin = (exp_sec60 * self.novelty_table.num_sectors) // 60
            # Match any overlapping active track to inherit its semantic category; else wildcard "*"
            ex, ey, ew, eh = exp_box
            matched_cat = "*"
            for tr in self._active.values():
                tx, ty, tw, th = tr["last_bbox"]
                if ex < tx + tw and ex + ew > tx and ey < ty + th and ey + eh > ty:
                    tr["ttl_expired"] = True
                    if tr.get("semantic_cat"):
                        matched_cat = tr["semantic_cat"]
            self.cooldown_cache.record_expiry(
                self.cfg.cam_id, exp_bin, matched_cat, self._frame_idx, int(timestamp_ms), exp_box
            )

        if res.is_warmup or res.ir_suppressed:
            return emitted

        for tr in self._active.values():
            tr["missed"] += 1
        used: set[int] = set()
        gray_full: Optional[np.ndarray] = None

        for ev in res.optic_evals:
            x, y, bw, bh = ev.bbox
            cx, cy = x + bw * 0.5, y + bh * 0.5
            best_tid: Optional[int] = None
            best_d2 = self._max_dist_sq
            for tid, tr in self._active.items():
                if tid in used:
                    continue
                d2 = (cx - tr["cx"]) ** 2 + (cy - tr["cy"]) ** 2
                if d2 <= best_d2:
                    best_d2, best_tid = d2, tid

            sec60 = int(project_roi_to_ray((x, y, bw, bh), (fw, fh), contour_area=ev.area).sector_60)
            if best_tid is None:
                best_tid = self._next_tid
                self._next_tid += 1
                self._active[best_tid] = {
                    "track_id": best_tid,
                    "cx": cx,
                    "cy": cy,
                    "first_frame": self._frame_idx,
                    "last_frame": self._frame_idx,
                    "first_ts_ms": int(timestamp_ms),
                    "last_ts_ms": int(timestamp_ms),
                    "first_bbox": ev.bbox,
                    "last_bbox": ev.bbox,
                    "last_area": int(ev.area),
                    "hits": 0,
                    "missed": 0,
                    "feet_xs": [],
                    "feet_ys": [],
                    "h_pxs": [],
                    "sectors": [],
                    "d1s": [],
                    "sdists": [],
                    "margins": [],
                    "semantic_cat": None,
                    "stage15_ms": 0.0,
                    "ttl_continuation": False,
                    "peak_area": 0,
                    "snaps": {},
                    "snap_meta": {},
                }
            tr = self._active[best_tid]
            tr["cx"], tr["cy"], tr["missed"] = cx, cy, 0
            tr["last_frame"], tr["last_ts_ms"] = self._frame_idx, int(timestamp_ms)
            tr["last_bbox"], tr["last_area"] = ev.bbox, int(ev.area)
            tr["hits"] += 1
            tr["feet_xs"].append(ev.feet_xy[0])
            tr["feet_ys"].append(ev.feet_xy[1])
            tr["h_pxs"].append(ev.bbox_h_px)
            tr["sectors"].append(sec60)
            tr["d1s"].append(ev.dist_l1)
            tr["sdists"].append(ev.structural_dist)
            tr["margins"].append(ev.margin_1_2)
            used.add(best_tid)

            # Bounded 3-snapshot ring buffer (entry / peak_area / last) ONLY when Stage 1.5b DNN is enabled
            if self.dnn_classifier is not None and self.dnn_classifier.available:
                box_area = int(bw * bh)
                snaps = tr["snaps"]
                snap_meta = tr["snap_meta"]
                if tr["hits"] == self.cfg.min_track_hits and "entry" not in snaps:
                    snaps["entry"] = (self._frame_idx, frame.copy(), ev.bbox)
                    snap_meta["entry"] = (self._frame_idx, int(timestamp_ms))
                if box_area > tr["peak_area"]:
                    tr["peak_area"] = box_area
                    snaps["peak"] = (self._frame_idx, frame.copy(), ev.bbox)
                    snap_meta["peak"] = (self._frame_idx, int(timestamp_ms))
                if tr["hits"] >= self.cfg.min_track_hits:
                    snaps["last"] = (self._frame_idx, frame.copy(), ev.bbox)
                    snap_meta["last"] = (self._frame_idx, int(timestamp_ms))

            if tr["hits"] == self.cfg.min_track_hits:
                if gray_full is None:
                    gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
                x0, y0 = max(0, x), max(0, y)
                x1, y1 = min(fw, x + bw), min(fh, y + bh)
                crop_g = gray_full[y0:y1, x0:x1]
                if crop_g.size > 16:
                    t0_ir = time.perf_counter_ns()
                    feats = extract_ir_bitmap_features(crop_g, enable_autocorr=False)
                    med_geo = {
                        "dist_l1": int(round(float(np.median(tr["d1s"])))),
                        "structural_dist": int(round(float(np.median(tr["sdists"])))),
                        "margin_1_2": float(np.median(tr["margins"])),
                        "hw_ratio": float(bh) / max(1.0, float(bw)),
                        "fill_ratio": float(ev.area) / max(1.0, float(bw * bh)),
                    }
                    sem = classify_stage15_semantic(med_geo, feats, hits=tr["hits"])
                    lat_ms = (time.perf_counter_ns() - t0_ir) / 1e6
                    tr["semantic_cat"] = sem.semantic_category
                    tr["reason_code"] = sem.reason_code
                    tr["is_ir_mode"] = estimate_is_ir_mode(frame)
                    tr["stage15_ms"] = round(lat_ms, 3)
                    self.stage15_lats_ms.append(lat_ms)

                    s_bin = (sec60 * self.novelty_table.num_sectors) // 60
                    tr["ttl_continuation"] = self.cooldown_cache.is_ttl_continuation(
                        self.cfg.cam_id,
                        s_bin,
                        sem.semantic_category,
                        tr["first_frame"],
                        tr["first_ts_ms"],
                        tr["first_bbox"],
                    )

        for tid in [k for k, v in self._active.items() if v["missed"] > self.cfg.max_track_missed]:
            tr = self._active.pop(tid)
            ln = self._finalize_track(tr, record_cooldown=True)
            if ln is not None:
                emitted.append(ln)

        return emitted

    def save_novelty_state(self, path: str | Path) -> None:
        self.novelty_table.save_json(path)

    def load_novelty_state(self, path: str | Path) -> None:
        self.novelty_table = SpatialTemporalNoveltyTable.load_json(path)

    def close(self) -> List[str]:
        """Flush remaining tracks and shut down optional `AsyncDnnWorker` and `AsyncSlmQueue` cleanly."""
        lines = self._flush_active(record_cooldown=False)
        if self.dnn_worker is not None:
            self.dnn_worker.close(timeout_s=15.0)
            lines.extend(self._drain_async_dnn_lines())
        if self.slm_queue is not None:
            self.slm_queue.close()
        return lines


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Optic Nerve v1.1 Unified Stage 0->2 Scene Event Runner")
    parser.add_argument("--video", required=True, help="Input video file path")
    parser.add_argument("--cam-id", type=int, default=1, help="Numeric camera ID (default: 1)")
    parser.add_argument("--node-id", default="optic-node-v1-1", help="JSONL node_id")
    parser.add_argument("--out-jsonl", default="-", help="Output JSONL path or '-' for stdout")
    parser.add_argument("--novelty-state", default="", help="Optional path to load/save novelty table JSON")
    parser.add_argument(
        "--slm-policy",
        choices=["none", "ambiguous_only", "ambiguous_or_novel", "unusual_only", "unusual_or_novel"],
        default="ambiguous_only",
    )
    parser.add_argument("--slm-mode", choices=["off", "advisory_text_only"], default="advisory_text_only")
    parser.add_argument("--no-slm", action="store_true", help="Disable live AsyncSlmQueue calls")
    parser.add_argument("--enable-dnn", action="store_true", help="Enable Stage 1.5b YOLOX-S 640 cv2.dnn classifier")
    parser.add_argument("--dnn-sync", action="store_true", help="Run Stage 1.5b DNN synchronously (batch mode)")
    parser.add_argument("--dnn-allowed-classes", default="", help="Comma-separated allowed DNN classes (empty = all)")
    parser.add_argument("--dnn-min-area-px", type=int, default=0, help="Min DNN bbox area px at 1280x720 (default: 0)")
    parser.add_argument("--dnn-min-iou", type=float, default=0.0, help="Min expanded-box IoU for DNN match (default: 0.0)")
    parser.add_argument("--source-fps", type=float, default=0.0, help="Override source FPS (0 = auto-detect from video)")
    parser.add_argument("--freeze-max-s", type=float, default=15.0, help="MOG2 freeze TTL in seconds (default: 15.0)")
    parser.add_argument("--keep-alive", default="30m", help="Ollama keep_alive duration (default: 30m)")
    args = parser.parse_args(argv)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"ERROR: cannot open video {args.video}", file=sys.stderr)
        return 1
    fps = float(args.source_fps) if args.source_fps > 0.0 else (cap.get(cv2.CAP_PROP_FPS) or 25.0)

    ncfg = CctvNightConfig.indoor_residential(
        source_fps=fps,
        ir_gate_suppress_s=1.8,
        slm_cooldown_s=3.0,
        freeze_max_s=args.freeze_max_s,
    )
    allowed_cls = (
        frozenset(c.strip() for c in args.dnn_allowed_classes.split(",") if c.strip())
        if args.dnn_allowed_classes.strip()
        else None
    )
    dcfg = Stage15bConfig(
        enabled=bool(args.enable_dnn),
        min_dnn_box_area_px=max(0, int(args.dnn_min_area_px)),
        min_overlap_iou=max(0.0, float(args.dnn_min_iou)),
        allowed_dnn_classes=allowed_cls,
    ) if args.enable_dnn else None
    rcfg = EventRunnerConfig(
        node_id=args.node_id,
        cam_id=args.cam_id,
        source_fps=fps,
        ttl_cooldown_s=3.0,
        enable_slm=(not args.no_slm and args.slm_mode != "off"),
        slm_mode="off" if args.no_slm else args.slm_mode,
        slm_route_policy="none" if args.no_slm else args.slm_policy,
        ollama_keep_alive=args.keep_alive,
        enable_stage15b_dnn=bool(args.enable_dnn),
        dnn_async=(not bool(args.dnn_sync)),
        dnn_config=dcfg,
        night_config=ncfg,
    )
    runner = SceneEventRunner(rcfg)
    if args.novelty_state and Path(args.novelty_state).exists():
        runner.load_novelty_state(args.novelty_state)

    out_fh = sys.stdout if args.out_jsonl == "-" else open(args.out_jsonl, "w", encoding="utf-8")
    f_idx = 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            ts_ms = int(round((f_idx / fps) * 1000.0))
            for ln in runner.process_frame(bgr, ts_ms):
                out_fh.write(ln + "\n")
            f_idx += 1
        for ln in runner.close():
            out_fh.write(ln + "\n")
    finally:
        cap.release()
        if out_fh is not sys.stdout:
            out_fh.close()
    if args.novelty_state:
        runner.save_novelty_state(args.novelty_state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
