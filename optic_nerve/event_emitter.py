#!/usr/bin/env python3
"""
optic_nerve.event_emitter — Zero-dependency versioned JSONL Edge Event Emitter
(schema_version = "1.0") for Edge-to-Cloud / MQTT / MCP pipelines.

Emits 4 structured event types using only Python stdlib:
  - track_created    : new moving object enters scene
  - track_classified : track matures or changes stabilized class / confidence_tier
  - track_lost       : track expires after leaving scene
  - heartbeat        : periodic node liveness + telemetry (IDLE or ACTIVE)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, IO, Optional, Sequence

SCHEMA_VERSION = "1.0"
DEFAULT_CAMERA_ID = "cam-01"


class EventEmitter:
    """Line-buffered JSONL event emitter writing to a file path or stdout (`-`)."""

    def __init__(
        self,
        destination: str | Path,
        node_id: str = "optic-node-01",
        camera_id: str = DEFAULT_CAMERA_ID,
    ) -> None:
        self.destination = str(destination)
        self.node_id = str(node_id)
        self.camera_id = str(camera_id)
        self._owns_stream = False
        self._stream: IO[str]
        self.events_emitted: int = 0
        self.bytes_written: int = 0
        self.counts_by_type: Dict[str, int] = {}

        if self.destination == "-":
            self._stream = sys.stdout
        else:
            p = Path(self.destination)
            p.parent.mkdir(parents=True, exist_ok=True)
            self._stream = open(p, "w", encoding="utf-8")
            self._owns_stream = True

    def __enter__(self) -> "EventEmitter":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_stream and not self._stream.closed:
            self._stream.flush()
            self._stream.close()

    def _emit(self, event_type: str, frame_idx: int, payload: Dict[str, Any]) -> Dict[str, Any]:
        envelope: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "node_id": self.node_id,
            "event_type": event_type,
            "timestamp_ms": int(time.time() * 1000),
            "frame_idx": int(frame_idx),
            "payload": payload,
        }
        line = json.dumps(envelope, separators=(",", ":"), ensure_ascii=False) + "\n"
        self._stream.write(line)
        self._stream.flush()
        self.events_emitted += 1
        self.bytes_written += len(line.encode("utf-8"))
        self.counts_by_type[event_type] = self.counts_by_type.get(event_type, 0) + 1
        return envelope

    def _attach_ray_fields(
        self,
        payload: Dict[str, Any],
        *,
        camera_id: Optional[str] = None,
        ray_azimuth_deg: float = 0.0,
        ray_elevation_deg: float = 0.0,
        angular_vel_deg_s: Sequence[float] = (0.0, 0.0),
        entropy_spike: bool = False,
    ) -> None:
        vel = list(angular_vel_deg_s)
        vx = round(float(vel[0]), 4) if len(vel) >= 1 else 0.0
        vy = round(float(vel[1]), 4) if len(vel) >= 2 else 0.0
        payload["camera_id"] = str(camera_id if camera_id is not None else self.camera_id)
        payload["ray_azimuth_deg"] = round(float(ray_azimuth_deg), 4)
        payload["ray_elevation_deg"] = round(float(ray_elevation_deg), 4)
        payload["angular_vel_deg_s"] = [vx, vy]
        payload["entropy_spike"] = bool(entropy_spike)

    def emit_track_created(
        self,
        frame_idx: int,
        track_id: int,
        bbox: Sequence[float],
        area_ratio: float,
        label: Optional[str] = None,
        confidence: Optional[float] = None,
        mode: Optional[str] = None,
        camera_id: Optional[str] = None,
        ray_azimuth_deg: float = 0.0,
        ray_elevation_deg: float = 0.0,
        angular_vel_deg_s: Sequence[float] = (0.0, 0.0),
        entropy_spike: bool = False,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "track_id": int(track_id),
            "bbox": [round(float(v), 4) for v in bbox],
            "area_ratio": round(float(area_ratio), 4),
        }
        self._attach_ray_fields(
            payload,
            camera_id=camera_id,
            ray_azimuth_deg=ray_azimuth_deg,
            ray_elevation_deg=ray_elevation_deg,
            angular_vel_deg_s=angular_vel_deg_s,
            entropy_spike=entropy_spike,
        )
        if label is not None:
            payload["label"] = str(label)
        if confidence is not None:
            payload["confidence"] = round(float(confidence), 4)
        if mode is not None:
            payload["mode"] = str(mode)
        return self._emit("track_created", frame_idx, payload)

    def emit_track_classified(
        self,
        frame_idx: int,
        track_id: int,
        cls: str,
        confidence_tier: str,
        dist_l1: int,
        geo60_margin: float,
        bbox: Sequence[float],
        slm_invoked: bool,
        latency_ms: float,
        confidence: Optional[float] = None,
        mode: Optional[str] = None,
        camera_id: Optional[str] = None,
        ray_azimuth_deg: float = 0.0,
        ray_elevation_deg: float = 0.0,
        angular_vel_deg_s: Sequence[float] = (0.0, 0.0),
        entropy_spike: bool = False,
    ) -> Dict[str, Any]:
        conf_val = (
            round(float(confidence), 4)
            if confidence is not None
            else (0.0 if mode == "tracking_only" else round(max(0.0, min(1.0, float(geo60_margin))), 4))
        )
        payload: Dict[str, Any] = {
            "track_id": int(track_id),
            "class": str(cls),
            "label": str(cls),
            "confidence": conf_val,
            "confidence_tier": str(confidence_tier),
            "dist_l1": int(dist_l1),
            "geo60_margin": round(float(geo60_margin), 4),
            "bbox": [round(float(v), 4) for v in bbox],
            "slm_invoked": bool(slm_invoked),
            "latency_ms": round(float(latency_ms), 2),
        }
        self._attach_ray_fields(
            payload,
            camera_id=camera_id,
            ray_azimuth_deg=ray_azimuth_deg,
            ray_elevation_deg=ray_elevation_deg,
            angular_vel_deg_s=angular_vel_deg_s,
            entropy_spike=entropy_spike,
        )
        if mode is not None:
            payload["mode"] = str(mode)
        return self._emit("track_classified", frame_idx, payload)

    def emit_track_lost(
        self,
        frame_idx: int,
        track_id: int,
        final_class: str,
        duration_frames: int,
        total_detections: int,
        mode: Optional[str] = None,
        camera_id: Optional[str] = None,
        ray_azimuth_deg: float = 0.0,
        ray_elevation_deg: float = 0.0,
        angular_vel_deg_s: Sequence[float] = (0.0, 0.0),
        entropy_spike: bool = False,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "track_id": int(track_id),
            "final_class": str(final_class),
            "duration_frames": int(duration_frames),
            "total_detections": int(total_detections),
        }
        self._attach_ray_fields(
            payload,
            camera_id=camera_id,
            ray_azimuth_deg=ray_azimuth_deg,
            ray_elevation_deg=ray_elevation_deg,
            angular_vel_deg_s=angular_vel_deg_s,
            entropy_spike=entropy_spike,
        )
        if mode is not None:
            payload["mode"] = str(mode)
        return self._emit("track_lost", frame_idx, payload)

    def emit_heartbeat(
        self,
        frame_idx: int,
        state: str,
        active_tracks: int,
        fps_vision: float,
        idle_gate_ratio: float,
        slm_calls_total: int,
        mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "state": str(state),
            "active_tracks": int(active_tracks),
            "fps_vision": round(float(fps_vision), 1),
            "idle_gate_ratio": round(float(idle_gate_ratio), 4),
            "slm_calls_total": int(slm_calls_total),
        }
        if mode is not None:
            payload["mode"] = str(mode)
        return self._emit("heartbeat", frame_idx, payload)
