#!/usr/bin/env python3
"""
optic_nerve.stage15b_dnn — Generic Scene-Class ONNX Classifier (`YOLOX-S 640`) via `cv2.dnn` CPU.

Strictly generic scene classes (no individual person identification):
  - `PERSON_DETECTED`   (COCO id 0: person)
  - `VEHICLE_DETECTED`  (COCO ids 1, 2, 3, 5, 6, 7: bicycle/car/motorcycle/bus/train/truck)
  - `ANIMAL_DETECTED`   (COCO ids 14..23: bird/cat/dog/horse/sheep/cow/elephant/bear/zebra/giraffe)
  - `OBJECT_DETECTED`   (any other COCO class)
  - Clean fallback when no detection overlaps the MOG2 track: preserves `SHADOW_OR_GLARE`,
    `STATIC_ARTIFACT`, `LIGHT_TRANSITION`, and maps any other unconfirmed motion to `UNVERIFIED_MOTION`
    (never emitting `HUMAN_SILHOUETTE` without visual confirmation).
"""
from __future__ import annotations

import os
import hashlib
import logging
import math
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

YOLOX_S_DEFAULT_PATH = os.environ.get("YOLOX_S_MODEL_PATH", "models/yolox_s.onnx")
YOLOX_S_DEFAULT_SHA256 = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"

STAGE15B_GENERIC_CATEGORIES = frozenset({
    "PERSON_DETECTED",
    "VEHICLE_DETECTED",
    "ANIMAL_DETECTED",
    "OBJECT_DETECTED",
    "UNVERIFIED_MOTION",
    "SHADOW_OR_GLARE",
    "STATIC_ARTIFACT",
    "LIGHT_TRANSITION",
})

COCO_NAMES: Tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
)

VEHICLE_COCO_IDS = frozenset({1, 2, 3, 5, 6, 7})
ANIMAL_COCO_IDS = frozenset({14, 15, 16, 17, 18, 19, 20, 21, 22, 23})


def map_coco_id_to_generic(coco_id: int) -> str:
    """Map a COCO-80 class id strictly to a generic scene category."""
    cid = int(coco_id)
    if cid == 0:
        return "PERSON_DETECTED"
    if cid in VEHICLE_COCO_IDS:
        return "VEHICLE_DETECTED"
    if cid in ANIMAL_COCO_IDS:
        return "ANIMAL_DETECTED"
    return "OBJECT_DETECTED"


def clean_stage15b_fallback(fallback_ir_category: str) -> str:
    """Never emit `HUMAN_SILHOUETTE` without visual confirmation; map unconfirmed motion to `UNVERIFIED_MOTION`."""
    cat = str(fallback_ir_category or "")
    if cat in ("SHADOW_OR_GLARE", "STATIC_ARTIFACT", "LIGHT_TRANSITION"):
        return cat
    return "UNVERIFIED_MOTION"


def box_iou_xywh(a: Sequence[int], b: Sequence[int]) -> float:
    ax1, ay1, aw, ah = int(a[0]), int(a[1]), int(a[2]), int(a[3])
    bx1, by1, bw, bh = int(b[0]), int(b[1]), int(b[2]), int(b[3])
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    return float(inter) / float(max(1, aw * ah + bw * bh - inter))


def expand_box_xywh(box: Sequence[int], ratio: float = 0.20) -> Tuple[int, int, int, int]:
    x, y, w, h = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    dx = int(round(w * ratio))
    dy = int(round(h * ratio))
    return (x - dx, y - dy, w + 2 * dx, h + 2 * dy)


@dataclass(frozen=True)
class Stage15bConfig:
    """
    Configuration for `YoloxStage15bClassifier` (YOLOX-S 640 via cv2.dnn CPU).
    - `min_dnn_box_area_px`: minimum DNN bbox area in pixels at 1280x720 reference resolution (`0` = disabled).
    - `min_overlap_iou`: minimum expanded-box IoU required to associate a detection (`0.0` = `IoU > 0` or center check).
    - `allowed_dnn_classes`: optional whitelist of generic classes (e.g. `frozenset({"PERSON_DETECTED", "VEHICLE_DETECTED"})`);
      `None` allows all generic COCO classes (default, suitable for outdoor/mixed scenes).
    """
    enabled: bool = False
    model_path: str = YOLOX_S_DEFAULT_PATH
    expected_sha256: Optional[str] = YOLOX_S_DEFAULT_SHA256
    input_size: int = 640
    conf_threshold: float = 0.35
    nms_threshold: float = 0.45
    early_exit_person_conf: float = 0.50
    max_frames_per_track: int = 3
    box_expand_ratio: float = 0.20
    min_dnn_box_area_px: int = 0
    min_overlap_iou: float = 0.0
    allowed_dnn_classes: Optional[frozenset[str]] = None
    dedup_iou_threshold: float = 0.50
    dedup_window_s: float = 2.0
    stationary_vehicle_window_s: float = 90.0
    stationary_vehicle_iou_thr: float = 0.75
    stationary_vehicle_max_center_shift_ratio: float = 0.05
    # Optional normalized exclusion zones `(cx_min, cx_max, cy_max, y2_max, h_max)` in [0..1]
    # (e.g., CAM 2 upper glass pane `(0.36, 0.60, 0.20, 0.35, 0.30)` to reject exterior bleed).
    exclude_det_zones_norm: Tuple[Tuple[float, float, float, float, float], ...] = ()
    model_tag: str = "yolox_s_640"

    @classmethod
    def residential_cam(cls, cam_id: int, **overrides: Any) -> "Stage15bConfig":
        """Site-configurable residential camera preset (`CAM 1` porch/driveway, `CAM 2` hallway w/ glass guard, `CAM 3-4` indoor)."""
        cid = int(cam_id)
        if cid == 1:
            base: Dict[str, Any] = {
                "enabled": True,
                "allowed_dnn_classes": frozenset({"PERSON_DETECTED", "VEHICLE_DETECTED"}),
                "stationary_vehicle_window_s": 90.0,
                "exclude_det_zones_norm": (),
            }
        elif cid == 2:
            base = {
                "enabled": True,
                "allowed_dnn_classes": frozenset({"PERSON_DETECTED"}),
                "stationary_vehicle_window_s": 90.0,
                "exclude_det_zones_norm": ((0.36, 0.60, 0.20, 0.35, 0.30),),
            }
        else:
            base = {
                "enabled": True,
                "allowed_dnn_classes": frozenset({"PERSON_DETECTED"}),
                "stationary_vehicle_window_s": 90.0,
                "exclude_det_zones_norm": (),
            }
        base.update(overrides)
        return cls(**base)


@dataclass(frozen=True)
class DnnDetection:
    bbox: Tuple[int, int, int, int]
    coco_id: int
    coco_name: str
    generic_class: str
    confidence: float


@dataclass(frozen=True)
class Stage15bResult:
    semantic_category: str
    dnn_used: bool
    dnn_model: str
    dnn_conf: float
    dnn_frame_slot: Optional[str]
    dnn_raw_class: Optional[str]
    det_bbox: Optional[Tuple[int, int, int, int]]
    frames_evaluated: int
    latency_ms: float
    dnn_filtered_reason: Optional[str] = None


class DnnSpatialDedupCache:
    """
    Deduplicates overlapping DNN detections across distinct tracks on the same camera:
    1. Short-window dedup (`window_s`, default `2.0 s`, `IoU >= 0.50`) for all classes.
    2. Optional stationary-vehicle suppression (`VEHICLE_DETECTED` only, `stationary_vehicle_window_s=90.0`,
       `IoU >= 0.75`, center shift `<= 5%` of bbox diagonal) returning reason `"stationary_vehicle_dup"`.
       Moving vehicles (> 5% shift or IoU < 0.75) and `PERSON_DETECTED` are never suppressed by this rule.
    """

    def __init__(
        self,
        *,
        iou_threshold: float = 0.50,
        window_s: float = 2.0,
        stationary_vehicle_window_s: float = 90.0,
        stationary_vehicle_iou_thr: float = 0.75,
        stationary_vehicle_max_center_shift_ratio: float = 0.05,
    ) -> None:
        self.iou_threshold = float(iou_threshold)
        self.window_ms = max(0, int(round(float(window_s) * 1000.0)))
        self.stationary_vehicle_window_ms = max(0, int(round(float(stationary_vehicle_window_s) * 1000.0)))
        self.stationary_vehicle_iou_thr = float(stationary_vehicle_iou_thr)
        self.stationary_vehicle_max_shift = float(stationary_vehicle_max_center_shift_ratio)
        self._entries: Dict[Tuple[int, str], List[Tuple[int, Tuple[int, int, int, int]]]] = {}

    def clear(self) -> None:
        self._entries.clear()

    def check_and_record_with_reason(
        self,
        cam_id: int,
        semantic_category: str,
        timestamp_ms: int,
        det_bbox: Optional[Sequence[int]],
    ) -> Tuple[bool, Optional[str]]:
        """
        Return `(is_dup, reason)` where `reason` is `"stationary_vehicle_dup"` when suppressed as a
        parked vehicle re-trigger, or `None` for normal short-window dedup / non-duplicate.
        """
        if det_bbox is None or (self.window_ms <= 0 and self.stationary_vehicle_window_ms <= 0):
            return False, None
        box = (int(det_bbox[0]), int(det_bbox[1]), int(det_bbox[2]), int(det_bbox[3]))
        cat = str(semantic_category)
        key = (int(cam_id), cat)
        ts = int(timestamp_ms)
        max_keep_ms = max(self.window_ms * 2, self.stationary_vehicle_window_ms * 2 if cat == "VEHICLE_DETECTED" else 0)
        hist = self._entries.get(key, [])
        fresh = [(t0, b0) for (t0, b0) in hist if abs(ts - t0) <= max_keep_ms]

        # 1. Standard short-window spatial dedup (all classes; abs handles concurrent track out-of-order closure)
        if self.window_ms > 0:
            for t0, b0 in fresh:
                if abs(ts - t0) <= self.window_ms and box_iou_xywh(box, b0) >= self.iou_threshold:
                    self._entries[key] = fresh[-32:]
                    return True, None

        # 2. Stationary parked-vehicle suppression (VEHICLE_DETECTED only)
        if cat == "VEHICLE_DETECTED" and self.stationary_vehicle_window_ms > 0:
            cx, cy = box[0] + box[2] * 0.5, box[1] + box[3] * 0.5
            diag = max(1.0, math.hypot(box[2], box[3]))
            for idx_e, (t0, b0) in enumerate(fresh):
                if abs(ts - t0) <= self.stationary_vehicle_window_ms:
                    if box_iou_xywh(box, b0) >= self.stationary_vehicle_iou_thr:
                        cx0, cy0 = b0[0] + b0[2] * 0.5, b0[1] + b0[3] * 0.5
                        if math.hypot(cx - cx0, cy - cy0) <= (self.stationary_vehicle_max_shift * diag):
                            # Refresh parked timestamp monotonically without double-counting
                            fresh[idx_e] = (max(ts, t0), b0)
                            self._entries[key] = fresh[-32:]
                            return True, "stationary_vehicle_dup"

        fresh.append((ts, box))
        self._entries[key] = fresh[-32:]
        return False, None

    def check_and_record(
        self,
        cam_id: int,
        semantic_category: str,
        timestamp_ms: int,
        det_bbox: Optional[Sequence[int]],
    ) -> bool:
        """Backward-compatible boolean wrapper around `check_and_record_with_reason`."""
        is_dup, _reason = self.check_and_record_with_reason(cam_id, semantic_category, timestamp_ms, det_bbox)
        return is_dup


def letterbox_yolox_bgr(bgr: np.ndarray, input_size: int = 640) -> Tuple[np.ndarray, float]:
    """
    Exact validated YOLOX preprocessing:
    aspect-preserving letterbox with pad=114, BGR order, float32 [0..255] (no /255).
    """
    h, w = bgr.shape[:2]
    r = min(float(input_size) / float(max(1, h)), float(input_size) / float(max(1, w)))
    nw, nh = max(1, int(w * r)), max(1, int(h * r))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    padded = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
    padded[:nh, :nw] = resized
    blob = padded.transpose(2, 0, 1)[None, ...].astype(np.float32)
    return blob, r


class YoloxStage15bClassifier:
    """
    Stage 1.5b ONNX visual classifier (`yolox_s.onnx`, 640x640) powered by OpenCV `cv2.dnn` CPU.
    Fails gracefully (`available=False`) if the ONNX file is missing or fails SHA-256 / load checks.
    """

    def __init__(self, config: Optional[Stage15bConfig] = None) -> None:
        self.cfg = config if config is not None else Stage15bConfig()
        self.available: bool = False
        self.load_error: Optional[str] = None
        self._net: Optional[Any] = None
        self._lock = threading.Lock()

        # Precompute YOLOX anchor grid for input_size (strides 8, 16, 32 -> 8400 anchors at 640)
        grids, expanded_strides = [], []
        for s in (8, 16, 32):
            hs = self.cfg.input_size // s
            ws = self.cfg.input_size // s
            xv, yv = np.meshgrid(np.arange(ws), np.arange(hs))
            grid = np.stack((xv, yv), 2).reshape(1, -1, 2)
            grids.append(grid)
            expanded_strides.append(np.full((*grid.shape[:2], 1), s, dtype=np.float32))
        self._grids = np.concatenate(grids, axis=1).astype(np.float32)
        self._strides = np.concatenate(expanded_strides, axis=1).astype(np.float32)

        self._try_load()

    def _try_load(self) -> None:
        p = Path(self.cfg.model_path)
        if not p.exists() or not p.is_file():
            self.load_error = f"ONNX model not found: {p}"
            logger.warning("[stage15b_dnn] %s — falling back cleanly to Stage 1.5 IR.", self.load_error)
            return
        try:
            if self.cfg.expected_sha256:
                h = hashlib.sha256(p.read_bytes()).hexdigest()
                if h.lower() != self.cfg.expected_sha256.lower():
                    self.load_error = f"SHA-256 mismatch for {p}: got {h}, expected {self.cfg.expected_sha256}"
                    logger.warning("[stage15b_dnn] %s — falling back cleanly.", self.load_error)
                    return
            net = cv2.dnn.readNetFromONNX(str(p))
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            self._net = net
            self.available = True
        except Exception as exc:
            self.load_error = f"Failed to load ONNX model {p}: {exc}"
            logger.warning("[stage15b_dnn] %s — falling back cleanly.", self.load_error)

    def decode_outputs(
        self,
        raw_out: np.ndarray,
        scale_r: float,
        orig_wh: Tuple[int, int],
        *,
        conf_threshold: Optional[float] = None,
    ) -> List[DnnDetection]:
        """Decode raw YOLOX `(1, N, 85)` tensor into per-class NMS `DnnDetection` list."""
        thr = self.cfg.conf_threshold if conf_threshold is None else float(conf_threshold)
        w, h = int(orig_wh[0]), int(orig_wh[1])
        preds = raw_out[0].copy()
        preds[:, :2] = (preds[:, :2] + self._grids[0]) * self._strides[0]
        preds[:, 2:4] = np.exp(preds[:, 2:4]) * self._strides[0]

        obj_conf = preds[:, 4]
        cls_scores = preds[:, 5:]
        cls_ids = np.argmax(cls_scores, axis=1)
        cls_conf = cls_scores[np.arange(len(cls_ids)), cls_ids]
        scores = obj_conf * cls_conf

        keep = scores >= thr
        if not np.any(keep):
            return []

        boxes_xywh = preds[keep, :4] / max(1e-6, float(scale_r))
        scores_k = scores[keep]
        cls_k = cls_ids[keep]

        x1 = np.clip(boxes_xywh[:, 0] - boxes_xywh[:, 2] * 0.5, 0, w)
        y1 = np.clip(boxes_xywh[:, 1] - boxes_xywh[:, 3] * 0.5, 0, h)
        bw = np.clip(boxes_xywh[:, 2], 1, w)
        bh = np.clip(boxes_xywh[:, 3], 1, h)

        # Per-class NMS via coordinate offset trick
        dets: List[DnnDetection] = []
        for cid_val in np.unique(cls_k):
            mask_c = cls_k == cid_val
            sub_idx = np.nonzero(mask_c)[0]
            nms_boxes = np.stack([x1[sub_idx], y1[sub_idx], bw[sub_idx], bh[sub_idx]], axis=1).tolist()
            sub_scores = scores_k[sub_idx].tolist()
            kept = cv2.dnn.NMSBoxes(nms_boxes, sub_scores, thr, self.cfg.nms_threshold)
            if len(kept) > 0:
                for k in np.array(kept).flatten():
                    j = sub_idx[int(k)]
                    cid = int(cls_k[j])
                    cname = COCO_NAMES[cid] if 0 <= cid < len(COCO_NAMES) else f"coco_{cid}"
                    dets.append(DnnDetection(
                        bbox=(int(round(x1[j])), int(round(y1[j])), int(round(bw[j])), int(round(bh[j]))),
                        coco_id=cid,
                        coco_name=cname,
                        generic_class=map_coco_id_to_generic(cid),
                        confidence=round(float(scores_k[j]), 3),
                    ))
        dets.sort(key=lambda d: d.confidence, reverse=True)
        return dets

    def detect_frame(self, bgr: np.ndarray) -> Tuple[List[DnnDetection], float]:
        """Run one forward pass on a BGR frame; returns `(detections, latency_ms)`."""
        if not self.available or self._net is None or bgr is None or bgr.size == 0:
            return [], 0.0
        img = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR) if bgr.ndim == 2 else bgr
        h, w = img.shape[:2]
        blob, r = letterbox_yolox_bgr(img, self.cfg.input_size)
        t0 = time.perf_counter()
        with self._lock:
            self._net.setInput(blob)
            out = self._net.forward()
        lat_ms = (time.perf_counter() - t0) * 1000.0
        dets = self.decode_outputs(out, r, (w, h))
        return dets, lat_ms

    def match_track_bbox_with_reason(
        self,
        mog2_bbox: Sequence[int],
        dets: Sequence[DnnDetection],
        *,
        frame_wh: Tuple[int, int] = (1280, 720),
    ) -> Tuple[Optional[DnnDetection], Optional[str]]:
        """
        Match a MOG2 box against detections applying optional `min_dnn_box_area_px`,
        `min_overlap_iou`, `allowed_dnn_classes`, and `exclude_det_zones_norm` filters.
        Returns `(matched_detection_or_None, filtered_reason_or_None)`.
        """
        exp = expand_box_xywh(mog2_bbox, self.cfg.box_expand_ratio)
        ex, ey, ew, eh = exp
        tx, ty, tw, th = int(mog2_bbox[0]), int(mog2_bbox[1]), int(mog2_bbox[2]), int(mog2_bbox[3])
        tcx, tcy = tx + tw * 0.5, ty + th * 0.5
        fw = max(1.0, float(frame_wh[0]))
        fh = max(1.0, float(frame_wh[1]))
        cands: List[Tuple[int, float, float, DnnDetection]] = []
        filtered_reason: Optional[str] = None

        for d in dets:
            if d.confidence < self.cfg.conf_threshold:
                continue
            dx, dy, dw, dh = d.bbox
            dcx, dcy = dx + dw * 0.5, dy + dh * 0.5
            iou = box_iou_xywh(exp, d.bbox)
            t_in_d = (dx <= tcx <= dx + dw) and (dy <= tcy <= dy + dh)
            d_in_e = (ex <= dcx <= ex + ew) and (ey <= dcy <= ey + eh)
            overlaps_loose = (iou > 0.0) or t_in_d or d_in_e
            if not overlaps_loose:
                continue

            if self.cfg.min_overlap_iou > 0.0 and iou < self.cfg.min_overlap_iou:
                if filtered_reason is None:
                    filtered_reason = f"min_iou:{iou:.3f}<{self.cfg.min_overlap_iou:.3f}"
                continue
            dnn_area = int(dw * dh)
            if self.cfg.min_dnn_box_area_px > 0 and dnn_area < self.cfg.min_dnn_box_area_px:
                if filtered_reason is None:
                    filtered_reason = f"min_area:{dnn_area}<{self.cfg.min_dnn_box_area_px}"
                continue
            if self.cfg.allowed_dnn_classes is not None and d.generic_class not in self.cfg.allowed_dnn_classes:
                if filtered_reason is None:
                    filtered_reason = f"class_not_allowed:{d.generic_class}"
                continue
            if self.cfg.exclude_det_zones_norm:
                ncx = dcx / fw
                ncy = dcy / fh
                ny2 = (dy + dh) / fh
                nh = dh / fh
                in_excluded_zone = False
                for cx_min, cx_max, cy_max, y2_max, h_max in self.cfg.exclude_det_zones_norm:
                    if (cx_min <= ncx <= cx_max) and (ncy <= cy_max) and (ny2 <= y2_max) and (nh <= h_max):
                        in_excluded_zone = True
                        break
                if in_excluded_zone:
                    if filtered_reason is None:
                        filtered_reason = "excluded_zone"
                    continue

            prio = 2 if d.generic_class == "PERSON_DETECTED" else 1
            cands.append((prio, d.confidence, iou, d))

        if not cands:
            return None, filtered_reason
        cands.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        return cands[0][3], None

    def match_track_bbox(
        self,
        mog2_bbox: Sequence[int],
        dets: Sequence[DnnDetection],
    ) -> Optional[DnnDetection]:
        """Match a MOG2 box against detections (`IoU > 0` or center inside expanded `±20%` box)."""
        det, _reason = self.match_track_bbox_with_reason(mog2_bbox, dets)
        return det

    def classify_track_frames(
        self,
        frames_and_boxes: Sequence[Tuple[str, np.ndarray, Sequence[int]]],
        fallback_ir_category: str,
    ) -> Stage15bResult:
        """
        Evaluate up to `max_frames_per_track` (default 3) snapshots `(slot_label, bgr_frame, mog2_bbox)`.
        Exits early as soon as `PERSON_DETECTED` reaches `early_exit_person_conf` (default 0.50).
        If no detection overlaps the track (or all overlapping detections are filtered), uses clean fallback
        (`UNVERIFIED_MOTION`, never `HUMAN_SILHOUETTE`).
        """
        if not self.available or not frames_and_boxes:
            return Stage15bResult(
                semantic_category=str(fallback_ir_category) if not self.available else clean_stage15b_fallback(fallback_ir_category),
                dnn_used=False,
                dnn_model=self.cfg.model_tag,
                dnn_conf=0.0,
                dnn_frame_slot=None,
                dnn_raw_class=None,
                det_bbox=None,
                frames_evaluated=0,
                latency_ms=0.0,
                dnn_filtered_reason=None,
            )

        best_det: Optional[DnnDetection] = None
        best_slot: Optional[str] = None
        last_filtered_reason: Optional[str] = None
        total_lat = 0.0
        n_eval = 0

        for slot_lbl, frame, mog_box in list(frames_and_boxes)[: self.cfg.max_frames_per_track]:
            dets, lat_ms = self.detect_frame(frame)
            total_lat += lat_ms
            n_eval += 1
            m, f_reason = self.match_track_bbox_with_reason(
                mog_box, dets, frame_wh=(frame.shape[1], frame.shape[0])
            )
            if f_reason is not None and last_filtered_reason is None:
                last_filtered_reason = f_reason
            if m is not None:
                if best_det is None or (
                    (m.generic_class == "PERSON_DETECTED" and best_det.generic_class != "PERSON_DETECTED")
                    or (m.generic_class == best_det.generic_class and m.confidence > best_det.confidence)
                ):
                    best_det = m
                    best_slot = str(slot_lbl)
                if m.generic_class == "PERSON_DETECTED" and m.confidence >= self.cfg.early_exit_person_conf:
                    break

        if best_det is not None:
            return Stage15bResult(
                semantic_category=best_det.generic_class,
                dnn_used=True,
                dnn_model=self.cfg.model_tag,
                dnn_conf=best_det.confidence,
                dnn_frame_slot=best_slot,
                dnn_raw_class=best_det.coco_name,
                det_bbox=best_det.bbox,
                frames_evaluated=n_eval,
                latency_ms=round(total_lat, 2),
                dnn_filtered_reason=None,
            )

        return Stage15bResult(
            semantic_category=clean_stage15b_fallback(fallback_ir_category),
            dnn_used=True,
            dnn_model=self.cfg.model_tag,
            dnn_conf=0.0,
            dnn_frame_slot=None,
            dnn_raw_class=None,
            det_bbox=None,
            frames_evaluated=n_eval,
            latency_ms=round(total_lat, 2),
            dnn_filtered_reason=last_filtered_reason,
        )


class AsyncDnnWorker:
    """
    Bounded non-blocking background worker (`maxsize=16`) for Stage 1.5b DNN classification
    so CPU inference (`~132 ms`) never stalls real-time Stage 0 frame capture.
    """

    def __init__(
        self,
        consumer_fn: Callable[[Any], Any],
        *,
        maxsize: int = 16,
        drop_policy: str = "drop_oldest",
    ) -> None:
        self._consumer = consumer_fn
        self.maxsize = max(1, int(maxsize))
        self.drop_policy = str(drop_policy)
        self._q: queue.Queue[Optional[Tuple[Any, Optional[Callable[[Any], None]]]]] = queue.Queue(maxsize=self.maxsize)
        self._results: queue.Queue[Any] = queue.Queue()
        self._lock = threading.Lock()
        self._closed = False
        self.submitted = 0
        self.completed = 0
        self.dropped = 0
        self.max_depth = 0
        self.total_frames_evaluated = 0
        self._thread = threading.Thread(target=self._run, name="optic-stage15b-dnn", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                self._q.task_done()
                break
            payload, cb = item
            try:
                res = self._consumer(payload)
                frames_ev = int(getattr(res, "frames_evaluated", 0)) if not isinstance(res, dict) else int(res.get("frames_evaluated", 0))
                with self._lock:
                    self.completed += 1
                    self.total_frames_evaluated += frames_ev
                if cb is not None:
                    cb(res)
                else:
                    self._results.put(res)
            except Exception as exc:
                logger.warning("[AsyncDnnWorker] consumer error: %s", exc)
            finally:
                self._q.task_done()

    def submit(self, payload: Any, callback: Optional[Callable[[Any], None]] = None) -> bool:
        with self._lock:
            if self._closed:
                return False
            self.submitted += 1
        try:
            self._q.put_nowait((payload, callback))
        except queue.Full:
            if self.drop_policy == "drop_oldest":
                try:
                    self._q.get_nowait()
                    self._q.task_done()
                    with self._lock:
                        self.dropped += 1
                except queue.Empty:
                    pass
                try:
                    self._q.put_nowait((payload, callback))
                except queue.Full:
                    with self._lock:
                        self.dropped += 1
                    return False
            else:
                with self._lock:
                    self.dropped += 1
                return False
        depth = self._q.qsize()
        with self._lock:
            if depth > self.max_depth:
                self.max_depth = depth
        return True

    def poll_results(self) -> List[Any]:
        out: List[Any] = []
        while True:
            try:
                out.append(self._results.get_nowait())
            except queue.Empty:
                break
        return out

    def drain(self, timeout_s: float = 15.0) -> None:
        t0 = time.perf_counter()
        while (self._q.unfinished_tasks > 0) and (time.perf_counter() - t0) < float(timeout_s):
            time.sleep(0.01)

    def close(self, timeout_s: float = 5.0) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self.drain(timeout_s=timeout_s)
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=max(0.1, float(timeout_s)))

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            avg_f = round(self.total_frames_evaluated / float(self.completed), 2) if self.completed > 0 else 0.0
            return {
                "submitted": self.submitted,
                "completed": self.completed,
                "dropped": self.dropped,
                "pending": self._q.qsize(),
                "max_depth": self.max_depth,
                "avg_frames_evaluated": avg_f,
                "drop_policy": self.drop_policy,
            }
