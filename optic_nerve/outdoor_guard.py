#!/usr/bin/env python3
"""
optic_nerve.outdoor_guard — Pure-CPU anti-shadow and anti-ghosting guard
for outdoor fixed-camera scenes (sun/cast shadows, stop-and-go pedestrians,
and newly-uncovered background ghosts).

Design principles:
  1. Strict cast-shadow rejection: OpenCV MOG2 with `detectShadows=True`
     binarized strictly at `fg_mask > 200` (discarding shadow value 127)
     BEFORE morphological operations, reinforced by Lab chroma constancy.
  2. Conservative learning rate (`active_bg_lr` ~ 0.001–0.002) when tracks are
     active + selective Q8 background protection inside live track bboxes so
     briefly stopped objects are not absorbed into the background model;
     learning accelerates automatically when the scene is idle (0 active tracks).
  3. Fast inter-frame grayscale delta (`absdiff`) to measure real internal
     motion energy per candidate ROI and heal expired ghost ROIs back into the
     background model.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from optic_nerve._core.cue_consensus import TemporalBackgroundModel
from optic_nerve._core.fast_retina import FastCandidate

_KERNEL_OPEN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_KERNEL_CLOSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_KERNEL_DILATE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def bg_lr_to_motion_shift(bg_lr: float) -> int:
    """
    Map a continuous background learning rate (e.g. 0.001–0.002) to the
    corresponding integer Q8 EMA shift for `TemporalBackgroundModel`.
      shift=3 -> ~0.0305  (fast warmup)
      shift=4 -> ~0.0152  (idle adaptation)
      shift=7 -> ~0.0019  (conservative active)
      shift=8 -> ~0.00093 (very conservative active)
    """
    lr = max(0.0002, min(0.05, float(bg_lr)))
    shift = int(round(math.log2(0.244 / lr)))
    return max(3, min(10, shift))


def _bbox_norm_to_px(
    bbox_norm: Tuple[float, float, float, float],
    width: int,
    height: int,
    margin: int = 0,
) -> Tuple[int, int, int, int]:
    bx, by, bw, bh = bbox_norm
    x1 = max(0, int(math.floor(bx * width)) - margin)
    y1 = max(0, int(math.floor(by * height)) - margin)
    x2 = min(width, int(math.ceil((bx + bw) * width)) + margin)
    y2 = min(height, int(math.ceil((by + bh) * height)) + margin)
    return x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)


class OutdoorMotionGuard:
    """
    Lightweight pure-CPU outdoor guard running at <=256px resolution (<1 ms/frame).
    """

    def __init__(
        self,
        *,
        max_dim: int = 256,
        active_bg_lr: float = 0.0015,
        idle_bg_lr: float = 0.015,
        warmup_bg_lr: float = 0.05,
        shadow_reject: bool = True,
        enable_fg_bg_lock: bool = True,
        mog2_var_threshold: float = 24.0,
        mog2_shadow_threshold: float = 0.5,
    ) -> None:
        self.max_dim = max(64, int(max_dim))
        self.active_bg_lr = max(0.0002, min(0.05, float(active_bg_lr)))
        self.idle_bg_lr = max(self.active_bg_lr, min(0.1, float(idle_bg_lr)))
        self.warmup_bg_lr = max(self.idle_bg_lr, min(0.25, float(warmup_bg_lr)))
        self.shadow_reject = bool(shadow_reject)
        self.enable_fg_bg_lock = bool(enable_fg_bg_lock)

        self.active_motion_shift = bg_lr_to_motion_shift(self.active_bg_lr)
        self.idle_motion_shift = bg_lr_to_motion_shift(self.idle_bg_lr)
        self.warmup_motion_shift = 3

        self._mog2: Optional[cv2.BackgroundSubtractorMOG2] = None
        if self.shadow_reject:
            self._mog2 = cv2.createBackgroundSubtractorMOG2(
                history=300,
                varThreshold=float(mog2_var_threshold),
                detectShadows=True,
            )
            self._mog2.setShadowThreshold(float(mog2_shadow_threshold))

        self._prev_gray: Optional[np.ndarray] = None
        self._mog2_frames: int = 0
        self.shadows_rejected_total: int = 0
        self.ghost_heals_total: int = 0

    def resize_small(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Downscale frame to `<= max_dim` matching `_core` processing dimensions."""
        h, w = frame_bgr.shape[:2]
        m = max(h, w)
        if m <= self.max_dim:
            return frame_bgr
        scale = self.max_dim / float(m)
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        return cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_AREA)

    def select_motion_shift(self, *, is_warmup: bool, has_active_tracks: bool) -> int:
        if is_warmup:
            return self.warmup_motion_shift
        return self.active_motion_shift if has_active_tracks else self.idle_motion_shift

    def select_learning_rate(self, *, is_warmup: bool, has_active_tracks: bool) -> float:
        if is_warmup:
            return self.warmup_bg_lr
        return self.active_bg_lr if has_active_tracks else self.idle_bg_lr

    def compute_frame_diff(self, frame_small: np.ndarray) -> np.ndarray:
        """Compute fast inter-frame grayscale `absdiff` (uint8, 0..255)."""
        gray = cv2.cvtColor(frame_small, cv2.COLOR_BGR2GRAY)
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            diff = np.zeros_like(gray, dtype=np.uint8)
        else:
            diff = cv2.absdiff(gray, self._prev_gray)
        self._prev_gray = gray
        return diff

    def update_shadow_mask(
        self,
        frame_small: np.ndarray,
        *,
        learning_rate: float,
        morph: bool = True,
    ) -> Optional[np.ndarray]:
        """
        Update MOG2 with `detectShadows=True` and strictly binarize `fg_mask > 200`
        (discarding shadow value 127) BEFORE morphological filtering.
        """
        if self._mog2 is None:
            return None
        raw_fg = self._mog2.apply(frame_small, learningRate=float(learning_rate))
        self._mog2_frames += 1
        # Strict foreground binarization: discard shadow pixels (127) without int64 np.where temp
        _, strict_fg = cv2.threshold(raw_fg, 200, 255, cv2.THRESH_BINARY)
        if morph:
            strict_fg = cv2.morphologyEx(strict_fg, cv2.MORPH_OPEN, _KERNEL_OPEN)
            strict_fg = cv2.morphologyEx(strict_fg, cv2.MORPH_CLOSE, _KERNEL_CLOSE)
        return strict_fg

    def snapshot_bg(
        self,
        bg_model: TemporalBackgroundModel,
    ) -> Optional[Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]]:
        """Snapshot Q8 background planes before an update when protecting live tracks."""
        if not self.enable_fg_bg_lock or bg_model.bg_luma_q8 is None:
            return None
        luma = bg_model.bg_luma_q8.copy()
        ca = bg_model.bg_chroma_a_q8.copy() if bg_model.bg_chroma_a_q8 is not None else None
        cb = bg_model.bg_chroma_b_q8.copy() if bg_model.bg_chroma_b_q8 is not None else None
        return (luma, ca, cb)

    def restore_protected_rois(
        self,
        bg_model: TemporalBackgroundModel,
        snapshot: Optional[Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]],
        protected_bboxes: Sequence[Tuple[float, float, float, float]],
    ) -> None:
        """
        Restore pre-update Q8 background pixels inside confirmed live track bboxes
        so a stopped person is never absorbed into `TemporalBackgroundModel`.
        """
        if snapshot is None or not protected_bboxes or bg_model.bg_luma_q8 is None:
            return
        snap_l, snap_a, snap_b = snapshot
        bh, bw = bg_model.bg_luma_q8.shape[:2]
        if snap_l.shape != (bh, bw):
            return
        for bbox in protected_bboxes:
            x1, y1, x2, y2 = _bbox_norm_to_px(bbox, bw, bh, margin=3)
            bg_model.bg_luma_q8[y1:y2, x1:x2] = snap_l[y1:y2, x1:x2]
            if snap_a is not None and bg_model.bg_chroma_a_q8 is not None:
                bg_model.bg_chroma_a_q8[y1:y2, x1:x2] = snap_a[y1:y2, x1:x2]
            if snap_b is not None and bg_model.bg_chroma_b_q8 is not None:
                bg_model.bg_chroma_b_q8[y1:y2, x1:x2] = snap_b[y1:y2, x1:x2]

    def heal_ghost_roi(
        self,
        bg_model: TemporalBackgroundModel,
        frame_small: np.ndarray,
        bbox_norm: Tuple[float, float, float, float],
        *,
        frame_lab: Optional[np.ndarray] = None,
    ) -> None:
        """
        Immediately heal an expired ghost region back into `TemporalBackgroundModel`
        so newly uncovered static background stops triggering ghost blobs.
        """
        if bg_model.bg_luma_q8 is None:
            return
        bh, bw = bg_model.bg_luma_q8.shape[:2]
        if frame_lab is not None and frame_lab.shape[:2] == (bh, bw):
            lab = frame_lab
        else:
            if frame_small.shape[:2] != (bh, bw):
                resized = cv2.resize(frame_small, (bw, bh), interpolation=cv2.INTER_AREA)
            else:
                resized = frame_small
            lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
        x1, y1, x2, y2 = _bbox_norm_to_px(bbox_norm, bw, bh, margin=4)

        bg_model.bg_luma_q8[y1:y2, x1:x2] = lab[y1:y2, x1:x2, 0].astype(np.uint16) << 8
        if bg_model.bg_chroma_a_q8 is not None:
            bg_model.bg_chroma_a_q8[y1:y2, x1:x2] = lab[y1:y2, x1:x2, 1].astype(np.uint16) << 8
        if bg_model.bg_chroma_b_q8 is not None:
            bg_model.bg_chroma_b_q8[y1:y2, x1:x2] = lab[y1:y2, x1:x2, 2].astype(np.uint16) << 8

        # Also accelerate MOG2 convergence on the healed frame so foliage/ghosts clear immediately
        if self._mog2 is not None:
            self._mog2.apply(frame_small, learningRate=0.15)
        self.ghost_heals_total += 1

    def _estimate_lab_shadow_ratio(
        self,
        frame_small: np.ndarray,
        bg_model: TemporalBackgroundModel,
        mask_bool: np.ndarray,
        *,
        frame_lab: Optional[np.ndarray] = None,
    ) -> float:
        """Estimate fraction of `mask_bool` pixels that are pure darker-luma cast shadows."""
        if bg_model.bg_luma_q8 is None or bg_model.bg_chroma_a_q8 is None or bg_model.bg_chroma_b_q8 is None:
            return 0.0
        bh, bw = bg_model.bg_luma_q8.shape[:2]
        if mask_bool.shape != (bh, bw):
            return 0.0
        n_pix = int(mask_bool.sum())
        if n_pix == 0:
            return 0.0

        if frame_lab is not None and frame_lab.shape[:2] == (bh, bw):
            lab = frame_lab
        else:
            resized = frame_small if frame_small.shape[:2] == (bh, bw) else cv2.resize(frame_small, (bw, bh), interpolation=cv2.INTER_AREA)
            lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
        l_cur = lab[:, :, 0][mask_bool].astype(np.int16)
        a_cur = lab[:, :, 1][mask_bool].astype(np.int16)
        b_cur = lab[:, :, 2][mask_bool].astype(np.int16)

        l_bg = (bg_model.bg_luma_q8[mask_bool] >> 8).astype(np.int16)
        a_bg = (bg_model.bg_chroma_a_q8[mask_bool] >> 8).astype(np.int16)
        b_bg = (bg_model.bg_chroma_b_q8[mask_bool] >> 8).astype(np.int16)

        # Cast shadow: darker than background (0.35*L_bg <= L_cur <= 0.92*L_bg) with nearly unchanged chroma
        l_darker = (l_cur < (l_bg - 8)) & (l_cur * 100 >= l_bg * 35) & (l_cur * 100 <= l_bg * 92)
        chroma_diff = np.abs(a_cur - a_bg) + np.abs(b_cur - b_bg)
        is_shadow = l_darker & (chroma_diff <= 14)
        return float(is_shadow.sum()) / float(n_pix)

    def refine_candidates(
        self,
        candidates: List[FastCandidate],
        frame_small: np.ndarray,
        frame_diff: np.ndarray,
        strict_fg_mask: Optional[np.ndarray],
        bg_model: TemporalBackgroundModel,
        min_area_ratio: float = 0.005,
        *,
        frame_lab: Optional[np.ndarray] = None,
    ) -> List[Tuple[FastCandidate, float]]:
        """
        Compute inter-frame `motion_energy` per candidate and trim/reject outdoor
        cast-shadow regions using `strict_fg_mask` (MOG2 > 200) + Lab shadow check.
        Returns list of `(candidate, motion_energy)` tuples.
        """
        self._last_lab_cache: Optional[np.ndarray] = frame_lab
        if not candidates:
            return []

        dh, dw = frame_diff.shape[:2]
        fg_dilated: Optional[np.ndarray] = None
        if self.shadow_reject and strict_fg_mask is not None and self._mog2_frames >= 8:
            fg_dilated = cv2.dilate(strict_fg_mask, _KERNEL_DILATE, iterations=1)

        lab_cache: Optional[np.ndarray] = frame_lab
        out: List[Tuple[FastCandidate, float]] = []
        for cand in candidates:
            x1, y1, x2, y2 = _bbox_norm_to_px(cand.bbox_norm, dw, dh, margin=0)
            roi_diff = frame_diff[y1:y2, x1:x2]
            motion_energy = float(roi_diff.mean()) if roi_diff.size > 0 else 0.0

            if fg_dilated is not None and cand.raw_mask is not None and cand.raw_mask.ndim == 2:
                rh, rw = cand.raw_mask.shape[:2]
                fg_match = (
                    fg_dilated
                    if fg_dilated.shape == (rh, rw)
                    else cv2.resize(fg_dilated, (rw, rh), interpolation=cv2.INTER_NEAREST)
                )
                cand_bool = cand.raw_mask > 0
                cand_area = int(cand_bool.sum())
                if cand_area > 0:
                    strict_overlap = cand_bool & (fg_match > 0)
                    overlap_area = int(strict_overlap.sum())
                    keep_ratio = overlap_area / float(cand_area)

                    # 1. Pure cast-shadow rejection (fails MOG2 > 200 AND looks like Lab cast shadow)
                    if keep_ratio < 0.08:
                        if lab_cache is None and bg_model.bg_luma_q8 is not None:
                            bh, bw = bg_model.bg_luma_q8.shape[:2]
                            src = (
                                frame_small
                                if frame_small.shape[:2] == (bh, bw)
                                else cv2.resize(frame_small, (bw, bh), interpolation=cv2.INTER_AREA)
                            )
                            lab_cache = cv2.cvtColor(src, cv2.COLOR_BGR2LAB)
                            self._last_lab_cache = lab_cache
                        shadow_ratio = self._estimate_lab_shadow_ratio(
                            frame_small, bg_model, cand_bool, frame_lab=lab_cache
                        )
                        if shadow_ratio >= 0.55:
                            self.shadows_rejected_total += 1
                            continue

                    # 2. Tighten bounding box when an attached cast shadow inflates the candidate
                    if 0.15 <= keep_ratio < 0.85:
                        ys, xs = np.nonzero(strict_overlap)
                        min_px = max(16, int(round(min_area_ratio * rh * rw * 0.5)))
                        if xs.size >= min_px:
                            nx1, nx2 = int(xs.min()), int(xs.max()) + 1
                            ny1, ny2 = int(ys.min()), int(ys.max()) + 1
                            cand.bbox_norm = (
                                nx1 / float(rw),
                                ny1 / float(rh),
                                (nx2 - nx1) / float(rw),
                                (ny2 - ny1) / float(rh),
                            )
                            cand.area_ratio = overlap_area / float(rh * rw)
                            # Recompute motion energy on the tightened core ROI
                            tx1, ty1, tx2, ty2 = _bbox_norm_to_px(cand.bbox_norm, dw, dh, margin=0)
                            troi = frame_diff[ty1:ty2, tx1:tx2]
                            motion_energy = float(troi.mean()) if troi.size > 0 else 0.0

            out.append((cand, motion_energy))
        return out
