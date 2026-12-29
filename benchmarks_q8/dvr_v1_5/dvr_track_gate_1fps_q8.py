#!/usr/bin/env python3
"""
Opt-in pure-integer 1 fps causal multi-frame tracker, VETO_TRACK_MAX,
stationary strict gate (G4: IoU >= 150 && net_disp < 32), and 1D LUT mask resize.

Strictly pure integer: 0 floats, 0 '/', 0 '//', 0 '%'.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


def resize_nearest_mask_lut(
    mask: bytes, x1: int, y1: int, x2: int, y2: int, full_w: int, full_h: int
) -> bytes:
    """Bit-exact aspect-preserving 128x128 nearest-neighbor mask crop using 1D X-LUT."""
    cw = x2 - x1
    if cw < 1:
        cw = 1
    ch = y2 - y1
    if ch < 1:
        ch = 1
    side = cw if cw >= ch else ch
    cx = (x1 + x2) >> 1
    cy = (y1 + y2) >> 1
    sx0 = cx - (side >> 1)
    sy0 = cy - (side >> 1)

    sx_map: List[Tuple[int, int]] = []
    dx = 0
    while dx < 128:
        sx = sx0 + ((dx * side) >> 7)
        if 0 <= sx < full_w:
            sx_map.append((dx, sx))
        dx += 1

    out_mask = bytearray(16384)
    if not sx_map:
        return bytes(out_mask)

    if len(sx_map) == 128:
        sxs = [sx for _, sx in sx_map]
        dy = 0
        while dy < 128:
            sy = sy0 + ((dy * side) >> 7)
            if 0 <= sy < full_h:
                row_off = sy * full_w
                di = dy << 7
                out_mask[di : di + 128] = bytes(mask[row_off + sx] for sx in sxs)
            dy += 1
    else:
        dy = 0
        while dy < 128:
            sy = sy0 + ((dy * side) >> 7)
            if 0 <= sy < full_h:
                row_off = sy * full_w
                di = dy << 7
                for dx_i, sx in sx_map:
                    out_mask[di + dx_i] = mask[row_off + sx]
            dy += 1
    return bytes(out_mask)


def bbox_iou_lt_q8(b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int], thr_q8: int) -> bool:
    """True iff IoU(b1, b2) * 256 < thr_q8 (pure integer, 0 division)."""
    ix1 = b1[0] if b1[0] > b2[0] else b2[0]
    iy1 = b1[1] if b1[1] > b2[1] else b2[1]
    ix2 = b1[2] if b1[2] < b2[2] else b2[2]
    iy2 = b1[3] if b1[3] < b2[3] else b2[3]
    if ix2 < ix1 or iy2 < iy1:
        return 0 < thr_q8
    inter = (ix2 - ix1 + 1) * (iy2 - iy1 + 1)
    a1 = (b1[2] - b1[0] + 1) * (b1[3] - b1[1] + 1)
    a2 = (b2[2] - b2[0] + 1) * (b2[3] - b2[1] + 1)
    union = a1 + a2 - inter
    return (inter << 8) < (thr_q8 * union)


def majority_vote_track_q8(
    preds: List[int], vetos: List[int], max_fg_area: int, cat_area_cap: int = 7500
) -> Tuple[int, int]:
    """
    Temporal majority vote + VETO_TRACK_MAX:
      If majority == cat (1) and max_fg_area > cat_area_cap -> (-1, 1) (veto).
    """
    c_pers = 0
    c_cat = 0
    c_abst = 0
    c_veto = 0
    i = 0
    while i < len(preds):
        p = preds[i]
        if p == 0:
            c_pers += 1
        elif p == 1:
            c_cat += 1
        else:
            c_abst += 1
            if i < len(vetos) and vetos[i]:
                c_veto += 1
        i += 1
    if c_pers > c_cat and c_pers >= c_abst:
        return 0, 0
    if c_cat > c_pers and c_cat >= c_abst:
        if cat_area_cap > 0 and max_fg_area > cat_area_cap:
            return -1, 1
        return 1, 0
    if c_pers > 0 and c_pers == c_cat and c_pers >= c_abst:
        return 0, 0
    return -1, (1 if c_veto > 0 and c_veto >= (c_abst >> 1) else 0)


@dataclass
class TrackState1FpsQ8:
    tid: int
    clip: str
    cam: str
    reg: str
    first_s_idx: int
    last_s_idx: int
    first_cx: int
    first_cy: int
    last_cx: int
    last_cy: int
    first_bbox: Tuple[int, int, int, int]
    last_bbox: Tuple[int, int, int, int]
    hits: int = 1
    total_path_px: int = 0
    net_disp_px: int = 0
    max_fg_area: int = 0
    preds: List[int] = field(default_factory=list)
    vetos: List[int] = field(default_factory=list)


class CausalTracker1FpsQ8:
    """
    Pure-integer causal tracker calibrated for 1 fps:
      - Association: |dx| <= 96 and |dy| <= 96 within same (clip, reg)
      - Gap tolerance: max_missed = 2 samples (2 s), track_ttl = 6 samples (6 s)
      - VETO_TRACK_MAX: cat_area_cap = 7500
      - G4 stationary strict: reject if IoU(first, last) * 256 >= 150 and net_disp < 32
    """

    def __init__(
        self,
        max_dx: int = 96,
        max_dy: int = 96,
        max_missed: int = 2,
        track_ttl: int = 6,
        cat_area_cap: int = 7500,
    ) -> None:
        self.max_dx = max_dx
        self.max_dy = max_dy
        self.max_missed = max_missed
        self.track_ttl = track_ttl
        self.cat_area_cap = cat_area_cap
        self._next_tid = 1
        self.active: List[TrackState1FpsQ8] = []
        self.closed: List[TrackState1FpsQ8] = []

    def step_frame(self, s_idx: int) -> None:
        kept: List[TrackState1FpsQ8] = []
        for tr in self.active:
            if s_idx - tr.last_s_idx > self.track_ttl:
                self.closed.append(tr)
            else:
                kept.append(tr)
        self.active = kept

    def update(
        self,
        clip: str,
        cam: str,
        reg: str,
        s_idx: int,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        fg_area: int,
        pred_class: int,
        veto_applied: int,
    ) -> TrackState1FpsQ8:
        cx = (x1 + x2) >> 1
        cy = (y1 + y2) >> 1
        bbox = (x1, y1, x2, y2)

        best_tr: Optional[TrackState1FpsQ8] = None
        best_dist = 0x7FFFFFFF
        for tr in self.active:
            if tr.clip != clip or tr.reg != reg:
                continue
            gap = s_idx - tr.last_s_idx
            if gap <= 0 or gap > (self.max_missed + 1):
                continue
            dx = cx - tr.last_cx
            if dx < 0:
                dx = -dx
            dy = cy - tr.last_cy
            if dy < 0:
                dy = -dy
            if dx <= self.max_dx and dy <= self.max_dy:
                d = dx + dy
                if d < best_dist:
                    best_dist = d
                    best_tr = tr

        if best_tr is None:
            tr = TrackState1FpsQ8(
                tid=self._next_tid,
                clip=clip,
                cam=cam,
                reg=reg,
                first_s_idx=s_idx,
                last_s_idx=s_idx,
                first_cx=cx,
                first_cy=cy,
                last_cx=cx,
                last_cy=cy,
                first_bbox=bbox,
                last_bbox=bbox,
                max_fg_area=fg_area,
            )
            self._next_tid += 1
            self.active.append(tr)
        else:
            tr = best_tr
            dx = cx - tr.last_cx
            if dx < 0:
                dx = -dx
            dy = cy - tr.last_cy
            if dy < 0:
                dy = -dy
            tr.total_path_px += dx + dy
            tr.last_cx = cx
            tr.last_cy = cy
            tr.last_s_idx = s_idx
            tr.last_bbox = bbox
            tr.hits += 1
            if fg_area > tr.max_fg_area:
                tr.max_fg_area = fg_area
            ndx = cx - tr.first_cx
            if ndx < 0:
                ndx = -ndx
            ndy = cy - tr.first_cy
            if ndy < 0:
                ndy = -ndy
            tr.net_disp_px = ndx + ndy

        tr.preds.append(pred_class)
        tr.vetos.append(veto_applied)
        return tr

    def passes_g1(
        self, tr: TrackState1FpsQ8, min_hits: int = 2, min_disp: int = 16, min_path: int = 24
    ) -> bool:
        return tr.hits >= min_hits and (tr.net_disp_px >= min_disp or tr.total_path_px >= min_path)

    def passes_g4_stationary_strict(
        self,
        tr: TrackState1FpsQ8,
        min_hits: int = 2,
        min_disp: int = 16,
        min_path: int = 24,
        iou_thr_q8: int = 150,
        disp_cap: int = 32,
    ) -> bool:
        if not self.passes_g1(tr, min_hits=min_hits, min_disp=min_disp, min_path=min_path):
            return False
        if tr.net_disp_px < disp_cap and not bbox_iou_lt_q8(tr.first_bbox, tr.last_bbox, iou_thr_q8):
            return False
        return True

    def vote_track(self, tr: TrackState1FpsQ8) -> Tuple[int, int]:
        return majority_vote_track_q8(tr.preds, tr.vetos, tr.max_fg_area, self.cat_area_cap)
