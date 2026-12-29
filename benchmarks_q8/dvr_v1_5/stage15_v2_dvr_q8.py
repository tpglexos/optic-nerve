#!/usr/bin/env python3
"""
Stage 1.5 v2 DVR opt-in pure-integer utilities for optic_nerve_v1_5.

All core functions operate strictly in pure integer arithmetic:
  - 0 floating-point operations or float literals
  - 0 '/', '//', or '%' operators in core hot paths (uses >> 5 and multiplicative checks)
  - Fixed 20x12 (32x32 px) hot-zone grid for 640x360 frames
"""

from __future__ import annotations

from dataclasses import dataclass
import ctypes
import hashlib
from typing import Dict, List, Optional, Sequence, Tuple


GRID_W = 20
GRID_H = 12
GRID_CELLS = 240  # 20 * 12 for 640x360 with >> 5


def unpack_strong_count_safe(res: Tuple[int, int]) -> Tuple[int, int]:
    """Safely unpack (fg_area, strong_cnt) from strong_count_luma_q8, enforcing strong_cnt <= fg_area."""
    fg_area = int(res[0])
    strong_cnt = int(res[1])
    if fg_area < 0 or strong_cnt < 0 or strong_cnt > fg_area:
        raise ValueError(f"Invalid (fg_area, strong_cnt) unpack: ({fg_area}, {strong_cnt})")
    return fg_area, strong_cnt


@dataclass
class CcBoxQ8:
    x1: int
    y1: int
    x2: int
    y2: int
    bw: int
    bh: int
    fg_area: int
    strong_px_q8: int
    edges_touched: int = 0
    cc_rank: int = 1


def can_merge_vertical_q8(a: CcBoxQ8, b: CcBoxQ8) -> bool:
    """Pure-integer vertical merge predicate (0 floats, 0 div/mod)."""
    if a.strong_px_q8 < 96 or b.strong_px_q8 < 96:
        return False

    x_left = a.x1 if a.x1 > b.x1 else b.x1
    x_right = a.x2 if a.x2 < b.x2 else b.x2
    ov_x = x_right - x_left + 1
    if ov_x <= 0:
        return False

    min_bw = a.bw if a.bw < b.bw else b.bw
    if ov_x * 100 < 45 * min_bw:
        return False

    if a.y2 < b.y1:
        gap_y = b.y1 - a.y2
    elif b.y2 < a.y1:
        gap_y = a.y1 - b.y2
    else:
        gap_y = 0
    if gap_y > 16:
        return False

    nx1 = a.x1 if a.x1 < b.x1 else b.x1
    nx2 = a.x2 if a.x2 > b.x2 else b.x2
    ny1 = a.y1 if a.y1 < b.y1 else b.y1
    ny2 = a.y2 if a.y2 > b.y2 else b.y2
    nbw = nx2 - nx1 + 1
    nbh = ny2 - ny1 + 1
    max_bw = a.bw if a.bw > b.bw else b.bw
    if nbw > 165 or nbw * 100 > 135 * max_bw:
        return False
    if nbh < nbw:
        return False
    return True


def cc_merge_boxes_q8(ccs: Sequence[CcBoxQ8]) -> Tuple[Optional[CcBoxQ8], int, List[int]]:
    """Greedily merge vertical body-part CCs starting from CC#1. Returns (merged_box, merged_n, used_indices)."""
    if not ccs:
        return None, 0, []

    first = ccs[0]
    base = CcBoxQ8(
        x1=first.x1, y1=first.y1, x2=first.x2, y2=first.y2,
        bw=first.bw, bh=first.bh, fg_area=first.fg_area,
        strong_px_q8=first.strong_px_q8, edges_touched=first.edges_touched,
        cc_rank=first.cc_rank,
    )
    used_list: List[int] = [0]
    used_set = {0}
    changed = True
    while changed:
        changed = False
        idx = 0
        while idx < len(ccs):
            if idx not in used_set:
                cand = ccs[idx]
                if can_merge_vertical_q8(base, cand):
                    used_set.add(idx)
                    used_list.append(idx)
                    changed = True
                    if cand.x1 < base.x1:
                        base.x1 = cand.x1
                    if cand.y1 < base.y1:
                        base.y1 = cand.y1
                    if cand.x2 > base.x2:
                        base.x2 = cand.x2
                    if cand.y2 > base.y2:
                        base.y2 = cand.y2
                    base.bw = base.x2 - base.x1 + 1
                    base.bh = base.y2 - base.y1 + 1
                    base.fg_area += cand.fg_area
                    if cand.edges_touched > base.edges_touched:
                        base.edges_touched = cand.edges_touched
            idx += 1
    return base, len(used_list), used_list


class HotZoneGrid20x12Q8:
    """
    Fixed 20x12 (32x32 px cell via >> 5) integer hot-zone filter for 640x360.

    Modes:
      - "offline_cap": accepts at most `offline_cap` detections per (regime_bit, cell)
      - "runtime_cooldown": suppresses repeating cell triggers (>= M in window W)
        for `cooldown` samples, unless fg_area >= area_bypass (default 4000).
    """

    def __init__(
        self,
        mode: str = "runtime_cooldown",
        offline_cap: int = 2,
        window_w: int = 192,
        trigger_m: int = 3,
        cooldown: int = 128,
        area_bypass: int = 4000,
    ) -> None:
        if mode not in ("offline_cap", "runtime_cooldown"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.mode = mode
        self.offline_cap = offline_cap
        self.window_w = window_w
        self.trigger_m = trigger_m
        self.cooldown = cooldown
        self.area_bypass = area_bypass
        # Fixed-size arrays for 2 regimes (0=DAY, 1=IR) x 240 cells = 480 slots
        self._counts: List[int] = [0] * 480
        self._cool_until: List[int] = [0] * 480
        self._hist: List[List[int]] = [[] for _ in range(480)]

    def reset(self) -> None:
        i = 0
        while i < 480:
            self._counts[i] = 0
            self._cool_until[i] = 0
            self._hist[i].clear()
            i += 1

    def cell_slot(self, x1: int, y1: int, x2: int, y2: int, is_ir: int) -> int:
        cx = (x1 + x2) >> 1
        cy = (y1 + y2) >> 1
        gx = cx >> 5
        gy = cy >> 5
        if gx < 0:
            gx = 0
        elif gx >= GRID_W:
            gx = GRID_W - 1
        if gy < 0:
            gy = 0
        elif gy >= GRID_H:
            gy = GRID_H - 1
        reg_off = 240 if is_ir else 0
        return reg_off + gy * GRID_W + gx

    def update(self, sample_idx: int, x1: int, y1: int, x2: int, y2: int, fg_area: int, is_ir: int) -> bool:
        slot = self.cell_slot(x1, y1, x2, y2, is_ir)
        if self.mode == "offline_cap":
            if self._counts[slot] < self.offline_cap:
                self._counts[slot] += 1
                return True
            return False

        # runtime_cooldown
        if sample_idx < self._cool_until[slot]:
            return fg_area >= self.area_bypass

        hl = self._hist[slot]
        kept: List[int] = []
        for t in hl:
            if sample_idx - t <= self.window_w:
                kept.append(t)
        kept.append(sample_idx)
        self._hist[slot] = kept

        if len(kept) >= self.trigger_m:
            self._cool_until[slot] = sample_idx + self.cooldown
        return True


def apply_cat_area_veto_q8(pred_class: int, fg_area: int, cat_area_cap: int = 7500) -> int:
    """
    Veto 'cat' (pred_class == 1) to ABSTAIN (-1) if fg_area exceeds cat_area_cap.
    Classes: 0=person_full, 1=cat_clean, -1=ABSTAIN.
    """
    if pred_class == 1 and fg_area > cat_area_cap:
        return -1
    return pred_class


def l1_sad_128_q8(a: Sequence[int], b: Sequence[int]) -> int:
    """Pure-integer 128-byte L1 SAD."""
    acc = 0
    i = 0
    while i < 128:
        da = a[i] - b[i]
        acc += -da if da < 0 else da
        i += 1
    return acc


def classify_2cls_l1_sad_hflip_q8(
    query_desc: Sequence[int],
    query_hflip_desc: Optional[Sequence[int]],
    person_bank: Sequence[Sequence[int]],
    cat_bank: Sequence[Sequence[int]],
    fg_area: int,
    d1_max: int = 2800,
    m_min: int = 120,
    cat_area_cap: int = 7500,
) -> Dict[str, int]:
    """
    Standalone pure-integer 2-class classifier (person_full=0 vs cat_clean=1, ABSTAIN=-1)
    with optional hflip symmetry and cat_area_cap veto.
    """
    d_ped = 0x7FFFFFFF
    for ref in person_bank:
        d = l1_sad_128_q8(query_desc, ref)
        if d < d_ped:
            d_ped = d
        if query_hflip_desc is not None:
            df = l1_sad_128_q8(query_hflip_desc, ref)
            if df < d_ped:
                d_ped = df

    d_cat = 0x7FFFFFFF
    for ref in cat_bank:
        d = l1_sad_128_q8(query_desc, ref)
        if d < d_cat:
            d_cat = d
        if query_hflip_desc is not None:
            df = l1_sad_128_q8(query_hflip_desc, ref)
            if df < d_cat:
                d_cat = df

    if d_ped <= d_cat:
        d1, d2, pred = d_ped, d_cat, 0
    else:
        d1, d2, pred = d_cat, d_ped, 1

    margin = d2 - d1
    if d1 > d1_max or margin < m_min:
        pred = -1
    else:
        pred = apply_cat_area_veto_q8(pred, fg_area, cat_area_cap)

    return {"pred_class": pred, "d_ped": d_ped, "d_cat": d_cat, "d1": d1, "margin": margin}


class Optic2ClsHflipBankC(ctypes.Structure):
    _fields_ = [
        ("person_desc", (ctypes.c_uint8 * 128) * 7),
        ("person_hflip", (ctypes.c_uint8 * 128) * 7),
        ("cat_desc", (ctypes.c_uint8 * 128) * 7),
        ("cat_hflip", (ctypes.c_uint8 * 128) * 7),
        ("d1_max", ctypes.c_uint16),
        ("m_min", ctypes.c_uint16),
        ("cat_area_cap", ctypes.c_uint32),
        ("person_count", ctypes.c_uint8),
        ("cat_count", ctypes.c_uint8),
        ("use_hflip", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8),
    ]


class Optic2ClsHflipInputC(ctypes.Structure):
    _fields_ = [
        ("query_128", ctypes.c_uint8 * 128),
        ("fg_area", ctypes.c_uint32),
    ]


class Optic2ClsHflipOutputC(ctypes.Structure):
    _fields_ = [
        ("d_person", ctypes.c_uint16),
        ("d_cat", ctypes.c_uint16),
        ("d1", ctypes.c_uint16),
        ("d2", ctypes.c_uint16),
        ("margin", ctypes.c_uint16),
        ("pred_class", ctypes.c_uint8),
        ("veto_applied", ctypes.c_uint8),
        ("best_idx_person", ctypes.c_uint8),
        ("best_idx_cat", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 2),
    ]


class Optic2ClsHflipNative:
    """
    Fail-closed SHA-256 verified ctypes wrapper for liboptic_2cls_hflip_q8.so.
    Pre-allocates the 3,596 B bank struct and input/output structs to avoid
    per-frame bank copies or heap allocations in the hot path.
    """

    def __init__(self, so_path: str, expected_sha256: str) -> None:
        h = hashlib.sha256()
        with open(so_path, "rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                h.update(chunk)
        actual = h.hexdigest()
        if actual != expected_sha256:
            raise RuntimeError(f"SHA-256 mismatch for {so_path}: {actual} != {expected_sha256}")

        if ctypes.sizeof(Optic2ClsHflipBankC) != 3596:
            raise AssertionError("Optic2ClsHflipBankC size mismatch")
        if ctypes.sizeof(Optic2ClsHflipInputC) != 132:
            raise AssertionError("Optic2ClsHflipInputC size mismatch")
        if ctypes.sizeof(Optic2ClsHflipOutputC) != 16:
            raise AssertionError("Optic2ClsHflipOutputC size mismatch")

        self._lib = ctypes.CDLL(so_path)
        self._fn = self._lib.optic_2cls_hflip_step_q8
        self._fn.argtypes = [
            ctypes.POINTER(Optic2ClsHflipBankC),
            ctypes.POINTER(Optic2ClsHflipInputC),
            ctypes.POINTER(Optic2ClsHflipOutputC),
        ]
        self._fn.restype = ctypes.c_int32

        self._bank = Optic2ClsHflipBankC()
        self._inp = Optic2ClsHflipInputC()
        self._out = Optic2ClsHflipOutputC()
        self._bank_ready = False

    def set_bank(
        self,
        person_desc: Sequence[Sequence[int]],
        person_hflip: Sequence[Sequence[int]],
        cat_desc: Sequence[Sequence[int]],
        cat_hflip: Sequence[Sequence[int]],
        d1_max: int = 2800,
        m_min: int = 120,
        cat_area_cap: int = 7500,
        use_hflip: int = 1,
    ) -> None:
        p_cnt = len(person_desc)
        c_cnt = len(cat_desc)
        if p_cnt < 1 or p_cnt > 7 or c_cnt < 1 or c_cnt > 7:
            raise ValueError("person_desc and cat_desc must have 1..7 entries")
        if len(person_hflip) != p_cnt or len(cat_hflip) != c_cnt:
            raise ValueError("hflip bank length mismatch")
        if use_hflip not in (0, 1):
            raise ValueError("use_hflip must be 0 or 1")

        ctypes.memset(ctypes.byref(self._bank), 0, ctypes.sizeof(Optic2ClsHflipBankC))
        for i in range(p_cnt):
            for j in range(128):
                self._bank.person_desc[i][j] = int(person_desc[i][j])
                self._bank.person_hflip[i][j] = int(person_hflip[i][j])
        for i in range(c_cnt):
            for j in range(128):
                self._bank.cat_desc[i][j] = int(cat_desc[i][j])
                self._bank.cat_hflip[i][j] = int(cat_hflip[i][j])
        self._bank.d1_max = int(d1_max)
        self._bank.m_min = int(m_min)
        self._bank.cat_area_cap = int(cat_area_cap)
        self._bank.person_count = p_cnt
        self._bank.cat_count = c_cnt
        self._bank.use_hflip = int(use_hflip)
        self._bank._pad = 0
        self._bank_ready = True

    def step(self, query_128: Sequence[int], fg_area: int) -> Dict[str, int]:
        if not self._bank_ready:
            raise RuntimeError("Bank not configured; call set_bank() first")
        for j in range(128):
            self._inp.query_128[j] = int(query_128[j])
        self._inp.fg_area = int(fg_area)
        rc = self._fn(ctypes.byref(self._bank), ctypes.byref(self._inp), ctypes.byref(self._out))
        if rc != 0:
            raise RuntimeError(f"optic_2cls_hflip_step_q8 returned error {rc}")
        pred_raw = int(self._out.pred_class)
        pred = -1 if pred_raw == 255 else pred_raw
        return {
            "pred_class": pred,
            "d_ped": int(self._out.d_person),
            "d_cat": int(self._out.d_cat),
            "d1": int(self._out.d1),
            "d2": int(self._out.d2),
            "margin": int(self._out.margin),
            "veto_applied": int(self._out.veto_applied),
            "best_idx_person": int(self._out.best_idx_person),
            "best_idx_cat": int(self._out.best_idx_cat),
        }
