#!/usr/bin/env python3
"""
optic_nerve.hud_renderer — Real-Time 1280x720 Telemetry HUD Renderer (100% OpenCV + NumPy).

Renders a dual-panel scientific telemetry monitor directly from live Optic Nerve v1.0.0 state:
  - Left Panel  (840x720): Live CCTV monitor with segmented mask overlays, contours,
    technical corner-bracket bounding boxes (green=CLASS LOCKED, cyan=EVAL 128B,
    amber=ENTROPY HOLD/SWAY), and 20-frame trajectory trails.
  - Right Panel (440x720): Live 16x8 Geo60Bytecode (128 B) hex/intensity inspector,
    Slot-0 dynamic Q4 weight bars (w1+w2+w3 == 16) & structural flags (Bytes 4..7),
    Top-3 L1 distance ranking bars, and CPU latency sparkline + AVX2/skip telemetry.
"""
from __future__ import annotations

import statistics
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from optic_nerve.geo60_adapter import (
    DEFAULT_CONFIDENCE_DIST_SCALE,
    UNCLASSIFIED_LABEL,
    UNKNOWN_LABEL,
    dist_l1_to_confidence,
)

# Canvas layout constants (1280 x 720)
HUD_WIDTH = 1280
HUD_HEIGHT = 720
LEFT_W = 840
RIGHT_X = 840
RIGHT_W = 440

# Color palette (BGR)
COL_BG = (23, 15, 11)          # #0B0F17
COL_CARD = (41, 27, 20)        # #141B29
COL_CARD_BORDER = (74, 50, 37) # #25324A
COL_TEXT = (245, 240, 235)
COL_MUTED = (175, 160, 145)
COL_LOCKED = (118, 230, 0)     # #00E676 green
COL_ACTIVE = (255, 229, 0)     # #00E5FF cyan
COL_AMBER = (0, 179, 255)      # #FFB300 amber
COL_VIOLET = (245, 130, 190)   # Unified tail accent
COL_BAR_BG = (54, 38, 30)

SYM_NAMES = ("C1", "C2", "C4", "Cinf")


def _draw_corner_box(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: Tuple[int, int, int],
    thickness: int = 2,
    corner_len: int = 14,
) -> None:
    """Draw a subtle 1px box reinforced with crisp technical corner brackets."""
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
    cl = max(6, min(corner_len, (x2 - x1) // 3, (y2 - y1) // 3))
    # Top-left
    cv2.line(img, (x1, y1), (x1 + cl, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y1), (x1, y1 + cl), color, thickness, cv2.LINE_AA)
    # Top-right
    cv2.line(img, (x2, y1), (x2 - cl, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2, y1 + cl), color, thickness, cv2.LINE_AA)
    # Bottom-left
    cv2.line(img, (x1, y2), (x1 + cl, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1, y2 - cl), color, thickness, cv2.LINE_AA)
    # Bottom-right
    cv2.line(img, (x2, y2), (x2 - cl, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2, y2 - cl), color, thickness, cv2.LINE_AA)


def _draw_card(img: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> None:
    cv2.rectangle(img, (x1, y1), (x2, y2), COL_CARD, -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), COL_CARD_BORDER, 1)


def _byte_cell_color(val: int, idx: int) -> Tuple[int, int, int]:
    """Map byte value [0..255] + structural region index into a high-contrast BGR fill."""
    t = val / 255.0
    if idx < 8:
        # Slot-0: warm amber/gold
        return (int(18 + 30 * t), int(34 + 135 * t), int(55 + 190 * t))
    if idx < 64:
        # Trunk: cool cyan/blue
        return (int(55 + 185 * t), int(38 + 150 * t), int(18 + 25 * t))
    if idx < 96:
        # Fine-Outer: emerald green
        return (int(28 + 80 * t), int(42 + 175 * t), int(18 + 22 * t))
    # Unified Tail: violet/magenta
    return (int(58 + 165 * t), int(26 + 75 * t), int(48 + 145 * t))


class TelemetryHUDRenderer:
    """Stateful 1280x720 real-time telemetry HUD compositor for Optic Nerve v1.0.0."""

    def __init__(
        self,
        *,
        version: str = "1.0.0",
        bank_ram_kib: float = 8.12,
        bank_name: str = "cctv_bank_128",
        has_avx2: bool = True,
        prune_mode_name: str = "conservative",
        trail_len: int = 20,
        sparkline_len: int = 80,
    ) -> None:
        self.version = str(version)
        self.bank_ram_kib = float(bank_ram_kib)
        self.bank_name = str(bank_name)
        self.has_avx2 = bool(has_avx2)
        self.prune_mode_name = str(prune_mode_name).upper()
        self.trail_len = max(2, int(trail_len))
        self.trails: Dict[int, Deque[Tuple[int, int]]] = {}
        self.lat_history: Deque[float] = deque(maxlen=max(10, int(sparkline_len)))

        # Cached real 128 B bytecode & Top-3 ranking per track so LOCKED·SKIP frames remain live
        self.track_bytecodes: Dict[int, np.ndarray] = {}
        self.track_top3: Dict[int, List[Dict[str, Any]]] = {}
        self.track_margin: Dict[int, float] = {}
        self.last_primary_tid: Optional[int] = None
        self.last_primary_bytecode: Optional[np.ndarray] = None
        self.last_primary_top3: List[Dict[str, Any]] = []
        self.last_primary_margin: float = 0.0
        self.last_primary_state: str = "IDLE"
        self.last_primary_label: str = "-"

        # Pre-rendered static HUD templates & reusable 1280x720 work canvas (zero per-frame alloc)
        self._work_canvas: np.ndarray = np.empty((HUD_HEIGHT, HUD_WIDTH, 3), dtype=np.uint8)
        self._static_templates: Dict[bool, np.ndarray] = {
            False: self._build_static_template(False),
            True: self._build_static_template(True),
        }
        self._static_canvas: np.ndarray = self._static_templates[False]
        self._right_cards_cache_key: Optional[Tuple[Any, ...]] = None
        self._right_cards_cache_img: Optional[np.ndarray] = None

    def _build_static_template(self, tracking_only: bool) -> np.ndarray:
        """Pre-render all static borders, cards, grid outlines, legends and fixed labels once."""
        canvas = np.full((HUD_HEIGHT, HUD_WIDTH, 3), COL_BG, dtype=np.uint8)

        # Left Panel header + divider
        cv2.rectangle(canvas, (0, 0), (LEFT_W - 1, 46), COL_CARD, -1)
        cv2.line(canvas, (0, 46), (LEFT_W - 1, 46), COL_CARD_BORDER, 1)
        cv2.line(canvas, (LEFT_W, 0), (LEFT_W, HUD_HEIGHT - 1), COL_CARD_BORDER, 1)

        cv2.putText(
            canvas,
            f"OPTIC NERVE v{self.version}",
            (14, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            COL_TEXT,
            2,
            cv2.LINE_AA,
        )
        mode_pill = "TRACKING-ONLY" if tracking_only else f"GEO60 128B | PRUNE:{self.prune_mode_name}"
        pill_col = COL_AMBER if tracking_only else COL_ACTIVE
        cv2.putText(
            canvas,
            mode_pill,
            (238, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            pill_col,
            1,
            cv2.LINE_AA,
        )

        # Bottom Left legend strip
        leg_y = HUD_HEIGHT - 16
        cv2.circle(canvas, (22, leg_y - 4), 4, COL_LOCKED, -1)
        cv2.putText(canvas, "CLASS LOCKED (GEO60 SKIP)", (32, leg_y), cv2.FONT_HERSHEY_SIMPLEX, 0.37, COL_MUTED, 1, cv2.LINE_AA)
        cv2.circle(canvas, (238, leg_y - 4), 4, COL_ACTIVE, -1)
        cv2.putText(canvas, "ACTIVE 128B EVAL", (248, leg_y), cv2.FONT_HERSHEY_SIMPLEX, 0.37, COL_MUTED, 1, cv2.LINE_AA)
        cv2.circle(canvas, (395, leg_y - 4), 4, COL_AMBER, -1)
        cv2.putText(canvas, "ENTROPY HOLD / SWAY / LOW CONF", (405, leg_y), cv2.FONT_HERSHEY_SIMPLEX, 0.37, COL_MUTED, 1, cv2.LINE_AA)

        rx1, rx2 = RIGHT_X + 12, HUD_WIDTH - 12

        # CARD 1 static chrome & region delimiters
        _draw_card(canvas, rx1, 12, rx2, 298)
        cv2.putText(canvas, "GEO60 BYTECODE 128B (16x8)", (rx1 + 10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.47, COL_TEXT, 1, cv2.LINE_AA)
        leg_items = [
            ("0..7 SLOT0", COL_AMBER, rx1 + 10),
            ("8..63 TRUNK", COL_ACTIVE, rx1 + 98),
            ("64..95 OUTER", COL_LOCKED, rx1 + 196),
            ("96..127 TAIL", COL_VIOLET, rx1 + 300),
        ]
        for txt, lcol, lx in leg_items:
            cv2.rectangle(canvas, (lx, 44), (lx + 8, 52), lcol, -1)
            cv2.putText(canvas, txt, (lx + 11, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.32, COL_MUTED, 1, cv2.LINE_AA)
        gx0, gy0 = rx1 + 8, 62
        cw, ch = 25, 28
        cv2.rectangle(canvas, (gx0 - 1, gy0 - 1), (gx0 + 8 * cw - 2, gy0 + ch - 1), COL_AMBER, 1)
        cv2.line(canvas, (gx0 + 8 * cw - 1, gy0 - 1), (gx0 + 16 * cw - 1, gy0 - 1), COL_ACTIVE, 1)
        cv2.line(canvas, (gx0 - 1, gy0 + 4 * ch - 1), (gx0 + 16 * cw - 1, gy0 + 4 * ch - 1), COL_ACTIVE, 1)
        cv2.rectangle(canvas, (gx0 - 1, gy0 + 4 * ch), (gx0 + 16 * cw - 1, gy0 + 6 * ch - 1), COL_LOCKED, 1)
        cv2.rectangle(canvas, (gx0 - 1, gy0 + 6 * ch), (gx0 + 16 * cw - 1, gy0 + 8 * ch - 1), COL_VIOLET, 1)

        # CARD 2 static chrome & weight labels
        _draw_card(canvas, rx1, 308, rx2, 444)
        cv2.putText(canvas, "SLOT-0 DYNAMIC WEIGHTS (Q4)", (rx1 + 10, 328), cv2.FONT_HERSHEY_SIMPLEX, 0.44, COL_TEXT, 1, cv2.LINE_AA)
        bar_x1, bar_x2 = rx1 + 132, rx2 - 58
        for k, wlbl in enumerate(("w1 Contour", "w2 Radial/Polar", "w3 Topology")):
            ry = 342 + k * 22
            cv2.putText(canvas, wlbl, (rx1 + 10, ry + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.38, COL_MUTED, 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (bar_x1, ry + 1), (bar_x2, ry + 13), COL_BAR_BG, -1)

        # CARD 3 static chrome
        _draw_card(canvas, rx1, 454, rx2, 574)
        cv2.putText(canvas, f"TOP-3 L1 RANKING ({self.bank_name})", (rx1 + 10, 474), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COL_TEXT, 1, cv2.LINE_AA)
        rbar_x1, rbar_x2 = rx1 + 114, rx2 - 86
        for k in range(3):
            ry = 488 + k * 27
            cv2.rectangle(canvas, (rbar_x1, ry + 2), (rbar_x2, ry + 15), COL_BAR_BG, -1)

        # CARD 4 static chrome & fixed telemetry labels
        _draw_card(canvas, rx1, 584, rx2, 708)
        cv2.putText(canvas, "CPU TELEMETRY (1-THREAD)", (rx1 + 10, 604), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COL_TEXT, 1, cv2.LINE_AA)
        badge_txt = "AVX2 ACTIVE" if self.has_avx2 else "SCALAR CPU"
        badge_col = COL_LOCKED if self.has_avx2 else COL_AMBER
        (btw, _), _ = cv2.getTextSize(badge_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
        bx_pill = rx2 - btw - 20
        cv2.rectangle(canvas, (bx_pill, 591), (rx2 - 8, 609), (26, 52, 28) if self.has_avx2 else (20, 42, 60), -1)
        cv2.rectangle(canvas, (bx_pill, 591), (rx2 - 8, 609), badge_col, 1)
        cv2.putText(canvas, badge_txt, (bx_pill + 6, 604), cv2.FONT_HERSHEY_SIMPLEX, 0.36, badge_col, 1, cv2.LINE_AA)

        sx1, sy1, sx2, sy2 = rx1 + 10, 616, rx1 + 224, 698
        cv2.rectangle(canvas, (sx1, sy1), (sx2, sy2), (24, 18, 14), -1)
        cv2.rectangle(canvas, (sx1, sy1), (sx2, sy2), COL_CARD_BORDER, 1)

        tx = rx1 + 234
        cv2.putText(canvas, "ACTIVE FPS", (tx, 628), cv2.FONT_HERSHEY_SIMPLEX, 0.34, COL_MUTED, 1, cv2.LINE_AA)
        cv2.putText(canvas, "GEO60 SKIP", (tx, 654), cv2.FONT_HERSHEY_SIMPLEX, 0.34, COL_MUTED, 1, cv2.LINE_AA)
        cv2.putText(canvas, "BANK RAM", (tx, 680), cv2.FONT_HERSHEY_SIMPLEX, 0.34, COL_MUTED, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{self.bank_ram_kib:4.2f} KiB", (tx + 96, 680), cv2.FONT_HERSHEY_SIMPLEX, 0.40, COL_AMBER, 1, cv2.LINE_AA)
        return canvas

    def _fit_viewport_dims(self, frame_bgr: np.ndarray) -> Tuple[int, int, int, int]:
        """Compute aspect-preserving destination box `(ox, oy, nw, nh)` in Left Panel."""
        top_bar_h = 46
        vp_x, vp_y = 12, top_bar_h + 8
        vp_w, vp_h = LEFT_W - 24, HUD_HEIGHT - vp_y - 12
        fh, fw = frame_bgr.shape[:2]
        scale = min(vp_w / float(max(1, fw)), vp_h / float(max(1, fh)))
        nw = max(1, int(round(fw * scale)))
        nh = max(1, int(round(fh * scale)))
        ox = vp_x + (vp_w - nw) // 2
        oy = vp_y + (vp_h - nh) // 2
        return ox, oy, nw, nh

    def _classify_track_visual(
        self, det: Dict[str, Any], tu: Dict[str, Any], tracking_only: bool
    ) -> Tuple[Tuple[int, int, int], str]:
        if tracking_only:
            return COL_ACTIVE, "TRACKING"
        if tu.get("entropy_hold") or tu.get("event_verdict") == "ENTROPY_SPIKE":
            return COL_AMBER, "ENTROPY HOLD"
        lbl = str(tu.get("stable_label", UNKNOWN_LABEL))
        if lbl in (UNKNOWN_LABEL, UNCLASSIFIED_LABEL):
            return COL_AMBER, "LOW CONF"
        if tu.get("locked_label"):
            if det.get("classification_skipped"):
                return COL_LOCKED, "LOCKED | GEO60 SKIP"
            return COL_LOCKED, "LOCKED | RECHECK"
        return COL_ACTIVE, "EVAL 128B"

    def render_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        frame_idx: int,
        dets: List[Dict[str, Any]],
        track_updates: List[Dict[str, Any]],
        masks_256: Optional[List[Optional[np.ndarray]]] = None,
        bytecodes: Optional[List[Optional[np.ndarray]]] = None,
        frame_ms: float = 0.0,
        live_fps: float = 0.0,
        encoder_calls: int = 0,
        encoder_skips: int = 0,
        active_track_ids: Optional[List[int]] = None,
        is_warmup: bool = False,
        tracking_only: bool = False,
    ) -> np.ndarray:
        """Compose a full 1280x720 BGR telemetry frame reusing pre-rendered static canvas."""
        canvas = self._work_canvas
        np.copyto(canvas, self._static_templates[bool(tracking_only)])
        if not is_warmup and frame_ms > 0.0:
            self.lat_history.append(float(frame_ms))

        status_rhs = (
            f"F{frame_idx:03d} | Q8 BG WARMUP"
            if is_warmup
            else f"F{frame_idx:03d} | {live_fps:4.1f} FPS | TRK:{len(active_track_ids) if active_track_ids is not None else len(track_updates)}"
        )
        (tw, _), _ = cv2.getTextSize(status_rhs, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        cv2.putText(
            canvas,
            status_rhs,
            (LEFT_W - tw - 14, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            COL_TEXT,
            1,
            cv2.LINE_AA,
        )

        # Resize source frame directly into the Left Panel viewport slice (zero extra copy)
        ox, oy, nw, nh = self._fit_viewport_dims(frame_bgr)
        monitor = canvas[oy : oy + nh, ox : ox + nw]
        cv2.resize(frame_bgr, (nw, nh), dst=monitor, interpolation=cv2.INTER_LINEAR)
        cv2.rectangle(canvas, (ox - 1, oy - 1), (ox + nw, oy + nh), COL_CARD_BORDER, 1)

        # Prune stale trails for expired tracks
        if active_track_ids is not None:
            alive = set(active_track_ids)
            for old_tid in [t for t in list(self.trails.keys()) if t not in alive]:
                self.trails.pop(old_tid, None)
                self.track_bytecodes.pop(old_tid, None)
                self.track_top3.pop(old_tid, None)
                self.track_margin.pop(old_tid, None)

        # Select primary track to inspect in Right Panel (prefer locked or largest active track)
        primary_choice: Optional[Tuple[int, int, str, str]] = None  # (priority, tid, label, state)

        n_items = min(len(dets), len(track_updates))
        for i in range(n_items):
            det = dets[i]
            tu = track_updates[i]
            if tu.get("is_ghost"):
                continue

            tid = int(tu["track_id"])
            bx, by, bw, bh = tu.get("bbox", det["bbox"])
            x1 = max(0, int(round(bx * nw)))
            y1 = max(0, int(round(by * nh)))
            x2 = min(nw - 1, int(round((bx + bw) * nw)))
            y2 = min(nh - 1, int(round((by + bh) * nh)))
            if x2 <= x1 + 2 or y2 <= y1 + 2:
                continue

            col, state_tag = self._classify_track_visual(det, tu, tracking_only)
            lbl = str(tu.get("stable_label", UNCLASSIFIED_LABEL if tracking_only else UNKNOWN_LABEL))

            # Cache real 128 B bytecode & Top-3 when freshly evaluated
            bc_i = bytecodes[i] if (bytecodes is not None and i < len(bytecodes)) else None
            if bc_i is not None:
                self.track_bytecodes[tid] = np.asarray(bc_i, dtype=np.uint8).ravel()[:128].copy()
            if not det.get("classification_skipped") and det.get("top_3"):
                self.track_top3[tid] = list(det["top_3"])
                self.track_margin[tid] = float(det.get("margin_1_2", 0.0))

            # Update 20-frame centroid trail
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            if tid not in self.trails:
                self.trails[tid] = deque(maxlen=self.trail_len)
            self.trails[tid].append((cx, cy))

            # Semi-transparent mask overlay + crisp outer contour inside bbox (directly on contiguous canvas)
            mask_i = masks_256[i] if (masks_256 is not None and i < len(masks_256)) else None
            if mask_i is not None and mask_i.size > 0:
                _, m_bin = cv2.threshold(mask_i, 127, 1, cv2.THRESH_BINARY)
                ys_m, xs_m = np.nonzero(m_bin)
                if ys_m.size >= 16:
                    crop_m = m_bin[int(ys_m.min()) : int(ys_m.max()) + 1, int(xs_m.min()) : int(xs_m.max()) + 1]
                    m_res = cv2.resize(crop_m, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
                    roi = canvas[oy + y1 : oy + y2, ox + x1 : ox + x2]
                    fg_sel = m_res > 0
                    if fg_sel.any():
                        fg_px = roi[fg_sel].astype(np.uint16)
                        col_u16 = np.array(col, dtype=np.uint16)
                        roi[fg_sel] = ((fg_px * 184 + col_u16 * 72) >> 8).astype(np.uint8)
                        cnts, _ = cv2.findContours(m_res, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        if cnts:
                            cv2.drawContours(canvas, cnts, -1, col, 1, cv2.LINE_AA, offset=(ox + x1, oy + y1))

            # Draw fading 20-frame trajectory trail
            pts = list(self.trails[tid])
            for k in range(1, len(pts)):
                frac = k / float(len(pts))
                tc = (int(col[0] * (0.25 + 0.75 * frac)), int(col[1] * (0.25 + 0.75 * frac)), int(col[2] * (0.25 + 0.75 * frac)))
                p0 = (ox + pts[k - 1][0], oy + pts[k - 1][1])
                p1 = (ox + pts[k][0], oy + pts[k][1])
                cv2.line(canvas, p0, p1, tc, 2 if frac > 0.6 else 1, cv2.LINE_AA)
            cv2.circle(canvas, (ox + cx, oy + cy), 3, col, -1, cv2.LINE_AA)

            # Technical corner-bracket bbox
            _draw_corner_box(canvas, ox + x1, oy + y1, ox + x2, oy + y2, col, thickness=2, corner_len=14)

            # Compact telemetry pill
            d1 = int(det["top_3"][0]["dist_l1"]) if det.get("top_3") else -1
            conf = float(det.get("confidence", dist_l1_to_confidence(d1) if d1 >= 0 else 0.0))
            if tracking_only:
                tag = f"#{tid} {UNCLASSIFIED_LABEL} [TRACKING]"
            else:
                tag = f"#{tid} {lbl} {int(round(conf * 100))}% d={d1} [{state_tag}]"
            (ltw, lth), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
            ty1 = oy + max(2, y1 - lth - 8)
            tx1 = ox + min(x1, max(2, nw - ltw - 10))
            cv2.rectangle(canvas, (tx1, ty1), (min(ox + nw - 2, tx1 + ltw + 8), ty1 + lth + 6), (18, 14, 12), -1)
            cv2.rectangle(canvas, (tx1, ty1), (min(ox + nw - 2, tx1 + ltw + 8), ty1 + lth + 6), col, 1)
            cv2.putText(canvas, tag, (tx1 + 4, ty1 + lth + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)

            # Choose primary track for right-panel inspector
            if tid in self.track_bytecodes:
                prio = (2 if tu.get("locked_label") else 1) * 10000 + int((x2 - x1) * (y2 - y1))
                if primary_choice is None or prio > primary_choice[0]:
                    primary_choice = (prio, tid, lbl, state_tag)

        # Update primary inspector snapshot
        if primary_choice is not None:
            _, ptid, plbl, pstate = primary_choice
            self.last_primary_tid = ptid
            self.last_primary_bytecode = self.track_bytecodes.get(ptid)
            self.last_primary_top3 = self.track_top3.get(ptid, [])
            self.last_primary_margin = self.track_margin.get(ptid, 0.0)
            self.last_primary_label = plbl
            self.last_primary_state = pstate

        # --- RIGHT PANEL (440x720): Bytecode 128B Inspector (Cards 1..3 cached on bytecode lock) ---
        rx1, rx2 = RIGHT_X + 12, HUD_WIDTH - 12
        bc = self.last_primary_bytecode
        top3 = self.last_primary_top3
        cache_key = (
            self.last_primary_tid,
            self.last_primary_label,
            "LOCKED" in self.last_primary_state,
            bc.tobytes() if bc is not None else None,
            tuple((str(item["class"]), int(item["dist_l1"])) for item in top3[:3]),
            round(self.last_primary_margin, 3),
        )
        if self._right_cards_cache_key == cache_key and self._right_cards_cache_img is not None:
            canvas[12:575, rx1 : rx2 + 1] = self._right_cards_cache_img
        else:
            tr_tag = (
                f"TRK #{self.last_primary_tid} | {self.last_primary_label.upper()}"
                if self.last_primary_tid is not None
                else "WAITING FOR TRACK"
            )
            tr_col = COL_LOCKED if "LOCKED" in self.last_primary_state else COL_ACTIVE
            (ttw, _), _ = cv2.getTextSize(tr_tag, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
            cv2.putText(canvas, tr_tag, (rx2 - ttw - 10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.38, tr_col, 1, cv2.LINE_AA)

            gx0, gy0 = rx1 + 8, 62
            cw, ch = 25, 28
            for r in range(8):
                for c in range(16):
                    idx = r * 16 + c
                    val = int(bc[idx]) if bc is not None else 0
                    cx1, cy1 = gx0 + c * cw, gy0 + r * ch
                    cx2, cy2 = cx1 + cw - 2, cy1 + ch - 2
                    fill = _byte_cell_color(val, idx) if bc is not None else COL_BAR_BG
                    cv2.rectangle(canvas, (cx1, cy1), (cx2, cy2), fill, -1)
                    hx = f"{val:02X}" if bc is not None else "--"
                    txt_col = (20, 20, 20) if (bc is not None and val > 155) else (235, 235, 235)
                    cv2.putText(canvas, hx, (cx1 + 4, cy1 + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.31, txt_col, 1, cv2.LINE_AA)

            # Re-stroke region delimiter outlines over grid cells
            cv2.rectangle(canvas, (gx0 - 1, gy0 - 1), (gx0 + 8 * cw - 2, gy0 + ch - 1), COL_AMBER, 1)
            cv2.line(canvas, (gx0 + 8 * cw - 1, gy0 - 1), (gx0 + 16 * cw - 1, gy0 - 1), COL_ACTIVE, 1)
            cv2.line(canvas, (gx0 - 1, gy0 + 4 * ch - 1), (gx0 + 16 * cw - 1, gy0 + 4 * ch - 1), COL_ACTIVE, 1)
            cv2.rectangle(canvas, (gx0 - 1, gy0 + 4 * ch), (gx0 + 16 * cw - 1, gy0 + 6 * ch - 1), COL_LOCKED, 1)
            cv2.rectangle(canvas, (gx0 - 1, gy0 + 6 * ch), (gx0 + 16 * cw - 1, gy0 + 8 * ch - 1), COL_VIOLET, 1)

            # CARD 2 dynamic values
            w1 = int(bc[1]) if bc is not None else 8
            w2 = int(bc[2]) if bc is not None else 4
            w3 = int(bc[3]) if bc is not None else 4
            wsum = w1 + w2 + w3
            sum_txt = f"SUM={wsum}/16"
            (stw, _), _ = cv2.getTextSize(sum_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
            cv2.putText(canvas, sum_txt, (rx2 - stw - 10, 328), cv2.FONT_HERSHEY_SIMPLEX, 0.38, COL_AMBER, 1, cv2.LINE_AA)

            bar_x1, bar_x2 = rx1 + 132, rx2 - 58
            bar_w = bar_x2 - bar_x1
            for k, (wval, wcol) in enumerate(((w1, COL_ACTIVE), (w2, COL_LOCKED), (w3, COL_VIOLET))):
                ry = 342 + k * 22
                fill_w = max(2, int(round((min(16, wval) / 16.0) * bar_w)))
                cv2.rectangle(canvas, (bar_x1, ry + 1), (bar_x1 + fill_w, ry + 13), wcol, -1)
                cv2.putText(canvas, f"{wval:2d}/16", (bar_x2 + 8, ry + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.38, COL_TEXT, 1, cv2.LINE_AA)

            sym_i = int(bc[4]) if bc is not None else 0
            sym_s = SYM_NAMES[sym_i] if 0 <= sym_i < len(SYM_NAMES) else str(sym_i)
            holes_b = int(bc[5]) if bc is not None else 0
            elong_q8 = int(bc[6]) if bc is not None else 0
            solid_q8 = int(bc[7]) if bc is not None else 0
            flags = (
                f"SYM:{sym_s}",
                f"HOLES:{holes_b}",
                f"ELONG:{elong_q8}",
                f"SOLID:{solid_q8}",
            )
            pill_w = (rx2 - rx1 - 32) // 4
            for idx_f, ftxt in enumerate(flags):
                px1 = rx1 + 10 + idx_f * (pill_w + 4)
                px2 = px1 + pill_w
                cv2.rectangle(canvas, (px1, 412), (px2, 434), (32, 22, 16), -1)
                cv2.rectangle(canvas, (px1, 412), (px2, 434), COL_CARD_BORDER, 1)
                cv2.putText(canvas, ftxt, (px1 + 6, 427), cv2.FONT_HERSHEY_SIMPLEX, 0.34, COL_AMBER, 1, cv2.LINE_AA)

            # CARD 3 dynamic ranking
            m_txt = f"MARGIN:{self.last_primary_margin:.3f}"
            (mtw, _), _ = cv2.getTextSize(m_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
            cv2.putText(canvas, m_txt, (rx2 - mtw - 10, 474), cv2.FONT_HERSHEY_SIMPLEX, 0.36, COL_ACTIVE, 1, cv2.LINE_AA)

            rbar_x1, rbar_x2 = rx1 + 114, rx2 - 86
            rbar_w = rbar_x2 - rbar_x1
            for k in range(3):
                ry = 488 + k * 27
                if k < len(top3):
                    cname = str(top3[k]["class"])[:11]
                    dval = int(top3[k]["dist_l1"])
                    c_pct = int(round(dist_l1_to_confidence(dval) * 100))
                    rcol = COL_LOCKED if k == 0 else (COL_ACTIVE if k == 1 else COL_MUTED)
                    cv2.putText(canvas, f"#{k + 1} {cname}", (rx1 + 10, ry + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, rcol, 1, cv2.LINE_AA)
                    frac = min(1.0, max(0.02, dval / DEFAULT_CONFIDENCE_DIST_SCALE))
                    cv2.rectangle(canvas, (rbar_x1, ry + 2), (rbar_x1 + int(round(frac * rbar_w)), ry + 15), rcol, -1)
                    cv2.putText(canvas, f"d={dval:4d} {c_pct:2d}%", (rbar_x2 + 6, ry + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.35, COL_TEXT, 1, cv2.LINE_AA)
                else:
                    cv2.putText(canvas, f"#{k + 1} ---", (rx1 + 10, ry + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, COL_MUTED, 1, cv2.LINE_AA)

            self._right_cards_cache_key = cache_key
            self._right_cards_cache_img = canvas[12:575, rx1 : rx2 + 1].copy()

        # CARD 4 dynamic sparkline & numeric telemetry
        sx1, sy1, sx2, sy2 = rx1 + 10, 616, rx1 + 224, 698
        if len(self.lat_history) >= 2:
            vals = list(self.lat_history)
            med_ms = statistics.median(vals)
            y_max = max(20.0, max(vals) * 1.15)
            med_y = sy2 - 4 - int(round((med_ms / y_max) * (sy2 - sy1 - 14)))
            cv2.line(canvas, (sx1 + 2, med_y), (sx2 - 2, med_y), (70, 90, 60), 1)
            pts_sp = []
            span = max(1, len(vals) - 1)
            for j, v in enumerate(vals):
                px = sx1 + 4 + int(round((j / float(span)) * (sx2 - sx1 - 8)))
                py = sy2 - 4 - int(round((min(v, y_max) / y_max) * (sy2 - sy1 - 14)))
                pts_sp.append((px, py))
            for j in range(1, len(pts_sp)):
                cv2.line(canvas, pts_sp[j - 1], pts_sp[j], COL_ACTIVE, 1, cv2.LINE_AA)
            cv2.putText(canvas, f"LAT med:{med_ms:.1f}ms", (sx1 + 5, sy1 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.33, COL_MUTED, 1, cv2.LINE_AA)
        else:
            cv2.putText(canvas, "LATENCY SPARKLINE", (sx1 + 14, (sy1 + sy2) // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, COL_MUTED, 1, cv2.LINE_AA)

        total_ops = encoder_calls + encoder_skips
        skip_pct = (100.0 * encoder_skips / total_ops) if total_ops > 0 else 0.0
        med_fps = (1000.0 / statistics.median(self.lat_history)) if self.lat_history else live_fps
        tx = rx1 + 234
        cv2.putText(canvas, f"{med_fps:5.1f} FPS", (tx + 96, 628), cv2.FONT_HERSHEY_SIMPLEX, 0.40, COL_LOCKED, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{skip_pct:5.1f}%", (tx + 96, 654), cv2.FONT_HERSHEY_SIMPLEX, 0.40, COL_ACTIVE, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"CALLS:{encoder_calls} SKIP:{encoder_skips}", (tx, 699), cv2.FONT_HERSHEY_SIMPLEX, 0.31, COL_MUTED, 1, cv2.LINE_AA)

        return canvas
