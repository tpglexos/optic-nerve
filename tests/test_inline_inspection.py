#!/usr/bin/env python3
"""
Unit tests & inline AOI line benchmark for `optic_nerve.inline_inspection` (`bank="aoi"`).

Verifies across all 6 industrial SKUs of `aoi_master.g60b` (`class_id 1..6`):
  1. Nominal clean parts & +-1 px conveyor vibration -> high PASS rate, exact SKU ID.
  2. Injected defects (extra pore / obstructed hole, localized edge notch / chipped corner,
     high-frequency edge burr, and wrong SKU on fixed line) -> 100% detection (0 false PASS)
     with exact defect verdict codes.
  3. Out-of-distribution (OOD) shapes & empty ROIs -> 100% UNKNOWN_SKU.
  4. Batch inspection summary contract (`total`, `passed`, `rejected`, `yield_pct`,
     `defect_breakdown`, `p50_us`, `p95_us`).
"""
from __future__ import annotations

import math
import unittest
from typing import List, Tuple

import cv2
import numpy as np

from optic_nerve.inline_inspection import (
    AOI_SKU_NAMES,
    InlineInspector,
    InspectionReport,
    InspectionThresholds,
    VERDICT_DEFECT_CONTOUR,
    VERDICT_DEFECT_SURFACE,
    VERDICT_DEFECT_TOPOLOGY,
    VERDICT_PASS,
    VERDICT_UNKNOWN_SKU,
)


def _draw_sku_canonical(sku_id: int, size: int = 256) -> Tuple[np.ndarray, List[Tuple[int, int, int]]]:
    """Render canonical 256x256 silhouette matching the 6 industrial SKUs in `aoi_master.g60b`."""
    m = np.zeros((size, size), dtype=np.uint8)
    c = size // 2
    holes: List[Tuple[int, int, int]] = []

    if sku_id == 1:  # bracket_2hole
        cv2.rectangle(m, (c - 64, c - 72), (c - 12, c + 68), 255, -1)
        cv2.rectangle(m, (c - 64, c + 16), (c + 72, c + 68), 255, -1)
        holes = [(c - 38, c - 42, 13), (c + 36, c + 42, 13)]
        for hx, hy, hr in holes:
            cv2.circle(m, (hx, hy), hr, 0, -1)
    elif sku_id == 2:  # notched_washer
        cv2.circle(m, (c, c), 74, 255, -1)
        cv2.rectangle(m, (c - 16, c - 80), (c + 16, c - 50), 0, -1)
        cv2.rectangle(m, (c - 22, c + 58), (c + 22, c + 84), 255, -1)
        holes = [(c, c, 28)]
        cv2.circle(m, (c, c), 28, 0, -1)
    elif sku_id == 3:  # connector_fork
        cv2.rectangle(m, (c - 66, c + 10), (c + 66, c + 56), 255, -1)
        cv2.rectangle(m, (c - 20, c + 52), (c + 20, c + 86), 255, -1)
        cv2.rectangle(m, (c - 64, c - 78), (c - 40, c + 14), 255, -1)
        cv2.rectangle(m, (c - 13, c - 60), (c + 13, c + 14), 255, -1)
        cv2.rectangle(m, (c + 40, c - 78), (c + 64, c + 14), 255, -1)
    elif sku_id == 4:  # extruded_t_profile
        cv2.rectangle(m, (c - 76, c - 64), (c + 76, c - 24), 255, -1)
        cv2.rectangle(m, (c - 28, c - 24), (c + 28, c + 76), 255, -1)
        cv2.rectangle(m, (c - 76, c - 26), (c - 54, c - 4), 255, -1)
        cv2.rectangle(m, (c + 54, c - 26), (c + 76, c - 4), 255, -1)
        holes = [(c, c + 24, 15)]
        cv2.circle(m, (c, c + 24), 15, 0, -1)
    elif sku_id == 5:  # hinge_plate
        pts = np.array(
            [[c - 72, c - 54], [c + 68, c - 36], [c + 68, c + 36], [c - 72, c + 54]],
            dtype=np.int32,
        )
        cv2.fillPoly(m, [pts], 255)
        cv2.rectangle(m, (c - 86, c - 48), (c - 70, c - 14), 255, -1)
        cv2.rectangle(m, (c - 86, c + 14), (c - 70, c + 48), 255, -1)
        holes = [(c - 42, c - 24, 11), (c - 42, c + 24, 11), (c + 34, c, 12)]
        for hx, hy, hr in holes:
            cv2.circle(m, (hx, hy), hr, 0, -1)
    elif sku_id == 6:  # cam_gear
        pts = []
        for k in range(120):
            ang = 2.0 * math.pi * k / 120.0
            r = 64.0 + 14.0 * math.cos(6.0 * ang) + 6.0 * math.cos(2.0 * ang)
            pts.append([int(round(c + r * math.cos(ang))), int(round(c + r * math.sin(ang)))])
        cv2.fillPoly(m, [np.array(pts, dtype=np.int32)], 255)
        holes = [(c, c, 24)]
        cv2.circle(m, (c, c), 24, 0, -1)
    else:
        raise ValueError(f"Unknown SKU id {sku_id}")

    return m, holes


def _rotate_and_jitter(
    mask: np.ndarray,
    angle_deg: float,
    rng: np.random.Generator,
    jitter_px: int = 0,
    scale: float = 1.0,
) -> np.ndarray:
    h, w = mask.shape
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_deg, scale)
    out = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    if jitter_px > 0:
        # Realistic conveyor belt vibration: rigid +-jitter_px translation + gentle band drift
        dx = float(rng.integers(-jitter_px, jitter_px + 1))
        dy = float(rng.integers(-jitter_px, jitter_px + 1))
        T = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
        out = cv2.warpAffine(out, T, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    return out


def _inject_extra_pore(mask: np.ndarray) -> np.ndarray:
    """Punch an anomalous through-pore in the deepest interior foreground pixel."""
    out = mask.copy()
    edt = cv2.distanceTransform(out, cv2.DIST_L2, 5)
    py, px = np.unravel_index(int(np.argmax(edt)), edt.shape)
    radius = max(7, min(11, int(edt[py, px] * 0.45)))
    cv2.circle(out, (int(px), int(py)), radius, 0, -1)
    return out


def _inject_obstructed_hole(mask: np.ndarray, holes: List[Tuple[int, int, int]]) -> np.ndarray:
    """Clog one internal bore completely."""
    out = mask.copy()
    hx, hy, hr = holes[0]
    cv2.circle(out, (hx, hy), hr + 2, 255, -1)
    return out


def _inject_hf_edge_burr(mask: np.ndarray) -> np.ndarray:
    """Add a sharp high-frequency stamping burr / serration cluster along the outer contour."""
    out = mask.copy()
    cnts, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea).reshape(-1, 2)
    cy, cx = np.nonzero(out)
    mx, my = float(cx.mean()), float(cy.mean())
    n = len(cnt)
    # Place 3 sharp micro-spikes on a local arc of the outer boundary
    for offset in (0, 6, 12):
        pt = cnt[(n // 5 + offset) % n]
        vx, vy = float(pt[0]) - mx, float(pt[1]) - my
        norm = max(1.0, math.hypot(vx, vy))
        ux, uy = vx / norm, vy / norm
        tip = (int(round(pt[0] + ux * 16.0)), int(round(pt[1] + uy * 16.0)))
        px_l = (int(round(pt[0] - uy * 3.0)), int(round(pt[1] + ux * 3.0)))
        px_r = (int(round(pt[0] + uy * 3.0)), int(round(pt[1] - ux * 3.0)))
        cv2.fillPoly(out, [np.array([px_l, tip, px_r], dtype=np.int32)], 255)
    return out


def _inject_contour_notch(mask: np.ndarray) -> np.ndarray:
    """Carve a smooth localized chunk/notch out of the outer boundary (without changing holes)."""
    out = mask.copy()
    cnts, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea).reshape(-1, 2)
    cy, cx = np.nonzero(out)
    mx, my = float(cx.mean()), float(cy.mean())
    dists = np.hypot(cnt[:, 0] - mx, cnt[:, 1] - my)
    far_pt = cnt[int(np.argmax(dists))]
    cv2.circle(out, (int(far_pt[0]), int(far_pt[1])), 24, 0, -1)
    return out


class TestInlineInspectionAOI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.inspector = InlineInspector(thresholds=InspectionThresholds())

    def test_nominal_clean_and_conveyor_jitter_pass_rate(self) -> None:
        rng = np.random.default_rng(20261215)
        clean_rois: List[np.ndarray] = []
        jitter_rois: List[np.ndarray] = []

        for sku_id in sorted(AOI_SKU_NAMES):
            base, _ = _draw_sku_canonical(sku_id)
            for k in range(12):
                angle = k * 30.0
                m_clean = _rotate_and_jitter(base, angle, rng, jitter_px=0)
                rep = self.inspector.inspect_roi(m_clean, expected_sku=sku_id)
                self.assertIsInstance(rep, InspectionReport)
                self.assertEqual(rep.sku_id, sku_id, f"Clean SKU {sku_id} misidentified as {rep.sku_id}")
                self.assertEqual(rep.verdict, VERDICT_PASS, f"Clean SKU {sku_id} rot={angle} rejected: {rep.reasons}")
                clean_rois.append(m_clean)

                m_jit = _rotate_and_jitter(base, angle + 7.5, rng, jitter_px=1)
                rep_j = self.inspector.inspect_roi(m_jit, expected_sku=sku_id)
                self.assertEqual(rep_j.sku_id, sku_id, f"Jitter SKU {sku_id} misidentified")
                jitter_rois.append(m_jit)

        summary_clean = self.inspector.inspect_batch(clean_rois)
        self.assertEqual(summary_clean["total"], 72)
        self.assertEqual(summary_clean["passed"], 72)
        self.assertEqual(summary_clean["rejected"], 0)
        self.assertEqual(summary_clean["yield_pct"], 100.0)
        self.assertGreater(summary_clean["p50_us"], 0.0)
        self.assertGreaterEqual(summary_clean["p95_us"], summary_clean["p50_us"])

        summary_jit = self.inspector.inspect_batch(jitter_rois)
        self.assertEqual(summary_jit["total"], 72)
        self.assertGreaterEqual(
            summary_jit["yield_pct"],
            95.0,
            f"Conveyor +-1px jitter yield too low: {summary_jit['yield_pct']}% breakdown={summary_jit['defect_breakdown']}",
        )

    def test_injected_defects_zero_false_pass_and_precise_codes(self) -> None:
        rng = np.random.default_rng(4242)

        # 1. Topology defects: extra through-pore (all 6 SKUs) + obstructed bore (5 holed SKUs)
        for sku_id in sorted(AOI_SKU_NAMES):
            base, holes = _draw_sku_canonical(sku_id)
            m_pore = _rotate_and_jitter(_inject_extra_pore(base), 25.0 * sku_id, rng, jitter_px=1)
            rep_pore = self.inspector.inspect_roi(m_pore, expected_sku=sku_id)
            self.assertNotEqual(rep_pore.verdict, VERDICT_PASS, f"False PASS on extra pore SKU {sku_id}")
            self.assertEqual(rep_pore.verdict, VERDICT_DEFECT_TOPOLOGY, f"Expected DEFECT_TOPOLOGY, got {rep_pore}")

            if holes:
                m_clog = _rotate_and_jitter(_inject_obstructed_hole(base, holes), 17.0 * sku_id, rng, jitter_px=1)
                rep_clog = self.inspector.inspect_roi(m_clog, expected_sku=sku_id)
                self.assertNotEqual(rep_clog.verdict, VERDICT_PASS, f"False PASS on clogged hole SKU {sku_id}")
                self.assertEqual(rep_clog.verdict, VERDICT_DEFECT_TOPOLOGY, f"Expected DEFECT_TOPOLOGY, got {rep_clog}")

        # 2. Surface defects: high-frequency edge burr cluster (all 6 SKUs)
        for sku_id in sorted(AOI_SKU_NAMES):
            base, _ = _draw_sku_canonical(sku_id)
            m_burr = _rotate_and_jitter(_inject_hf_edge_burr(base), 40.0 * sku_id, rng, jitter_px=0)
            rep_burr = self.inspector.inspect_roi(m_burr, expected_sku=sku_id)
            self.assertNotEqual(rep_burr.verdict, VERDICT_PASS, f"False PASS on HF burr SKU {sku_id}")
            self.assertEqual(
                rep_burr.verdict,
                VERDICT_DEFECT_SURFACE,
                f"Expected DEFECT_SURFACE on burr SKU {sku_id}, got {rep_burr.verdict} reasons={rep_burr.reasons} hf={rep_burr.hf_spike_energy_q8}",
            )

        # 3. Contour defects: localized edge notch / chipped outer chunk (all 6 SKUs)
        for sku_id in sorted(AOI_SKU_NAMES):
            base, _ = _draw_sku_canonical(sku_id)
            m_notch = _rotate_and_jitter(_inject_contour_notch(base), 55.0 * sku_id, rng, jitter_px=0)
            rep_notch = self.inspector.inspect_roi(m_notch, expected_sku=sku_id)
            self.assertNotEqual(rep_notch.verdict, VERDICT_PASS, f"False PASS on contour notch SKU {sku_id}")
            self.assertIn(
                rep_notch.verdict,
                (VERDICT_DEFECT_CONTOUR, VERDICT_DEFECT_SURFACE),
                f"Expected contour/surface defect on notch SKU {sku_id}, got {rep_notch}",
            )

        # 4. Wrong SKU on fixed-SKU production line -> UNKNOWN_SKU (0 false PASS)
        for sku_id in sorted(AOI_SKU_NAMES):
            wrong_expected = (sku_id % 6) + 1
            base, _ = _draw_sku_canonical(sku_id)
            rep_wrong = self.inspector.inspect_roi(base, expected_sku=wrong_expected)
            self.assertEqual(rep_wrong.verdict, VERDICT_UNKNOWN_SKU)
            self.assertTrue(any("wrong_sku_on_line" in r for r in rep_wrong.reasons))

    def test_ood_shapes_and_degenerate_rois_rejected_as_unknown_sku(self) -> None:
        oods: List[Tuple[str, np.ndarray]] = []

        m = np.zeros((256, 256), dtype=np.uint8)
        cv2.circle(m, (128, 128), 65, 255, -1)
        oods.append(("solid_circle", m))

        m = np.zeros((256, 256), dtype=np.uint8)
        cv2.rectangle(m, (112, 30), (144, 226), 255, -1)
        oods.append(("thin_bar", m))

        m = np.zeros((256, 256), dtype=np.uint8)
        cv2.fillPoly(m, [np.array([[128, 36], [210, 200], [46, 200]])], 255)
        oods.append(("triangle", m))

        m = np.zeros((256, 256), dtype=np.uint8)
        pts = [
            [int(128 + (75 if k % 2 == 0 else 30) * math.cos(k * math.pi / 5.0)),
             int(128 + (75 if k % 2 == 0 else 30) * math.sin(k * math.pi / 5.0))]
            for k in range(10)
        ]
        cv2.fillPoly(m, [np.array(pts, dtype=np.int32)], 255)
        oods.append(("star5", m))

        m = np.zeros((256, 256), dtype=np.uint8)
        cv2.rectangle(m, (108, 40), (148, 216), 255, -1)
        cv2.rectangle(m, (40, 108), (216, 148), 255, -1)
        oods.append(("cross", m))

        m = np.zeros((256, 256), dtype=np.uint8)
        cv2.ellipse(m, (128, 128), (85, 35), 25, 0, 360, 255, -1)
        oods.append(("ellipse", m))

        oods.append(("empty_roi", np.zeros((256, 256), dtype=np.uint8)))

        for name, mask in oods:
            rep = self.inspector.inspect_roi(mask)
            self.assertEqual(
                rep.verdict,
                VERDICT_UNKNOWN_SKU,
                f"OOD shape {name} was not rejected as UNKNOWN_SKU: {rep}",
            )


if __name__ == "__main__":
    unittest.main()
