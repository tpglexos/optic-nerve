#!/usr/bin/env python3
"""Unit tests for `optic_nerve.stage15_ir` (4 IR-safe features, latency, 5 semantic categories)."""
from __future__ import annotations

import statistics
import time
import unittest

import cv2
import numpy as np

from optic_nerve import (
    SEMANTIC_CATEGORIES,
    IrBitmapFeatures,
    classify_stage15_semantic,
    extract_ir_bitmap_features,
)
from optic_nerve.slm_cortex import evaluate_stage15_deterministic


class TestStage15Ir(unittest.TestCase):
    def test_extract_ir_features_latency_under_half_ms(self) -> None:
        # Synthetic upright person silhouette on textured dark IR background
        rng = np.random.default_rng(42)
        crop = rng.integers(30, 55, size=(160, 80), dtype=np.uint8)
        mask = np.zeros((160, 80), dtype=np.uint8)
        cv2.circle(crop, (40, 28), 14, 195, -1)
        cv2.rectangle(crop, (24, 44), (56, 108), 175, -1)
        cv2.rectangle(crop, (26, 108), (37, 152), 165, -1)
        cv2.rectangle(crop, (43, 108), (54, 152), 165, -1)
        cv2.circle(mask, (40, 28), 14, 255, -1)
        cv2.rectangle(mask, (24, 44), (56, 108), 255, -1)
        cv2.rectangle(mask, (26, 108), (37, 152), 255, -1)
        cv2.rectangle(mask, (43, 108), (54, 152), 255, -1)

        # Warmup + 30 timed calls (enable_autocorr=False default)
        extract_ir_bitmap_features(crop, mask)
        lats_ms = []
        feats = None
        for _ in range(30):
            t0 = time.perf_counter_ns()
            feats = extract_ir_bitmap_features(crop, mask, enable_autocorr=False)
            lats_ms.append((time.perf_counter_ns() - t0) / 1e6)

        assert feats is not None
        self.assertGreater(feats.bilateral_symmetry, 0.70)
        self.assertGreater(feats.laplacian_var, 100.0)
        self.assertEqual(feats.periodic_autocorr, 0.0)
        p50 = statistics.median(lats_ms)
        self.assertLess(p50, 0.5, f"Expected <0.5 ms p50 without autocorr, got {p50:.3f} ms")

    def test_classify_five_generic_semantic_categories(self) -> None:
        # 1) HUMAN_SILHOUETTE
        f_hum = IrBitmapFeatures(0.20, 0.25, 0.72, 180.0)
        r_hum = classify_stage15_semantic({"dist_l1": 540, "structural_dist": 160, "hw_ratio": 2.1, "fill_ratio": 0.62}, f_hum, hits=7)
        self.assertEqual(r_hum.semantic_category, "HUMAN_SILHOUETTE")

        # 2) SHADOW_OR_GLARE (horizontal band)
        f_glare = IrBitmapFeatures(0.45, 0.15, 0.70, 50.0)
        r_glare = classify_stage15_semantic({"dist_l1": 650, "structural_dist": 340, "hw_ratio": 0.35, "fill_ratio": 0.88}, f_glare, hits=6)
        self.assertEqual(r_glare.semantic_category, "SHADOW_OR_GLARE")

        # 3) LIGHT_TRANSITION (ephemeral high-polarity flash)
        f_flash = IrBitmapFeatures(0.75, 0.30, 0.10, 40.0)
        r_flash = classify_stage15_semantic({"dist_l1": 740, "structural_dist": 300, "hw_ratio": 1.2, "fill_ratio": 0.50}, f_flash, hits=1)
        self.assertEqual(r_flash.semantic_category, "LIGHT_TRANSITION")

        # 4) STATIC_ARTIFACT (razor-straight doorframe / box edge)
        f_static = IrBitmapFeatures(0.20, 0.68, 0.65, 310.0)
        r_static = classify_stage15_semantic({"dist_l1": 815, "structural_dist": 170, "hw_ratio": 3.4, "fill_ratio": 0.81}, f_static, hits=5)
        self.assertEqual(r_static.semantic_category, "STATIC_ARTIFACT")

        # 5) AMBIGUOUS_MOTION (replaces legacy UNUSUAL_PATTERN)
        f_ambig = IrBitmapFeatures(0.25, 0.35, 0.20, 260.0)
        r_ambig = classify_stage15_semantic({"dist_l1": 730, "structural_dist": 310, "hw_ratio": 1.0, "fill_ratio": 0.55}, f_ambig, hits=8)
        self.assertEqual(r_ambig.semantic_category, "AMBIGUOUS_MOTION")
        self.assertNotIn("UNUSUAL_PATTERN", SEMANTIC_CATEGORIES)

        for r in (r_hum, r_glare, r_flash, r_static, r_ambig):
            self.assertIn(r.semantic_category, SEMANTIC_CATEGORIES)

    def test_calibration_blocks_case13_false_positive_and_retains_real_humans(self) -> None:
        # Case #13 style low-contrast high-d1 vertical railing/edge (d1=1335, hits=5, lap=17.8, coh=0.68)
        f13 = IrBitmapFeatures(0.11, 0.68, 0.25, 17.8)
        r13 = classify_stage15_semantic({"dist_l1": 1335, "structural_dist": 220, "hw_ratio": 2.27, "fill_ratio": 0.50}, f13, hits=5)
        self.assertNotEqual(r13.semantic_category, "HUMAN_SILHOUETTE")

        # Case #04 style crisp organic human silhouette (d1=860, hw=1.36, sym=0.69, lap=390.1, coh=0.27)
        f04 = IrBitmapFeatures(0.37, 0.27, 0.69, 390.1)
        r04 = classify_stage15_semantic({"dist_l1": 860, "structural_dist": 240, "hw_ratio": 1.36, "fill_ratio": 0.55}, f04, hits=6)
        self.assertEqual(r04.semantic_category, "HUMAN_SILHOUETTE")

        # Case #18 style persistent upright human (d1=709, hw=2.36, sym=0.35, lap=355.7, coh=0.33)
        f18 = IrBitmapFeatures(0.03, 0.33, 0.35, 355.7)
        r18 = classify_stage15_semantic({"dist_l1": 709, "structural_dist": 265, "hw_ratio": 2.36, "fill_ratio": 0.52}, f18, hits=10)
        self.assertEqual(r18.semantic_category, "HUMAN_SILHOUETTE")

        # Case #16 / #19 / #20 controls retained in HUMAN_SILHOUETTE or AMBIGUOUS_MOTION
        f16 = IrBitmapFeatures(0.02, 0.18, 0.30, 71.5)
        r16 = classify_stage15_semantic({"dist_l1": 627, "structural_dist": 200, "hw_ratio": 3.17, "fill_ratio": 0.52}, f16, hits=13)
        self.assertEqual(r16.semantic_category, "HUMAN_SILHOUETTE")

        f20 = IrBitmapFeatures(0.89, 0.40, 0.50, 1002.8)
        r20 = classify_stage15_semantic({"dist_l1": 829, "structural_dist": 260, "hw_ratio": 0.75, "fill_ratio": 0.52}, f20, hits=10)
        self.assertIn(r20.semantic_category, ("HUMAN_SILHOUETTE", "AMBIGUOUS_MOTION"))

    def test_slm_cortex_optional_ir_enrichment_backward_compat(self) -> None:
        base_cand = {
            "hits": 6,
            "age_frames": 7,
            "d_top1": 610,
            "margin_1_2": 0.12,
            "structural_dist": 170,
            "hw_ratio": 2.0,
            "fill_ratio": 0.60,
        }
        r_plain = evaluate_stage15_deterministic(base_cand)
        self.assertEqual(r_plain["verdict"], "IDENTIFIED")
        self.assertNotIn("semantic_category", r_plain)

        enriched = dict(base_cand)
        enriched["ir_features"] = IrBitmapFeatures(0.20, 0.25, 0.70, 150.0)
        r_enr = evaluate_stage15_deterministic(enriched)
        self.assertEqual(r_enr["verdict"], "IDENTIFIED")
        self.assertEqual(r_enr["semantic_category"], "HUMAN_SILHOUETTE")


if __name__ == "__main__":
    unittest.main()
