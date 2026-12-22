#!/usr/bin/env python3
"""
test_track_filter_laws_q8.py — AST audit + all 6 contract laws for track_filter_q8.py.
"""
from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

B2_DIR = Path(__file__).resolve().parent.parent / "core_q8"
if str(B2_DIR) not in sys.path:
    sys.path.insert(0, str(B2_DIR))

import track_filter_q8 as tf


class TestTrackFilterLawsQ8(unittest.TestCase):
    def test_00_ast_audit_pure_integer(self) -> None:
        src = (B2_DIR / "track_filter_q8.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        floats, divs, fdivs, sqrts, ext_imports = [], [], [], [], []
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, float):
                floats.append((node.lineno, node.value))
            if isinstance(node, ast.Div):
                divs.append(node.lineno)
            if isinstance(node, ast.FloorDiv):
                fdivs.append(node.lineno)
            if isinstance(node, ast.Name) and node.id in ("float", "sqrt"):
                sqrts.append((node.lineno, node.id))
            if isinstance(node, ast.Attribute) and node.attr == "sqrt":
                sqrts.append((node.lineno, "attr.sqrt"))
            if isinstance(node, ast.Import):
                ext_imports.extend(a.name for a in node.names)
            if isinstance(node, ast.ImportFrom) and node.module != "__future__":
                ext_imports.append(node.module)
        print(f"\n[AST AUDIT track_filter_q8] floats={len(floats)} divs(/)={len(divs)} floor_divs(//)={len(fdivs)} sqrt/float={len(sqrts)} ext_imports={ext_imports}")
        self.assertEqual(floats, [])
        self.assertEqual(divs, [])
        self.assertEqual(fdivs, [])
        self.assertEqual(sqrts, [])
        self.assertEqual(ext_imports, [])

    def test_01_law_side_crop_exact_id7_id33(self) -> None:
        # W=360, side_margin_q8=5 => 5*360/256 = 7.03 px (x1 <= 7 or x2 >= 353)
        # ID7 left edge crop: x1=0, x2=28
        r_l = tf.filter_track_obs_q8((0, 83, 28, 212), (360, 288), 179, (140 * 256, 352 * 256), False, [], None, 10)
        self.assertTrue(r_l["side_border_crop"])
        self.assertFalse(r_l["clean_for_stats"])
        self.assertFalse(r_l["update_history"])
        # ID33 right edge crop: x1=345, x2=359
        r_r = tf.filter_track_obs_q8((345, 58, 359, 163), (360, 288), 202, (264 * 256, 157 * 256), False, [], None, 10)
        self.assertTrue(r_r["side_border_crop"])
        self.assertFalse(r_r["clean_for_stats"])
        # Interior bbox x1=100, x2=140 -> False
        r_in = tf.filter_track_obs_q8((100, 30, 140, 160), (360, 288), 250, (150 * 256, 200 * 256), False, [], None, 10)
        self.assertFalse(r_in["side_border_crop"])
        self.assertTrue(r_in["clean_for_stats"])

    def test_02_law_single_spike_catch_and_no_poison_id56(self) -> None:
        # Normal history for ID56 before f=3090 jump to (-20, -329)
        hist_h = [234, 233, 236]
        prev_fg = (146 * 256, 50 * 256)
        # Spike: ground jumps ~380 u. in dt=10 frames (max_step=20*10=200 u.) AND height jumps 234->257 (9.8%)
        r_spk = tf.filter_track_obs_q8(
            (234, 25, 250, 74), (360, 288), 257, (-20 * 256, -329 * 256), False, hist_h, prev_fg, dt_frames=10,
            max_step_q8=20 * 256,  # note: foot_gnd_q8 is scaled by 256
        )
        self.assertTrue(r_spk["gnd_jump"])
        self.assertTrue(r_spk["occlusion_jump"])
        self.assertFalse(r_spk["clean_for_stats"])
        self.assertFalse(r_spk["update_history"])  # NO POISON!

        # Pure height spike (>12% with 0 ground move)
        r_hspk = tf.filter_track_obs_q8(
            (120, 30, 150, 160), (360, 288), 200, prev_fg, False, [250, 252, 249], prev_fg, dt_frames=10,
            max_step_q8=20 * 256,
        )
        self.assertTrue(r_hspk["height_jump"])
        self.assertFalse(r_hspk["gnd_jump"])
        self.assertTrue(r_hspk["occlusion_jump"])
        self.assertFalse(r_hspk["update_history"])

    def test_03_law_steady_walk_pass(self) -> None:
        hist_h = [249, 251, 250, 252]
        prev_fg = (150 * 256, 200 * 256)
        next_fg = (158 * 256, 212 * 256)  # ~14.4 u. in dt=10 frames
        r = tf.filter_track_obs_q8(
            (120, 30, 160, 180), (360, 288), 253, next_fg, False, hist_h, prev_fg, dt_frames=10,
            max_step_q8=20 * 256,
        )
        self.assertFalse(r["side_border_crop"])
        self.assertFalse(r["occlusion_jump"])
        self.assertTrue(r["clean_for_stats"])
        self.assertTrue(r["update_history"])
        self.assertEqual(r["h_med_q8"], 250)

    def test_04_law_scale_invariant(self) -> None:
        r1 = tf.filter_track_obs_q8(
            (10, 20, 50, 180), (360, 288), 250, (100, 100), False, [250, 250], (0, 0), dt_frames=5, max_step_q8=25
        )
        r2 = tf.filter_track_obs_q8(
            (20, 40, 100, 360), (720, 576), 250, (200, 200), False, [250, 250], (0, 0), dt_frames=5, max_step_q8=50
        )
        self.assertEqual(r1["side_border_crop"], r2["side_border_crop"])
        self.assertEqual(r1["gnd_jump"], r2["gnd_jump"])
        self.assertEqual(r1["clean_for_stats"], r2["clean_for_stats"])

        # Side border edge scaled by 3x
        rb1 = tf.filter_track_obs_q8((7, 20, 50, 180), (360, 288), 250, (0, 0), False, [], None, 1)
        rb2 = tf.filter_track_obs_q8((21, 60, 150, 540), (1080, 864), 250, (0, 0), False, [], None, 1)
        self.assertTrue(rb1["side_border_crop"])
        self.assertTrue(rb2["side_border_crop"])

    def test_05_law_no_i64_overflow(self) -> None:
        # Huge coordinate jump must cleanly flag gnd_jump=True without wrap/panic
        r = tf.filter_track_obs_q8(
            (100, 30, 150, 180), (360, 288), 250, (1 << 40, -(1 << 40)), False, [250, 250], (0, 0), dt_frames=1
        )
        self.assertTrue(r["gnd_jump"])
        self.assertTrue(r["occlusion_jump"])
        self.assertFalse(r["update_history"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
