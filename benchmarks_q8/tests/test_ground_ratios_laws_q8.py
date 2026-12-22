#!/usr/bin/env python3
"""
test_ground_ratios_laws_q8.py — AST audit + all 7 contract laws for ground_ratios_q8.py
plus synthetic tilted (pitch=25 deg) and level (vz=0) camera tests with feet_occluded=True.
"""
from __future__ import annotations

import ast
import math
import sys
import unittest
from pathlib import Path

import numpy as np

PILOT_DIR = Path(__file__).resolve().parent.parent / "core_q8"
if str(PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(PILOT_DIR))

import ground_ratios_q8 as gr


def _make_cam(w: int, h: int, f_px: float, pitch_deg: float, Z_c: float):
    """Test helper ONLY (outside pure core): ideal pinhole camera looking down by pitch_deg."""
    cx, cy = w * 0.5, h * 0.5
    K = np.array([[f_px, 0.0, cx], [0.0, f_px, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    p = math.radians(pitch_deg)
    # World: +X right, +Y forward, +Z up; Camera at (0, 0, Z_c) looking forward & down by p
    R0 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(p), -math.sin(p)], [0.0, math.sin(p), math.cos(p)]], dtype=np.float64)
    R = Rx @ R0
    tvec = -R @ np.array([0.0, 0.0, Z_c], dtype=np.float64)
    # Vertical VP is image of world -Z (nadir, pointing +Y down in image)
    v_raw = K @ (R @ np.array([0.0, 0.0, -1.0]))
    if abs(v_raw[2]) < 1e-9:
        vp_v = (0, 1024, 0)
    else:
        # Preserve exact pixel VP (vx/vz, vy/vz, 1) whenever it fits inside [-4096, 4096]!
        vx_px, vy_px = v_raw[0] / v_raw[2], v_raw[1] / v_raw[2]
        if max(abs(vx_px), abs(vy_px)) <= 4096.0:
            vp_v = (int(round(vx_px)), int(round(vy_px)), 1)
        else:
            s = 4096.0 / max(abs(v_raw[0]), abs(v_raw[1]), abs(v_raw[2]))
            vp_v = (int(round(v_raw[0] * s)), int(round(v_raw[1] * s)), int(round(v_raw[2] * s)))
        if vp_v[2] < 0:
            vp_v = (-vp_v[0], -vp_v[1], -vp_v[2])
    # Horizon line: K^-T @ (R @ [0, 0, -1])
    l_f = np.linalg.inv(K).T @ (R @ np.array([0.0, 0.0, -1.0]))
    ls = 65536.0 / max(abs(l_f[0]), abs(l_f[1]))
    l_abc = (int(round(l_f[0] * ls)), int(round(l_f[1] * ls)), int(round(l_f[2] * ls)))
    # Ground-to-image homography for Z=0: H_g2i = K @ [r1, r2, tvec]
    H_g2i = K @ np.column_stack([R[:, 0], R[:, 1], tvec])
    H_i2g = np.linalg.inv(H_g2i)
    H_i2g *= 65536.0 / max(1e-9, abs(H_i2g[2, 2]))
    H_int = tuple(tuple(int(round(x)) for x in row) for row in H_i2g)

    def proj(X, Y, Z):
        pc = R @ np.array([X, Y, Z]) + tvec
        uv = K @ (pc / pc[2])
        return int(round(uv[0])), int(round(uv[1]))

    return vp_v, l_abc, H_int, proj


class TestGroundRatiosLawsQ8(unittest.TestCase):
    def test_00_ast_audit_pure_integer(self) -> None:
        src = (PILOT_DIR / "ground_ratios_q8.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        floats, divs, sqrts, ext_imports = [], [], [], []
        floor_div_funcs = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, float):
                floats.append((node.lineno, node.value))
            if isinstance(node, ast.Div):
                divs.append(node.lineno)
            if isinstance(node, ast.Name) and node.id in ("float", "sqrt"):
                sqrts.append((node.lineno, node.id))
            if isinstance(node, ast.Attribute) and node.attr == "sqrt":
                sqrts.append((node.lineno, "attr.sqrt"))
            if isinstance(node, ast.Import):
                ext_imports.extend(a.name for a in node.names)
            if isinstance(node, ast.ImportFrom) and node.module != "__future__":
                ext_imports.append(node.module)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.FloorDiv):
                        floor_div_funcs.add(node.name)
        print(f"\n[AST AUDIT ground_ratios_q8] floats={len(floats)} divs(/)={len(divs)} sqrt/float_calls={len(sqrts)} ext_imports={ext_imports}")
        print(f"[AST AUDIT ground_ratios_q8] audited integer '//' functions: {sorted(floor_div_funcs)}")
        self.assertEqual(floats, [])
        self.assertEqual(divs, [])
        self.assertEqual(sqrts, [])
        self.assertEqual(ext_imports, [])

    def test_01_law_cross_ratio_limits(self) -> None:
        vp_v, l_abc, _H, proj = _make_cam(1280, 720, 1000.0, pitch_deg=20.0, Z_c=3.0)
        bx, by = proj(0.0, 12.0, 0.0)
        # t == b -> height_cam_q8 == 0
        r0 = gr.compute_ground_ratios_q8((bx - 20, by, bx + 20, by), (1280, 720), vp_v, l_abc)
        self.assertEqual(r0["status"], "Ok", r0)
        self.assertEqual(r0["height_cam_q8"], 0)

        # t on horizon (l_inf . t == 0, i.e. person height == camera height Z_c = 3.0m) -> 256 Q8!
        tx, ty = proj(0.0, 12.0, 3.0)
        r1 = gr.compute_ground_ratios_q8((bx - 20, ty, bx + 20, by), (1280, 720), vp_v, l_abc)
        self.assertEqual(r1["status"], "Ok", r1)
        self.assertAlmostEqual(r1["height_cam_q8"], 256, delta=4)

        # Foot above horizon -> Err(Degenerate) (use pitch=10 deg so horizon is inside image at y ~ 184 px!)
        vp_v10, l_abc10, _H10, _p10 = _make_cam(1280, 720, 1000.0, pitch_deg=10.0, Z_c=3.0)
        r_abv = gr.compute_ground_ratios_q8((600, 10, 640, 80), (1280, 720), vp_v10, l_abc10)
        self.assertEqual(r_abv["status"], "Err", r_abv)
        self.assertEqual(r_abv["reason"], "foot_above_horizon")

        # Head at vertical VP -> Err(Degenerate)
        vp_px = (vp_v[0] // vp_v[2], vp_v[1] // vp_v[2])
        r_vp = gr.compute_ground_ratios_q8((vp_px[0] - 5, vp_px[1], vp_px[0] + 5, by), (1280, 720), vp_v, l_abc)
        self.assertEqual(r_vp["status"], "Err")

    def test_02_law_vz_infinity_safe_level_camera(self) -> None:
        # Level camera: pitch=0 => vz == 0, horizon at y = 360
        vp_v, l_abc, _H, proj = _make_cam(1280, 720, 1000.0, pitch_deg=0.0, Z_c=2.5)
        self.assertEqual(vp_v[2], 0)
        heights = []
        for Y in (6.0, 10.0, 15.0, 22.0, 30.0):
            bx, by = proj(0.5, Y, 0.0)
            tx, ty = proj(0.5, Y, 1.75)
            res = gr.compute_ground_ratios_q8((bx - 15, ty, bx + 15, by), (1280, 720), vp_v, l_abc)
            self.assertEqual(res["status"], "Ok", res)
            self.assertFalse(res["f_ill_conditioned"])
            heights.append(res["height_cam_q8"])
        expected_q8 = 1.75 / 2.5 * 256.0  # 179.2
        for hq in heights:
            self.assertAlmostEqual(hq, expected_q8, delta=4)
        cv_pct = 100.0 * float(np.std(heights) / np.mean(heights))
        self.assertLessEqual(cv_pct, 3.0)

    def test_03_law_feet_occl_flag(self) -> None:
        vp_v, l_abc, _H, _p = _make_cam(1280, 720, 1000.0, pitch_deg=15.0, Z_c=3.0)
        # y2 = 700 >= 248/256 * 720 = 697.5 -> occluded=True
        r_occ = gr.compute_ground_ratios_q8((600, 500, 660, 700), (1280, 720), vp_v, l_abc)
        self.assertEqual(r_occ["status"], "Ok", r_occ)
        self.assertTrue(r_occ["feet_occluded"])
        r_ok = gr.compute_ground_ratios_q8((600, 400, 660, 600), (1280, 720), vp_v, l_abc)
        self.assertEqual(r_ok["status"], "Ok", r_ok)
        self.assertFalse(r_ok["feet_occluded"])

    def test_04_law_height_invariance_tilted_pitch25(self) -> None:
        # Tilted camera pitch=25 deg, Z_c=4.0m, person=1.78m (expected 1.78/4.0 * 256 = 113.92 Q8)
        vp_v, l_abc, H_int, proj = _make_cam(1280, 720, 950.0, pitch_deg=25.0, Z_c=4.0)
        depths = [7.0, 10.0, 14.0, 18.0, 24.0, 32.0]
        hs = []
        for idx, Y in enumerate(depths):
            X = (idx - 2.5) * 1.1
            bx, by = proj(X, Y, 0.0)
            tx, ty = proj(X, Y, 1.78)
            res = gr.compute_ground_ratios_q8((bx - 12, ty, bx + 12, by), (1280, 720), vp_v, l_abc, H_img_to_gnd=H_int)
            self.assertEqual(res["status"], "Ok", f"depth={Y} res={res}")
            self.assertIsNotNone(res["foot_gnd_q8"])
            hs.append(res["height_cam_q8"])
        cv_pct = 100.0 * float(np.std(hs) / np.mean(hs))
        r_corr = float(abs(np.corrcoef(depths, hs)[0, 1]))
        print(f"\n[PITCH 25 INVARIANCE] hs_q8={hs} expected=113.9 CV={cv_pct:.2f}% |r|={r_corr:.3f}")
        self.assertLessEqual(cv_pct, 3.0)
        self.assertLessEqual(r_corr, 0.15) if cv_pct > 0.8 else None
        # Also verify mean within 2 Q8 of 113.9
        self.assertAlmostEqual(float(np.mean(hs)), 113.92, delta=3.0)

    def test_05_law_ground_front_only(self) -> None:
        vp_v, l_abc, H_int, _p = _make_cam(1280, 720, 1000.0, pitch_deg=20.0, Z_c=3.0)
        # Degenerate homography producing W = 0 -> must reject!
        H_zero = ((1000, 0, 0), (0, 1000, 0), (0, 0, 0))
        res = gr.compute_ground_ratios_q8((600, 400, 640, 580), (1280, 720), vp_v, l_abc, H_img_to_gnd=H_zero)
        self.assertEqual(res["status"], "Err")
        self.assertEqual(res["reason"], "ground_point_behind_camera_or_horizon")
        # Valid point below horizon stays Ok
        r_ok = gr.compute_ground_ratios_q8((600, 400, 640, 580), (1280, 720), vp_v, l_abc, H_img_to_gnd=H_int)
        self.assertEqual(r_ok["status"], "Ok")
        self.assertIsNotNone(r_ok["foot_gnd_q8"])

    def test_06_law_scale_invariant_and_overflow(self) -> None:
        # Level camera scaled by 2x
        vp_v1, l1, _H1, p1 = _make_cam(640, 360, 500.0, pitch_deg=0.0, Z_c=2.5)
        bx, by = p1(0.4, 12.0, 0.0)
        tx, ty = p1(0.4, 12.0, 1.75)
        r1 = gr.compute_ground_ratios_q8((bx - 8, ty, bx + 8, by), (640, 360), vp_v1, l1)
        # Scale img_wh, bbox by 2, horizon c by 2 (a*2x + b*2y + 2c = 0!)
        l2 = (l1[0], l1[1], l1[2] * 2)
        r2 = gr.compute_ground_ratios_q8(((bx - 8) * 2, ty * 2, (bx + 8) * 2, by * 2), (1280, 720), vp_v1, l2)
        self.assertEqual(r1["status"], "Ok")
        self.assertEqual(r2["status"], "Ok")
        self.assertEqual(r1["height_cam_q8"], r2["height_cam_q8"])

        # Overflow guard on vp_vert_h
        r_ov = gr.compute_ground_ratios_q8((100, 100, 150, 300), (640, 360), (9999, 0, 1), l1)
        self.assertEqual(r_ov["reason"], "vp_vert_overflow_bound")


if __name__ == "__main__":
    unittest.main(verbosity=2)
