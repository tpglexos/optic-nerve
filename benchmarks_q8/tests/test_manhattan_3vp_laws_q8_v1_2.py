#!/usr/bin/env python3
"""
test_manhattan_3vp_laws_q8_v1_2.py — AST audit + 8 inherited v1.1 laws + 3 new v1.2 laws:
  - k1_at_f_bound (gb_14, P1040833, wide-angle f/h=0.59, P1040826)
  - no_warped_2vp_fake
  - low_support_flagged
"""
from __future__ import annotations

import ast
import math
import sys
import unittest
from pathlib import Path

V12_DIR = Path(__file__).resolve().parent.parent / "core_q8"
if str(V12_DIR) not in sys.path:
    sys.path.insert(0, str(V12_DIR))

import manhattan_3vp_core_q8_v1_2 as core

Q8_TEST = 256


def _make_synthetic_vps(f_over_h: float, pitch_deg: float, roll_deg: float, yaw_deg: float) -> list[tuple[int, int, int, int]]:
    p, r, y = math.radians(pitch_deg), math.radians(roll_deg), math.radians(yaw_deg)
    Rz = [[math.cos(y), -math.sin(y), 0.0], [math.sin(y), math.cos(y), 0.0], [0.0, 0.0, 1.0]]
    Rx = [[1.0, 0.0, 0.0], [0.0, math.cos(p), -math.sin(p)], [0.0, math.sin(p), math.cos(p)]]
    Rr = [[math.cos(r), -math.sin(r), 0.0], [math.sin(r), math.cos(r), 0.0], [0.0, 0.0, 1.0]]
    R0 = [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]

    def mm(A, B):
        return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]

    R = mm(Rr, mm(Rx, mm(R0, Rz)))
    vps = []
    for col, w in ((0, 40), (1, 35), (2, 50)):
        hx, hy, hz = R[0][col] * f_over_h, R[1][col] * f_over_h, R[2][col]
        m = max(abs(hx), abs(hy), abs(hz))
        s = 1024.0 / max(1e-9, m)
        vps.append((int(round(hx * s)), int(round(hy * s)), int(round(hz * s)), w))
    return vps


class TestManhattan3VPLawsQ8V12(unittest.TestCase):
    def test_00_ast_audit_pure_integer(self) -> None:
        src = (V12_DIR / "manhattan_3vp_core_q8_v1_2.py").read_text(encoding="utf-8")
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
        print(f"\n[AST AUDIT v1.2] floats={len(floats)} divs(/)={len(divs)} sqrt/float_calls={len(sqrts)} ext_imports={ext_imports}")
        print(f"[AST AUDIT v1.2] audited integer '//' functions: {sorted(floor_div_funcs)}")
        self.assertEqual(floats, [])
        self.assertEqual(divs, [])
        self.assertEqual(sqrts, [])
        self.assertEqual(ext_imports, [])

    def test_01_inherited_triplet_ortho_and_focal_consistency(self) -> None:
        vps = _make_synthetic_vps(1.406, 12.0, 2.0, 32.0)
        res = core.solve_manhattan_3vp_q8(vps, 427)
        self.assertEqual(res["status"], "Ok")
        self.assertAlmostEqual(res["f_over_h_q8"] / 256.0, 1.406, delta=0.05)
        bad_vps = [vps[0], vps[1], (vps[2][0] + 400, vps[2][1] - 350, vps[2][2], vps[2][3])]
        self.assertEqual(core.solve_manhattan_3vp_q8(bad_vps, 427)["status"], "Err")

    def test_02_inherited_vertical_unique_and_ambig(self) -> None:
        r_n = core.solve_manhattan_3vp_q8(_make_synthetic_vps(1.4, 15.0, 3.0, 28.0), 427)
        self.assertFalse(r_n["vert_ambig"])
        r_s = core.solve_manhattan_3vp_q8(_make_synthetic_vps(1.4, 52.0, 0.0, 45.0), 427)
        self.assertTrue(r_s["vert_ambig"])

    def test_03_inherited_horizon_perp_vert_and_right_handed(self) -> None:
        vps = _make_synthetic_vps(1.35, 18.0, -4.0, 35.0)
        res = core.solve_manhattan_3vp_q8(vps, 427)
        res_m = core.solve_manhattan_3vp_q8([vps[1], vps[0], vps[2]], 427)
        self.assertGreater(core._det3(res["r_h1"], res["r_vert"], res["r_h2"]), 0)
        self.assertGreater(core._det3(res_m["r_h1"], res_m["r_vert"], res_m["r_h2"]), 0)
        a, b, c = res["horizon_abc"]
        f_q8 = res["f_over_h_q8"]
        for rh in (res["r_h1"], res["r_h2"]):
            self.assertEqual(a * rh[0] * f_q8 + b * rh[1] * f_q8 + c * Q8_TEST * rh[2], Q8_TEST * f_q8 * core._dot3(res["r_vert"], rh))

    def test_04_inherited_scale_invariant_and_overflow(self) -> None:
        vps = _make_synthetic_vps(1.40, 12.0, 2.5, 31.0)
        r1 = core.solve_manhattan_3vp_q8(vps, 427)
        r2 = core.solve_manhattan_3vp_q8([(v[0] * 2, v[1] * 2, v[2] * 2, v[3]) for v in vps], 427)
        self.assertEqual((r1["f_over_h_q8"], r1["r_vert"]), (r2["f_over_h_q8"], r2["r_vert"]))
        self.assertEqual(core.solve_manhattan_3vp_q8([(5000, 0, 256, 10), (0, 5000, 256, 10), (0, 0, 256, 10)], 427)["reason"], "input_overflow_bound")
        self.assertEqual(core.solve_manhattan_3vp_q8([(1024, 0, 0, 10), (0, 1024, 0, 10), (724, 724, 0, 10)], 427)["reason"], "all_vps_at_infinity")

    def test_05_inherited_k1_coupling_guard(self) -> None:
        r0 = {"status": "Ok", "f_over_h_q8": 352, "max_cos2_q16": 80, "total_support": 100}
        rt_ok = {"status": "Ok", "k1_q8": -15, "f_over_h_q8": 352, "max_cos2_q16": 60, "total_support": 110, "src_kind": core.SRC_Q8_3VP}
        self.assertTrue(core.accept_k1_candidate_q8(r0, rt_ok, 50, 45, 427))
        self.assertFalse(core.accept_k1_candidate_q8(r0, rt_ok, 50, 49, 427))

    def test_06_new_law_k1_at_f_bound(self) -> None:
        # Case 1: gb_14 (k1=-0.21 -> -54 Q8, f/h=1378.59/865=1.594 -> 408 Q8) => |k1_at_f|=0.533 > 0.352 -> BLOCK!
        self.assertFalse(core.check_k1_at_f_bound_q8(k1_q8=-54, f_over_h_q8=408))
        # Case 2: P1040833 (k1=-0.165 -> -42 Q8, f/h=633.7/480=1.320 -> 338 Q8) => |k1_at_f|=0.288 <= 0.352 -> ALLOW!
        self.assertTrue(core.check_k1_at_f_bound_q8(k1_q8=-42, f_over_h_q8=338))
        # Case 3: Wide-angle lens (f/h=0.59 -> 151 Q8, k1=-0.35 -> -90 Q8) => |k1_at_f|=0.122 <= 0.352 -> ALLOW!
        self.assertTrue(core.check_k1_at_f_bound_q8(k1_q8=-90, f_over_h_q8=151))
        # Case 4: P1040826 extreme rescue (k1=-0.24 -> -61 Q8, f/h~1001/480=2.085 -> 534 Q8) => |k1_at_f|=1.04 > 0.352 -> BLOCK!
        self.assertFalse(core.check_k1_at_f_bound_q8(k1_q8=-61, f_over_h_q8=534))
        # Verify inside solve_manhattan_3vp_q8 too:
        vps = _make_synthetic_vps(1.594, 15.0, 1.8, 25.0)
        self.assertEqual(core.solve_manhattan_3vp_q8(vps, 444, k1_q8=-54)["reason"], "k1_at_f_bound_exceeded")
        # Safe wide-angle stays Ok:
        vps_w = _make_synthetic_vps(0.59, 10.0, 0.0, 30.0)
        self.assertEqual(core.solve_manhattan_3vp_q8(vps_w, 427, k1_q8=-90)["status"], "Ok")
        # No i64 overflow at extreme legal bounds
        self.assertFalse(core.check_k1_at_f_bound_q8(-4096, 4096))

    def test_07_new_law_no_warped_2vp_fake(self) -> None:
        vps = _make_synthetic_vps(1.40, 12.0, 1.0, 30.0)
        # Blocked when PLANAR_2VP_IMPLIED_Z + k1 < 0 + !k0_valid
        r_blk = core.solve_manhattan_3vp_q8(
            vps, 427, k1_q8=-15, src_kind=core.SRC_PLANAR_2VP, k0_valid=False
        )
        self.assertEqual(r_blk["status"], "Err")
        self.assertEqual(r_blk["reason"], "warped_planar_2vp_blocked")
        # Allowed when k0_valid=True OR k1 == 0 OR Q8_3VP
        self.assertEqual(core.solve_manhattan_3vp_q8(vps, 427, k1_q8=0, src_kind=core.SRC_PLANAR_2VP, k0_valid=False)["status"], "Ok")
        self.assertEqual(core.solve_manhattan_3vp_q8(vps, 427, k1_q8=-15, src_kind=core.SRC_PLANAR_2VP, k0_valid=True)["status"], "Ok")
        self.assertEqual(core.solve_manhattan_3vp_q8(vps, 427, k1_q8=-15, src_kind=core.SRC_Q8_3VP, k0_valid=False)["status"], "Ok")
        # Also blocked inside accept_k1_candidate_q8
        r0_err = {"status": "Err"}
        rt_2vp = {"status": "Ok", "k1_q8": -15, "f_over_h_q8": 358, "max_cos2_q16": 10, "total_support": 100, "src_kind": core.SRC_PLANAR_2VP}
        self.assertFalse(core.accept_k1_candidate_q8(r0_err, rt_2vp, 512, 100, 427))

    def test_08_new_law_low_support_flagged(self) -> None:
        vps = _make_synthetic_vps(1.40, 12.0, 1.0, 30.0)
        # Normal support (40, 35, 50) -> False
        r_hi = core.solve_manhattan_3vp_q8(vps, 427, axis_counts=(40, 35, 50))
        self.assertFalse(r_hi["low_axis_support"])
        # Frontal view with weak 3rd axis (153, 4, 81) like P1080084 -> True (NOT discarded!)
        r_lo = core.solve_manhattan_3vp_q8(vps, 427, axis_counts=(153, 4, 81))
        self.assertEqual(r_lo["status"], "Ok")
        self.assertTrue(r_lo["low_axis_support"])
        # Boundary exactly 8 -> False
        r_b = core.solve_manhattan_3vp_q8(vps, 427, axis_counts=(8, 30, 50))
        self.assertFalse(r_b["low_axis_support"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
