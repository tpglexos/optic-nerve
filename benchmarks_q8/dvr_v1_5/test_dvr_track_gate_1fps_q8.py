#!/usr/bin/env python3
"""Unit, AST, LUT parity, VETO_TRACK_MAX, and G4 stationary strict tests for dvr_track_gate_1fps_q8.py."""

import ast
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dvr_track_gate_1fps_q8 import (
    CausalTracker1FpsQ8,
    bbox_iou_lt_q8,
    majority_vote_track_q8,
    resize_nearest_mask_lut,
)


def test_ast_pure_integer():
    src_path = os.path.join(os.path.dirname(__file__), "dvr_track_gate_1fps_q8.py")
    tree = ast.parse(open(src_path).read(), filename=src_path)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            raise AssertionError(f"Float literal forbidden: {node.value} at line {node.lineno}")
        if isinstance(node, (ast.Div, ast.FloorDiv, ast.Mod)):
            raise AssertionError(f"Division/modulo forbidden: {type(node).__name__} at line {node.lineno}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
            raise AssertionError(f"float() forbidden at line {node.lineno}")
    print("PASS test_ast_pure_integer (0 floats, 0 /, 0 //, 0 %)")


def test_lut_parity_60():
    try:
        from fase2_extract import resize_nearest_rgb_and_mask
    except ImportError:
        print("SKIP test_lut_parity_60 (optional local reference module not present)")
        return

    W, H = 640, 360
    N = W * H
    rng = random.Random(2026)
    rgb = bytes([(i * 7) & 255 for i in range(N * 3)])
    mask = bytearray((1 if (i % 7 < 3) else 0) * 255 for i in range(N))
    mask_b = bytes(mask)
    cases = [
        (0, 0, 19, 23),
        (100, 100, 399, 159),
        (619, 300, 639, 359),
        (0, 50, 33, 181),
    ]
    for _ in range(56):
        bw = rng.randint(15, 280)
        bh = rng.randint(17, 300)
        x1 = rng.randint(0, W - bw)
        y1 = rng.randint(0, H - bh)
        x2 = x1 + bw - 1
        y2 = y1 + bh - 1
        px, py = bw // 10, bh // 10
        cases.append((max(0, x1 - px), max(0, y1 - py), min(W - 1, x2 + px), min(H - 1, y2 + py)))

    for bx1, by1, bx2, by2 in cases:
        _, m_ref = resize_nearest_rgb_and_mask(rgb, mask, W, H, bx1, by1, bx2, by2, W, H)
        m_lut = resize_nearest_mask_lut(mask_b, bx1, by1, bx2, by2, W, H)
        assert bytes(m_ref) == m_lut, f"LUT mismatch at {(bx1, by1, bx2, by2)}"
    print(f"PASS test_lut_parity_60 ({len(cases)}/60 bit-exact)")


def test_veto_track_max_and_g4():
    # VETO_TRACK_MAX boundary: 7500 vs 7501
    p_ok, v_ok = majority_vote_track_q8([1, 1, 0], [0, 0, 0], max_fg_area=7500, cat_area_cap=7500)
    assert (p_ok, v_ok) == (1, 0)
    p_vt, v_vt = majority_vote_track_q8([1, 1, 0], [0, 0, 0], max_fg_area=7501, cat_area_cap=7500)
    assert (p_vt, v_vt) == (-1, 1)

    # IoU boundary: identical box => IoU=256 >= 150
    assert not bbox_iou_lt_q8((100, 100, 160, 220), (100, 100, 160, 220), 150)
    assert bbox_iou_lt_q8((100, 100, 160, 220), (300, 100, 360, 220), 150)

    tracker = CausalTracker1FpsQ8(max_dx=96, max_dy=96, max_missed=2, track_ttl=6, cat_area_cap=7500)
    # T120-like stationary door wedge: IoU >= 150, disp=16 < 32 -> rejected by G4
    t_door = tracker.update("c3", "cam3", "DA", 10, 200, 50, 280, 250, 14000, 0, 0)
    tracker.step_frame(11)
    t_door = tracker.update("c3", "cam3", "DA", 11, 208, 50, 288, 250, 14500, 0, 0)
    tracker.step_frame(12)
    t_door = tracker.update("c3", "cam3", "DA", 12, 216, 50, 296, 250, 14200, 0, 0)
    assert tracker.passes_g1(t_door, min_hits=3)
    assert not tracker.passes_g4_stationary_strict(t_door, min_hits=3)

    # Moving person: disp=120 >= 32 -> accepted by G4
    t_pers = tracker.update("c1", "cam1", "IR", 20, 100, 80, 170, 260, 8337, 1, 0)
    tracker.step_frame(21)
    t_pers = tracker.update("c1", "cam1", "IR", 21, 160, 80, 230, 260, 6200, 1, 0)
    tracker.step_frame(22)
    t_pers = tracker.update("c1", "cam1", "IR", 22, 220, 80, 290, 260, 6100, 0, 0)
    assert tracker.passes_g4_stationary_strict(t_pers, min_hits=3)
    # VETO_TRACK_MAX triggers on t_pers because max_fg=8337 > 7500 and majority=cat(1)
    assert tracker.vote_track(t_pers) == (-1, 1)
    print("PASS test_veto_track_max_and_g4")


if __name__ == "__main__":
    test_ast_pure_integer()
    test_lut_parity_60()
    test_veto_track_max_and_g4()
    print("ALL DVR_TRACK_GATE_1FPS_Q8 TESTS PASSED!")
