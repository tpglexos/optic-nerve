#!/usr/bin/env python3
"""Tests for opt-in two_stage_v14_q8.py (AST purity, V13 parity vectors, incomplete vis_mask)."""

import ast
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from two_stage_v14_q8 import (
    FROZEN_CAT_FEATS, FROZEN_PERSON_FEATS, classify_b_2cls_q8,
    detach_day_peel3_mask_q8, g_margin_gated_v14_q8,
    stage_a_sa2_q8, two_stage_v14_step_q8, veh_veto_geom_q8,
)
from light_shift_veto_q8 import day_light_shift_veto_q8


def test_ast_pure_integers():
    for fname in ("two_stage_v14_q8.py", "light_shift_veto_q8.py", "sanctuary_detach_q8.py"):
        path = os.path.join(HERE, fname)
        with open(path) as f:
            src = f.read()
        tree = ast.parse(src)
        bad = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, float):
                bad.append(("float", node.lineno, node.value))
            elif isinstance(node, (ast.Div, ast.FloorDiv, ast.Mod)):
                bad.append((type(node).__name__, getattr(node, "lineno", "?")))
            elif isinstance(node, ast.Attribute) and node.attr == "bit_count":
                bad.append(("bit_count", getattr(node, "lineno", "?")))
        assert not bad, f"AST purity violation in {fname}: {bad}"


def test_v13_parity_vectors():
    # T099 vehicle veto in cam1 upper driveway (reason=2)
    is_live, reason = stage_a_sa2_q8(
        cam="cam1", hits=6, net_disp=49, path=156, iou_ge_150=False,
        pk_fg=7036, pk_bw=187, pk_bh=119, pk_yf=118, pk_er=132, pk_d_min=2253, mw_span=65,
    )
    assert not is_live and reason == 2, f"Expected T099 VEH_VETO (2), got {(is_live, reason)}"

    # T120 empty_artifact G4 reject (reason=1)
    is_live, reason = stage_a_sa2_q8(
        cam="cam3", hits=2, net_disp=4, path=4, iou_ge_150=True,
        pk_fg=4000, pk_bw=80, pk_bh=230, pk_yf=300, pk_er=52, pk_d_min=2700, mw_span=2,
    )
    assert not is_live and reason == 1, f"Expected T120 G4_REJECT (1), got {(is_live, reason)}"

    # Rigid panel veto (reason=3)
    is_live, reason = stage_a_sa2_q8(
        cam="cam3", hits=3, net_disp=20, path=28, iou_ge_150=False,
        pk_fg=3500, pk_bw=60, pk_bh=140, pk_yf=250, pk_er=40, pk_d_min=2500, mw_span=4,
    )
    assert not is_live and reason == 3, f"Expected RIGID_PANEL_VETO (3), got {(is_live, reason)}"

    # Live person matching frozen person medoid 0
    code, pred, margin = two_stage_v14_step_q8(
        cam="cam1", hits=10, net_disp=167, path=229, iou_ge_150=False,
        pk_fg=6853, pk_bw=102, pk_bh=219, pk_yf=280, pk_er=72, pk_d_min=2081, mw_span=42,
        q_u8=FROZEN_PERSON_FEATS[0], q_vis=7976, sil_pred=0, d_fixed_cls=0,
    )
    assert code == 0 and pred == 0 and margin > 0, f"Expected LIVE person, got {(code, pred, margin)}"

    # Live cat matching frozen cat medoid 0
    code, pred, margin = two_stage_v14_step_q8(
        cam="cam3", hits=5, net_disp=64, path=90, iou_ge_150=False,
        pk_fg=2400, pk_bw=60, pk_bh=110, pk_yf=240, pk_er=140, pk_d_min=1900, mw_span=18,
        q_u8=FROZEN_CAT_FEATS[0], q_vis=7976, sil_pred=1, d_fixed_cls=1,
    )
    assert code == 0 and pred == 1 and margin > 0, f"Expected LIVE cat, got {(code, pred, margin)}"


def test_incomplete_vis_mask_deterministic():
    # Fewer than min_vis=6 shared bits -> deterministic ABSTAIN (-1, 0)
    p_cls, margin, dp, dc = classify_b_2cls_q8(FROZEN_PERSON_FEATS[0], q_vis=(1 << 3) | (1 << 5), min_vis=6)
    assert p_cls == -1 and margin == 0 and dp == 0x7FFFFFFF and dc == 0x7FFFFFFF

    # Repeated calls with partial mask (6 bits) are 100% deterministic
    q_vis_6 = (1 << 3) | (1 << 5) | (1 << 8) | (1 << 9) | (1 << 10) | (1 << 11)
    r1 = classify_b_2cls_q8(FROZEN_PERSON_FEATS[0], q_vis=q_vis_6, min_vis=6)
    r2 = classify_b_2cls_q8(FROZEN_PERSON_FEATS[0], q_vis=q_vis_6, min_vis=6)
    assert r1 == r2 and r1[0] == 0


def test_ir_high_recall_and_veh_veto_geom():
    # Default ir_high_recall=False rejects H033 (hits=2, net_disp=14, path=14, iou=True)
    ok_def, r_def = stage_a_sa2_q8(
        cam="cam3", hits=2, net_disp=14, path=14, iou_ge_150=True,
        pk_fg=981, pk_bw=37, pk_bh=77, pk_yf=359, pk_er=104, pk_d_min=1900, mw_span=4,
        ir_high_recall=False, is_ir=True,
    )
    assert not ok_def and r_def == 1

    # Opt-in ir_high_recall=True rescues H033 in IR_GRAY
    ok_r2, r_r2 = stage_a_sa2_q8(
        cam="cam3", hits=2, net_disp=14, path=14, iou_ge_150=True,
        pk_fg=981, pk_bw=37, pk_bh=77, pk_yf=359, pk_er=104, pk_d_min=1900, mw_span=4,
        ir_high_recall=True, is_ir=True, fill_over_obb_q8=110, axis_tilt_z240=60,
    )
    assert ok_r2 and r_r2 == 0

    # veh_veto_geom_q8: T099 vetoed; T145 (bh=71) & MEVA G331_bus T2/T3/T4/T6 NOT vetoed
    assert veh_veto_geom_q8(187, 119, 130, 90, 118, veh_roi_y_max=None) is True   # T099 vehicle
    assert veh_veto_geom_q8(148, 71, 132, 0, 130, veh_roi_y_max=None) is False   # T145 cat_walk
    assert veh_veto_geom_q8(267, 205, 135, 90, 319, veh_roi_y_max=None) is False # G331_bus T2
    assert veh_veto_geom_q8(162, 205, 97, 90, 359, veh_roi_y_max=None) is False  # G331_bus T3
    assert veh_veto_geom_q8(296, 220, 83, 30, 359, veh_roi_y_max=None) is False  # G331_bus T4
    assert veh_veto_geom_q8(126, 193, 119, 90, 352, veh_roi_y_max=None) is False # G331_bus T6


def _make_textured_lightshift_bufs(w=32, h=32, x1=4, y1=4, x2=24, y2=24, shift=12, fg_val=1):
    # High-frequency texture in bg_y so POPCNT_LUT[cb] >= 2, and uniform brightness shift in cur_y
    bg_y = [40 + ((x * 23 + y * 37) % 100) for y in range(h) for x in range(w)]
    cur_y = [min(255, v + shift) for v in bg_y]
    fg_mask = [0] * (w * h)
    for y in range(y1, y2 + 1):
        for x in range(x1, x2 + 1):
            fg_mask[y * w + x] = fg_val
    return cur_y, bg_y, fg_mask


def test_optin_flags_and_guards():
    w, h = 32, 32
    cur_y, bg_y, fg_mask = _make_textured_lightshift_bufs(w, h, 4, 4, 24, 24, shift=12)

    # 1) cnt_tex >= 16 guard: tiny 4x4 box (cnt_tex < 16) must NOT veto
    veto_small, cnt_small, _, _ = day_light_shift_veto_q8(cur_y, bg_y, fg_mask, 4, 4, 8, 8, w, h)
    assert cnt_small < 16 and not veto_small, f"Guard failed: {(veto_small, cnt_small)}"

    # 2) Full 20x20 textured light-shift box (cnt_tex >= 16) MUST veto in DAY_COLOR
    veto_big, cnt_big, cx_sum, bge_sum = day_light_shift_veto_q8(cur_y, bg_y, fg_mask, 4, 4, 24, 24, w, h)
    assert cnt_big >= 16 and veto_big and cx_sum == 0 and bge_sum == 0

    # 3) stage_a_sa2_q8 default (all False) is LIVE; day_light_shift_veto=True vetoes DAY_COLOR (reason=5),
    #    but leaves IR_GRAY untouched (LIVE, reason=0)
    ok_def, r_def = stage_a_sa2_q8(
        cam="cam1", hits=6, net_disp=60, path=90, iou_ge_150=False,
        pk_fg=400, pk_bw=21, pk_bh=21, pk_yf=24, pk_er=100, pk_d_min=1800, mw_span=20,
        is_ir=False, day_light_shift_veto=False, cur_y=cur_y, bg_y=bg_y, fg_mask=fg_mask,
        bbox=(4, 4, 24, 24), img_w=w, img_h=h,
    )
    assert ok_def and r_def == 0

    ok_ls, r_ls = stage_a_sa2_q8(
        cam="cam1", hits=6, net_disp=60, path=90, iou_ge_150=False,
        pk_fg=400, pk_bw=21, pk_bh=21, pk_yf=24, pk_er=100, pk_d_min=1800, mw_span=20,
        is_ir=False, day_light_shift_veto=True, cur_y=cur_y, bg_y=bg_y, fg_mask=fg_mask,
        bbox=(4, 4, 24, 24), img_w=w, img_h=h,
    )
    assert (not ok_ls) and r_ls == 5

    ok_ir, r_ir = stage_a_sa2_q8(
        cam="cam1", hits=6, net_disp=60, path=90, iou_ge_150=False,
        pk_fg=400, pk_bw=21, pk_bh=21, pk_yf=24, pk_er=100, pk_d_min=1800, mw_span=20,
        is_ir=True, day_light_shift_veto=True, cur_y=cur_y, bg_y=bg_y, fg_mask=fg_mask,
        bbox=(4, 4, 24, 24), img_w=w, img_h=h,
    )
    assert ok_ir and r_ir == 0

    # 4) stageb_av9_fallback: when b_margin < 100 and sil_pred=-1, default falls back to d_fixed_cls,
    #    whereas stageb_av9_fallback=True keeps b_cls (does not use d_fixed_cls)
    assert g_margin_gated_v14_q8(0, 40, sil_pred=-1, d_fixed_cls=1, margin_thr=100, stageb_av9_fallback=False) == 1
    assert g_margin_gated_v14_q8(0, 40, sil_pred=-1, d_fixed_cls=1, margin_thr=100, stageb_av9_fallback=True) == 0
    assert g_margin_gated_v14_q8(0, 40, sil_pred=1, d_fixed_cls=0, margin_thr=100, stageb_av9_fallback=True) == 1

    # 5) stageb_day_peel3: only used when not is_ir; IR_GRAY keeps original q_u8/q_vis
    c_def, p_def, m_def = two_stage_v14_step_q8(
        cam="cam1", hits=10, net_disp=167, path=229, iou_ge_150=False,
        pk_fg=6853, pk_bw=102, pk_bh=219, pk_yf=280, pk_er=72, pk_d_min=2081, mw_span=42,
        q_u8=FROZEN_PERSON_FEATS[0], q_vis=7976, sil_pred=-1, d_fixed_cls=1,
        is_ir=False, stageb_day_peel3=False, stageb_av9_fallback=False,
        peel3_q_u8=FROZEN_CAT_FEATS[0], peel3_q_vis=7976,
    )
    assert c_def == 0 and p_def == 0 and m_def > 100

    c_p3, p_p3, _ = two_stage_v14_step_q8(
        cam="cam1", hits=10, net_disp=167, path=229, iou_ge_150=False,
        pk_fg=6853, pk_bw=102, pk_bh=219, pk_yf=280, pk_er=72, pk_d_min=2081, mw_span=42,
        q_u8=FROZEN_PERSON_FEATS[0], q_vis=7976, sil_pred=-1, d_fixed_cls=1,
        is_ir=False, stageb_day_peel3=True, stageb_av9_fallback=True,
        peel3_q_u8=FROZEN_CAT_FEATS[0], peel3_q_vis=7976,
    )
    assert c_p3 == 0 and p_p3 == 1

    c_ir, p_ir, _ = two_stage_v14_step_q8(
        cam="cam1", hits=10, net_disp=167, path=229, iou_ge_150=False,
        pk_fg=6853, pk_bw=102, pk_bh=219, pk_yf=280, pk_er=72, pk_d_min=2081, mw_span=42,
        q_u8=FROZEN_PERSON_FEATS[0], q_vis=7976, sil_pred=-1, d_fixed_cls=1,
        is_ir=True, stageb_day_peel3=True, stageb_av9_fallback=True,
        peel3_q_u8=FROZEN_CAT_FEATS[0], peel3_q_vis=7976,
    )
    assert c_ir == 0 and p_ir == 0

    # 6) detach_day_peel3_mask_q8 peels neutral darkening border (shadow) while preserving bright core
    bg_rgb = [160, 160, 160] * (w * h)
    cur_rgb = list(bg_rgb)
    m_in = [0] * (w * h)
    for y in range(6, 20):
        for x in range(6, 20):
            m_in[y * w + x] = 1
            ro = (y * w + x) * 3
            if 10 <= x < 16 and 10 <= y < 16:
                cur_rgb[ro:ro + 3] = [240, 80, 80]  # bright chromatic core
            else:
                cur_rgb[ro:ro + 3] = [100, 100, 100]  # exterior shadow (ratio ~0.625)
    cl_m, _, cl_fg = detach_day_peel3_mask_q8(cur_rgb, bg_rgb, m_in, 6, 6, 19, 19, w, h)
    assert 0 < cl_fg < sum(m_in)
    assert cl_m[12 * w + 12] == 1 and cl_m[6 * w + 6] == 0

    # 7) M072 (cam3_aft_19 cat: 158x99, fill_obb=214, ax=30, DAY_COLOR):
    #    NOT vetoed when ir_high_recall=True & veh_veto_geom=False; vetoed (reason=2) when veh_veto_geom=True;
    #    NOT vetoed when veh_veto_geom=True & veh_veto_ir_only=True in DAY_COLOR.
    ok_m072_safe, r_m072_safe = stage_a_sa2_q8(
        cam="cam3", hits=5, net_disp=249, path=280, iou_ge_150=False,
        pk_fg=8593, pk_bw=158, pk_bh=99, pk_yf=360, pk_er=92, pk_d_min=1900, mw_span=30,
        ir_high_recall=True, is_ir=False, fill_over_obb_q8=214, axis_tilt_z240=30,
        veh_veto_geom=False,
    )
    assert ok_m072_safe and r_m072_safe == 0

    ok_m072_veh, r_m072_veh = stage_a_sa2_q8(
        cam="cam3", hits=5, net_disp=249, path=280, iou_ge_150=False,
        pk_fg=8593, pk_bw=158, pk_bh=99, pk_yf=360, pk_er=92, pk_d_min=1900, mw_span=30,
        ir_high_recall=True, is_ir=False, fill_over_obb_q8=214, axis_tilt_z240=30,
        veh_veto_geom=True, veh_veto_ir_only=False,
    )
    assert (not ok_m072_veh) and r_m072_veh == 2

    ok_m072_ir_only, r_m072_ir_only = stage_a_sa2_q8(
        cam="cam3", hits=5, net_disp=249, path=280, iou_ge_150=False,
        pk_fg=8593, pk_bw=158, pk_bh=99, pk_yf=360, pk_er=92, pk_d_min=1900, mw_span=30,
        ir_high_recall=True, is_ir=False, fill_over_obb_q8=214, axis_tilt_z240=30,
        veh_veto_geom=True, veh_veto_ir_only=True,
    )
    assert ok_m072_ir_only and r_m072_ir_only == 0


if __name__ == "__main__":
    test_ast_pure_integers()
    test_v13_parity_vectors()
    test_incomplete_vis_mask_deterministic()
    test_ir_high_recall_and_veh_veto_geom()
    test_optin_flags_and_guards()
    print("ALL test_two_stage_v14_q8 TESTS PASSED")
