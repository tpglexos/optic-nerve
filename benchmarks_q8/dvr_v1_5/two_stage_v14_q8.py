#!/usr/bin/env python3
"""
Opt-in two-stage DVR track classifier (V14, pure-integer, 0 floats, 0 '/', 0 '//', 0 '%'):
  - Stage A (S_A2_in_fold): G4 stationary strict + V_RIGID_MOVING + recalibrated S_RIGID_PANEL
    Provenance: V13_LOCO_94 unanimous in-fold thresholds (er_thr=56, mw_span_thr=8,
    d_min_thr=2000, disp_thr=28, static_d_min_thr=2400).
  - Stage B (G_margin_gated / B_geom_majmin): 2-class (0=person, 1=cat) masked L1-SAD
    over frozen 94-track medoid bank (V13_LOCO_94), with optional margin-gated fallback
    to Optic2ClsHflipNative / D_fixed when b_margin < margin_thr (default margin_thr=100).

Experimental opt-in module: does NOT replace the core baseline or track_filter_q8.py.
"""

from __future__ import annotations
from typing import Optional, Sequence, Tuple

from light_shift_veto_q8 import day_light_shift_veto_q8
from sanctuary_detach_q8 import sanctuary_detach_peel3_mask_q8

detach_day_peel3_mask_q8 = sanctuary_detach_peel3_mask_q8

# Provenance: V13_LOCO_94 unanimous in-fold Stage A S_A2 thresholds
SA2_ER_THR = 56
SA2_MW_SPAN_THR = 8
SA2_D_MIN_THR = 2000
SA2_DISP_THR = 28
SA2_STATIC_D_MIN_THR = 2400
DEFAULT_MARGIN_THR = 100

# Provenance: V13_LOCO_94 frozen 5+5 medoids (24-byte geometric slots, vis_mask_u32)
FROZEN_PERSON_FEATS: Tuple[Tuple[int, ...], ...] = (
    (0, 0, 0, 102, 0, 94, 128, 151, 60, 255, 100, 200, 172, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 0, 0, 32, 0, 199, 224, 128, 0, 160, 96, 12, 56, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 0, 0, 189, 0, 114, 128, 77, 60, 224, 56, 84, 92, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 0, 0, 77, 0, 38, 128, 70, 30, 255, 200, 68, 200, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 0, 0, 44, 0, 106, 128, 180, 0, 255, 96, 0, 172, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
)
FROZEN_PERSON_MASKS: Tuple[int, ...] = (7976, 8168, 7976, 8168, 8168)

FROZEN_CAT_FEATS: Tuple[Tuple[int, ...], ...] = (
    (0, 0, 0, 125, 0, 99, 192, 136, 60, 255, 116, 60, 164, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 0, 0, 30, 0, 79, 128, 122, 0, 255, 180, 32, 192, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 0, 0, 35, 0, 119, 192, 140, 30, 224, 152, 0, 136, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 0, 0, 204, 0, 153, 192, 73, 60, 255, 128, 28, 120, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 0, 0, 83, 0, 93, 192, 192, 90, 255, 92, 4, 140, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
)
FROZEN_CAT_MASKS: Tuple[int, ...] = (7976, 8168, 8168, 7976, 8168)

FROZEN_BANK_FEATS = (FROZEN_PERSON_FEATS, FROZEN_CAT_FEATS)
FROZEN_BANK_MASKS = (FROZEN_PERSON_MASKS, FROZEN_CAT_MASKS)

RECIP_24_Q8 = (
    0, 6144, 3072, 2048, 1536, 1229, 1024, 878,
    768, 683, 614, 559, 512, 473, 439, 410,
    384, 361, 341, 323, 307, 293, 279, 267,
    256,
)


def passes_g4_q8(hits: int, net_disp: int, path: int, iou_ge_150: bool) -> bool:
    if hits < 2:
        return False
    if net_disp < 16 and path < 24:
        return False
    if net_disp < 32 and iou_ge_150:
        return False
    return True


def veh_veto_geom_q8(
    bw: int,
    bh: int,
    fill_over_obb_q8: int,
    axis_tilt_z240: int,
    y_foot: int,
    veh_roi_y_max: Optional[int] = None,
) -> bool:
    """
    Camera-agnostic geometric vehicle veto (0 floats, 0 div):
      - bw >= 140 and bh >= 95 (excludes horizontal cats such as T145 bh=71)
      - bw * 256 >= 340 * bh (aspect >= 1.328, excludes human groups such as G331_bus T2)
      - fill_over_obb_q8 >= 120 and axis_tilt_z240 != 60
      - optional veh_roi_y_max: if provided and y_foot > veh_roi_y_max -> False
    """
    if bw < 140 or bh < 95:
        return False
    if bw * 256 < 340 * bh:
        return False
    if fill_over_obb_q8 < 120 or axis_tilt_z240 == 60:
        return False
    if veh_roi_y_max is not None and y_foot > veh_roi_y_max:
        return False
    return True


def stage_a_sa2_q8(
    cam: str,
    hits: int,
    net_disp: int,
    path: int,
    iou_ge_150: bool,
    pk_fg: int,
    pk_bw: int,
    pk_bh: int,
    pk_yf: int,
    pk_er: int,
    pk_d_min: int,
    mw_span: int,
    er_thr: int = SA2_ER_THR,
    mw_span_thr: int = SA2_MW_SPAN_THR,
    d_min_thr: int = SA2_D_MIN_THR,
    disp_thr: int = SA2_DISP_THR,
    static_d_min_thr: int = SA2_STATIC_D_MIN_THR,
    ir_high_recall: bool = False,
    is_ir: bool = False,
    fill_over_obb_q8: int = 0,
    axis_tilt_z240: int = 60,
    veh_roi_y_max: Optional[int] = None,
    day_light_shift_veto: bool = False,
    cur_y: Optional[Sequence[int]] = None,
    bg_y: Optional[Sequence[int]] = None,
    fg_mask: Optional[Sequence[int]] = None,
    bbox: Optional[Tuple[int, int, int, int]] = None,
    img_w: int = 640,
    img_h: int = 360,
    veh_veto_geom: bool = False,
    veh_veto_ir_only: bool = False,
) -> Tuple[bool, int]:
    """
    Stage A S_A2 pure-integer gate.
    When all opt-in flags are False (default), behavior is bit-identical to S_A2.
    When ir_high_recall=True (and veh_veto_geom=False), enables R2_ir_mild rescue in IR_GRAY only
      (is_ir and hits >= 2 and (net_disp >= 12 or path >= 18) and pk_er >= 80).
    When veh_veto_geom=True, applies camera-agnostic veh_veto_geom_q8 (if veh_veto_ir_only=True, only when is_ir).
    When day_light_shift_veto=True and not is_ir, applies Census-8bit light-shift veto.
    Returns (is_live, reason_code):
      0=LIVE, 1=G4_REJECT, 2=VEHICLE_VETO, 3=RIGID_PANEL_VETO, 4=STATIC_GLARE_VETO, 5=LIGHT_SHIFT_VETO.
    """
    if veh_veto_geom and ((not veh_veto_ir_only) or is_ir):
        if veh_veto_geom_q8(pk_bw, pk_bh, fill_over_obb_q8, axis_tilt_z240, pk_yf, veh_roi_y_max):
            return False, 2

    live_res = False
    reason_res = 1
    if not passes_g4_q8(hits, net_disp, path, iou_ge_150):
        if ir_high_recall and is_ir and hits >= 2 and pk_er >= 80 and (net_disp >= 12 or path >= 18):
            live_res, reason_res = True, 0
        else:
            return False, 1
    else:
        if cam == "cam1" and pk_fg >= 5500 and pk_bw >= 140 and pk_bh <= 150 and pk_yf <= 160:
            return False, 2
        if pk_er <= er_thr and mw_span <= mw_span_thr and pk_d_min >= d_min_thr and pk_fg < 9000:
            return False, 3
        if net_disp < disp_thr and mw_span <= 8 and pk_d_min >= static_d_min_thr:
            return False, 4
        live_res, reason_res = True, 0

    if (
        live_res
        and day_light_shift_veto
        and (not is_ir)
        and cur_y is not None
        and bg_y is not None
        and fg_mask is not None
        and bbox is not None
    ):
        vetoed, _, _, _ = day_light_shift_veto_q8(
            cur_y, bg_y, fg_mask, bbox[0], bbox[1], bbox[2], bbox[3], img_w, img_h
        )
        if vetoed:
            return False, 5

    return live_res, reason_res


def classify_b_2cls_q8(
    q_u8: Sequence[int],
    q_vis: int,
    bank_feats: Sequence[Sequence[Sequence[int]]] = FROZEN_BANK_FEATS,
    bank_masks: Sequence[Sequence[int]] = FROZEN_BANK_MASKS,
    min_vis: int = 6,
) -> Tuple[int, int, int, int]:
    """
    Masked L1-SAD 2-class (0=person, 1=cat, -1=ABSTAIN) over 24-byte geometric slots.
    Returns (pred_cls, margin, d_person, d_cat).
    """
    d_best = [0x7FFFFFFF, 0x7FFFFFFF]
    c_idx = 0
    while c_idx < 2:
        meds = bank_feats[c_idx]
        m_masks = bank_masks[c_idx]
        m_i = 0
        while m_i < len(meds):
            shared = q_vis & m_masks[m_i]
            v = shared & 0xFFFFFF
            cnt = 0
            while v != 0:
                v &= v - 1
                cnt += 1
            if cnt >= min_vis:
                row = meds[m_i]
                sad = 0
                b = 0
                while b < 24:
                    if (shared >> b) & 1:
                        df = q_u8[b] - row[b]
                        if df < 0:
                            df = -df
                        sad += df
                    b += 1
                scaled = (sad * RECIP_24_Q8[cnt]) >> 8
                if scaled < d_best[c_idx]:
                    d_best[c_idx] = scaled
            m_i += 1
        c_idx += 1

    dp, dc = d_best[0], d_best[1]
    if dp == 0x7FFFFFFF and dc == 0x7FFFFFFF:
        return -1, 0, dp, dc
    if dp <= dc:
        return 0, dc - dp, dp, dc
    return 1, dp - dc, dp, dc


def g_margin_gated_v14_q8(
    b_cls: int,
    b_margin: int,
    sil_pred: int = -1,
    d_fixed_cls: int = -1,
    margin_thr: int = DEFAULT_MARGIN_THR,
    stageb_av9_fallback: bool = False,
) -> int:
    """
    Stage B margin-gated fusion (0=person, 1=cat, -1=ABSTAIN).
    When stageb_av9_fallback=True, uses sil_pred (A_V9 multi-frame) instead of d_fixed_cls.
    """
    if b_cls not in (0, 1):
        if sil_pred in (0, 1):
            return sil_pred
        return -1 if stageb_av9_fallback else d_fixed_cls
    if b_margin >= margin_thr:
        return b_cls
    if sil_pred in (0, 1):
        return sil_pred
    if (not stageb_av9_fallback) and d_fixed_cls in (0, 1):
        return d_fixed_cls
    return b_cls


def two_stage_v14_step_q8(
    cam: str,
    hits: int,
    net_disp: int,
    path: int,
    iou_ge_150: bool,
    pk_fg: int,
    pk_bw: int,
    pk_bh: int,
    pk_yf: int,
    pk_er: int,
    pk_d_min: int,
    mw_span: int,
    q_u8: Sequence[int],
    q_vis: int,
    sil_pred: int = -1,
    d_fixed_cls: int = -1,
    margin_thr: int = DEFAULT_MARGIN_THR,
    ir_high_recall: bool = False,
    is_ir: bool = False,
    fill_over_obb_q8: int = 0,
    axis_tilt_z240: int = 60,
    veh_roi_y_max: Optional[int] = None,
    day_light_shift_veto: bool = False,
    stageb_av9_fallback: bool = False,
    stageb_day_peel3: bool = False,
    cur_y: Optional[Sequence[int]] = None,
    bg_y: Optional[Sequence[int]] = None,
    fg_mask: Optional[Sequence[int]] = None,
    bbox: Optional[Tuple[int, int, int, int]] = None,
    img_w: int = 640,
    img_h: int = 360,
    peel3_q_u8: Optional[Sequence[int]] = None,
    peel3_q_vis: Optional[int] = None,
    veh_veto_geom: bool = False,
    veh_veto_ir_only: bool = False,
) -> Tuple[int, int, int]:
    """
    Combined opt-in Stage A (S_A2) + Stage B (G_margin_gated) track decision.
    Returns (stage_a_code, pred_cls, b_margin):
      stage_a_code == 0 -> LIVE, pred_cls in {0=person, 1=cat, -1=ABSTAIN}
      stage_a_code > 0  -> NON_LIVE veto reason (1..5), pred_cls = -1.
    """
    is_live, reason = stage_a_sa2_q8(
        cam, hits, net_disp, path, iou_ge_150,
        pk_fg, pk_bw, pk_bh, pk_yf, pk_er, pk_d_min, mw_span,
        ir_high_recall=ir_high_recall, is_ir=is_ir,
        fill_over_obb_q8=fill_over_obb_q8, axis_tilt_z240=axis_tilt_z240,
        veh_roi_y_max=veh_roi_y_max,
        day_light_shift_veto=day_light_shift_veto,
        cur_y=cur_y, bg_y=bg_y, fg_mask=fg_mask, bbox=bbox, img_w=img_w, img_h=img_h,
        veh_veto_geom=veh_veto_geom, veh_veto_ir_only=veh_veto_ir_only,
    )
    if not is_live:
        return reason, -1, 0
    use_qu8 = q_u8
    use_qvis = q_vis
    if stageb_day_peel3 and (not is_ir) and peel3_q_u8 is not None and peel3_q_vis is not None:
        use_qu8 = peel3_q_u8
        use_qvis = peel3_q_vis
    b_cls, b_margin, _, _ = classify_b_2cls_q8(use_qu8, use_qvis, min_vis=6)
    pred = g_margin_gated_v14_q8(
        b_cls, b_margin, sil_pred, d_fixed_cls, margin_thr=margin_thr,
        stageb_av9_fallback=stageb_av9_fallback,
    )
    return 0, pred, b_margin
