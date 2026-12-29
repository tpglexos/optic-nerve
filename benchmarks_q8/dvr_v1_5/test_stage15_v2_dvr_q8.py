#!/usr/bin/env python3
"""Unit, AST, parity, and regression tests for stage15_v2_dvr_q8.py."""

import ast
import ctypes
import glob
import os
import struct
import subprocess
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from stage15_v2_dvr_q8 import (
    CcBoxQ8,
    HotZoneGrid20x12Q8,
    Optic2ClsHflipNative,
    apply_cat_area_veto_q8,
    can_merge_vertical_q8,
    cc_merge_boxes_q8,
    classify_2cls_l1_sad_hflip_q8,
    l1_sad_128_q8,
    unpack_strong_count_safe,
)


def load_npy_u8(zf, name):
    raw = zf.read(name)
    hlen = struct.unpack("<H", raw[8:10])[0]
    arr = raw[10 + hlen :]
    return [list(arr[i * 128 : (i + 1) * 128]) for i in range(len(arr) // 128)]


def test_ast_pure_integer():
    src_path = os.path.join(os.path.dirname(__file__), "stage15_v2_dvr_q8.py")
    tree = ast.parse(open(src_path).read(), filename=src_path)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            raise AssertionError(f"Float literal forbidden: {node.value} at line {node.lineno}")
        if isinstance(node, (ast.Div, ast.FloorDiv, ast.Mod)):
            raise AssertionError(f"Division/modulo operator forbidden: {type(node).__name__} at line {node.lineno}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
            raise AssertionError(f"float() call forbidden at line {node.lineno}")
    print("PASS test_ast_pure_integer (0 floats, 0 /, 0 //, 0 %)")


def test_unpack_strong_count():
    assert unpack_strong_count_safe((100, 80)) == (100, 80)
    assert unpack_strong_count_safe((100, 100)) == (100, 100)
    failed = False
    try:
        unpack_strong_count_safe((100, 120))
    except ValueError:
        failed = True
    assert failed, "Expected ValueError for (100, 120)"
    print("PASS test_unpack_strong_count")


def test_cc_merge():
    # Valid vertical merge: torso + legs
    a = CcBoxQ8(x1=100, y1=80, x2=159, y2=169, bw=60, bh=90, fg_area=2400, strong_px_q8=200, cc_rank=1)
    b = CcBoxQ8(x1=105, y1=175, x2=155, y2=244, bw=51, bh=70, fg_area=1500, strong_px_q8=180, cc_rank=2)
    assert can_merge_vertical_q8(a, b) is True
    # Lateral jump rejected (no x overlap)
    c_lat = CcBoxQ8(x1=200, y1=80, x2=240, y2=160, bw=41, bh=81, fg_area=900, strong_px_q8=210, cc_rank=3)
    assert can_merge_vertical_q8(a, c_lat) is False
    # Weak s40 rejected
    c_weak = CcBoxQ8(x1=105, y1=175, x2=155, y2=244, bw=51, bh=70, fg_area=1500, strong_px_q8=40, cc_rank=3)
    assert can_merge_vertical_q8(a, c_weak) is False
    merged, n_m, used = cc_merge_boxes_q8([a, b, c_lat])
    assert n_m == 2 and used == [0, 1] and merged.bh == 165 and merged.fg_area == 3900
    print("PASS test_cc_merge")


def test_hotzone():
    hz_off = HotZoneGrid20x12Q8(mode="offline_cap", offline_cap=2)
    assert hz_off.update(10, 100, 100, 130, 140, 800, is_ir=1) is True
    assert hz_off.update(20, 100, 100, 130, 140, 800, is_ir=1) is True
    assert hz_off.update(30, 100, 100, 130, 140, 800, is_ir=1) is False

    hz_rt = HotZoneGrid20x12Q8(mode="runtime_cooldown", window_w=192, trigger_m=3, cooldown=128, area_bypass=4000)
    assert hz_rt.update(10, 280, 16, 320, 66, 700, is_ir=1) is True
    assert hz_rt.update(50, 280, 16, 320, 66, 700, is_ir=1) is True
    assert hz_rt.update(90, 280, 16, 320, 66, 700, is_ir=1) is True   # 3rd triggers cooldown until 218
    assert hz_rt.update(120, 280, 16, 320, 66, 700, is_ir=1) is False # suppressed
    assert hz_rt.update(130, 280, 16, 320, 66, 5000, is_ir=1) is True # bypass fg >= 4000!
    assert hz_rt.update(220, 280, 16, 320, 66, 700, is_ir=1) is True  # after cooldown
    print("PASS test_hotzone")


def test_cat_area_veto_and_classifier():
    assert apply_cat_area_veto_q8(1, 7500, 7500) == 1
    assert apply_cat_area_veto_q8(1, 7501, 7500) == -1
    assert apply_cat_area_veto_q8(0, 12000, 7500) == 0

    # L1 SAD parity check
    a = [i & 0xFF for i in range(128)]
    b = [(i * 3) & 0xFF for i in range(128)]
    expected_sad = sum(abs(x - y) for x, y in zip(a, b))
    assert l1_sad_128_q8(a, b) == expected_sad

    res_ok = classify_2cls_l1_sad_hflip_q8(a, None, [b], [a], fg_area=2500, d1_max=2800, m_min=120, cat_area_cap=7500)
    assert res_ok["pred_class"] == 1 and res_ok["d1"] == 0
    res_veto = classify_2cls_l1_sad_hflip_q8(a, None, [b], [a], fg_area=8500, d1_max=2800, m_min=120, cat_area_cap=7500)
    assert res_veto["pred_class"] == -1
    print("PASS test_cat_area_veto_and_classifier")


def test_regression_exp_bank_and_dataset_c():
    exp_npz = os.path.join(os.path.dirname(__file__), "experimental", "dvr_bank_2cls_v5_exp.npz")
    if not os.path.isfile(exp_npz):
        print("SKIP test_regression_exp_bank_and_dataset_c (experimental bank not included)")
        return
    with zipfile.ZipFile(exp_npz, "r") as zf:
        ped_b = load_npy_u8(zf, "person_desc.npy")
        cat_b = load_npy_u8(zf, "cat_desc.npy")

    v5_npz = os.environ.get("OPTIC_NERVE_V5_DESC_NPZ", "")
    if v5_npz and os.path.isfile(v5_npz):
        with zipfile.ZipFile(v5_npz, "r") as zf:
            d10 = load_npy_u8(zf, "desc128_pad10.npy")
            d10_hf = load_npy_u8(zf, "desc128_pad10_hflip.npy")
        # U006, U014, U060 should be cat(1)
        for cid, fg in [(6, 2656), (14, 3850), (60, 2621)]:
            r = classify_2cls_l1_sad_hflip_q8(d10[cid], d10_hf[cid], ped_b, cat_b, fg, 2800, 120, 7500)
            assert r["pred_class"] == 1, f"Expected cat(1) for U{cid:03d}, got {r}"

    demos_dir = os.environ.get("OPTIC_NERVE_DEMOS_DIR", "")
    if demos_dir and os.path.isdir(demos_dir):
        from fase2_extract import CcStats, load_geo60, load_pixel_core, resize_nearest_rgb_and_mask
        pc = load_pixel_core()
        u8p = ctypes.POINTER(ctypes.c_uint8)
        pc.pc_border_bg_rgb_dist.argtypes = [u8p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint8, u8p]
        geo = load_geo60()
        W, H = 640, 360
        N = W * H
        ab = 0
        demos = sorted(glob.glob(os.path.join(demos_dir, "*.jpg")))
        for p in demos:
            rgb = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", p, "-vf", f"scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"], capture_output=True, check=True).stdout
            rgb_a = (ctypes.c_uint8 * (N * 3)).from_buffer_copy(rgb)
            dist_b = (ctypes.c_uint8 * N)()
            pc.pc_border_bg_rgb_dist(rgb_a, W, H, 8, dist_b)
            otsu = int(pc.pc_otsu_threshold(dist_b, W, H))
            mask_b = (ctypes.c_uint8 * N)()
            pc.pc_threshold_mask(dist_b, W, H, max(18, otsu), 0, mask_b)
            cc_b = (ctypes.c_uint8 * N)()
            st = CcStats()
            pc.pc_largest_cc(mask_b, W, H, cc_b, ctypes.byref(st))
            x1, y1, x2, y2 = int(st.bbox[0]), int(st.bbox[1]), int(st.bbox[2]), int(st.bbox[3])
            _, m128 = resize_nearest_rgb_and_mask(rgb, bytes(cc_b), W, H, x1, y1, x2, y2, W, H)
            d_out = (ctypes.c_uint8 * 128)()
            geo.geo60_encode_128((ctypes.c_uint8 * (128 * 128)).from_buffer_copy(m128), 128, 128, d_out)
            r = classify_2cls_l1_sad_hflip_q8(list(d_out), None, ped_b, cat_b, int(st.fg_area), 2800, 120, 7500)
            if r["pred_class"] == -1:
                ab += 1
        assert ab == len(demos), f"Expected 100% ABSTAIN on Dataset C, got {ab}/{len(demos)}"
    print("PASS test_regression_exp_bank_and_dataset_c")


def test_native_2cls_hflip():
    sha = "b7da2ebe61f6ac30b634459cacfd6e36f43319e2e057eb4a79a66b446d9f6505"
    env_so = os.environ.get("OPTIC_NERVE_2CLS_NATIVE_SO", "")
    candidates = [env_so] if env_so else []
    so_path = next((p for p in candidates if os.path.isfile(p)), None)
    if so_path is None:
        print("SKIP test_native_2cls_hflip (.so not built/promoted)")
        return

    # Fail-closed SHA-256 check
    try:
        Optic2ClsHflipNative(so_path, "0" * 64)
        raise AssertionError("Expected RuntimeError on bad SHA-256")
    except RuntimeError:
        pass

    nat = Optic2ClsHflipNative(so_path, sha)
    import random
    rng = random.Random(123)
    for _ in range(60):
        kp, kc = rng.randint(1, 7), rng.randint(1, 7)
        uh, cap = rng.choice([0, 1]), rng.choice([0, 7500])
        pd = [[rng.randint(0, 255) for _ in range(128)] for _ in range(kp)]
        ph = [[rng.randint(0, 255) for _ in range(128)] for _ in range(kp)]
        cd = [[rng.randint(0, 255) for _ in range(128)] for _ in range(kc)]
        ch = [[rng.randint(0, 255) for _ in range(128)] for _ in range(kc)]
        q = [rng.randint(0, 255) for _ in range(128)]
        fg = rng.randint(400, 12000)
        nat.set_bank(pd, ph, cd, ch, 2800, 120, cap, uh)
        rn = nat.step(q, fg)
        pb = pd + ph if uh == 1 else pd
        cb = cd + ch if uh == 1 else cd
        rp = classify_2cls_l1_sad_hflip_q8(q, None, pb, cb, fg, 2800, 120, cap)
        assert rn["pred_class"] == rp["pred_class"] and rn["d1"] == rp["d1"] and rn["margin"] == rp["margin"]
    print("PASS test_native_2cls_hflip")


if __name__ == "__main__":
    test_ast_pure_integer()
    test_unpack_strong_count()
    test_cc_merge()
    test_hotzone()
    test_cat_area_veto_and_classifier()
    test_regression_exp_bank_and_dataset_c()
    test_native_2cls_hflip()
    print("ALL STAGE15_V2_DVR_Q8 TESTS PASSED!")
