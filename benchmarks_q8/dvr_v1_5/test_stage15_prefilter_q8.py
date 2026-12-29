#!/usr/bin/env python3
"""AST, unit, real-regression, and pixel-IR tests for stage15_dvr_prefilter_q8.py."""

import ast
import csv
import json
import os
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from stage15_dvr_prefilter_q8 import (
    DEFAULT_OSD_IGNORE_RECTS_640X360,
    detect_is_ir_q8,
    get_osd_ignore_rects,
    prefilter_candidate_ir_strict_q8,
    prefilter_candidate_q8,
    zero_osd_rects_u8,
)

PREFILTER_PATH = os.path.join(_HERE, "stage15_dvr_prefilter_q8.py")


def test_ast_pure_integer():
    src = open(PREFILTER_PATH, "r", encoding="utf-8").read()
    tree = ast.parse(src, filename=PREFILTER_PATH)
    floats = 0
    divs = 0
    floor_divs = 0
    mods = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            floats += 1
        elif isinstance(node, ast.Div):
            divs += 1
        elif isinstance(node, ast.FloorDiv):
            floor_divs += 1
        elif isinstance(node, ast.Mod):
            mods += 1
        elif isinstance(node, ast.Name) and node.id == "float":
            floats += 1
    assert floats == 0 and divs == 0 and floor_divs == 0 and mods == 0, (
        f"AST check failed: floats={floats} divs={divs} floor_divs={floor_divs} mods={mods}"
    )
    return {"floats": floats, "divs": divs, "floor_divs": floor_divs, "mods": mods}


def test_synthetic_units():
    # 1. OSD zeroing on 640x360 (top-right timestamp up to x2=635 + cam1 bottom-left)
    buf = bytearray([200] * (640 * 360))
    rects = get_osd_ignore_rects("cam1", 640, 360)
    assert rects == ((467, 7, 635, 28), (0, 321, 117, 354))
    zero_osd_rects_u8(buf, 640, 360, rects)
    assert buf[15 * 640 + 620] == 0  # covered by x2=635
    assert buf[330 * 640 + 50] == 0  # covered by CAM 1 box
    assert buf[330 * 640 + 150] == 200  # sidewalk stays untouched

    # 2. cam2 timestamp strip bh=15 rejected (bh < 24)
    r_strip = prefilter_candidate_q8(fg_area=1200, bw=100, bh=15, borders_touched=0, strong_cnt=900)
    assert not r_strip["accepted"] and r_strip["reason"] == "bbox_too_small"

    # 3. M23-like cat 27x37 accepted
    r_cat = prefilter_candidate_q8(fg_area=520, bw=27, bh=37, borders_touched=0, strong_cnt=470)
    assert r_cat["accepted"] and r_cat["reason"] == "ok"

    # 4. detect_is_ir_q8: grayscale vs color
    gray_rgb = bytes([120, 121, 119] * (640 * 360))
    col_rgb = bytes([180, 90, 60] * (640 * 360))
    assert detect_is_ir_q8(gray_rgb, 640, 360) is True
    assert detect_is_ir_q8(col_rgb, 640, 360) is False

    # 5. strong_thr_q8=48 vs 64 boundary (C05=53, M04=57 on fg=1000)
    # 53/256 * 1000 -> 208 (208*256=53248 >= 48000, < 64000)
    r48 = prefilter_candidate_q8(fg_area=1000, bw=40, bh=60, borders_touched=0, strong_cnt=208, strong_thr_q8=48)
    r64 = prefilter_candidate_ir_strict_q8(fg_area=1000, bw=40, bh=60, borders_touched=0, strong_cnt=208)
    assert r48["accepted"] is True
    assert r64["accepted"] is False and r64["reason"] == "low_strong_px"
    return 5


def eval_csv_set(path: str, is_ir_mine: bool = False):
    rows = list(csv.DictReader(open(path)))
    res = {}
    for thr in (48, 64):
        kept = 0
        for r in rows:
            fg = int(r["fg_area"])
            bw = int(r["bw"])
            bh = int(r["bh"])
            sq = int(r["strong_px_q8"])
            # strong_cnt approximation consistent with strong_px_q8 = (strong_cnt << 8) // fg
            # To avoid any rounding loss, use exact integer threshold comparison:
            # (sq * fg + 255) >> 8 recovers strong_cnt >= floor(sq*fg/256)
            sc = ((sq * fg) + 255) >> 8
            out = prefilter_candidate_q8(fg, bw, bh, 0, sc, strong_thr_q8=thr)
            if out["accepted"]:
                kept += 1
        res[f"thr_{thr}"] = {"total": len(rows), "kept": kept}
    return res


def test_real_regression_and_is_ir():
    data_dir = os.environ.get("OPTIC_NERVE_DVR_TEST_DATA", "")
    if not data_dir or not os.path.isdir(data_dir):
        return {"skipped": "optional local DVR regression dataset not present"}
    ir_res = eval_csv_set(os.path.join(data_dir, "ir_mined.csv"), True)
    bal_res = eval_csv_set(os.path.join(data_dir, "balanced_candidates.csv"), False)

    # clean28 (from fase1_photometric.json)
    c28 = json.load(open(os.path.join(data_dir, "fase1_photometric.json")))["rows"]
    c28_res = {}
    for thr in (48, 64):
        kept = 0
        for r in c28:
            fg, bw, bh, sq = r["fg_area"], r["bw"], r["bh"], r["strong_px_q8"]
            sc = ((sq * fg) + 255) >> 8
            if prefilter_candidate_q8(fg, bw, bh, 0, sc, strong_thr_q8=thr)["accepted"]:
                kept += 1
        c28_res[f"thr_{thr}"] = {"total": len(c28), "kept": kept}

    # Verify detect_is_ir_q8 on M06, M08, M12, M26, M27, M28, M31, M34
    ir_rows = {int(r["id"]): r for r in csv.DictReader(open(os.path.join(data_dir, "ir_mined.csv")))}
    check_ids = [6, 8, 12, 26, 27, 28, 31, 34]
    is_ir_actual = {}
    video_dirs = [d for d in os.environ.get("OPTIC_NERVE_DVR_VIDEO_DIRS", "").split(":") if d]
    for mid in check_ids:
        row = ir_rows[mid]
        cname = row["clip"]
        f0 = int(row["frame_idx"])
        vpath = None
        for d in video_dirs:
            cand = os.path.join(d, cname)
            if os.path.isfile(cand):
                vpath = cand
                break
        assert vpath is not None
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-ss", f"{f0 // 25}", "-i", vpath,
            "-frames:v", "1", "-vf", "scale=640:360",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ]
        rgb = subprocess.run(cmd, capture_output=True, check=True).stdout
        is_ir_actual[f"M{mid:02d}"] = {
            "clip": cname,
            "frame": f0,
            "is_ir_px": detect_is_ir_q8(rgb, 640, 360),
        }

    return {
        "ir_mined_36": ir_res,
        "balanced_67": bal_res,
        "clean28": c28_res,
        "is_ir_px_spotcheck": is_ir_actual,
    }


def main():
    ast_res = test_ast_pure_integer()
    unit_n = test_synthetic_units()
    real_res = test_real_regression_and_is_ir()
    print(json.dumps({
        "status": "OK",
        "ast": ast_res,
        "synthetic_units": unit_n,
        "real_regression": real_res,
    }, indent=2))


if __name__ == "__main__":
    main()
