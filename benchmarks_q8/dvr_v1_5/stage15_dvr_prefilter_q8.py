"""Opt-in pure-integer Stage 1.5 prefilter for DVR camera candidates.

Zero external dependencies, zero floats, zero '/', '//' or '%' in hot-path logic.
"""

from typing import Dict, Optional, Sequence, Tuple

Rect = Tuple[int, int, int, int]

DEFAULT_OSD_IGNORE_RECTS_640X360: Dict[str, Tuple[Rect, ...]] = {
    "cam1": ((467, 7, 635, 28), (0, 321, 117, 354)),
    "cam2": ((468, 7, 635, 28), (9, 322, 95, 350)),
    "cam3": ((467, 7, 635, 28), (9, 322, 94, 350)),
    "cam4": ((467, 7, 635, 28), (9, 322, 96, 350)),
}

DEFAULT_STRONG_THR_Q8 = 48
IR_STRICT_STRONG_THR_Q8 = 64


def get_osd_ignore_rects(cam: str, width: int = 640, height: int = 360) -> Tuple[Rect, ...]:
    """Return OSD ignore rects for cam1..cam4 at 640x360 or 1280x720 (shift-only)."""
    rects = DEFAULT_OSD_IGNORE_RECTS_640X360.get(cam, ())
    if width == 640 and height == 360:
        return rects
    if width == 1280 and height == 720:
        return tuple((x1 << 1, y1 << 1, x2 << 1, y2 << 1) for (x1, y1, x2, y2) in rects)
    raise ValueError("get_osd_ignore_rects supports 640x360 or 1280x720")


def zero_osd_rects_u8(
    diff_buf: bytearray,
    width: int,
    height: int,
    osd_rects: Sequence[Rect],
) -> None:
    """Zero out OSD ignore rectangles in a width*height u8 buffer."""
    for rx1, ry1, rx2, ry2 in osd_rects:
        x1 = 0 if rx1 < 0 else rx1
        y1 = 0 if ry1 < 0 else ry1
        x2 = width if rx2 > width else rx2
        y2 = height if ry2 > height else ry2
        span = x2 - x1
        if span <= 0 or y2 <= y1:
            continue
        zeros = b"\x00" * span
        for y in range(y1, y2):
            off = y * width + x1
            diff_buf[off : off + span] = zeros


def detect_is_ir_q8(
    rgb_buf: bytes | bytearray | memoryview,
    width: int,
    height: int,
    stride_step: int = 16,
    chroma_thr: int = 6,
    pct_thr_q8: int = 230,
) -> bool:
    """Detect real grayscale/IR mode from RGB pixels without relying on filenames."""
    if stride_step < 1:
        raise ValueError("stride_step must be >= 1")
    total_bytes = width * height * 3
    if len(rgb_buf) < total_bytes or total_bytes <= 0:
        return False

    step_bytes = stride_step * 3
    gray_cnt = 0
    sample_cnt = 0
    for idx in range(0, total_bytes - 2, step_bytes):
        r = rgb_buf[idx]
        g = rgb_buf[idx + 1]
        b = rgb_buf[idx + 2]
        drg = r - g if r >= g else g - r
        dgb = g - b if g >= b else b - g
        drb = r - b if r >= b else b - r
        if drg <= chroma_thr and dgb <= chroma_thr and drb <= chroma_thr:
            gray_cnt += 1
        sample_cnt += 1

    if sample_cnt == 0:
        return False
    return (gray_cnt << 8) >= (pct_thr_q8 * sample_cnt)


def prefilter_candidate_q8(
    fg_area: int,
    bw: int,
    bh: int,
    borders_touched: int,
    strong_cnt: int,
    *,
    strong_thr_q8: int = DEFAULT_STRONG_THR_Q8,
    is_ir_px: bool = False,
    bbox_y1: Optional[int] = None,
) -> Dict[str, object]:
    """Pure-integer Stage 1.5 prefilter (0 floats, 0 '/', '//' or '%')."""
    if fg_area < 400 or fg_area > 20000:
        return {
            "accepted": False,
            "reason": "fg_area_out_of_range",
            "is_ir_px": bool(is_ir_px),
            "strong_px_q8_ok": False,
        }
    if bw < 20 or bh < 24:
        return {
            "accepted": False,
            "reason": "bbox_too_small",
            "is_ir_px": bool(is_ir_px),
            "strong_px_q8_ok": False,
        }
    bbox_area = bw * bh
    if (fg_area * 100 < 15 * bbox_area) or (fg_area * 100 > 85 * bbox_area):
        return {
            "accepted": False,
            "reason": "fill_out_of_range",
            "is_ir_px": bool(is_ir_px),
            "strong_px_q8_ok": False,
        }
    if borders_touched >= 2:
        return {
            "accepted": False,
            "reason": "touches_multiple_borders",
            "is_ir_px": bool(is_ir_px),
            "strong_px_q8_ok": False,
        }
    if bbox_y1 is not None and bbox_y1 == 0 and bh < 80:
        return {
            "accepted": False,
            "reason": "top_band_artifact",
            "is_ir_px": bool(is_ir_px),
            "strong_px_q8_ok": False,
        }

    strong_ok = (strong_cnt << 8) >= (strong_thr_q8 * fg_area)
    if not strong_ok:
        return {
            "accepted": False,
            "reason": "low_strong_px",
            "is_ir_px": bool(is_ir_px),
            "strong_px_q8_ok": False,
        }

    return {
        "accepted": True,
        "reason": "ok",
        "is_ir_px": bool(is_ir_px),
        "strong_px_q8_ok": True,
    }


def prefilter_candidate_ir_strict_q8(
    fg_area: int,
    bw: int,
    bh: int,
    borders_touched: int,
    strong_cnt: int,
    *,
    is_ir_px: bool = True,
    bbox_y1: Optional[int] = None,
) -> Dict[str, object]:
    """Preset with strong_thr_q8=64 for noisy IR scenes."""
    return prefilter_candidate_q8(
        fg_area,
        bw,
        bh,
        borders_touched,
        strong_cnt,
        strong_thr_q8=IR_STRICT_STRONG_THR_Q8,
        is_ir_px=is_ir_px,
        bbox_y1=bbox_y1,
    )


import ctypes
import hashlib

_REASON_CODE_MAP = {
    0: "ok",
    1: "fg_area_out_of_range",
    2: "bbox_too_small",
    3: "fill_out_of_range",
    4: "touches_multiple_borders",
    5: "top_band_artifact",
    6: "low_strong_px",
    255: "null_input",
}


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class Stage15CandidateInput(ctypes.Structure):
    _fields_ = [
        ("fg_area", ctypes.c_uint32),
        ("bw", ctypes.c_uint32),
        ("bh", ctypes.c_uint32),
        ("strong_cnt", ctypes.c_uint32),
        ("borders_touched", ctypes.c_uint8),
        ("is_ir_px", ctypes.c_uint8),
        ("has_bbox_y1", ctypes.c_uint8),
        ("_pad0", ctypes.c_uint8),
        ("bbox_y1", ctypes.c_uint16),
        ("strong_thr_q8", ctypes.c_uint16),
    ]


class Stage15CandidateOutput(ctypes.Structure):
    _fields_ = [
        ("accepted", ctypes.c_uint8),
        ("reason_code", ctypes.c_uint8),
        ("is_ir_px", ctypes.c_uint8),
        ("strong_px_q8_ok", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 4),
    ]


class Stage15NativeHost:
    """Opt-in native C-ABI wrapper for libstage15_prefilter_host.so (fail-closed SHA-256)."""

    def __init__(self, so_path: str, expected_sha256: str) -> None:
        actual = _sha256_file(so_path)
        if actual != expected_sha256:
            raise RuntimeError(
                f"SHA-256 mismatch for {so_path}: expected {expected_sha256}, got {actual}"
            )
        self.so_path = so_path
        self.sha256 = actual
        self._lib = ctypes.CDLL(so_path)

        u8p = ctypes.POINTER(ctypes.c_uint8)
        u16p = ctypes.POINTER(ctypes.c_uint16)
        u32p = ctypes.POINTER(ctypes.c_uint32)

        self._is_ir_fn = self._lib.s15_is_ir_rgb_q8
        self._is_ir_fn.argtypes = [
            u8p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint8, ctypes.c_uint16, u8p, u16p,
        ]
        self._is_ir_fn.restype = ctypes.c_int32

        self._strong_fn = self._lib.s15_strong_count_luma_q8
        self._strong_fn.argtypes = [
            u8p, u8p, u8p, ctypes.c_uint32, ctypes.c_uint8, u32p, u32p,
        ]
        self._strong_fn.restype = ctypes.c_int32

        self._pref_fn = self._lib.s15_prefilter_candidate_q8
        self._pref_fn.argtypes = [
            ctypes.POINTER(Stage15CandidateInput),
            ctypes.POINTER(Stage15CandidateOutput),
        ]
        self._pref_fn.restype = None

        self._inp = Stage15CandidateInput()
        self._out = Stage15CandidateOutput()
        self._out_ir = ctypes.c_uint8(0)
        self._out_gq8 = ctypes.c_uint16(0)
        self._out_fg = ctypes.c_uint32(0)
        self._out_sc = ctypes.c_uint32(0)

    def is_ir_rgb_q8(
        self,
        rgb_buf: bytes | bytearray,
        width: int,
        height: int,
        stride_step: int = 16,
        chroma_thr: int = 6,
        pct_thr_q8: int = 230,
    ) -> Tuple[bool, int]:
        arr = (ctypes.c_uint8 * len(rgb_buf)).from_buffer_copy(rgb_buf) if isinstance(rgb_buf, bytes) else (ctypes.c_uint8 * len(rgb_buf)).from_buffer(rgb_buf)
        rc = self._is_ir_fn(
            arr,
            width,
            height,
            stride_step,
            chroma_thr,
            pct_thr_q8,
            ctypes.byref(self._out_ir),
            ctypes.byref(self._out_gq8),
        )
        if rc != 0:
            raise RuntimeError(f"s15_is_ir_rgb_q8 failed with rc={rc}")
        return bool(self._out_ir.value), int(self._out_gq8.value)

    def strong_count_luma_q8(
        self,
        cur_luma: bytes | bytearray,
        bg_luma: bytes | bytearray,
        fg_mask: bytes | bytearray,
        diff_thr: int = 40,
    ) -> Tuple[int, int]:
        n = len(cur_luma)
        if len(bg_luma) != n or len(fg_mask) != n:
            raise ValueError("cur_luma, bg_luma, fg_mask must have equal length")
        c_arr = (ctypes.c_uint8 * n).from_buffer_copy(cur_luma) if isinstance(cur_luma, bytes) else (ctypes.c_uint8 * n).from_buffer(cur_luma)
        b_arr = (ctypes.c_uint8 * n).from_buffer_copy(bg_luma) if isinstance(bg_luma, bytes) else (ctypes.c_uint8 * n).from_buffer(bg_luma)
        m_arr = (ctypes.c_uint8 * n).from_buffer_copy(fg_mask) if isinstance(fg_mask, bytes) else (ctypes.c_uint8 * n).from_buffer(fg_mask)
        rc = self._strong_fn(
            c_arr, b_arr, m_arr, n, diff_thr,
            ctypes.byref(self._out_fg), ctypes.byref(self._out_sc),
        )
        if rc != 0:
            raise RuntimeError(f"s15_strong_count_luma_q8 failed with rc={rc}")
        return int(self._out_fg.value), int(self._out_sc.value)

    def prefilter_candidate_q8(
        self,
        fg_area: int,
        bw: int,
        bh: int,
        borders_touched: int,
        strong_cnt: int,
        *,
        strong_thr_q8: int = DEFAULT_STRONG_THR_Q8,
        is_ir_px: bool = False,
        bbox_y1: Optional[int] = None,
    ) -> Dict[str, object]:
        inp = self._inp
        inp.fg_area = fg_area
        inp.bw = bw
        inp.bh = bh
        inp.strong_cnt = strong_cnt
        inp.borders_touched = borders_touched
        inp.is_ir_px = 1 if is_ir_px else 0
        if bbox_y1 is None:
            inp.has_bbox_y1 = 0
            inp.bbox_y1 = 0
        else:
            inp.has_bbox_y1 = 1
            inp.bbox_y1 = bbox_y1
        inp._pad0 = 0
        inp.strong_thr_q8 = strong_thr_q8
        self._pref_fn(ctypes.byref(inp), ctypes.byref(self._out))
        out = self._out
        return {
            "accepted": bool(out.accepted),
            "reason": _REASON_CODE_MAP.get(int(out.reason_code), "unknown"),
            "is_ir_px": bool(out.is_ir_px),
            "strong_px_q8_ok": bool(out.strong_px_q8_ok),
        }


class IsIrFrameCache:
    """Optional per-camera periodic cache for detect_is_ir_q8."""

    def __init__(self, refresh_every_n: int = 25) -> None:
        if refresh_every_n < 1:
            raise ValueError("refresh_every_n must be >= 1")
        self.refresh_every_n = refresh_every_n
        self._state: Dict[str, Tuple[int, bool]] = {}

    def get_or_update(
        self,
        cam_id: str,
        frame_idx: int,
        rgb_buf: bytes | bytearray | memoryview,
        width: int,
        height: int,
        *,
        native_host: Optional[Stage15NativeHost] = None,
        stride_step: int = 16,
    ) -> bool:
        prev = self._state.get(cam_id)
        if prev is not None:
            last_f, last_val = prev
            delta = frame_idx - last_f if frame_idx >= last_f else last_f - frame_idx
            if delta < self.refresh_every_n:
                return last_val
        if native_host is not None:
            val, _ = native_host.is_ir_rgb_q8(rgb_buf, width, height, stride_step=stride_step)
        else:
            val = detect_is_ir_q8(rgb_buf, width, height, stride_step=stride_step)
        self._state[cam_id] = (frame_idx, val)
        return val
