"""
Lightweight ctypes wrapper for `libgeo60` (v0.1.0, Binary Blackbox Distribution).

Loads `bin/linux-x86_64/libgeo60.so` by default, or a custom shared library via
`lib_path` / the `GEO60_LIB_PATH` environment variable.
Requires only Python stdlib and `numpy`.
"""
from __future__ import annotations

import ctypes
import os
from enum import IntEnum
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

GEO60_BYTECODE_LEN: int = 128
GEO60_BYTECODE_ALIGN: int = 64
PRUNED_DISTANCE: int = 1_000_000


class PruneMode(IntEnum):
    OFF = 0
    CONSERVATIVE = 1
    MODERATE = 2
    AGGRESSIVE = 3


GEO60_BANK_NAME_TO_ID = {
    "optic": 0,
    "ray": 1,
    "aoi": 2,
}
GEO60_BANK_ID_TO_NAME = {
    0: "optic",
    1: "ray",
    2: "aoi",
}


def _normalize_bank_id(bank: str | int) -> int:
    if isinstance(bank, bool):
        raise ValueError(f"Invalid bank selector: {bank!r}")
    if isinstance(bank, int):
        if bank in GEO60_BANK_ID_TO_NAME:
            return bank
        raise ValueError(f"Unknown bank id {bank!r}; expected 0 ('optic'), 1 ('ray'), or 2 ('aoi')")
    key = str(bank).strip().lower()
    if key in GEO60_BANK_NAME_TO_ID:
        return GEO60_BANK_NAME_TO_ID[key]
    raise ValueError(f"Unknown bank name {bank!r}; expected 'optic', 'ray', or 'aoi'")


def _resolve_default_lib_path() -> Path:
    env_lib = os.environ.get("GEO60_LIB_PATH", "").strip()
    if env_lib:
        return Path(env_lib)
    pkg_dir = Path(__file__).resolve().parent
    direct = pkg_dir / "libgeo60.so"
    if direct.exists():
        return direct
    bundled = pkg_dir / "_bin" / "linux-x86_64" / "libgeo60.so"
    if bundled.exists():
        return bundled
    repo_bundled = pkg_dir.parent / "bin" / "linux-x86_64" / "libgeo60.so"
    if repo_bundled.exists():
        return repo_bundled
    return bundled


def alloc_aligned_bank(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Allocate a 64-byte-aligned contiguous `(n, 128)` `uint8` bank.

    Returns `(backing_buffer, aligned_view)` — keep `backing_buffer` alive for the lifetime
    of `aligned_view` (or use `AlignedBank`).
    """
    if n <= 0:
        raise ValueError("Bank size n must be positive")
    raw = np.empty(n * GEO60_BYTECODE_LEN + GEO60_BYTECODE_ALIGN, dtype=np.uint8)
    offset = (GEO60_BYTECODE_ALIGN - (raw.ctypes.data % GEO60_BYTECODE_ALIGN)) % GEO60_BYTECODE_ALIGN
    view = raw[offset : offset + n * GEO60_BYTECODE_LEN].reshape(n, GEO60_BYTECODE_LEN)
    return raw, view


def _ensure_aligned_128(arr: np.ndarray, ndim: int) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """Ensure `arr` is contiguous uint8 with 64-byte pointer alignment (zero-copy if already aligned)."""
    c = np.ascontiguousarray(arr, dtype=np.uint8)
    if ndim == 1:
        if c.shape != (GEO60_BYTECODE_LEN,):
            raise ValueError(f"Expected ({GEO60_BYTECODE_LEN},) uint8 descriptor, got {c.shape}")
        if c.ctypes.data % GEO60_BYTECODE_ALIGN == 0:
            return None, c
        raw, aligned = alloc_aligned_bank(1)
        aligned[0] = c
        return raw, aligned[0]
    if c.ndim != 2 or c.shape[1] != GEO60_BYTECODE_LEN:
        raise ValueError(f"Expected (N, {GEO60_BYTECODE_LEN}) uint8 bank, got {c.shape}")
    if c.ctypes.data % GEO60_BYTECODE_ALIGN == 0:
        return None, c
    raw, aligned = alloc_aligned_bank(int(c.shape[0]))
    aligned[:] = c
    return raw, aligned


class Geo60EvalResult(ctypes.Structure):
    """64-byte cache-line-aligned output from single-pass `geo60_eval_unified`."""

    _fields_ = [
        ("top1_proto_id", ctypes.c_uint16),
        ("top1_class_id", ctypes.c_uint16),
        ("dist_l1", ctypes.c_uint16),
        ("margin_1_2", ctypes.c_uint16),
        ("structural_dist", ctypes.c_uint16),
        ("orientation_sector", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("raw_area", ctypes.c_uint32),
        ("raw_rg_q8", ctypes.c_uint32),
        ("hull_solidity_q8", ctypes.c_uint8),
        ("hole_count", ctypes.c_uint8),
        ("hf_spike_energy_q8", ctypes.c_uint16),
        ("perim_hull_ratio_q8", ctypes.c_uint16),
        ("turning_excess_q8", ctypes.c_uint16),
        ("_reserved", ctypes.c_uint8 * 36),
    ]


class AlignedBank:
    """Contiguous 64-byte cache-line-aligned array of `N x 128 B` descriptors."""

    def __init__(self, n: int):
        self._raw, self.data = alloc_aligned_bank(n)

    def __len__(self) -> int:
        return int(self.data.shape[0])

    def __getitem__(self, idx):
        return self.data[idx]


class Geo60:
    """Python FFI handle to the precompiled `libgeo60.so` blackbox binary."""

    def __init__(self, lib_path: Optional[str | Path] = None):
        if lib_path is None:
            env_lib = os.environ.get("GEO60_LIB_PATH")
            lib_path = Path(env_lib) if env_lib else _resolve_default_lib_path()
        self.lib_path = Path(lib_path)
        if not self.lib_path.exists():
            raise FileNotFoundError(
                f"libgeo60 shared library not found at {self.lib_path}. "
                "Ensure bin/linux-x86_64/libgeo60.so is present or set GEO60_LIB_PATH."
            )

        self._lib = ctypes.CDLL(str(self.lib_path))
        u8p = ctypes.POINTER(ctypes.c_uint8)
        u32p = ctypes.POINTER(ctypes.c_uint32)

        self._lib.geo60_has_avx2.argtypes = []
        self._lib.geo60_has_avx2.restype = ctypes.c_int

        self._lib.geo60_encode_128.argtypes = [u8p, ctypes.c_size_t, ctypes.c_size_t, u8p]
        self._lib.geo60_encode_128.restype = ctypes.c_int

        self._lib.geo60_distance_128.argtypes = [u8p, u8p, ctypes.c_uint8]
        self._lib.geo60_distance_128.restype = ctypes.c_uint32

        self._lib.geo60_search_top1_128.argtypes = [
            u8p,
            u8p,
            ctypes.c_size_t,
            ctypes.c_uint8,
            u32p,
        ]
        self._lib.geo60_search_top1_128.restype = ctypes.c_int64

        self._lib.geo60_search_batch_128.argtypes = [
            u8p,
            ctypes.c_size_t,
            u8p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_uint8,
            u32p,
            u32p,
        ]
        self._lib.geo60_search_batch_128.restype = ctypes.c_uint64

        self._lib.geo60_pairwise_matrix_128.argtypes = [
            u8p,
            ctypes.c_size_t,
            ctypes.c_uint8,
            u32p,
        ]
        self._lib.geo60_pairwise_matrix_128.restype = ctypes.c_uint64

        self._lib.geo60_bench_encode_ns.argtypes = [
            u8p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_uint32,
            u8p,
        ]
        self._lib.geo60_bench_encode_ns.restype = ctypes.c_uint64

        self._lib.geo60_bench_search_ns.argtypes = [
            u8p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_uint8,
            ctypes.c_uint32,
        ]
        self._lib.geo60_bench_search_ns.restype = ctypes.c_uint64
        self._morph_gate_fn = getattr(self._lib, "geo60_morph_gate_score", None)
        if self._morph_gate_fn is not None:
            self._morph_gate_fn.argtypes = [u8p, ctypes.c_int32, ctypes.c_int32]
            self._morph_gate_fn.restype = ctypes.c_uint16
        self._eval_unified_fn = getattr(self._lib, "geo60_eval_unified", None)
        if self._eval_unified_fn is not None:
            self._eval_unified_fn.argtypes = [
                u8p,
                ctypes.c_int32,
                ctypes.c_int32,
                u8p,
                ctypes.c_size_t,
                ctypes.POINTER(Geo60EvalResult),
                u8p,
            ]
            self._eval_unified_fn.restype = ctypes.c_int32
        self._set_active_bank_fn = getattr(self._lib, "geo60_set_active_bank", None)
        if self._set_active_bank_fn is not None:
            self._set_active_bank_fn.argtypes = [ctypes.c_uint32]
            self._set_active_bank_fn.restype = ctypes.c_int32
        self._get_active_bank_fn = getattr(self._lib, "geo60_get_active_bank", None)
        if self._get_active_bank_fn is not None:
            self._get_active_bank_fn.argtypes = []
            self._get_active_bank_fn.restype = ctypes.c_uint32
        self._available_banks_mask_fn = getattr(self._lib, "geo60_available_banks_mask", None)
        if self._available_banks_mask_fn is not None:
            self._available_banks_mask_fn.argtypes = []
            self._available_banks_mask_fn.restype = ctypes.c_uint32
        u64p = ctypes.POINTER(ctypes.c_uint64)
        self._extract_fca_intent_fn = getattr(self._lib, "geo60_extract_fca_intent_u64", None)
        if self._extract_fca_intent_fn is not None:
            self._extract_fca_intent_fn.argtypes = [u8p, ctypes.c_size_t, ctypes.c_size_t]
            self._extract_fca_intent_fn.restype = ctypes.c_uint64
        self._eval_stats_get_fn = getattr(self._lib, "geo60_eval_unified_stats_get", None)
        if self._eval_stats_get_fn is not None:
            self._eval_stats_get_fn.argtypes = [u64p, u64p]
            self._eval_stats_get_fn.restype = None
        self._eval_stats_reset_fn = getattr(self._lib, "geo60_eval_unified_stats_reset", None)
        if self._eval_stats_reset_fn is not None:
            self._eval_stats_reset_fn.argtypes = []
            self._eval_stats_reset_fn.restype = None
        self._enc_raw, self._enc_view = alloc_aligned_bank(1)

    @property
    def has_avx2(self) -> bool:
        return bool(self._lib.geo60_has_avx2())

    def available_banks(self) -> list[str]:
        """Return the list of embedded domain cartridges compiled into `libgeo60.so`."""
        if self._available_banks_mask_fn is None:
            return ["optic"]
        mask = int(self._available_banks_mask_fn())
        return [
            name for bid, name in sorted(GEO60_BANK_ID_TO_NAME.items()) if (mask & (1 << bid)) != 0
        ]

    def get_active_bank(self) -> str:
        """Return the currently active embedded domain cartridge name ('optic'|'ray'|'aoi')."""
        if self._get_active_bank_fn is None:
            return "optic"
        bid = int(self._get_active_bank_fn())
        return GEO60_BANK_ID_TO_NAME.get(bid, "optic")

    def set_active_bank(self, bank: str | int) -> str:
        """Switch active embedded domain cartridge ('optic'/0, 'ray'/1, 'aoi'/2)."""
        bid = _normalize_bank_id(bank)
        name = GEO60_BANK_ID_TO_NAME[bid]
        if self._set_active_bank_fn is None:
            if bid == 0:
                return "optic"
            raise ValueError(f"Domain bank {name!r} not available in single-bank libgeo60.so")
        rc = int(self._set_active_bank_fn(ctypes.c_uint32(bid)))
        if rc != 0:
            avail = self.available_banks()
            raise ValueError(f"Domain bank {name!r} (id={bid}) is not available; compiled banks={avail}")
        return name

    def morph_gate_score(self, mask: np.ndarray) -> int:
        """Compute structural morphological gate distance in [0..1000] (lower = closer).
        Falls back cleanly to 1000 if the native symbol is unavailable or mask is invalid.
        """
        if self._morph_gate_fn is None or mask is None:
            return 1000
        arr = np.ascontiguousarray(mask, dtype=np.uint8)
        if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
            return 1000
        h, w = arr.shape
        u8p = ctypes.POINTER(ctypes.c_uint8)
        return int(self._morph_gate_fn(arr.ctypes.data_as(u8p), ctypes.c_int32(w), ctypes.c_int32(h)))

    def extract_fca_intent_u64(self, mask: np.ndarray) -> int:
        """Extract 64-bit FCA + Bravais morphological intent bitmask from a 2D binary `uint8` mask.
        Returns `0` if the native symbol is unavailable or mask is empty/invalid.
        """
        if self._extract_fca_intent_fn is None or mask is None:
            return 0
        arr = np.ascontiguousarray(mask, dtype=np.uint8)
        if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
            return 0
        h, w = arr.shape
        u8p = ctypes.POINTER(ctypes.c_uint8)
        return int(self._extract_fca_intent_fn(arr.ctypes.data_as(u8p), ctypes.c_size_t(w), ctypes.c_size_t(h)))

    def eval_unified_stats_get(self) -> Tuple[int, int]:
        """Read internal `geo60_eval_unified` counters `(total_calls, escalated_to_192b)`.
        Returns `(0, 0)` if the native symbol is unavailable.
        """
        if self._eval_stats_get_fn is None:
            return (0, 0)
        tot = ctypes.c_uint64(0)
        esc = ctypes.c_uint64(0)
        self._eval_stats_get_fn(ctypes.byref(tot), ctypes.byref(esc))
        return (int(tot.value), int(esc.value))

    def eval_unified_stats_reset(self) -> None:
        """Reset internal `geo60_eval_unified` diagnostic counters."""
        if self._eval_stats_reset_fn is not None:
            self._eval_stats_reset_fn()

    def eval_unified(
        self,
        mask: np.ndarray,
        bank: Optional[str | int | np.ndarray | AlignedBank] = None,
        out_code: Optional[np.ndarray] = None,
    ) -> Tuple[Geo60EvalResult, np.ndarray]:
        """Execute single-pass unified geometry, bytecode 128B, and structural evaluation.

        `bank` may be:
          - `None`: evaluate against the currently active embedded `.g60b` cartridge.
          - `str | int` (`'optic'`/`0`, `'ray'`/`1`, `'aoi'`/`2`): temporarily switch to that
            embedded domain cartridge for this call and restore the previous bank afterward.
          - `np.ndarray | AlignedBank`: evaluate against an external 128 B descriptor bank.
        """
        arr = np.ascontiguousarray(mask, dtype=np.uint8)
        if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
            raise ValueError(f"Expected positive 2D mask, got shape {arr.shape}")
        h, w = arr.shape
        u8p = ctypes.POINTER(ctypes.c_uint8)

        res = Geo60EvalResult()
        if out_code is None:
            code_view = self._enc_view[0]
            ret_copy = True
        else:
            if out_code.shape != (GEO60_BYTECODE_LEN,) or out_code.dtype != np.uint8 or not out_code.flags.c_contiguous:
                raise ValueError("`out_code` must be a contiguous (128,) uint8 array")
            code_view = out_code
            ret_copy = False

        if self._eval_unified_fn is None:
            code = self.encode_128(arr, out=None if ret_copy else code_view)
            res.structural_dist = self.morph_gate_score(arr)
            return res, code

        prev_bank: Optional[str] = None
        ext_bank: Optional[np.ndarray | AlignedBank] = None
        if isinstance(bank, (str, int)):
            prev_bank = self.get_active_bank()
            self.set_active_bank(bank)
        elif bank is not None:
            ext_bank = bank

        try:
            if ext_bank is not None:
                b_in = ext_bank.data if isinstance(ext_bank, AlignedBank) else ext_bank
                _rb, b_arr = _ensure_aligned_128(b_in, 2)
                bank_ptr = b_arr.ctypes.data_as(u8p)
                bank_len = int(b_arr.shape[0])
            else:
                bank_ptr = u8p()
                bank_len = 0

            rc = self._eval_unified_fn(
                arr.ctypes.data_as(u8p),
                ctypes.c_int32(w),
                ctypes.c_int32(h),
                bank_ptr,
                ctypes.c_size_t(bank_len),
                ctypes.byref(res),
                code_view.ctypes.data_as(u8p),
            )
            if rc != 0:
                raise RuntimeError(f"geo60_eval_unified failed with error code {rc}")
            return res, (code_view.copy() if ret_copy else code_view)
        finally:
            if prev_bank is not None:
                self.set_active_bank(prev_bank)

    def encode_128(self, mask: np.ndarray, out: Optional[np.ndarray] = None) -> np.ndarray:
        """Encode a 2D binary `uint8` mask (foreground where `> 0`) into a 128-byte descriptor."""
        arr = np.ascontiguousarray(mask, dtype=np.uint8)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D mask, got shape {arr.shape}")
        h, w = arr.shape
        u8p = ctypes.POINTER(ctypes.c_uint8)
        if out is None:
            rc = self._lib.geo60_encode_128(
                arr.ctypes.data_as(u8p), w, h, self._enc_view[0].ctypes.data_as(u8p)
            )
            if rc != 0:
                raise RuntimeError(f"geo60_encode_128 failed with error code {rc}")
            return self._enc_view[0].copy()
        if out.shape != (GEO60_BYTECODE_LEN,) or out.dtype != np.uint8 or not out.flags.c_contiguous:
            raise ValueError("`out` must be a contiguous (128,) uint8 array")
        if out.ctypes.data % GEO60_BYTECODE_ALIGN == 0:
            rc = self._lib.geo60_encode_128(
                arr.ctypes.data_as(u8p), w, h, out.ctypes.data_as(u8p)
            )
            if rc != 0:
                raise RuntimeError(f"geo60_encode_128 failed with error code {rc}")
            return out
        rc = self._lib.geo60_encode_128(
            arr.ctypes.data_as(u8p), w, h, self._enc_view[0].ctypes.data_as(u8p)
        )
        if rc != 0:
            raise RuntimeError(f"geo60_encode_128 failed with error code {rc}")
        out[:] = self._enc_view[0]
        return out

    def encode_bank(self, masks: Sequence[np.ndarray]) -> AlignedBank:
        """Encode a sequence of 2D binary masks into a 64-byte-aligned `AlignedBank`."""
        bank = AlignedBank(len(masks))
        for i, m in enumerate(masks):
            self.encode_128(m, out=bank.data[i])
        return bank

    def distance_128(
        self, a: np.ndarray, b: np.ndarray, prune_mode: PruneMode = PruneMode.OFF
    ) -> int:
        """Compute symmetric Micro-VM distance between two 128-byte descriptors."""
        _ra, aa = _ensure_aligned_128(a, 1)
        _rb, bb = _ensure_aligned_128(b, 1)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        return int(
            self._lib.geo60_distance_128(
                aa.ctypes.data_as(u8p), bb.ctypes.data_as(u8p), int(prune_mode)
            )
        )

    def search_top1_128(
        self,
        query: np.ndarray,
        bank: np.ndarray | AlignedBank,
        prune_mode: PruneMode = PruneMode.CONSERVATIVE,
    ) -> Tuple[int, int]:
        """Search Top-1 nearest descriptor in `bank`, returning `(best_index, best_distance)`."""
        b_in = bank.data if isinstance(bank, AlignedBank) else bank
        _rq, q_arr = _ensure_aligned_128(query, 1)
        _rb, b_arr = _ensure_aligned_128(b_in, 2)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        best_dist = ctypes.c_uint32(0)
        idx = self._lib.geo60_search_top1_128(
            q_arr.ctypes.data_as(u8p),
            b_arr.ctypes.data_as(u8p),
            b_arr.shape[0],
            int(prune_mode),
            ctypes.byref(best_dist),
        )
        return int(idx), int(best_dist.value)

    def search_batch_128(
        self,
        queries: np.ndarray | AlignedBank,
        bank: np.ndarray | AlignedBank,
        k: int = 1,
        prune_mode: PruneMode = PruneMode.CONSERVATIVE,
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        """Batch Top-K search returning `(indices [Q, k], dists [Q, k], pruned_comparisons)`."""
        q_in = queries.data if isinstance(queries, AlignedBank) else queries
        b_in = bank.data if isinstance(bank, AlignedBank) else bank
        _rq, q_arr = _ensure_aligned_128(q_in, 2)
        _rb, b_arr = _ensure_aligned_128(b_in, 2)
        keff = min(int(k), b_arr.shape[0])
        out_idx = np.empty((q_arr.shape[0], keff), dtype=np.uint32)
        out_dist = np.empty((q_arr.shape[0], keff), dtype=np.uint32)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        u32p = ctypes.POINTER(ctypes.c_uint32)
        pruned = self._lib.geo60_search_batch_128(
            q_arr.ctypes.data_as(u8p),
            q_arr.shape[0],
            b_arr.ctypes.data_as(u8p),
            b_arr.shape[0],
            keff,
            int(prune_mode),
            out_idx.ctypes.data_as(u32p),
            out_dist.ctypes.data_as(u32p),
        )
        return out_idx, out_dist, int(pruned)

    def pairwise_matrix_128(
        self,
        bank: np.ndarray | AlignedBank,
        prune_mode: PruneMode = PruneMode.OFF,
    ) -> Tuple[np.ndarray, int]:
        """Compute full `(N, N)` symmetric `uint32` distance matrix, returning `(dmat, pruned_pairs)`."""
        b_in = bank.data if isinstance(bank, AlignedBank) else bank
        _rb, b_arr = _ensure_aligned_128(b_in, 2)
        n = b_arr.shape[0]
        dmat = np.empty((n, n), dtype=np.uint32)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        u32p = ctypes.POINTER(ctypes.c_uint32)
        pruned = self._lib.geo60_pairwise_matrix_128(
            b_arr.ctypes.data_as(u8p), n, int(prune_mode), dmat.ctypes.data_as(u32p)
        )
        return dmat, int(pruned)

    def bench_encode_us(self, mask: np.ndarray, reps: int = 20) -> float:
        """Measure native in-library encoding latency (us/mask) for a single mask."""
        arr = np.ascontiguousarray(mask, dtype=np.uint8)
        h, w = arr.shape
        _ro, out = alloc_aligned_bank(1)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        ns = self._lib.geo60_bench_encode_ns(
            arr.ctypes.data_as(u8p), w, h, int(reps), out[0].ctypes.data_as(u8p)
        )
        return float(ns) / 1000.0

    def bench_search_us(
        self,
        bank: np.ndarray | AlignedBank,
        n_queries: int = 100,
        prune_mode: PruneMode = PruneMode.CONSERVATIVE,
        reps: int = 10,
    ) -> float:
        """Measure native in-library Top-1 scan latency (us/query) over `bank`."""
        b_in = bank.data if isinstance(bank, AlignedBank) else bank
        _rb, b_arr = _ensure_aligned_128(b_in, 2)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        ns = self._lib.geo60_bench_search_ns(
            b_arr.ctypes.data_as(u8p), b_arr.shape[0], int(n_queries), int(prune_mode), int(reps)
        )
        return float(ns) / 1000.0
