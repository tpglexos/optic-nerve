#!/usr/bin/env python3
"""
optic_nerve.geo60_adapter — Native 128-byte Geo60 blackbox binary adapter (`libgeo60.so`)
with 64-byte-aligned contiguous banks and AVX2 Slot-0 Micro-VM matching.

Resolution order for `load_geo60_encoder(...)`:
  1. Explicit `tracking_only=True` -> deterministic placeholder + TRACKING-ONLY mode.
  2. Explicit `plugin_spec` (or `GEO60_ENCODER_ENTRYPOINT`) -> custom 128 B plugin callable.
  3. Native `libgeo60.so` via `lib_path`, `GEO60_LIB_PATH`, or bundled `optic_nerve/_bin/linux-x86_64/libgeo60.so`.
  4. Graceful fallback to TRACKING-ONLY mode if no binary or plugin is available.
"""
from __future__ import annotations

import importlib
import importlib.util
import math
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from optic_nerve._geo60_ffi import (
    GEO60_BYTECODE_ALIGN,
    GEO60_BYTECODE_LEN,
    PRUNED_DISTANCE,
    AlignedBank,
    Geo60,
    Geo60EvalResult,
    PruneMode,
    alloc_aligned_bank,
)

Geo60EncoderFn = Callable[[np.ndarray], np.ndarray]

UNCLASSIFIED_LABEL = "unclassified"
UNKNOWN_LABEL = "unknown"
TRACKING_ONLY_MODE = "tracking_only"

# Calibrated thresholds for the Geo60 128B weighted integer L1 distance scale
DEFAULT_MIN_CONFIDENCE = 0.45
DEFAULT_MAX_TOPK_ENTROPY = 0.90
DEFAULT_CONFIDENCE_DIST_SCALE = 1350.0
DEFAULT_TOPK_ENTROPY_TAU = 85.0
DIST_LOW_SIGNAL_MIN = 900
DEFAULT_PRUNE_MODE = PruneMode.CONSERVATIVE

_PRUNE_MODE_MAP: Dict[str, PruneMode] = {
    "off": PruneMode.OFF,
    "conservative": PruneMode.CONSERVATIVE,
    "moderate": PruneMode.MODERATE,
    "aggressive": PruneMode.AGGRESSIVE,
}

_CACHED_ENGINES: Dict[str, Geo60] = {}


def parse_prune_mode(mode: str | PruneMode | int) -> PruneMode:
    if isinstance(mode, PruneMode):
        return mode
    if isinstance(mode, int):
        return PruneMode(mode)
    key = str(mode).strip().lower()
    if key not in _PRUNE_MODE_MAP:
        raise ValueError(f"Unknown prune mode {mode!r}; use off|conservative|moderate|aggressive")
    return _PRUNE_MODE_MAP[key]


def get_geo60_engine(lib_path: Optional[str | Path] = None) -> Geo60:
    """Return a cached native `Geo60` FFI handle for `libgeo60.so`."""
    key = str(Path(lib_path).resolve()) if lib_path is not None else os.environ.get("GEO60_LIB_PATH", "__default__")
    eng = _CACHED_ENGINES.get(key)
    if eng is None:
        eng = Geo60(lib_path=lib_path)
        _CACHED_ENGINES[key] = eng
    return eng


def dist_l1_to_confidence(
    dist_l1: int,
    dist_scale: float = DEFAULT_CONFIDENCE_DIST_SCALE,
) -> float:
    """
    Convert a Geo60 128B Micro-VM distance into a calibrated [0.0, 1.0] confidence.
    With default dist_scale=1350.0:
      - dist_l1 = 0      -> 1.000
      - dist_l1 = 525    -> 0.611 (typical OOS CCTV match)
      - dist_l1 = 742    -> 0.450 (default min_confidence gate)
      - dist_l1 >= 1350  -> 0.000 (or pruned sentinel 1_000_000 -> 0.000)
    """
    if dist_l1 < 0 or dist_l1 >= PRUNED_DISTANCE:
        return 0.0
    scale = max(1.0, float(dist_scale))
    return round(max(0.0, min(1.0, 1.0 - (float(dist_l1) / scale))), 4)


def compute_topk_shannon_entropy(
    dists: List[int] | List[float],
    tau: float = DEFAULT_TOPK_ENTROPY_TAU,
) -> float:
    """
    Compute normalized Shannon entropy in [0.0, 1.0] over Top-K (up to 5)
    distinct-class 128B distances using softmin probabilities p_i ~ exp(-d_i / tau).
      - 0.0 -> single dominant class (sharp separation)
      - 1.0 -> flat uniform distribution (out-of-domain / ambiguous silhouette)
    """
    valid = [float(d) for d in dists if float(d) < PRUNED_DISTANCE]
    k = len(valid)
    if k <= 1:
        return 0.0
    t = max(1.0, float(tau))
    d0 = min(valid)
    weights = [math.exp(-max(0.0, d - d0) / t) for d in valid]
    z = sum(weights)
    if z <= 1e-12:
        return 1.0
    h = 0.0
    for w in weights:
        p = w / z
        if p > 1e-12:
            h -= p * math.log(p)
    return round(max(0.0, min(1.0, h / math.log(float(k)))), 4)


def is_tracking_only_provider(provider_name: str) -> bool:
    """Return True when no real Geo60-128B binary or plugin is active."""
    name = str(provider_name or "")
    return name.startswith("tracking_only:") or name.startswith("placeholder:")


def public_placeholder_128_encoder(mask_256: np.ndarray) -> np.ndarray:
    """
    Lightweight deterministic 128-byte placeholder used exclusively in TRACKING-ONLY
    mode when `libgeo60.so` is disabled or a requested plugin path is missing.
    """
    out = np.zeros(GEO60_BYTECODE_LEN, dtype=np.uint8)
    out[0] = 0x01
    out[1], out[2], out[3] = 8, 4, 4
    m = np.where(mask_256 > 127, 255, 0).astype(np.uint8)
    grid8 = cv2.resize(m, (8, 8), interpolation=cv2.INTER_AREA).ravel()
    out[8:40] = grid8[:32]
    out[40:56] = grid8[32:48]
    out[56:64] = (grid8[48:56].astype(np.uint16) * 112 // 255).astype(np.uint8)
    out[64:128] = grid8
    return out


def _to_binary_mask_u8(mask_256: np.ndarray, *, assume_binary: bool = False) -> np.ndarray:
    """Ensure contiguous uint8 {0, 255} mask without unnecessary int64 `np.where`."""
    if assume_binary and mask_256.dtype == np.uint8 and mask_256.flags.c_contiguous:
        return mask_256
    if mask_256.dtype == np.uint8:
        arr = np.ascontiguousarray(mask_256)
        _, mask_bin = cv2.threshold(arr, 127, 255, cv2.THRESH_BINARY)
        return mask_bin
    if mask_256.dtype == np.bool_:
        arr_b = np.ascontiguousarray(mask_256)
        return arr_b.view(np.uint8) * np.uint8(255)
    arr_u8 = np.ascontiguousarray(mask_256, dtype=np.uint8)
    _, mask_bin = cv2.threshold(arr_u8, 127, 255, cv2.THRESH_BINARY)
    return mask_bin


def _wrap_encoder_128(
    fn: Callable[..., Any],
    *,
    native_engine: Optional[Geo60] = None,
) -> Geo60EncoderFn:
    if native_engine is not None:
        def _encode_native(mask_256: np.ndarray, *, assume_binary: bool = False) -> np.ndarray:
            mask_bin = _to_binary_mask_u8(mask_256, assume_binary=assume_binary)
            return native_engine.encode_128(mask_bin)

        _encode_native._geo60_native_engine = native_engine  # type: ignore[attr-defined]
        return _encode_native

    def _encode(mask_256: np.ndarray) -> np.ndarray:
        mask_bin = _to_binary_mask_u8(mask_256, assume_binary=False)
        raw = fn(mask_bin)
        if isinstance(raw, (bytes, bytearray)):
            vec = np.frombuffer(raw[:GEO60_BYTECODE_LEN], dtype=np.uint8).copy()
        else:
            vec = np.asarray(raw, dtype=np.uint8).ravel()[:GEO60_BYTECODE_LEN]
            if not vec.flags.c_contiguous:
                vec = np.ascontiguousarray(vec, dtype=np.uint8)
        if vec.shape != (GEO60_BYTECODE_LEN,):
            raise ValueError(f"Geo60-128B encoder must return 128 bytes, got shape={vec.shape}")
        return vec

    return _encode


def _load_plugin_from_file(file_path: Path, attr_name: Optional[str] = None) -> Geo60EncoderFn:
    spec = importlib.util.spec_from_file_location("_optic_nerve_geo60_plugin", str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load plugin module from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    candidates = [attr_name] if attr_name else ["encode_mask_128", "encode_128", "encode_mask"]
    for name in candidates:
        if name and hasattr(mod, name):
            return _wrap_encoder_128(getattr(mod, name))
    raise AttributeError(f"Plugin {file_path} does not expose any of {candidates!r}")


def load_geo60_encoder(
    plugin_spec: Optional[str] = None,
    *,
    lib_path: Optional[str | Path] = None,
    tracking_only: bool = False,
) -> Tuple[Geo60EncoderFn, str]:
    """
    Load a Geo60-128B mask encoder callable.
    Returns `(encoder_fn, provider_name)`.
    """
    if tracking_only:
        return public_placeholder_128_encoder, "tracking_only:explicit"

    spec = (plugin_spec or os.environ.get("GEO60_ENCODER_ENTRYPOINT", "")).strip()
    if spec:
        if ":" in spec:
            left, attr_name = spec.split(":", 1)
            left_path = Path(left)
            if left.endswith(".py") or "/" in left or "\\" in left:
                if not left_path.is_file():
                    return public_placeholder_128_encoder, f"tracking_only:missing_path({left})"
                return _load_plugin_from_file(left_path, attr_name), f"plugin:{spec}"
            try:
                mod = importlib.import_module(left)
            except ModuleNotFoundError:
                return public_placeholder_128_encoder, f"tracking_only:missing_module({left})"
            fn = getattr(mod, attr_name)
            return _wrap_encoder_128(fn), f"plugin:{spec}"

        p = Path(spec)
        if not p.is_file():
            return public_placeholder_128_encoder, f"tracking_only:missing_path({spec})"
        return _load_plugin_from_file(p, None), f"plugin:{spec}"

    # Default native path: bundled or GEO60_LIB_PATH libgeo60.so
    try:
        engine = get_geo60_engine(lib_path=lib_path)
        backend = "avx2" if engine.has_avx2 else "scalar"
        return _wrap_encoder_128(engine.encode_128, native_engine=engine), f"libgeo60:{backend}"
    except (FileNotFoundError, OSError):
        return public_placeholder_128_encoder, "tracking_only:no_libgeo60"


class Geo60_128Index:
    """
    Native AVX2 Slot-0 Micro-VM nearest-neighbor index over 64-byte-aligned
    128-byte `Geo60Bytecode` descriptors (`libgeo60.so`).
    """

    def __init__(
        self,
        bank_path: Path | str,
        *,
        lib_path: Optional[str | Path] = None,
        prune_mode: str | PruneMode = DEFAULT_PRUNE_MODE,
    ) -> None:
        p = Path(bank_path)
        if not p.is_file():
            raise FileNotFoundError(f"Geo60-128B bank not found: {p}")

        data = np.load(p, allow_pickle=True)
        raw_desc = np.ascontiguousarray(data["descriptors"], dtype=np.uint8)
        if raw_desc.ndim != 2 or raw_desc.shape[1] != GEO60_BYTECODE_LEN:
            raise ValueError(
                f"Expected (N, {GEO60_BYTECODE_LEN}) uint8 Geo60-128B descriptors, got {raw_desc.shape}"
            )

        n = int(raw_desc.shape[0])
        self._bank: AlignedBank = AlignedBank(n)
        self._bank.data[:] = raw_desc
        self.descriptors: np.ndarray = self._bank.data
        assert self.descriptors.ctypes.data % GEO60_BYTECODE_ALIGN == 0

        names = [str(c) for c in data["class_names"]]
        self.class_names: List[str] = names
        self.labels: np.ndarray = np.asarray(data["labels"], dtype=np.int32)
        self.class_labels: List[str] = [names[int(i)] for i in self.labels]
        self.filenames: List[str] = (
            [str(f) for f in data["filenames"]]
            if "filenames" in data.files
            else [f"proto_{i}" for i in range(n)]
        )
        self.num_items: int = n
        self.bank_path: Path = p
        self.disk_kib: float = p.stat().st_size / 1024.0
        self.ram_kib: float = self.descriptors.nbytes / 1024.0
        self.prune_mode: PruneMode = parse_prune_mode(prune_mode)
        self._engine: Geo60 = get_geo60_engine(lib_path=lib_path)

        # Reusable 64-byte-aligned single-query and batch scratch buffers (zero per-frame alloc)
        self._q_raw, self._q_view = alloc_aligned_bank(1)
        self._batch_bank: AlignedBank = AlignedBank(8)

    @property
    def has_avx2(self) -> bool:
        return self._engine.has_avx2

    def search_top1(
        self,
        query_128: np.ndarray,
        *,
        prune_mode: Optional[str | PruneMode] = None,
    ) -> Tuple[int, str, int]:
        """Fast Top-1 lookup directly via `geo60_search_top1_128`, returning `(idx, class, dist)`."""
        pm = self.prune_mode if prune_mode is None else parse_prune_mode(prune_mode)
        self._q_view[0] = np.asarray(query_128, dtype=np.uint8).ravel()[:GEO60_BYTECODE_LEN]
        idx, dist = self._engine.search_top1_128(self._q_view[0], self._bank, prune_mode=pm)
        if idx < 0 or dist >= PRUNED_DISTANCE:
            return -1, UNKNOWN_LABEL, int(dist)
        return idx, self.class_labels[idx], int(dist)

    def search_batch(
        self,
        queries_128: np.ndarray | AlignedBank,
        *,
        k: int = 1,
        prune_mode: Optional[str | PruneMode] = None,
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        """Batch Top-K lookup directly via `geo60_search_batch_128`."""
        pm = self.prune_mode if prune_mode is None else parse_prune_mode(prune_mode)
        return self._engine.search_batch_128(queries_128, self._bank, k=k, prune_mode=pm)

    def _format_search_result(
        self,
        order: np.ndarray,
        dists: np.ndarray,
        pruned_cnt: int,
        *,
        top_k: int,
        exclude_filename: Optional[str],
        min_confidence: float,
        max_topk_entropy: float,
        dist_scale: float,
        entropy_tau: float,
    ) -> Dict[str, Any]:
        target_k = max(int(top_k), 5)
        top_classes_all: List[Dict[str, Any]] = []
        seen: set[str] = set()
        for pos in range(len(order)):
            idx = int(order[pos])
            d_val = int(dists[pos])
            if d_val >= PRUNED_DISTANCE:
                continue
            fn = self.filenames[idx]
            if exclude_filename is not None and fn == exclude_filename:
                continue
            cls = self.class_labels[idx]
            if cls in seen:
                continue
            seen.add(cls)
            top_classes_all.append({
                "class": cls,
                "dist_l1": d_val,
                "confidence": dist_l1_to_confidence(d_val, dist_scale=dist_scale),
                "exemplar": fn,
            })
            if len(top_classes_all) >= target_k:
                break

        # If Conservative/Moderate/Aggressive pruned all entries, gracefully report unknown
        top_classes = top_classes_all[: int(top_k)]
        top5_dists = [int(x["dist_l1"]) for x in top_classes_all[:5]]
        topk_entropy = compute_topk_shannon_entropy(top5_dists, tau=entropy_tau)

        if len(top_classes) >= 2:
            d1 = float(top_classes[0]["dist_l1"])
            d2 = float(top_classes[1]["dist_l1"])
            margin_1_2 = (d2 - d1) / max(1.0, d2)
        elif len(top_classes) == 1:
            # Single surviving class after pruning (other classes pruned as structurally distant)
            margin_1_2 = 1.0 if pruned_cnt > 0 else 0.0
        else:
            margin_1_2 = 0.0

        top1_conf = float(top_classes[0]["confidence"]) if top_classes else 0.0
        conf_ok = bool(top_classes) and (top1_conf >= float(min_confidence))
        entropy_ok = topk_entropy <= float(max_topk_entropy)
        gate_passed = conf_ok and entropy_ok
        gated_label = str(top_classes[0]["class"]) if gate_passed else UNKNOWN_LABEL

        return {
            "top_k": top_classes,
            "margin_1_2": round(float(margin_1_2), 4),
            "confidence": round(top1_conf, 4),
            "topk_entropy": topk_entropy,
            "label": gated_label,
            "below_min_confidence": not gate_passed,
            "above_max_entropy": not entropy_ok,
            "pruned_count": int(pruned_cnt),
        }

    def search_128(
        self,
        query_128: np.ndarray,
        top_k: int = 3,
        exclude_filename: Optional[str] = None,
        min_confidence: float = 0.0,
        max_topk_entropy: float = 1.0,
        dist_scale: float = DEFAULT_CONFIDENCE_DIST_SCALE,
        entropy_tau: float = DEFAULT_TOPK_ENTROPY_TAU,
        prune_mode: Optional[str | PruneMode] = None,
    ) -> Dict[str, Any]:
        """
        Return top-K distinct classes via native AVX2 `geo60_search_batch_128` with
        calibrated 128B confidence, margin_1_2, and Top-5 Shannon entropy gate.
        """
        pm = self.prune_mode if prune_mode is None else parse_prune_mode(prune_mode)
        self._q_view[0] = np.asarray(query_128, dtype=np.uint8).ravel()[:GEO60_BYTECODE_LEN]

        # Retrieve sorted indices/dists via native AVX2 batch search over contiguous aligned bank
        fetch_k = self.num_items if self.num_items <= 256 else min(self.num_items, max(64, int(top_k) * 16))
        idxs_mat, dists_mat, pruned_cnt = self._engine.search_batch_128(
            self._q_view, self._bank, k=fetch_k, prune_mode=pm
        )
        return self._format_search_result(
            idxs_mat[0],
            dists_mat[0],
            int(pruned_cnt),
            top_k=top_k,
            exclude_filename=exclude_filename,
            min_confidence=min_confidence,
            max_topk_entropy=max_topk_entropy,
            dist_scale=dist_scale,
            entropy_tau=entropy_tau,
        )

    def encode_and_search_batch(
        self,
        masks: Sequence[np.ndarray],
        *,
        top_k: int = 3,
        exclude_filename: Optional[str] = None,
        min_confidence: float = 0.0,
        max_topk_entropy: float = 1.0,
        dist_scale: float = DEFAULT_CONFIDENCE_DIST_SCALE,
        entropy_tau: float = DEFAULT_TOPK_ENTROPY_TAU,
        prune_mode: Optional[str | PruneMode] = None,
        encoder_fn: Optional[Geo60EncoderFn] = None,
        assume_binary: bool = False,
    ) -> Tuple[List[Dict[str, Any]], List[np.ndarray]]:
        """
        Encode `Q` masks directly into persistent 64B-aligned scratch rows (zero
        intermediate `.copy()`) and execute a single batched FFI `search_batch_128` call.
        """
        q = len(masks)
        if q == 0:
            return [], []
        if q > len(self._batch_bank):
            self._batch_bank = AlignedBank(q)

        native_eng = (
            getattr(encoder_fn, "_geo60_native_engine", None)
            if encoder_fn is not None
            else self._engine
        )
        use_native = (encoder_fn is None) or (native_eng is self._engine)
        q_buf = self._batch_bank.data[:q]

        for i, mask_256 in enumerate(masks):
            if use_native:
                mask_bin = _to_binary_mask_u8(mask_256, assume_binary=assume_binary)
                self._engine.encode_128(mask_bin, out=q_buf[i])
            else:
                q_buf[i] = encoder_fn(mask_256)[:GEO60_BYTECODE_LEN]  # type: ignore[misc]

        pm = self.prune_mode if prune_mode is None else parse_prune_mode(prune_mode)
        fetch_k = self.num_items if self.num_items <= 256 else min(self.num_items, max(64, int(top_k) * 16))
        idxs_mat, dists_mat, pruned_cnt = self._engine.search_batch_128(
            q_buf, self._bank, k=fetch_k, prune_mode=pm
        )
        per_item_pruned = int(pruned_cnt) // q if pruned_cnt else 0
        results = [
            self._format_search_result(
                idxs_mat[i],
                dists_mat[i],
                per_item_pruned,
                top_k=top_k,
                exclude_filename=exclude_filename,
                min_confidence=min_confidence,
                max_topk_entropy=max_topk_entropy,
                dist_scale=dist_scale,
                entropy_tau=entropy_tau,
            )
            for i in range(q)
        ]
        bytecodes = [q_buf[i].copy() for i in range(q)]
        return results, bytecodes

    def morph_gate_score(
        self,
        mask_256: np.ndarray,
        *,
        assume_binary: bool = False,
    ) -> int:
        """Score a candidate binary silhouette (`[0..1000]`) via native morphological gate.
        Falls back safely to `1000` if the native library lacks the symbol or input is empty.
        """
        if self._engine is None or mask_256 is None or not hasattr(self._engine, "morph_gate_score"):
            return 1000
        try:
            mask_bin = _to_binary_mask_u8(mask_256, assume_binary=assume_binary)
            return int(self._engine.morph_gate_score(mask_bin))
        except Exception:
            return 1000

    def eval_unified(
        self,
        mask_256: np.ndarray,
        *,
        use_index_bank: bool = True,
        assume_binary: bool = False,
    ) -> Tuple[Geo60EvalResult, np.ndarray]:
        """Run single-pass unified C ABI evaluation returning `(Geo60EvalResult, bytecode_128)`."""
        mask_bin = _to_binary_mask_u8(mask_256, assume_binary=assume_binary)
        bank = self._bank if use_index_bank else None
        return self._engine.eval_unified(mask_bin, bank=bank)


# Convenience alias
Geo60Index = Geo60_128Index
