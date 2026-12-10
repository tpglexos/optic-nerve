#!/usr/bin/env python3
"""
optic_nerve.geo60_adapter — Decoupled blackbox adapter for Geo60-512 (512 B uint8 in Z_240)
and exact circular L1 matching: sum(min(|a - b|, 240 - |a - b|)).

Supports plugging in an external Geo60-512 encoder via:
  1. Explicit `plugin_spec="module.path:callable_name"` argument
  2. Environment variable `GEO60_ENCODER_ENTRYPOINT="module.path:callable_name"`
  3. An installed public `geo60` package (`geo60.encode_mask_512`)
If no external encoder is configured, falls back to a lightweight public deterministic
Z_240 placeholder encoder so the CLI and smoke tests remain 100% self-contained.
"""
from __future__ import annotations

import importlib
import importlib.util
import math
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

Geo60EncoderFn = Callable[[np.ndarray], np.ndarray]

UNCLASSIFIED_LABEL = "unclassified"
UNKNOWN_LABEL = "unknown"
TRACKING_ONLY_MODE = "tracking_only"
DEFAULT_MIN_CONFIDENCE = 0.45
DEFAULT_MAX_TOPK_ENTROPY = 0.90
DEFAULT_CONFIDENCE_DIST_SCALE = 6500.0
DEFAULT_TOPK_ENTROPY_TAU = 600.0


def dist_l1_to_confidence(
    dist_l1: int,
    dist_scale: float = DEFAULT_CONFIDENCE_DIST_SCALE,
) -> float:
    """
    Convert a Geo60-512 circular L1 distance into a calibrated [0.0, 1.0] confidence.
    With default dist_scale=6500.0:
      - dist_l1 = 0     -> 1.000
      - dist_l1 = 2800  -> 0.569 (strong match)
      - dist_l1 = 3575  -> 0.450 (default min_confidence gate)
      - dist_l1 >= 6500 -> 0.000
    """
    if dist_l1 < 0:
        return 0.0
    scale = max(1.0, float(dist_scale))
    return round(max(0.0, min(1.0, 1.0 - (float(dist_l1) / scale))), 4)


def compute_topk_shannon_entropy(
    dists: List[int] | List[float],
    tau: float = DEFAULT_TOPK_ENTROPY_TAU,
) -> float:
    """
    Compute normalized Shannon entropy in [0.0, 1.0] over Top-K (up to 5)
    distinct-class L1 distances using softmin probabilities p_i ~ exp(-d_i / tau).
      - 0.0 -> single dominant class (sharp distance separation)
      - 1.0 -> flat uniform distribution (out-of-domain / ambiguous silhouette)
    """
    k = len(dists)
    if k <= 1:
        return 0.0
    t = max(1.0, float(tau))
    d0 = min(float(d) for d in dists)
    weights = [math.exp(-max(0.0, float(d) - d0) / t) for d in dists]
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
    """Return True when no real Geo60-512 plugin is active (tracking-only fallback)."""
    name = str(provider_name or "")
    return name.startswith("tracking_only:") or name.startswith("placeholder:")


def public_placeholder_z240_encoder(mask_256: np.ndarray) -> np.ndarray:
    """
    Public deterministic fallback encoder (non-proprietary placeholder).
    Maps a 256x256 binary mask into a valid 512-byte uint8 vector in [0..239]
    for offline smoke-testing when no external Geo60-512 binary plugin is attached.
    """
    m = np.where(mask_256 > 127, 255, 0).astype(np.uint8)
    grid16 = cv2.resize(m, (16, 16), interpolation=cv2.INTER_AREA).ravel()
    part_a = ((grid16.astype(np.uint16) * 239) // 255).astype(np.uint8)
    row_proj = cv2.resize(m.mean(axis=1, keepdims=True).astype(np.uint8), (1, 128), interpolation=cv2.INTER_AREA).ravel()
    col_proj = cv2.resize(m.mean(axis=0, keepdims=True).astype(np.uint8), (128, 1), interpolation=cv2.INTER_AREA).ravel()
    part_b = ((np.concatenate([row_proj, col_proj]).astype(np.uint16) * 239) // 255).astype(np.uint8)
    return np.ascontiguousarray(np.concatenate([part_a, part_b]), dtype=np.uint8)


def _wrap_encoder(fn: Callable[..., Any]) -> Geo60EncoderFn:
    def _encode(mask_256: np.ndarray) -> np.ndarray:
        mask_bin = np.where(mask_256 > 127, 255, 0).astype(np.uint8)
        raw = fn(mask_bin)
        if isinstance(raw, (bytes, bytearray)):
            vec = np.frombuffer(raw[:512], dtype=np.uint8).copy()
        else:
            vec = np.asarray(raw, dtype=np.uint8).ravel()[:512].copy()
        if vec.shape != (512,):
            raise ValueError(f"Geo60-512 encoder must return 512 bytes, got shape={vec.shape}")
        if int(vec.max()) > 239:
            vec = (vec % 240).astype(np.uint8)
        return vec
    return _encode


def _load_plugin_from_file(file_path: Path, attr_name: str = "encode_mask_512") -> Geo60EncoderFn:
    spec = importlib.util.spec_from_file_location("_optic_nerve_geo60_plugin", str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load plugin module from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, attr_name):
        raise AttributeError(f"Plugin {file_path} does not expose callable {attr_name!r}")
    return _wrap_encoder(getattr(mod, attr_name))


def load_geo60_encoder(plugin_spec: Optional[str] = None) -> Tuple[Geo60EncoderFn, str]:
    """
    Load a Geo60-512 mask encoder callable.
    Returns `(encoder_fn, provider_name)`.

    Supported `plugin_spec` formats (or `GEO60_ENCODER_ENTRYPOINT` env var):
      - `module.path:callable_name`
      - `/path/to/plugin.py:callable_name` or `/path/to/plugin.py` (default callable: `encode_mask_512`)

    If no plugin is provided, or if the specified file path / module cannot be found,
    returns `(public_placeholder_z240_encoder, "tracking_only:...")` so callers can
    enter explicit TRACKING-ONLY mode cleanly without inventing random class labels.
    """
    spec = (plugin_spec or os.environ.get("GEO60_ENCODER_ENTRYPOINT", "")).strip()
    if spec:
        if ":" in spec:
            left, attr_name = spec.split(":", 1)
            left_path = Path(left)
            if left.endswith(".py") or "/" in left or "\\" in left:
                if not left_path.is_file():
                    return public_placeholder_z240_encoder, f"tracking_only:missing_path({left})"
                return _load_plugin_from_file(left_path, attr_name), f"plugin:{spec}"
            try:
                mod = importlib.import_module(left)
            except ModuleNotFoundError:
                return public_placeholder_z240_encoder, f"tracking_only:missing_module({left})"
            fn = getattr(mod, attr_name)
            return _wrap_encoder(fn), f"plugin:{spec}"

        # Direct filesystem path (e.g. --geo60-plugin /path/to/encoder.py)
        p = Path(spec)
        if not p.is_file():
            return public_placeholder_z240_encoder, f"tracking_only:missing_path({spec})"
        return _load_plugin_from_file(p, "encode_mask_512"), f"plugin:{spec}"

    try:
        geo60_mod = importlib.import_module("geo60")
        if hasattr(geo60_mod, "encode_mask_512"):
            return _wrap_encoder(geo60_mod.encode_mask_512), "geo60:encode_mask_512"
    except ImportError:
        pass

    return public_placeholder_z240_encoder, "tracking_only:no_plugin"


class Geo60_512Index:
    """
    Exact circular L1 nearest-neighbor index over 512-byte uint8 Z_240 descriptors:
        d(a, b) = sum_i min(|a_i - b_i|, 240 - |a_i - b_i|)
    """

    def __init__(self, bank_path: Path | str) -> None:
        p = Path(bank_path)
        if not p.is_file():
            raise FileNotFoundError(f"Geo60-512 bank not found: {p}")

        data = np.load(p, allow_pickle=True)
        desc = np.ascontiguousarray(data["descriptors"][:, :512], dtype=np.uint8)
        if desc.ndim != 2 or desc.shape[1] != 512:
            raise ValueError(f"Expected (N, 512) uint8 descriptors, got {desc.shape}")
        if int(desc.max()) > 239:
            raise ValueError(f"Descriptors out of Z_240 range [0..239]: max={int(desc.max())}")

        names = [str(c) for c in data["class_names"]]
        self.descriptors: np.ndarray = desc
        self.descriptors_i16: np.ndarray = desc.astype(np.int16)
        self.class_labels: List[str] = [names[int(i)] for i in data["labels"]]
        self.filenames: List[str] = (
            [str(f) for f in data["filenames"]]
            if "filenames" in data.files
            else [f"proto_{i}" for i in range(len(self.class_labels))]
        )
        self.num_items: int = int(desc.shape[0])
        self.bank_path: Path = p
        self.disk_kib: float = p.stat().st_size / 1024.0
        self.ram_kib: float = desc.nbytes / 1024.0

    def search_l1_z240(
        self,
        query_512: np.ndarray,
        top_k: int = 3,
        exclude_filename: Optional[str] = None,
        min_confidence: float = 0.0,
        max_topk_entropy: float = 1.0,
        dist_scale: float = DEFAULT_CONFIDENCE_DIST_SCALE,
        entropy_tau: float = DEFAULT_TOPK_ENTROPY_TAU,
    ) -> Dict[str, Any]:
        """Return top-K distinct classes with exact Z_240 circular L1 distance, margin_1_2, confidence, and Top-5 Shannon entropy gate."""
        q_i16 = np.asarray(query_512, dtype=np.int16).reshape(1, 512)
        diff = np.abs(self.descriptors_i16 - q_i16)
        dists = np.minimum(diff, 240 - diff).sum(axis=1, dtype=np.int32)

        if exclude_filename is not None:
            for idx, fn in enumerate(self.filenames):
                if fn == exclude_filename:
                    dists[idx] = 2**30

        order = np.argsort(dists, kind="mergesort")
        target_k = max(int(top_k), 5)
        top_classes_all: List[Dict[str, Any]] = []
        seen: set[str] = set()
        for idx in order:
            cls = self.class_labels[int(idx)]
            if cls in seen:
                continue
            seen.add(cls)
            d_val = int(dists[int(idx)])
            top_classes_all.append({
                "class": cls,
                "dist_l1": d_val,
                "confidence": dist_l1_to_confidence(d_val, dist_scale=dist_scale),
                "exemplar": self.filenames[int(idx)],
            })
            if len(top_classes_all) >= target_k:
                break

        top_classes = top_classes_all[: int(top_k)]
        top5_dists = [int(x["dist_l1"]) for x in top_classes_all[:5]]
        topk_entropy = compute_topk_shannon_entropy(top5_dists, tau=entropy_tau)

        if len(top_classes) >= 2:
            d1 = float(top_classes[0]["dist_l1"])
            d2 = float(top_classes[1]["dist_l1"])
            margin_1_2 = (d2 - d1) / max(1.0, d2)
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
        }
