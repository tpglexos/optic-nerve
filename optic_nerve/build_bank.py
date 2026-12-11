#!/usr/bin/env python3
"""
optic_nerve.build_bank — Custom Geo60-128B Descriptor Bank (.npz) Builder.

Compiles a directory of class-organized reference images into a compact,
64-byte-alignable 128 B `.npz` bank consumable by `Geo60_128Index` and `optic-nerve`,
using the bundled native `libgeo60.so` binary by default (or an optional `--geo60-plugin`).

Directory layout expected under `--input-dir`:
    dataset/
      ├── gear_ring/
      │   ├── sample_01.png
      │   └── sample_02.jpg
      └── cross_bracket/
          └── sample_01.png

Usage:
    python3 -m optic_nerve.build_bank \
        --input-dir ./dataset \
        --output ./custom_bank_128.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from optic_nerve._geo60_ffi import GEO60_BYTECODE_LEN, PruneMode
from optic_nerve.geo60_adapter import (
    Geo60EncoderFn,
    get_geo60_engine,
    is_tracking_only_provider,
    load_geo60_encoder,
)

SUPPORTED_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"})
_MORPH_KERNEL_3X3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
AMBIGUITY_L1_WARN_THRESH = 25


def _has_real_alpha(img: np.ndarray) -> bool:
    if img.ndim != 3 or img.shape[2] != 4:
        return False
    alpha = img[:, :, 3]
    return bool((alpha <= 127).any() and (alpha > 127).any())


def _count_touched_borders(mask_bin: np.ndarray) -> int:
    """Count how many of the 4 image borders contain active foreground pixels."""
    if mask_bin.size == 0:
        return 4
    touched = 0
    if (mask_bin[0, :] > 127).any():
        touched += 1
    if (mask_bin[-1, :] > 127).any():
        touched += 1
    if (mask_bin[:, 0] > 127).any():
        touched += 1
    if (mask_bin[:, -1] > 127).any():
        touched += 1
    return touched


def _choose_otsu_polarity(gray: np.ndarray) -> np.ndarray:
    """
    Binarize grayscale image with Otsu, selecting the polarity whose foreground
    touches fewer borders (preferring an object centered over light or dark BG).
    """
    _, bin_light = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bin_dark = cv2.bitwise_not(bin_light)

    b_light = _count_touched_borders(bin_light)
    b_dark = _count_touched_borders(bin_dark)
    if b_light < b_dark:
        chosen = bin_light
    elif b_dark < b_light:
        chosen = bin_dark
    else:
        # Tie-breaker: prefer smaller foreground area (object < background)
        chosen = bin_light if int((bin_light > 127).sum()) <= int((bin_dark > 127).sum()) else bin_dark

    cleaned = cv2.morphologyEx(chosen, cv2.MORPH_OPEN, _MORPH_KERNEL_3X3)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, _MORPH_KERNEL_3X3)
    return cleaned


def _crop_and_center_256(
    mask_bin: np.ndarray,
    *,
    margin_px: int = 4,
    min_area: int = 64,
    canvas_size: int = 256,
) -> Optional[np.ndarray]:
    """
    Validate active pixel count >= `min_area`, crop to tight foreground bbox +
    `margin_px` padding, and fit aspect-preserving onto a `canvas_size x canvas_size`
    binary uint8 mask ({0, 255}).
    """
    active = mask_bin > 127
    if int(active.sum()) < int(min_area):
        return None

    h, w = mask_bin.shape[:2]
    ys, xs = np.nonzero(active)
    x1 = max(0, int(xs.min()) - margin_px)
    y1 = max(0, int(ys.min()) - margin_px)
    x2 = min(w, int(xs.max()) + 1 + margin_px)
    y2 = min(h, int(ys.max()) + 1 + margin_px)
    crop = np.where(mask_bin[y1:y2, x1:x2] > 127, 255, 0).astype(np.uint8)

    ch, cw = crop.shape[:2]
    # Fit inside (canvas_size - 8) so a clean 4 px outer margin always remains
    inner = max(16, canvas_size - 2 * margin_px)
    scale = inner / float(max(ch, cw))
    nw = max(1, min(inner, int(round(cw * scale))))
    nh = max(1, min(inner, int(round(ch * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_NEAREST
    resized = cv2.resize(crop, (nw, nh), interpolation=interp)
    resized = np.where(resized > 127, 255, 0).astype(np.uint8)

    canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    ox = (canvas_size - nw) // 2
    oy = (canvas_size - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    if int((canvas > 127).sum()) < int(min_area):
        return None
    return canvas


def extract_object_mask(
    img_raw: np.ndarray,
    *,
    mask_mode: str = "auto",
    bg_bgr: Optional[np.ndarray] = None,
    min_area: int = 64,
    margin_px: int = 4,
) -> Optional[np.ndarray]:
    """
    Extract a clean, cropped 256x256 binary uint8 object mask from an input image.
    Modes:
      - alpha   : alpha channel (> 127) for RGBA images with real transparency
      - bg_diff : absdiff vs empty `--bg-image` + Otsu + morphology
      - otsu    : grayscale Otsu with automatic border-touching polarity selection
      - auto    : alpha -> bg_diff (if bg_bgr given) -> otsu
    """
    mode = str(mask_mode).strip().lower()
    if mode not in ("auto", "alpha", "otsu", "bg_diff"):
        raise ValueError(f"Unsupported mask_mode={mask_mode!r}; use auto|alpha|otsu|bg_diff")

    if img_raw is None or img_raw.size == 0:
        return None

    # Normalize to BGR / Gray helpers
    if img_raw.ndim == 2:
        bgr = cv2.cvtColor(img_raw, cv2.COLOR_GRAY2BGR)
        gray = img_raw
    elif img_raw.shape[2] == 4:
        bgr = img_raw[:, :, :3]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    else:
        bgr = img_raw[:, :, :3]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    mask_bin: Optional[np.ndarray] = None

    if mode == "alpha":
        if not _has_real_alpha(img_raw):
            return None
        mask_bin = np.where(img_raw[:, :, 3] > 127, 255, 0).astype(np.uint8)
    elif mode == "bg_diff":
        if bg_bgr is None:
            raise ValueError("--bg-image is required when --mask-mode=bg_diff")
        bg_use = bg_bgr
        if bg_use.shape[:2] != bgr.shape[:2]:
            bg_use = cv2.resize(bg_use, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_AREA)
        diff_bgr = cv2.absdiff(bgr, bg_use[:, :, :3])
        diff_gray = diff_bgr.max(axis=2).astype(np.uint8)
        _, raw_bin = cv2.threshold(diff_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask_bin = cv2.morphologyEx(raw_bin, cv2.MORPH_OPEN, _MORPH_KERNEL_3X3)
        mask_bin = cv2.morphologyEx(mask_bin, cv2.MORPH_CLOSE, _MORPH_KERNEL_3X3)
    elif mode == "otsu":
        mask_bin = _choose_otsu_polarity(gray)
    else:
        # auto: alpha -> bg_diff (if bg_bgr provided) -> otsu
        if _has_real_alpha(img_raw):
            mask_bin = np.where(img_raw[:, :, 3] > 127, 255, 0).astype(np.uint8)
        elif bg_bgr is not None:
            bg_use = bg_bgr
            if bg_use.shape[:2] != bgr.shape[:2]:
                bg_use = cv2.resize(bg_use, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_AREA)
            diff_bgr = cv2.absdiff(bgr, bg_use[:, :, :3])
            diff_gray = diff_bgr.max(axis=2).astype(np.uint8)
            _, raw_bin = cv2.threshold(diff_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            mask_bin = cv2.morphologyEx(raw_bin, cv2.MORPH_OPEN, _MORPH_KERNEL_3X3)
            mask_bin = cv2.morphologyEx(mask_bin, cv2.MORPH_CLOSE, _MORPH_KERNEL_3X3)
        else:
            mask_bin = _choose_otsu_polarity(gray)

    if mask_bin is None:
        return None
    return _crop_and_center_256(mask_bin, margin_px=margin_px, min_area=min_area, canvas_size=256)


def generate_morph_variants(
    mask_256: np.ndarray,
    *,
    min_area: int = 64,
) -> List[Tuple[str, np.ndarray]]:
    """Return original mask plus 3x3 eroded (1 iter) and 3x3 dilated (1 iter) variants."""
    variants: List[Tuple[str, np.ndarray]] = [("orig", mask_256)]
    eroded = cv2.erode(mask_256, _MORPH_KERNEL_3X3, iterations=1)
    if int((eroded > 127).sum()) >= int(min_area):
        variants.append(("erode", eroded))
    dilated = cv2.dilate(mask_256, _MORPH_KERNEL_3X3, iterations=1)
    if int((dilated > 127).sum()) >= int(min_area):
        variants.append(("dilate", dilated))
    return variants


def geo60_128_distance_matrix(
    descriptors: np.ndarray,
    *,
    lib_path: Optional[Path | str] = None,
) -> np.ndarray:
    """Compute exact pairwise 128 B Micro-VM distance matrix via native `libgeo60.so`."""
    n = int(descriptors.shape[0])
    if n == 0:
        return np.zeros((0, 0), dtype=np.int32)
    eng = get_geo60_engine(lib_path=lib_path)
    dmat, _ = eng.pairwise_matrix_128(descriptors, prune_mode=PruneMode.OFF)
    return dmat.astype(np.int32)


def _compute_quality_report(
    descriptors: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str],
    image_counts: Dict[str, int],
    *,
    lib_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    dmat = geo60_128_distance_matrix(descriptors, lib_path=lib_path)
    class_stats: List[Dict[str, Any]] = []
    for cid, cname in enumerate(class_names):
        idxs = np.where(labels == cid)[0]
        n_proto = int(idxs.size)
        if n_proto >= 2:
            sub = dmat[np.ix_(idxs, idxs)]
            triu = sub[np.triu_indices(n_proto, k=1)]
            intra_mean = float(triu.mean())
        else:
            intra_mean = 0.0
        class_stats.append({
            "class": str(cname),
            "images": int(image_counts.get(str(cname), 0)),
            "prototypes": n_proto,
            "intra_l1_mean": round(intra_mean, 1),
        })

    min_inter_l1: Optional[int] = None
    ambiguous_pairs: List[Dict[str, Any]] = []
    num_classes = len(class_names)
    for i in range(num_classes):
        idx_i = np.where(labels == i)[0]
        if idx_i.size == 0:
            continue
        for j in range(i + 1, num_classes):
            idx_j = np.where(labels == j)[0]
            if idx_j.size == 0:
                continue
            pair_min = int(dmat[np.ix_(idx_i, idx_j)].min())
            if min_inter_l1 is None or pair_min < min_inter_l1:
                min_inter_l1 = pair_min
            if pair_min < AMBIGUITY_L1_WARN_THRESH:
                ambiguous_pairs.append({
                    "class_a": str(class_names[i]),
                    "class_b": str(class_names[j]),
                    "min_l1": pair_min,
                })

    overlap_warnings: List[Dict[str, Any]] = []
    if min_inter_l1 is not None and min_inter_l1 > 0:
        for row in class_stats:
            if float(row["intra_l1_mean"]) >= float(min_inter_l1):
                overlap_warnings.append({
                    "class": str(row["class"]),
                    "intra_l1_mean": float(row["intra_l1_mean"]),
                    "min_inter_class_l1": int(min_inter_l1),
                })

    return {
        "class_stats": class_stats,
        "min_inter_class_l1": min_inter_l1,
        "ambiguous_pairs": ambiguous_pairs,
        "overlap_warnings": overlap_warnings,
    }


def _discover_class_images(input_dir: Path) -> List[Tuple[str, List[Path]]]:
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    classes: List[Tuple[str, List[Path]]] = []
    for sub in sorted(input_dir.iterdir(), key=lambda p: p.name):
        if not sub.is_dir() or sub.name.startswith("."):
            continue
        imgs = [
            f
            for f in sorted(sub.iterdir(), key=lambda p: p.name)
            if f.is_file() and not f.name.startswith(".") and f.suffix.lower() in SUPPORTED_IMAGE_EXTS
        ]
        if imgs:
            classes.append((sub.name, imgs))
    if not classes:
        raise ValueError(f"No class subdirectories with supported images found under {input_dir}")
    return classes


def build_bank(
    input_dir: Path | str,
    output_path: Path | str,
    *,
    geo60_plugin: Optional[str] = None,
    geo60_lib: Optional[Path | str] = None,
    encoder_fn: Optional[Geo60EncoderFn] = None,
    mask_mode: str = "auto",
    bg_image: Optional[Path | str] = None,
    morph_variants: bool = True,
    min_area: int = 64,
    quiet: bool = False,
) -> Dict[str, Any]:
    """
    Build a binary-compatible Geo60-128B `.npz` bank from class subdirectories.
    Uses bundled `libgeo60.so` by default when neither `encoder_fn` nor `geo60_plugin` is specified.
    """
    in_dir = Path(input_dir)
    out_path = Path(output_path)

    if encoder_fn is None:
        enc, provider_name = load_geo60_encoder(geo60_plugin, lib_path=geo60_lib)
        if is_tracking_only_provider(provider_name):
            raise FileNotFoundError(
                f"Could not load Geo60-128B encoder ({provider_name}); ensure libgeo60.so or --geo60-plugin is available"
            )
    else:
        enc = encoder_fn
        provider_name = "callable"

    bg_bgr: Optional[np.ndarray] = None
    if bg_image is not None:
        bg_p = Path(bg_image)
        if not bg_p.is_file():
            raise FileNotFoundError(f"Background image not found: {bg_p}")
        bg_bgr = cv2.imread(str(bg_p), cv2.IMREAD_COLOR)
        if bg_bgr is None:
            raise ValueError(f"Failed to decode background image: {bg_p}")

    class_entries = _discover_class_images(in_dir)
    class_names: List[str] = []
    descriptors_list: List[np.ndarray] = []
    labels_list: List[int] = []
    filenames_list: List[str] = []
    sources_list: List[str] = []
    image_counts: Dict[str, int] = {}
    skipped_images = 0

    for cname, img_paths in class_entries:
        valid_imgs = 0
        class_protos: List[Tuple[np.ndarray, str]] = []
        for img_path in img_paths:
            raw = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
            if raw is None:
                skipped_images += 1
                continue
            mask_256 = extract_object_mask(
                raw,
                mask_mode=mask_mode,
                bg_bgr=bg_bgr,
                min_area=min_area,
            )
            if mask_256 is None:
                skipped_images += 1
                continue

            valid_imgs += 1
            variants = generate_morph_variants(mask_256, min_area=min_area) if morph_variants else [("orig", mask_256)]
            for vtag, vmask in variants:
                vec = np.asarray(enc(vmask), dtype=np.uint8).ravel()
                if vec.shape != (GEO60_BYTECODE_LEN,):
                    raise ValueError(f"Encoder must return {GEO60_BYTECODE_LEN} bytes, got shape={vec.shape}")
                proto_name = f"{cname}_{img_path.stem}" if vtag == "orig" else f"{cname}_{img_path.stem}_{vtag}"
                class_protos.append((vec, proto_name))

        if class_protos:
            cid = len(class_names)
            class_names.append(cname)
            image_counts[cname] = valid_imgs
            for vec, pname in class_protos:
                descriptors_list.append(vec)
                labels_list.append(cid)
                filenames_list.append(pname)
                sources_list.append(f"build_bank:{mask_mode}")

    if not descriptors_list:
        raise RuntimeError(f"No valid object masks (>= {min_area} px) extracted from {in_dir}")

    descriptors = np.ascontiguousarray(np.vstack(descriptors_list), dtype=np.uint8)
    labels = np.asarray(labels_list, dtype=np.int32)
    class_names_arr = np.asarray(class_names, dtype=str)
    filenames_arr = np.asarray(filenames_list, dtype=str)
    sources_arr = np.asarray(sources_list, dtype=str)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_path),
        descriptors=descriptors,
        labels=labels,
        class_names=class_names_arr,
        filenames=filenames_arr,
        sources=sources_arr,
    )

    disk_kib = out_path.stat().st_size / 1024.0
    quality = _compute_quality_report(descriptors, labels, class_names, image_counts, lib_path=geo60_lib)
    summary: Dict[str, Any] = {
        "output_path": str(out_path),
        "provider": provider_name,
        "num_classes": len(class_names),
        "num_prototypes": int(descriptors.shape[0]),
        "skipped_images": skipped_images,
        "disk_kib": round(disk_kib, 2),
        **quality,
    }

    if not quiet:
        print(f"[build_bank] Compiled {summary['num_prototypes']} prototypes across {summary['num_classes']} classes")
        print(f"  {'Class':<22s} | {'Images':>6s} | {'Protos':>6s} | {'Intra-L1 Disp':>13s}")
        print(f"  {'-' * 22}-+-{'-' * 6}-+-{'-' * 6}-+-{'-' * 13}")
        for row in quality["class_stats"]:
            print(
                f"  {row['class']:<22s} | {row['images']:>6d} | {row['prototypes']:>6d} | {row['intra_l1_mean']:>13.1f}"
            )
        if quality["min_inter_class_l1"] is not None:
            print(f"  Min inter-class L1 : {quality['min_inter_class_l1']}")
        for amb in quality["ambiguous_pairs"]:
            print(
                f"  [WARN] Ambiguous silhouettes: '{amb['class_a']}' vs '{amb['class_b']}' "
                f"have min inter-class L1 = {amb['min_l1']} (< {AMBIGUITY_L1_WARN_THRESH})"
            )
        for ov in quality["overlap_warnings"]:
            print(
                f"  [WARN] High intra-class dispersion in '{ov['class']}': "
                f"intra_l1_mean={ov['intra_l1_mean']:.1f} >= min_inter_class_l1={ov['min_inter_class_l1']}. "
                "Possible mixed geometries/SKUs in one folder or imperfect silhouette crop "
                "(e.g. light object on light background with otsu). "
                "Separate into one folder per SKU or use --mask-mode bg_diff / --mask-mode alpha."
            )
        if skipped_images > 0:
            print(f"  Skipped images     : {skipped_images} (below min_area={min_area} or unreadable)")
        print(f"  Output bank size   : {disk_kib:.2f} KiB -> {out_path.name}")

    return summary


# Backwards-compatible alias
build_bank_from_dir = build_bank


def run_cli(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m optic_nerve.build_bank",
        description="Build a custom Geo60-128B descriptor bank (.npz) from class-organized image folders.",
    )
    parser.add_argument("--input-dir", required=True, help="Root folder containing one subfolder per class")
    parser.add_argument("--output", required=True, help="Destination .npz descriptor bank path")
    parser.add_argument(
        "--geo60-lib",
        default=None,
        help="Optional path to libgeo60.so (defaults to GEO60_LIB_PATH or bundled binary)",
    )
    parser.add_argument(
        "--geo60-plugin",
        default=None,
        help="Optional custom 128B encoder plugin spec ('module:fn' or '/path/to/plugin.py:fn')",
    )
    parser.add_argument(
        "--mask-mode",
        choices=("auto", "alpha", "otsu", "bg_diff"),
        default="auto",
        help="Foreground mask extraction mode (default: auto)",
    )
    parser.add_argument("--bg-image", default=None, help="Optional empty background reference image for bg_diff/auto")
    parser.add_argument(
        "--morph-variants",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Encode original + 3x3 eroded + 3x3 dilated variants per mask (default: enabled)",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=64,
        help="Minimum active foreground pixel count to accept a crop (default: 64)",
    )
    args = parser.parse_args(argv)

    build_bank(
        input_dir=args.input_dir,
        output_path=args.output,
        geo60_plugin=args.geo60_plugin,
        geo60_lib=args.geo60_lib,
        mask_mode=args.mask_mode,
        bg_image=args.bg_image,
        morph_variants=bool(args.morph_variants),
        min_area=int(args.min_area),
        quiet=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli())
