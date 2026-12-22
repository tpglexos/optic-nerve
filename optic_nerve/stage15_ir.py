#!/usr/bin/env python3
"""
optic_nerve.stage15_ir — Fast Monochrome / IR-Safe Stage 1.5 Semantic Arbiter (< 0.5 ms p50).

Zero RGB/HSV/Lab dependencies and zero external imports beyond `cv2` + `numpy`:
  1. `polarity_balance`: Otsu dark_mass vs. light_mass balance.
  2. `scharr_coherence`: Scharr 2x2 structure-tensor anisotropy/coherence.
  3. `bilateral_symmetry`: L-R binary silhouette symmetry IoU.
  4. `laplacian_var`: internal sharpness variance.
  5. Optional `periodic_autocorr` (`enable_autocorr=False` by default).

Classifies ROI candidates into 5 generic scene/artifact categories:
  - `HUMAN_SILHOUETTE`
  - `SHADOW_OR_GLARE`
  - `LIGHT_TRANSITION`
  - `STATIC_ARTIFACT`
  - `AMBIGUOUS_MOTION` (replaces legacy `UNUSUAL_PATTERN` to decouple motion shape from statistical novelty)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

SEMANTIC_CATEGORIES = frozenset({
    "HUMAN_SILHOUETTE",
    "SHADOW_OR_GLARE",
    "LIGHT_TRANSITION",
    "STATIC_ARTIFACT",
    "AMBIGUOUS_MOTION",
    "UNVERIFIED_MOTION",
})

LEGACY_CATEGORY_MAP: Dict[str, str] = {
    "UNUSUAL_PATTERN": "AMBIGUOUS_MOTION",
}


@dataclass(frozen=True)
class IrBitmapFeatures:
    """Monochrome/IR-safe bitmap features extracted from an ROI crop."""
    polarity_balance: float
    scharr_coherence: float
    bilateral_symmetry: float
    laplacian_var: float
    periodic_autocorr: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        return {
            "polarity_balance": self.polarity_balance,
            "scharr_coherence": self.scharr_coherence,
            "bilateral_symmetry": self.bilateral_symmetry,
            "laplacian_var": self.laplacian_var,
            "periodic_autocorr": self.periodic_autocorr,
        }


@dataclass(frozen=True)
class Stage15SemanticResult:
    """Generic scene-level Stage 1.5 classification output."""
    semantic_category: str
    features: IrBitmapFeatures
    reason_code: str
    confidence: float


def extract_ir_bitmap_features(
    gray_crop: np.ndarray,
    mask_u8: Optional[np.ndarray] = None,
    *,
    max_side: int = 96,
    enable_autocorr: bool = False,
) -> IrBitmapFeatures:
    """
    Extract 4 fast monochrome/IR-safe features from an ROI crop (`< 0.5 ms` p50 without autocorr).
    Accepts 2D grayscale or 3-channel BGR (converted to grayscale internally).
    """
    if gray_crop is None or gray_crop.size == 0:
        return IrBitmapFeatures(0.0, 0.0, 0.0, 0.0, 0.0)

    g_in = cv2.cvtColor(gray_crop, cv2.COLOR_BGR2GRAY) if gray_crop.ndim == 3 else gray_crop
    h, w = g_in.shape[:2]
    if h < 4 or w < 4:
        return IrBitmapFeatures(0.0, 0.0, 0.0, 0.0, 0.0)

    if max(h, w) > max_side:
        sc = float(max_side) / float(max(h, w))
        nw, nh = max(8, int(round(w * sc))), max(8, int(round(h * sc)))
        g = cv2.resize(g_in, (nw, nh), interpolation=cv2.INTER_AREA)
        m = (
            cv2.resize(mask_u8, (nw, nh), interpolation=cv2.INTER_NEAREST)
            if mask_u8 is not None and mask_u8.size > 0
            else None
        )
    else:
        g = g_in
        m = mask_u8 if (mask_u8 is not None and mask_u8.shape[:2] == (h, w)) else None

    # 1. polarity_balance (Otsu dark_mass vs light_mass)
    thr, bw_otsu = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    med = float(np.median(g))
    light_cnt = int(np.count_nonzero(g > max(thr, med)))
    dark_cnt = int(np.count_nonzero(g <= min(thr, med)))
    polarity_balance = abs(light_cnt - dark_cnt) / float(max(1, light_cnt + dark_cnt))

    # 2. scharr_coherence (2x2 structure tensor anisotropy)
    gx = cv2.Scharr(g, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(g, cv2.CV_32F, 0, 1)
    mag2 = gx * gx + gy * gy
    valid = mag2 >= 225.0
    if int(np.count_nonzero(valid)) >= 10:
        gxv = gx[valid]
        gyv = gy[valid]
        jxx = float(np.mean(gxv * gxv))
        jyy = float(np.mean(gyv * gyv))
        jxy = float(np.mean(gxv * gyv))
        tr = jxx + jyy
        det_term = math.sqrt(max(0.0, (jxx - jyy) ** 2 + 4.0 * jxy * jxy))
        scharr_coherence = (det_term / max(1e-6, tr)) ** 2
    else:
        scharr_coherence = 0.0

    # 3. bilateral_symmetry (L-R flip IoU on binary mask)
    mb = (m > 0) if m is not None else (bw_otsu > 0)
    if int(np.count_nonzero(mb)) >= 10:
        flipped = np.fliplr(mb)
        inter = int(np.count_nonzero(mb & flipped))
        union = int(np.count_nonzero(mb | flipped))
        bilateral_symmetry = float(inter) / float(max(1, union))
    else:
        bilateral_symmetry = 0.0

    # 4. laplacian_var (internal sharpness)
    lap_var = float(cv2.Laplacian(g, cv2.CV_32F).var())

    # 5. Optional lightweight periodic autocorrelation (lag 8/16/32)
    max_ac = 0.0
    if enable_autocorr:
        gf = g.astype(np.float32)
        gh, gw = gf.shape
        for step in (8, 16, 32):
            if gw > step + 4:
                a, b = gf[:, :-step], gf[:, step:]
                sa, sb = float(np.std(a)), float(np.std(b))
                if sa > 1.0 and sb > 1.0:
                    c = float(np.mean((a - np.mean(a)) * (b - np.mean(b))) / (sa * sb))
                    if c > max_ac:
                        max_ac = c
            if gh > step + 4:
                a, b = gf[:-step, :], gf[step:, :]
                sa, sb = float(np.std(a)), float(np.std(b))
                if sa > 1.0 and sb > 1.0:
                    c = float(np.mean((a - np.mean(a)) * (b - np.mean(b))) / (sa * sb))
                    if c > max_ac:
                        max_ac = c

    return IrBitmapFeatures(
        polarity_balance=round(polarity_balance, 3),
        scharr_coherence=round(scharr_coherence, 3),
        bilateral_symmetry=round(bilateral_symmetry, 3),
        laplacian_var=round(lap_var, 1),
        periodic_autocorr=round(max_ac, 3),
    )


def _extract_geo_scalars(geo_eval: Any) -> Tuple[int, int, float, float, float]:
    """Read (dist_l1, structural_dist, margin_1_2, hw_ratio, fill_ratio) from dict or object."""
    if isinstance(geo_eval, dict):
        d1 = int(geo_eval.get("dist_l1", geo_eval.get("d_top1", 9999)))
        sdist = int(geo_eval.get("structural_dist", 300))
        margin = float(geo_eval.get("margin_1_2", 0.0))
        hw = float(geo_eval.get("hw_ratio", 1.0))
        fill = float(geo_eval.get("fill_ratio", 0.5))
        return d1, sdist, margin, hw, fill

    d1 = int(getattr(geo_eval, "dist_l1", 9999))
    sdist = int(getattr(geo_eval, "structural_dist", 300))
    raw_m = getattr(geo_eval, "margin_1_2", 0.0)
    margin = float(raw_m) / 4096.0 if isinstance(raw_m, int) and raw_m > 1 else float(raw_m)
    hw = float(getattr(geo_eval, "hw_ratio", 1.0))
    bbox = getattr(geo_eval, "bbox", None)
    area = int(getattr(geo_eval, "area", getattr(geo_eval, "raw_area", 0)))
    if bbox is not None and len(bbox) == 4 and area > 0:
        fill = float(area) / max(1.0, float(int(bbox[2]) * int(bbox[3])))
    else:
        fill = 0.5
    return d1, sdist, margin, hw, fill


def classify_stage15_semantic(
    geo_eval: Any,
    ir_features: IrBitmapFeatures,
    *,
    hits: int = 5,
    hw_ratio: Optional[float] = None,
    fill_ratio: Optional[float] = None,
    is_light_transition: bool = False,
) -> Stage15SemanticResult:
    """
    Combine `Geo60EvalResult` / `NightRoiEval` geometry with monochrome `IrBitmapFeatures`
    into one of the 5 generic scene/artifact semantic categories.
    """
    d1, sdist, _margin, g_hw, g_fill = _extract_geo_scalars(geo_eval)
    hw = float(hw_ratio) if hw_ratio is not None else g_hw
    fill = float(fill_ratio) if fill_ratio is not None else g_fill

    pol = ir_features.polarity_balance
    coh = ir_features.scharr_coherence
    sym = ir_features.bilateral_symmetry
    lap = ir_features.laplacian_var
    ac = ir_features.periodic_autocorr

    # 1. Explicit global light/IR transition or ephemeral high-polarity flash
    if is_light_transition or (hits <= 2 and pol >= 0.65):
        return Stage15SemanticResult(
            semantic_category="LIGHT_TRANSITION",
            features=ir_features,
            reason_code="GLOBAL_OR_POLARITY_FLASH",
            confidence=0.88,
        )

    # 2. Ephemeral flicker, flat horizontal glare, or very low-contrast shadow
    if hits <= 2 or hw < 0.60 or fill < 0.20:
        return Stage15SemanticResult(
            semantic_category="SHADOW_OR_GLARE",
            features=ir_features,
            reason_code="EPHEMERAL_OR_FLAT_GLARE",
            confidence=0.85,
        )
    if lap < 18.0 and d1 >= 800:
        return Stage15SemanticResult(
            semantic_category="SHADOW_OR_GLARE",
            features=ir_features,
            reason_code="LOW_CONTRAST_SHADOW",
            confidence=0.82,
        )

    # 3. High-coherence straight structural edge or periodic static fixture (doorframe / railing / box)
    if (coh >= 0.65 and sdist > 240) or (ac >= 0.72 and sdist > 220):
        return Stage15SemanticResult(
            semantic_category="STATIC_ARTIFACT",
            features=ir_features,
            reason_code="HIGH_COHERENCE_STATIC_EDGE",
            confidence=0.82,
        )
    if coh >= 0.65 and sym < 0.25 and d1 >= 750:
        return Stage15SemanticResult(
            semantic_category="STATIC_ARTIFACT",
            features=ir_features,
            reason_code="ASYMMETRIC_STATIC_EDGE",
            confidence=0.82,
        )
    if d1 >= 780 and coh >= 0.55 and fill >= 0.75:
        return Stage15SemanticResult(
            semantic_category="STATIC_ARTIFACT",
            features=ir_features,
            reason_code="RECTANGULAR_EDGE_HIGH_DIST",
            confidence=0.80,
        )

    # 4. Strong Geo60 upright silhouette or coherent organic human form (hard ceiling d1 < 900)
    if d1 < 640 and sdist <= 260 and hw >= 0.75 and lap >= 25.0:
        return Stage15SemanticResult(
            semantic_category="HUMAN_SILHOUETTE",
            features=ir_features,
            reason_code="GEO60_STRONG_UPRIGHT",
            confidence=0.88,
        )
    if d1 < 780 and sdist <= 280 and hw >= 0.85 and sym >= 0.30 and lap >= 35.0 and coh < 0.65:
        return Stage15SemanticResult(
            semantic_category="HUMAN_SILHOUETTE",
            features=ir_features,
            reason_code="HYBRID_COHERENT_UPRIGHT",
            confidence=0.80,
        )
    if d1 < 900 and sdist <= 320 and hw >= 1.0 and sym >= 0.45 and lap >= 120.0 and coh < 0.50:
        return Stage15SemanticResult(
            semantic_category="HUMAN_SILHOUETTE",
            features=ir_features,
            reason_code="ORGANIC_SHARP_UPRIGHT",
            confidence=0.76,
        )

    # 5. Persistent sharp non-canonical motion (e.g. partial/cropped silhouette, moving door, carried object)
    if hits >= 5 and lap >= 80.0 and fill >= 0.30 and sdist <= 400 and d1 < 1150:
        return Stage15SemanticResult(
            semantic_category="AMBIGUOUS_MOTION",
            features=ir_features,
            reason_code="PERSISTENT_SHARP_AMBIGUOUS",
            confidence=0.65,
        )

    return Stage15SemanticResult(
        semantic_category="SHADOW_OR_GLARE",
        features=ir_features,
        reason_code="DIFFUSE_LOW_SIGNAL_SHADOW",
        confidence=0.75,
    )
