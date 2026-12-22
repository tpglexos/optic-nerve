"""
Inline Automated Optical Inspection (AOI) quality-control module over `bank="aoi"`.

Uses single-pass `Geo60.eval_unified(roi_mask, bank="aoi")` (`72` prototypes across `6`
industrial SKUs in `aoi_master.g60b`) with strict manufacturing defect auditing:
  - `PASS`             : verified SKU identity and all topological/surface/contour metrics nominal
  - `DEFECT_TOPOLOGY`  : hole count mismatch (clogged bore or anomalous extra through-pore)
  - `DEFECT_SURFACE`   : edge burr, micro-burr, serration, or roughness spike (`hf_spike_energy_q8` / `turning_excess_q8`)
  - `DEFECT_CONTOUR`   : chipped corner, localized notch, warp/bend (`dist_l1`, `structural_dist`, `hull_solidity_q8`)
  - `UNKNOWN_SKU`      : OOD part outside catalog, low margin, empty ROI, or wrong SKU on fixed line
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ._geo60_ffi import Geo60, Geo60EvalResult

VERDICT_PASS = "PASS"
VERDICT_DEFECT_TOPOLOGY = "DEFECT_TOPOLOGY"
VERDICT_DEFECT_SURFACE = "DEFECT_SURFACE"
VERDICT_DEFECT_CONTOUR = "DEFECT_CONTOUR"
VERDICT_UNKNOWN_SKU = "UNKNOWN_SKU"

ALL_VERDICTS = (
    VERDICT_PASS,
    VERDICT_DEFECT_TOPOLOGY,
    VERDICT_DEFECT_SURFACE,
    VERDICT_DEFECT_CONTOUR,
    VERDICT_UNKNOWN_SKU,
)

# Canonical SKU names matching `aoi_master.g60b` (`class_id 1..6`)
AOI_SKU_NAMES: Dict[int, str] = {
    1: "bracket_2hole",
    2: "notched_washer",
    3: "connector_fork",
    4: "extruded_t_profile",
    5: "hinge_plate",
    6: "cam_gear",
}


@dataclass(frozen=True)
class SkuReferenceProfile:
    """Calibrated nominal tolerance envelope for a single industrial SKU."""

    sku_id: int
    name: str
    expected_holes: Optional[int]
    max_dist_l1: int
    max_structural_dist: int
    max_hf_spike_q8: int
    max_turning_excess_q8: int
    nominal_solidity_q8: int
    solidity_tol_q8: int


DEFAULT_AOI_SKU_PROFILES: Dict[int, SkuReferenceProfile] = {
    1: SkuReferenceProfile(
        sku_id=1,
        name="bracket_2hole",
        expected_holes=2,
        max_dist_l1=135,
        max_structural_dist=148,
        max_hf_spike_q8=18,
        max_turning_excess_q8=4400,
        nominal_solidity_q8=178,
        solidity_tol_q8=14,
    ),
    2: SkuReferenceProfile(
        sku_id=2,
        name="notched_washer",
        expected_holes=1,
        max_dist_l1=92,
        max_structural_dist=105,
        max_hf_spike_q8=40,
        max_turning_excess_q8=2450,
        nominal_solidity_q8=206,
        solidity_tol_q8=12,
    ),
    3: SkuReferenceProfile(
        sku_id=3,
        name="connector_fork",
        expected_holes=0,
        max_dist_l1=138,
        max_structural_dist=142,
        max_hf_spike_q8=18,
        max_turning_excess_q8=2650,
        nominal_solidity_q8=173,
        solidity_tol_q8=14,
    ),
    4: SkuReferenceProfile(
        sku_id=4,
        name="extruded_t_profile",
        expected_holes=1,
        max_dist_l1=114,
        max_structural_dist=122,
        max_hf_spike_q8=18,
        max_turning_excess_q8=2650,
        nominal_solidity_q8=177,
        solidity_tol_q8=14,
    ),
    5: SkuReferenceProfile(
        sku_id=5,
        name="hinge_plate",
        expected_holes=3,
        max_dist_l1=108,
        max_structural_dist=112,
        max_hf_spike_q8=16,
        max_turning_excess_q8=1750,
        nominal_solidity_q8=224,
        solidity_tol_q8=14,
    ),
    6: SkuReferenceProfile(
        sku_id=6,
        name="cam_gear",
        expected_holes=1,
        max_dist_l1=98,
        max_structural_dist=102,
        max_hf_spike_q8=12,
        max_turning_excess_q8=1300,
        nominal_solidity_q8=183,
        solidity_tol_q8=12,
    ),
}


@dataclass
class InspectionThresholds:
    """Global OOD/identity gates and per-SKU defect audit envelopes."""

    max_unknown_dist_l1: int = 780
    min_margin_1_2: float = 0.25
    min_roi_area: int = 64
    default_max_dist_l1: int = 135
    default_max_structural_dist: int = 148
    default_max_hf_spike_q8: int = 20
    default_max_turning_excess_q8: int = 3000
    default_solidity_tol_q8: int = 16
    sku_profiles: Dict[int, SkuReferenceProfile] = field(
        default_factory=lambda: dict(DEFAULT_AOI_SKU_PROFILES)
    )

    def profile_for(self, sku_id: int) -> SkuReferenceProfile:
        prof = self.sku_profiles.get(sku_id)
        if prof is not None:
            return prof
        return SkuReferenceProfile(
            sku_id=sku_id,
            name=AOI_SKU_NAMES.get(sku_id, f"sku_{sku_id}"),
            expected_holes=None,
            max_dist_l1=self.default_max_dist_l1,
            max_structural_dist=self.default_max_structural_dist,
            max_hf_spike_q8=self.default_max_hf_spike_q8,
            max_turning_excess_q8=self.default_max_turning_excess_q8,
            nominal_solidity_q8=192,
            solidity_tol_q8=self.default_solidity_tol_q8,
        )


@dataclass
class InspectionReport:
    """Structured inline inspection verdict for a single part ROI."""

    verdict: str
    sku_id: int
    proto_id: int
    dist_l1: int
    margin_1_2: float
    structural_dist: int
    defect_score_q8: int
    reasons: List[str]
    latency_us: float
    hole_count: int = 0
    hf_spike_energy_q8: int = 0
    turning_excess_q8: int = 0
    hull_solidity_q8: int = 0
    perim_hull_ratio_q8: int = 256

    @property
    def passed(self) -> bool:
        return self.verdict == VERDICT_PASS

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verdict": self.verdict,
            "sku_id": self.sku_id,
            "proto_id": self.proto_id,
            "dist_l1": self.dist_l1,
            "margin_1_2": round(self.margin_1_2, 4),
            "structural_dist": self.structural_dist,
            "defect_score_q8": self.defect_score_q8,
            "reasons": list(self.reasons),
            "latency_us": round(self.latency_us, 2),
            "hole_count": self.hole_count,
            "hf_spike_energy_q8": self.hf_spike_energy_q8,
            "turning_excess_q8": self.turning_excess_q8,
            "hull_solidity_q8": self.hull_solidity_q8,
            "perim_hull_ratio_q8": self.perim_hull_ratio_q8,
        }


class InlineInspector:
    """Deterministic inline AOI quality-control inspector backed by `eval_unified(..., bank='aoi')`."""

    def __init__(
        self,
        thresholds: Optional[InspectionThresholds] = None,
        geo60: Optional[Geo60] = None,
        lib_path: Optional[str | Path] = None,
        bank: str = "aoi",
    ) -> None:
        self.thresholds = thresholds if thresholds is not None else InspectionThresholds()
        self.geo60 = geo60 if geo60 is not None else Geo60(lib_path=lib_path)
        self.bank = bank
        if bank not in self.geo60.available_banks():
            raise RuntimeError(
                f"Required bank {bank!r} not compiled into {self.geo60.lib_path}; "
                f"available={self.geo60.available_banks()}"
            )

    def _audit_eval_result(
        self,
        res: Geo60EvalResult,
        expected_sku: Optional[int],
        latency_us: float,
    ) -> InspectionReport:
        th = self.thresholds
        sku_id = int(res.top1_class_id)
        proto_id = int(res.top1_proto_id)
        dist_l1 = int(res.dist_l1)
        margin_1_2 = float(res.margin_1_2) / 4096.0
        structural_dist = int(res.structural_dist)
        hole_count = int(res.hole_count)
        hf_spike = int(res.hf_spike_energy_q8)
        turning_excess = int(res.turning_excess_q8)
        hull_solidity = int(res.hull_solidity_q8)
        perim_hull = int(res.perim_hull_ratio_q8)
        raw_area = int(res.raw_area)

        # 1. Empty / degenerate ROI or OOD / low-margin SKU identity gate
        unknown_reasons: List[str] = []
        if raw_area < th.min_roi_area:
            unknown_reasons.append(f"roi_area_too_small:area={raw_area}<{th.min_roi_area}")
        if sku_id == 0:
            unknown_reasons.append("no_sku_match")
        if dist_l1 > th.max_unknown_dist_l1:
            unknown_reasons.append(f"dist_l1_ood:{dist_l1}>{th.max_unknown_dist_l1}")
        if margin_1_2 < th.min_margin_1_2:
            unknown_reasons.append(f"low_margin:{margin_1_2:.3f}<{th.min_margin_1_2:.3f}")
        if expected_sku is not None and sku_id != expected_sku:
            unknown_reasons.append(f"wrong_sku_on_line:detected={sku_id},expected={expected_sku}")

        if unknown_reasons:
            score_q8 = min(
                65535,
                256
                + max(0, dist_l1 - th.max_unknown_dist_l1)
                + int(max(0.0, th.min_margin_1_2 - margin_1_2) * 512.0),
            )
            return InspectionReport(
                verdict=VERDICT_UNKNOWN_SKU,
                sku_id=sku_id,
                proto_id=proto_id,
                dist_l1=dist_l1,
                margin_1_2=margin_1_2,
                structural_dist=structural_dist,
                defect_score_q8=score_q8,
                reasons=unknown_reasons,
                latency_us=latency_us,
                hole_count=hole_count,
                hf_spike_energy_q8=hf_spike,
                turning_excess_q8=turning_excess,
                hull_solidity_q8=hull_solidity,
                perim_hull_ratio_q8=perim_hull,
            )

        # 2. Strict per-SKU defect audit (topology -> surface -> contour)
        prof = th.profile_for(sku_id)
        topo_reasons: List[str] = []
        surf_reasons: List[str] = []
        cont_reasons: List[str] = []
        severity_q8 = 0

        # A. Topology: missing/obstructed bore or anomalous extra through-pore
        if prof.expected_holes is not None and hole_count != prof.expected_holes:
            diff = abs(hole_count - prof.expected_holes)
            topo_reasons.append(f"hole_count_mismatch:got={hole_count},expected={prof.expected_holes}")
            severity_q8 += 256 * diff

        # B. Surface / edge roughness: burrs, micro-burrs, serration, chipping spikes
        if hf_spike > prof.max_hf_spike_q8:
            excess = hf_spike - prof.max_hf_spike_q8
            surf_reasons.append(f"hf_spike_excess:{hf_spike}>{prof.max_hf_spike_q8}")
            severity_q8 += 128 + min(1024, excess * 8)
        if turning_excess > prof.max_turning_excess_q8:
            excess = turning_excess - prof.max_turning_excess_q8
            surf_reasons.append(f"turning_excess:{turning_excess}>{prof.max_turning_excess_q8}")
            severity_q8 += 128 + min(1024, excess // 4)

        # C. Contour / global geometry: chipped corner, localized notch, warp/bend
        if dist_l1 > prof.max_dist_l1:
            excess = dist_l1 - prof.max_dist_l1
            cont_reasons.append(f"dist_l1_excess:{dist_l1}>{prof.max_dist_l1}")
            severity_q8 += 128 + min(2048, excess * 4)
        if structural_dist > prof.max_structural_dist:
            excess = structural_dist - prof.max_structural_dist
            cont_reasons.append(f"structural_dist_excess:{structural_dist}>{prof.max_structural_dist}")
            severity_q8 += 128 + min(1024, excess * 6)
        sol_diff = abs(hull_solidity - prof.nominal_solidity_q8)
        if sol_diff > prof.solidity_tol_q8:
            cont_reasons.append(
                f"solidity_deviation:got={hull_solidity},nominal={prof.nominal_solidity_q8}+/-{prof.solidity_tol_q8}"
            )
            severity_q8 += 128 + min(1024, (sol_diff - prof.solidity_tol_q8) * 16)

        all_reasons = topo_reasons + surf_reasons + cont_reasons
        if topo_reasons:
            verdict = VERDICT_DEFECT_TOPOLOGY
        elif surf_reasons:
            verdict = VERDICT_DEFECT_SURFACE
        elif cont_reasons:
            verdict = VERDICT_DEFECT_CONTOUR
        else:
            verdict = VERDICT_PASS
            # Nominal margin score in [0..255] reflecting proximity to tolerance boundary
            severity_q8 = min(255, int(round((dist_l1 / max(1, prof.max_dist_l1)) * 200.0)))

        return InspectionReport(
            verdict=verdict,
            sku_id=sku_id,
            proto_id=proto_id,
            dist_l1=dist_l1,
            margin_1_2=margin_1_2,
            structural_dist=structural_dist,
            defect_score_q8=min(65535, severity_q8),
            reasons=all_reasons,
            latency_us=latency_us,
            hole_count=hole_count,
            hf_spike_energy_q8=hf_spike,
            turning_excess_q8=turning_excess,
            hull_solidity_q8=hull_solidity,
            perim_hull_ratio_q8=perim_hull,
        )

    def inspect_roi(
        self,
        roi_mask: np.ndarray,
        expected_sku: Optional[int] = None,
    ) -> InspectionReport:
        """Inspect a single 2D binary ROI mask (`> 0` foreground) against `bank='aoi'`."""
        t0 = time.perf_counter()
        if roi_mask is None:
            return InspectionReport(
                verdict=VERDICT_UNKNOWN_SKU,
                sku_id=0,
                proto_id=0,
                dist_l1=65535,
                margin_1_2=0.0,
                structural_dist=1000,
                defect_score_q8=65535,
                reasons=["null_roi_mask"],
                latency_us=(time.perf_counter() - t0) * 1e6,
            )

        arr = np.ascontiguousarray(roi_mask, dtype=np.uint8)
        if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
            return InspectionReport(
                verdict=VERDICT_UNKNOWN_SKU,
                sku_id=0,
                proto_id=0,
                dist_l1=65535,
                margin_1_2=0.0,
                structural_dist=1000,
                defect_score_q8=65535,
                reasons=[f"invalid_roi_shape:{arr.shape}"],
                latency_us=(time.perf_counter() - t0) * 1e6,
            )

        res, _ = self.geo60.eval_unified(arr, bank=self.bank)
        latency_us = (time.perf_counter() - t0) * 1e6
        return self._audit_eval_result(res, expected_sku=expected_sku, latency_us=latency_us)

    def inspect_batch(
        self,
        rois: Sequence[np.ndarray],
        expected_sku: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Inspect a batch of ROI masks and return yield, defect breakdown, and latency percentiles."""
        reports: List[InspectionReport] = []
        breakdown: Dict[str, int] = {v: 0 for v in ALL_VERDICTS}
        latencies: List[float] = []

        for roi in rois:
            rep = self.inspect_roi(roi, expected_sku=expected_sku)
            reports.append(rep)
            breakdown[rep.verdict] = breakdown.get(rep.verdict, 0) + 1
            latencies.append(rep.latency_us)

        total = len(reports)
        passed = breakdown[VERDICT_PASS]
        rejected = total - passed
        yield_pct = (100.0 * passed / total) if total > 0 else 0.0

        if latencies:
            lat_arr = np.asarray(latencies, dtype=np.float64)
            p50_us = float(np.percentile(lat_arr, 50))
            p95_us = float(np.percentile(lat_arr, 95))
        else:
            p50_us = 0.0
            p95_us = 0.0

        return {
            "total": total,
            "passed": passed,
            "rejected": rejected,
            "yield_pct": round(yield_pct, 2),
            "defect_breakdown": breakdown,
            "p50_us": round(p50_us, 2),
            "p95_us": round(p95_us, 2),
            "reports": reports,
        }
