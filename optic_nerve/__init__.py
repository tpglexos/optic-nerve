"""Optic Nerve — Pure-CPU Integer Visual Perception & Temporal Tracking powered by Geo60 128B AVX2."""
import importlib
from typing import Any

from optic_nerve._core.cue_consensus import (
    FOCUS_PRESETS,
    CueLanes,
    FocusPolicy,
    TemporalBackgroundModel,
    compute_consensus_contrast,
    extract_cue_lanes,
    fuse_consensus,
    suggest_focus_policy,
)
from optic_nerve._core.fast_retina import FastCandidate, extract_fast_candidates
from optic_nerve._geo60_ffi import (
    GEO60_BYTECODE_ALIGN,
    GEO60_BYTECODE_LEN,
    PRUNED_DISTANCE,
    AlignedBank,
    Geo60,
    Geo60EvalResult,
    PruneMode,
)
from optic_nerve.event_emitter import DEFAULT_CAMERA_ID, SCHEMA_VERSION, EventEmitter
from optic_nerve.geo60_adapter import (
    DEFAULT_CONFIDENCE_DIST_SCALE,
    DEFAULT_MAX_TOPK_ENTROPY,
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_PRUNE_MODE,
    DEFAULT_TOPK_ENTROPY_TAU,
    DIST_LOW_SIGNAL_MIN,
    TRACKING_ONLY_MODE,
    UNCLASSIFIED_LABEL,
    UNKNOWN_LABEL,
    Geo60_128Index,
    Geo60Index,
    compute_topk_shannon_entropy,
    dist_l1_to_confidence,
    get_geo60_engine,
    is_tracking_only_provider,
    load_geo60_encoder,
    parse_prune_mode,
)
from optic_nerve.hud_renderer import HUD_HEIGHT, HUD_WIDTH, TelemetryHUDRenderer
from optic_nerve.outdoor_guard import OutdoorMotionGuard, bg_lr_to_motion_shift
from optic_nerve.slm_cortex import OllamaSLMCortex
from optic_nerve.temporal_tracker import (
    DEFAULT_HFOV_DEG,
    ENTROPY_SPIKE_ENTER,
    ENTROPY_SPIKE_EXIT,
    TemporalTracker,
    TrackState,
    compute_label_shannon_entropy,
    project_bbox_to_ray,
)

__version__ = "1.1.0"

__all__ = [
    "__version__",
    "SCHEMA_VERSION",
    "GEO60_BYTECODE_LEN",
    "GEO60_BYTECODE_ALIGN",
    "PRUNED_DISTANCE",
    "TRACKING_ONLY_MODE",
    "UNCLASSIFIED_LABEL",
    "UNKNOWN_LABEL",
    "DEFAULT_MIN_CONFIDENCE",
    "DEFAULT_MAX_TOPK_ENTROPY",
    "DEFAULT_CONFIDENCE_DIST_SCALE",
    "DEFAULT_TOPK_ENTROPY_TAU",
    "DIST_LOW_SIGNAL_MIN",
    "DEFAULT_PRUNE_MODE",
    "DEFAULT_CAMERA_ID",
    "DEFAULT_HFOV_DEG",
    "ENTROPY_SPIKE_ENTER",
    "ENTROPY_SPIKE_EXIT",
    "AlignedBank",
    "Geo60",
    "Geo60EvalResult",
    "PruneMode",
    "EventEmitter",
    "build_bank",
    "build_bank_from_dir",
    "extract_object_mask",
    "FOCUS_PRESETS",
    "FocusPolicy",
    "CueLanes",
    "TemporalBackgroundModel",
    "extract_cue_lanes",
    "fuse_consensus",
    "suggest_focus_policy",
    "compute_consensus_contrast",
    "FastCandidate",
    "extract_fast_candidates",
    "Geo60_128Index",
    "Geo60Index",
    "get_geo60_engine",
    "parse_prune_mode",
    "compute_topk_shannon_entropy",
    "dist_l1_to_confidence",
    "compute_label_shannon_entropy",
    "project_bbox_to_ray",
    "is_tracking_only_provider",
    "load_geo60_encoder",
    "HUD_WIDTH",
    "HUD_HEIGHT",
    "TelemetryHUDRenderer",
    "OutdoorMotionGuard",
    "bg_lr_to_motion_shift",
    "OllamaSLMCortex",
    "TemporalTracker",
    "TrackState",
]


def __getattr__(name: str) -> Any:
    """Lazy access to `build_bank` so `python -m optic_nerve.build_bank` emits zero runpy warnings."""
    if name == "build_bank":
        return importlib.import_module(".build_bank", __name__)
    if name in ("build_bank_from_dir", "extract_object_mask"):
        mod = importlib.import_module(".build_bank", __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
