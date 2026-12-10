"""Optic Nerve — Pure-CPU Integer Visual Perception & Temporal Tracking for Geo60-512."""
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
from optic_nerve.build_bank import build_bank, extract_object_mask
from optic_nerve.event_emitter import SCHEMA_VERSION, EventEmitter
from optic_nerve.geo60_adapter import (
    DEFAULT_MAX_TOPK_ENTROPY,
    DEFAULT_MIN_CONFIDENCE,
    TRACKING_ONLY_MODE,
    UNCLASSIFIED_LABEL,
    UNKNOWN_LABEL,
    Geo60_512Index,
    compute_topk_shannon_entropy,
    dist_l1_to_confidence,
    is_tracking_only_provider,
    load_geo60_encoder,
)
from optic_nerve.outdoor_guard import OutdoorMotionGuard, bg_lr_to_motion_shift
from optic_nerve.slm_cortex import OllamaSLMCortex
from optic_nerve.temporal_tracker import (
    ENTROPY_SPIKE_ENTER,
    ENTROPY_SPIKE_EXIT,
    TemporalTracker,
    TrackState,
    compute_label_shannon_entropy,
)

__version__ = "0.8.3"

__all__ = [
    "__version__",
    "SCHEMA_VERSION",
    "TRACKING_ONLY_MODE",
    "UNCLASSIFIED_LABEL",
    "UNKNOWN_LABEL",
    "DEFAULT_MIN_CONFIDENCE",
    "DEFAULT_MAX_TOPK_ENTROPY",
    "ENTROPY_SPIKE_ENTER",
    "ENTROPY_SPIKE_EXIT",
    "EventEmitter",
    "build_bank",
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
    "Geo60_512Index",
    "compute_topk_shannon_entropy",
    "dist_l1_to_confidence",
    "compute_label_shannon_entropy",
    "is_tracking_only_provider",
    "load_geo60_encoder",
    "OutdoorMotionGuard",
    "bg_lr_to_motion_shift",
    "OllamaSLMCortex",
    "TemporalTracker",
    "TrackState",
]
