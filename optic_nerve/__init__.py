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
from optic_nerve.event_emitter import SCHEMA_VERSION, EventEmitter
from optic_nerve.geo60_adapter import (
    TRACKING_ONLY_MODE,
    UNCLASSIFIED_LABEL,
    Geo60_512Index,
    is_tracking_only_provider,
    load_geo60_encoder,
)
from optic_nerve.outdoor_guard import OutdoorMotionGuard, bg_lr_to_motion_shift
from optic_nerve.slm_cortex import OllamaSLMCortex
from optic_nerve.temporal_tracker import TemporalTracker, TrackState

__version__ = "0.8.2"

__all__ = [
    "__version__",
    "SCHEMA_VERSION",
    "TRACKING_ONLY_MODE",
    "UNCLASSIFIED_LABEL",
    "EventEmitter",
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
    "is_tracking_only_provider",
    "load_geo60_encoder",
    "OutdoorMotionGuard",
    "bg_lr_to_motion_shift",
    "OllamaSLMCortex",
    "TemporalTracker",
    "TrackState",
]
