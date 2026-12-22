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
from optic_nerve.cctv_night import (
    AsyncSlmQueue,
    CctvNightConfig,
    LightIrGate,
    NightCctvPipeline,
    NightFrameResult,
    NightRoiEval,
    SlmDispatchEvent,
    TrackSlmGate,
    merge_vertical_person_boxes,
    prefilter_nocturnal_roi,
)
from optic_nerve.event_emitter import DEFAULT_CAMERA_ID, SCHEMA_VERSION, EventEmitter
from optic_nerve.event_runner import (
    CooldownCache,
    EventRunnerConfig,
    SceneEventRunner,
)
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
from optic_nerve.inline_inspection import (
    DEFAULT_AOI_SKU_PROFILES,
    InlineInspector,
    InspectionReport,
    InspectionThresholds,
    SkuReferenceProfile,
)
from optic_nerve.novelty_table import (
    NoveltyResult,
    SpatialTemporalNoveltyTable,
    build_event_jsonl_v1_0,
    compute_hour_bucket,
    estimate_is_ir_mode,
)
from optic_nerve.outdoor_guard import OutdoorMotionGuard, bg_lr_to_motion_shift
from optic_nerve.slm_cortex import OllamaSLMCortex
from optic_nerve.stage15_ir import (
    SEMANTIC_CATEGORIES,
    IrBitmapFeatures,
    Stage15SemanticResult,
    classify_stage15_semantic,
    extract_ir_bitmap_features,
)
from optic_nerve.stage15b_dnn import (
    STAGE15B_GENERIC_CATEGORIES,
    YOLOX_S_DEFAULT_PATH,
    YOLOX_S_DEFAULT_SHA256,
    AsyncDnnWorker,
    DnnDetection,
    DnnSpatialDedupCache,
    Stage15bConfig,
    Stage15bResult,
    YoloxStage15bClassifier,
    clean_stage15b_fallback,
    letterbox_yolox_bgr,
    map_coco_id_to_generic,
)
from optic_nerve.spatial_ray_solver import (
    CameraSceneProfile,
    PlimptonRay60,
    PortalZone,
    RayFrameSolution,
    RayProjection,
    RayTrack,
    SpatialRaySolver,
    angle_to_sector,
    project_roi_to_ray,
)
from optic_nerve.temporal_tracker import (
    DEFAULT_HFOV_DEG,
    ENTROPY_SPIKE_ENTER,
    ENTROPY_SPIKE_EXIT,
    TemporalTracker,
    TrackState,
    compute_label_shannon_entropy,
    project_bbox_to_ray,
)

__version__ = "1.4.0"


def set_active_bank(bank: str | int) -> str:
    """Switch active embedded domain cartridge ('optic'/0, 'ray'/1, 'aoi'/2)."""
    return get_geo60_engine().set_active_bank(bank)


def get_active_bank() -> str:
    """Return currently active embedded domain cartridge name."""
    return get_geo60_engine().get_active_bank()


def available_banks() -> list[str]:
    """Return list of embedded domain cartridges compiled into libgeo60.so."""
    return get_geo60_engine().available_banks()


__all__ = [
    "__version__",
    "set_active_bank",
    "get_active_bank",
    "available_banks",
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
    "CooldownCache",
    "EventRunnerConfig",
    "SceneEventRunner",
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
    "PlimptonRay60",
    "PortalZone",
    "CameraSceneProfile",
    "RayProjection",
    "RayTrack",
    "RayFrameSolution",
    "SpatialRaySolver",
    "angle_to_sector",
    "project_roi_to_ray",
    "SkuReferenceProfile",
    "DEFAULT_AOI_SKU_PROFILES",
    "InspectionThresholds",
    "InspectionReport",
    "InlineInspector",
    "AsyncSlmQueue",
    "CctvNightConfig",
    "LightIrGate",
    "SlmDispatchEvent",
    "TrackSlmGate",
    "NightRoiEval",
    "NightFrameResult",
    "NightCctvPipeline",
    "merge_vertical_person_boxes",
    "prefilter_nocturnal_roi",
    "SEMANTIC_CATEGORIES",
    "IrBitmapFeatures",
    "Stage15SemanticResult",
    "extract_ir_bitmap_features",
    "classify_stage15_semantic",
    "NoveltyResult",
    "SpatialTemporalNoveltyTable",
    "build_event_jsonl_v1_0",
    "compute_hour_bucket",
    "estimate_is_ir_mode",
    "STAGE15B_GENERIC_CATEGORIES",
    "YOLOX_S_DEFAULT_PATH",
    "YOLOX_S_DEFAULT_SHA256",
    "Stage15bConfig",
    "DnnDetection",
    "Stage15bResult",
    "DnnSpatialDedupCache",
    "YoloxStage15bClassifier",
    "AsyncDnnWorker",
    "map_coco_id_to_generic",
    "clean_stage15b_fallback",
    "letterbox_yolox_bgr",
]


def __getattr__(name: str) -> Any:
    """Lazy access to `build_bank` so `python -m optic_nerve.build_bank` emits zero runpy warnings."""
    if name == "build_bank":
        return importlib.import_module(".build_bank", __name__)
    if name in ("build_bank_from_dir", "extract_object_mask"):
        mod = importlib.import_module(".build_bank", __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
