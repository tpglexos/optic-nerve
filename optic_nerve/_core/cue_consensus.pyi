"""Public type stubs for compiled `cue_consensus` binary module."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np

@dataclass(frozen=True)
class FocusPolicy:
    w_chroma: int
    w_luma: int
    w_edge: int
    w_thermal: int
    w_motion: int = 0
    name: str = "CUSTOM"

FOCUS_PRESETS: Dict[str, FocusPolicy]

class TemporalBackgroundModel:
    bg_luma_q8: Optional[np.ndarray]
    bg_chroma_a_q8: Optional[np.ndarray]
    bg_chroma_b_q8: Optional[np.ndarray]
    active_diff_thresh: int
    noise_floor: int
    frame_count: int

    def __init__(self, active_diff_thresh: int = 22, noise_floor: int = 10) -> None: ...
    def reset(self) -> None: ...
    def update_and_diff(
        self,
        frame_luma_u8: np.ndarray,
        shift: int = 4,
        frame_a_u8: Optional[np.ndarray] = None,
        frame_b_u8: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float]: ...

@dataclass(frozen=True)
class CueLanes:
    chroma: np.ndarray
    luma: np.ndarray
    edge: np.ndarray
    thermal: np.ndarray
    motion: np.ndarray
    height: int
    width: int
    thermal_detected: bool
    bg_luma_iqr: int
    bg_chroma_iqr: int
    chroma_p95: int
    luma_p95: int
    edge_p95: int
    shadow_pct: int
    motion_active_frac: float = 0.0

def extract_cue_lanes(
    img_bgr: np.ndarray,
    max_dim: int = 256,
    bg_model: Optional[TemporalBackgroundModel] = None,
    precomputed_motion: Optional[Tuple[np.ndarray, float]] = None,
    motion_shift: int = 4,
) -> CueLanes: ...

def fuse_consensus(lanes: CueLanes, policy: FocusPolicy) -> np.ndarray: ...
def suggest_focus_policy(lanes: CueLanes) -> str: ...
def compute_consensus_contrast(consensus_u8: np.ndarray) -> Tuple[int, int, int]: ...
