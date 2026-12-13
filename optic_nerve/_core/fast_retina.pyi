"""Public type stubs for compiled `fast_retina` binary module."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from optic_nerve._core.cue_consensus import FocusPolicy, TemporalBackgroundModel

@dataclass
class FastCandidate:
    candidate_id: int
    mask_256: np.ndarray
    bbox_norm: Tuple[float, float, float, float]
    area_ratio: float
    contrast_score: float
    polarity: str
    threshold_mode: str
    focus_policy: str
    filled_specular_holes: int
    raw_mask: np.ndarray

    def to_summary_dict(self) -> Dict[str, Any]: ...

def extract_fast_candidates(
    img_bgr: np.ndarray,
    max_dim: int = 256,
    min_area_ratio: float = 0.012,
    max_area_ratio: float = 0.85,
    max_candidates: int = 3,
    focus_policy: Optional[str | FocusPolicy] = None,
    bg_model: Optional[TemporalBackgroundModel] = None,
    idle_thresh: float = 0.004,
    motion_shift: int = 4,
) -> List[FastCandidate]: ...
