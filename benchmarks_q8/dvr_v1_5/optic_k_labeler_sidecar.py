"""Opt-in semantic K-medoids labeler sidecar for optic_nerve_v1_5.

Pure Python stdlib (0 external dependencies, 0 floats, 0 '/' or '%' in tracking).
Resolves liboptic_k_labeler_q8.so and cctv_bank_c3k7.bin from a local artifact hub
with fail-closed SHA-256 verification.
"""

import ctypes
import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from track_filter_q8 import filter_track_obs_q8

CLASS_NAMES = ("pedestrian", "vehicle", "animal")
UNKNOWN_LABEL = 255
DEFAULT_HUB_DIR = os.environ.get("OPTIC_NERVE_HUB_DIR", "")
BANK_BYTES = 2688
DESC_BYTES = 128


def _sha256_and_size(path: str) -> tuple[str, int]:
    h = hashlib.sha256()
    total = 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            total += len(chunk)
            h.update(chunk)
    return h.hexdigest(), total


class OpticKLabelerInput(ctypes.Structure):
    _fields_ = [
        ("query_128", ctypes.c_uint8 * 128),
        ("protos", ctypes.c_uint8 * BANK_BYTES),
        ("votes_ring", ctypes.c_uint8 * 5),
        ("ring_head", ctypes.c_uint8),
        ("k_active", ctypes.c_uint8),
        ("win_len", ctypes.c_uint8),
        ("clean_for_stats", ctypes.c_uint8),
        ("last_voted", ctypes.c_uint8),
        ("m_min", ctypes.c_uint16),
        ("d1_max", ctypes.c_uint16),
        ("_pad", ctypes.c_uint8 * 2),
    ]


class OpticKLabelerOutput(ctypes.Structure):
    _fields_ = [
        ("d1", ctypes.c_uint16),
        ("d2_other_cls", ctypes.c_uint16),
        ("margin", ctypes.c_uint16),
        ("raw_label", ctypes.c_uint8),
        ("voted_label", ctypes.c_uint8),
        ("confident", ctypes.c_uint8),
        ("label_switch", ctypes.c_uint8),
        ("votes_top", ctypes.c_uint8),
        ("votes_total", ctypes.c_uint8),
        ("next_ring_head", ctypes.c_uint8),
        ("next_votes_ring", ctypes.c_uint8 * 5),
        ("_pad", ctypes.c_uint8 * 6),
    ]


assert ctypes.sizeof(OpticKLabelerInput) == 2832
assert ctypes.sizeof(OpticKLabelerOutput) == 24


@dataclass
class TrackLabelState:
    votes_ring: List[int] = field(default_factory=lambda: [255, 255, 255, 255, 255])
    ring_head: int = 0
    last_voted: int = UNKNOWN_LABEL
    last_confident: int = 0
    last_raw: int = UNKNOWN_LABEL
    last_d1: int = 0
    last_margin: int = 0


def resolve_verified_artifact(hub_dir: str, artifact_name: str) -> tuple[str, str, int]:
    cur_path = os.path.join(hub_dir, "current_slot.json")
    if not os.path.isfile(cur_path):
        raise RuntimeError(f"Missing current_slot.json in {hub_dir}")
    with open(cur_path, "r", encoding="utf-8") as f:
        cur = json.load(f)
    active_slot = cur.get("active_slot")
    if not active_slot:
        raise RuntimeError("Missing active_slot in current_slot.json")
    index_path = os.path.join(hub_dir, "indices", f"{active_slot}.json")
    if not os.path.isfile(index_path):
        raise RuntimeError(f"Missing slot index: {index_path}")
    with open(index_path, "r", encoding="utf-8") as f:
        slot_data = json.load(f)
    artifacts = slot_data.get("artifacts", {})
    if artifact_name not in artifacts:
        raise RuntimeError(f"Artifact {artifact_name} missing from {active_slot}")
    meta = artifacts[artifact_name]
    expected_sha = meta["sha256"]
    expected_size = int(meta["size_bytes"])
    blob_path = os.path.join(hub_dir, "blobs", "sha256", expected_sha)
    if not os.path.isfile(blob_path):
        raise RuntimeError(f"Missing blob for {artifact_name}: {blob_path}")
    actual_sha, actual_size = _sha256_and_size(blob_path)
    if actual_sha != expected_sha or actual_size != expected_size:
        raise RuntimeError(
            f"Integrity check failed for {artifact_name}: "
            f"expected ({expected_sha}, {expected_size}), got ({actual_sha}, {actual_size})"
        )
    return blob_path, expected_sha, expected_size


class OpticKLabelerSidecar:
    """Opt-in wrapper around liboptic_k_labeler_q8.so + cctv_bank_c3k7.bin.

    Note: optic_k_labeler_q8 evaluates unweighted l1_sad_128 (~3.86x larger than
    weighted geo60_distance_128), so thresholds (d1_max, m_min) are in l1_sad_128 scale.
    """

    def __init__(
        self,
        hub_dir: str = DEFAULT_HUB_DIR,
        *,
        k_active: int = 7,
        win_len: int = 5,
        m_min: int = 120,
        d1_max: int = 2400,
    ) -> None:
        if not (1 <= k_active <= 7):
            raise ValueError("k_active must be in 1..7")
        if not (1 <= win_len <= 5):
            raise ValueError("win_len must be in 1..5")

        so_path, so_sha, _ = resolve_verified_artifact(hub_dir, "liboptic_k_labeler_q8.so")
        bank_path, bank_sha, bank_size = resolve_verified_artifact(hub_dir, "cctv_bank_c3k7.bin")
        if bank_size != BANK_BYTES:
            raise RuntimeError(f"Unexpected bank size: {bank_size}")

        with open(bank_path, "rb") as f:
            bank_raw = f.read()
        if len(bank_raw) != BANK_BYTES:
            raise RuntimeError("Bank read length mismatch")

        self.hub_dir = hub_dir
        self.so_path = so_path
        self.so_sha256 = so_sha
        self.bank_path = bank_path
        self.bank_sha256 = bank_sha
        self.k_active = int(k_active)
        self.win_len = int(win_len)
        self.m_min = int(m_min)
        self.d1_max = int(d1_max)

        self._lib = ctypes.CDLL(so_path)
        self._step_fn = self._lib.optic_k_labeler_step_q8
        self._step_fn.argtypes = [
            ctypes.POINTER(OpticKLabelerInput),
            ctypes.POINTER(OpticKLabelerOutput),
        ]
        self._step_fn.restype = None

        self._inp = OpticKLabelerInput()
        ctypes.memmove(self._inp.protos, bank_raw, BANK_BYTES)
        self._inp.k_active = self.k_active
        self._inp.win_len = self.win_len
        self._inp.m_min = self.m_min
        self._inp.d1_max = self.d1_max
        self._inp._pad[0] = 0
        self._inp._pad[1] = 0
        self._out = OpticKLabelerOutput()

    @classmethod
    def strict(cls, hub_dir: str = DEFAULT_HUB_DIR) -> "OpticKLabelerSidecar":
        """High-precision preset calibrated on cctv_bank_128.npz (l1_sad_128 scale).

        May abstain ~100% on raw DVR footage without a local camera bank.
        """
        return cls(hub_dir=hub_dir, k_active=7, win_len=5, m_min=450, d1_max=2400)

    def step(
        self,
        desc_128: bytes | bytearray | Sequence[int],
        *,
        clean_for_stats: int,
        state: TrackLabelState,
    ) -> Dict[str, Any]:
        if isinstance(desc_128, (bytes, bytearray)):
            if len(desc_128) != DESC_BYTES:
                raise ValueError(f"desc_128 must have {DESC_BYTES} bytes")
            ctypes.memmove(self._inp.query_128, bytes(desc_128), DESC_BYTES)
        else:
            if len(desc_128) != DESC_BYTES:
                raise ValueError(f"desc_128 must have {DESC_BYTES} bytes")
            for i in range(DESC_BYTES):
                self._inp.query_128[i] = int(desc_128[i]) & 0xFF

        for i in range(5):
            self._inp.votes_ring[i] = state.votes_ring[i] & 0xFF
        self._inp.ring_head = state.ring_head & 0xFF
        self._inp.clean_for_stats = 1 if clean_for_stats else 0
        self._inp.last_voted = state.last_voted & 0xFF

        self._step_fn(ctypes.byref(self._inp), ctypes.byref(self._out))

        out = self._out
        for i in range(5):
            state.votes_ring[i] = int(out.next_votes_ring[i])
        state.ring_head = int(out.next_ring_head)
        state.last_voted = int(out.voted_label)
        state.last_confident = int(out.confident)
        state.last_raw = int(out.raw_label)
        state.last_d1 = int(out.d1)
        state.last_margin = int(out.margin)

        voted_name = (
            CLASS_NAMES[out.voted_label]
            if out.voted_label < len(CLASS_NAMES)
            else "unknown"
        )
        raw_name = (
            CLASS_NAMES[out.raw_label]
            if out.raw_label < len(CLASS_NAMES)
            else "unknown"
        )
        return {
            "d1": int(out.d1),
            "d2_other_cls": int(out.d2_other_cls),
            "margin": int(out.margin),
            "raw_label": int(out.raw_label),
            "raw_name": raw_name,
            "voted_label": int(out.voted_label),
            "voted_name": voted_name,
            "confident": int(out.confident),
            "label_switch": int(out.label_switch),
            "votes_top": int(out.votes_top),
            "votes_total": int(out.votes_total),
        }


def step_track_with_optional_label(
    bbox_px: Sequence[int],
    img_wh: Sequence[int],
    height_cam_q8: int,
    foot_gnd_q8: Sequence[int],
    feet_occluded: int,
    prev_heights_q8: Sequence[int],
    prev_foot_gnd: Optional[Sequence[int]],
    dt_frames: int,
    *,
    desc_128: Optional[bytes | bytearray | Sequence[int]] = None,
    labeler: Optional[OpticKLabelerSidecar] = None,
    label_state: Optional[TrackLabelState] = None,
    **tf_kwargs: Any,
) -> Dict[str, Any]:
    """Run track_filter_q8 unchanged; optionally attach semantic label sidecar."""
    tf_res = filter_track_obs_q8(
        bbox_px,
        img_wh,
        height_cam_q8,
        foot_gnd_q8,
        feet_occluded,
        prev_heights_q8,
        prev_foot_gnd,
        dt_frames,
        **tf_kwargs,
    )
    if labeler is None:
        return tf_res

    out = dict(tf_res)
    if desc_128 is None:
        out["label_sidecar"] = None
        return out

    st = label_state if label_state is not None else TrackLabelState()
    out["label_sidecar"] = labeler.step(
        desc_128,
        clean_for_stats=tf_res["clean_for_stats"],
        state=st,
    )
    return out
