#!/usr/bin/env python3
"""
optic_nerve.slm_cortex — Calibrated Deterministic Reflex Gate + Optional Local SLM Cortex
(Ollama, temperature=0.0) consuming ONLY symbolic geometric telemetry (zero raw pixels).

Reflex Gate (0 ms SLM, calibrated for Geo60-128B weighted integer L1):
- d_top1 < 620 and margin_1_2 >= 0.15   -> FAST_IDENTIFIED
- d_top1 > 820 (or no candidates)       -> FAST_LOW_SIGNAL
- margin_1_2 < 0.04                     -> FAST_AMBIGUOUS
- Gray zone                             -> optional Ollama call (skipped when disabled)
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

VALID_SLM_VERDICTS = {"IDENTIFIED", "AMBIGUOUS", "LOW_SIGNAL"}

DIST_STRONG_MAX = 620
DIST_REJECT_MIN = 820
MARGIN_STRONG_MIN = 0.15
MARGIN_AMBIGUOUS_MAX = 0.04


def _is_edge_osd_strip(cand: Dict[str, Any]) -> bool:
    area = float(cand.get("area_ratio", 0.0))
    bbox = cand.get("bbox", [0.0, 0.0, 1.0, 1.0])
    if len(bbox) != 4:
        return False
    x, y, bw, bh = [float(v) for v in bbox]
    touch_lr = (x <= 0.05) or (x + bw >= 0.95)
    touch_tb = (y <= 0.05) or (y + bh >= 0.95)
    aspect = max(bw / max(1e-4, bh), bh / max(1e-4, bw))
    return (touch_lr or touch_tb) and area < 0.025 and aspect > 3.2


def _select_primary_candidate(cands: List[Dict[str, Any]]) -> Dict[str, Any]:
    if len(cands) == 1:
        return cands[0]
    non_osd = [c for c in cands if not _is_edge_osd_strip(c)]
    pool = non_osd if non_osd else cands
    largest = max(pool, key=lambda c: float(c.get("area_ratio", 0.0)))
    max_area = max(1e-6, float(largest.get("area_ratio", 0.0)))
    best = largest
    best_d = int(largest["top_3"][0]["dist_l1"]) if largest.get("top_3") else 10**9
    for c in pool:
        if float(c.get("area_ratio", 0.0)) < 0.35 * max_area:
            continue
        top3 = c.get("top_3", [])
        if top3 and int(top3[0]["dist_l1"]) < best_d:
            best_d = int(top3[0]["dist_l1"])
            best = c
    return best


def _build_prompt(cand: Dict[str, Any]) -> str:
    top3 = cand.get("top_3", [])
    tags = ["BEST_MATCH", "RUNNER_UP", "THIRD"]
    lines = [
        f"  {tags[i] if i < 3 else f'#{i+1}'}: {item['class']} (dist_l1={item['dist_l1']})"
        for i, item in enumerate(top3)
    ]
    return (
        "You are the Geo60-128B Semantic Vision Cortex (gray-zone arbiter, zero raw pixels).\n"
        f"Candidate #{cand['candidate_id']}:\n"
        f"- area_ratio: {cand['area_ratio']}\n"
        f"- contrast_score: {cand.get('contrast_score', 0.0)}\n"
        f"- margin_1_2: {cand.get('margin_1_2', 0.0)}\n"
        "- Top-3 Geo60-128B matches (lower dist_l1 is closer):\n" + "\n".join(lines) + "\n"
        "Respond with JSON only:\n"
        '{"scene_objects": [{"candidate_id": int, "label": str, "confidence": float}], '
        '"verdict": "IDENTIFIED" | "AMBIGUOUS" | "LOW_SIGNAL", "reasoning": str}'
    )


class OllamaSLMCortex:
    def __init__(
        self,
        model: str = "qwen2.5:1.5b",
        base_url: str = "http://127.0.0.1:11434",
        timeout_sec: float = 15.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = float(timeout_sec)

    def is_available(self) -> bool:
        try:
            req = urllib.request.Request(f"{self.base_url}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                return resp.status == 200
        except Exception:
            return False

    def evaluate_scene(self, scene_summary: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        cands = scene_summary.get("candidates", [])
        if not cands:
            return {
                "scene_objects": [],
                "verdict": "FAST_LOW_SIGNAL",
                "reasoning": "Reflex gate: no foreground candidates.",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "provider": "reflex_gate",
                "slm_attempted": False,
            }

        primary = _select_primary_candidate(cands)
        top3 = primary.get("top_3", [])
        if not top3:
            return {
                "scene_objects": [],
                "verdict": "FAST_LOW_SIGNAL",
                "reasoning": "Reflex gate: candidate has no bank matches.",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "provider": "reflex_gate",
                "slm_attempted": False,
            }

        d1 = int(top3[0]["dist_l1"])
        top1_cls = str(top3[0]["class"])
        margin = float(primary.get("margin_1_2", 0.0))

        if d1 < DIST_STRONG_MAX and margin >= MARGIN_STRONG_MIN:
            return {
                "scene_objects": [{"candidate_id": primary["candidate_id"], "label": top1_cls, "confidence": 0.9}],
                "verdict": "FAST_IDENTIFIED",
                "reasoning": f"Reflex gate: Strong match '{top1_cls}' (d={d1}, margin={margin:.3f}).",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "provider": "reflex_gate",
                "slm_attempted": False,
            }

        if d1 > DIST_REJECT_MIN:
            return {
                "scene_objects": [{"candidate_id": primary["candidate_id"], "label": top1_cls, "confidence": 0.15}],
                "verdict": "FAST_LOW_SIGNAL",
                "reasoning": f"Reflex gate: Rejected weak match '{top1_cls}' (d={d1}).",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "provider": "reflex_gate",
                "slm_attempted": False,
            }

        if margin < MARGIN_AMBIGUOUS_MAX:
            return {
                "scene_objects": [{"candidate_id": primary["candidate_id"], "label": top1_cls, "confidence": 0.35}],
                "verdict": "FAST_AMBIGUOUS",
                "reasoning": f"Reflex gate: Narrow margin ({margin:.3f} < {MARGIN_AMBIGUOUS_MAX}); skipping SLM.",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "provider": "reflex_gate",
                "slm_attempted": False,
            }

        payload = {
            "model": self.model,
            "prompt": _build_prompt(primary),
            "format": "json",
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 128},
        }
        try:
            req = urllib.request.Request(
                f"{self.base_url}/api/generate",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            parsed = json.loads(raw.get("response", "{}"))
            verdict = str(parsed.get("verdict", "AMBIGUOUS")).upper()
            if verdict not in VALID_SLM_VERDICTS:
                verdict = "AMBIGUOUS"
            return {
                "scene_objects": parsed.get("scene_objects", []),
                "verdict": verdict,
                "reasoning": str(parsed.get("reasoning", "")),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "provider": f"ollama:{self.model}",
                "slm_attempted": True,
            }
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
            return {
                "scene_objects": [{"candidate_id": primary["candidate_id"], "label": top1_cls, "confidence": 0.5}],
                "verdict": "AMBIGUOUS",
                "reasoning": f"Ollama fallback ({type(exc).__name__}): gray-zone d={d1}, m={margin:.3f}.",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "provider": "fallback_deterministic",
                "slm_attempted": True,
            }
