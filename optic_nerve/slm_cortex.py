#!/usr/bin/env python3
"""
optic_nerve.slm_cortex — Calibrated Deterministic Reflex Gate + Optional Local SLM Cortex
(Ollama, temperature=0.0) consuming ONLY symbolic geometric telemetry (zero raw pixels).

Reflex Gate (0 ms SLM):
- d_top1 < 2800 and margin_1_2 >= 0.15  -> FAST_IDENTIFIED
- d_top1 > 3600 (or no candidates)      -> FAST_LOW_SIGNAL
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

DIST_STRONG_MAX = 2800
DIST_REJECT_MIN = 3600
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
    if area < 0.06 and touch_lr and (bh / max(bw, 1e-4)) >= 2.2:
        return True
    if area < 0.06 and touch_tb and (bw / max(bh, 1e-4)) >= 3.0:
        return True
    return False


def _select_primary_candidate(candidates: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not candidates:
        return None
    non_strip = [c for c in candidates if not _is_edge_osd_strip(c)]
    pool = non_strip if non_strip else candidates
    pool_sorted = sorted(pool, key=lambda c: float(c.get("area_ratio", 0.0)), reverse=True)
    largest = pool_sorted[0]
    max_area = float(largest.get("area_ratio", 0.0))
    substantial = [c for c in pool_sorted if float(c.get("area_ratio", 0.0)) >= 0.50 * max_area]
    best = largest
    best_d = int(largest["top_3"][0]["dist_l1"]) if largest.get("top_3") else 10**9
    for c in substantial[1:]:
        top3 = c.get("top_3", [])
        if top3 and int(top3[0]["dist_l1"]) < best_d:
            best_d = int(top3[0]["dist_l1"])
            best = c
    return best


def build_explicit_cortex_prompt(image_id: str, cand: Dict[str, Any]) -> str:
    top3 = cand.get("top_3", [])
    tags = ["#1 CLOSEST", "#2 SECOND", "#3 THIRD"]
    lines = [
        f"  {tags[i] if i < 3 else f'#{i+1}'}: {item['class']} (dist_l1={item['dist_l1']})"
        for i, item in enumerate(top3[:3])
    ]
    ranking_block = "\n".join(lines) if lines else "  (none)"
    return (
        "You are the Geo60-512 Semantic Vision Cortex (gray-zone arbiter, zero raw pixels).\n"
        f"IMAGE: {image_id} | CANDIDATE #{cand['candidate_id']}\n"
        f"- area_ratio: {cand.get('area_ratio', 0.0)}\n"
        f"- contrast_score: {cand.get('contrast_score', 0.0)}\n"
        f"- margin_1_2: {cand.get('margin_1_2', 0.0)}\n"
        f"- PRE-SORTED TOP-3 MATCHES (closest first):\n{ranking_block}\n\n"
        "Respond ONLY with valid JSON (1 short sentence reasoning):\n"
        '{"scene_objects": [{"candidate_id": int, "label": str, "confidence": float}], '
        '"verdict": "IDENTIFIED" | "AMBIGUOUS" | "LOW_SIGNAL", "reasoning": str}'
    )


class OllamaSLMCortex:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "qwen2.5:1.5b",
        timeout_seconds: float = 35.0,
        temperature: float = 0.0,
        num_predict: int = 260,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature
        self.num_predict = num_predict

    def is_available(self, timeout: float = 2.0) -> bool:
        try:
            req = urllib.request.Request(f"{self.base_url}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status == 200
        except Exception:
            return False

    def evaluate_scene(self, scene_payload: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        cands = scene_payload.get("candidates", [])
        image_id = str(scene_payload.get("image_id", "unknown"))

        if not cands:
            return {
                "scene_objects": [],
                "verdict": "FAST_LOW_SIGNAL",
                "reasoning": "Reflex gate: No foreground candidates.",
                "provider": "reflex_gate",
                "slm_called": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        primary = _select_primary_candidate(cands)
        assert primary is not None
        top3 = primary.get("top_3", [])
        if not top3:
            return {
                "scene_objects": [],
                "verdict": "FAST_LOW_SIGNAL",
                "reasoning": "Reflex gate: Empty retrieval list.",
                "provider": "reflex_gate",
                "slm_called": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        d1 = int(top3[0]["dist_l1"])
        top1_cls = str(top3[0]["class"])
        margin = float(primary.get("margin_1_2", 0.0))

        if d1 < DIST_STRONG_MAX and margin >= MARGIN_STRONG_MIN:
            return {
                "scene_objects": [{"candidate_id": primary["candidate_id"], "label": top1_cls, "confidence": 0.9}],
                "verdict": "FAST_IDENTIFIED",
                "reasoning": f"Reflex gate: Strong match '{top1_cls}' (d={d1}, margin={margin:.3f}).",
                "provider": "reflex_gate",
                "slm_called": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        if d1 > DIST_REJECT_MIN:
            return {
                "scene_objects": [{"candidate_id": primary["candidate_id"], "label": top1_cls, "confidence": 0.15}],
                "verdict": "FAST_LOW_SIGNAL",
                "reasoning": f"Reflex gate: Rejected weak match '{top1_cls}' (d={d1}).",
                "provider": "reflex_gate",
                "slm_called": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        if margin < MARGIN_AMBIGUOUS_MAX:
            return {
                "scene_objects": [{"candidate_id": primary["candidate_id"], "label": top1_cls, "confidence": 0.35}],
                "verdict": "FAST_AMBIGUOUS",
                "reasoning": f"Reflex gate: Narrow margin ({margin:.3f} < {MARGIN_AMBIGUOUS_MAX}); skipping SLM.",
                "provider": "reflex_gate",
                "slm_called": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        prompt = build_explicit_cortex_prompt(image_id, primary)
        body = json.dumps({
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": self.temperature, "num_predict": self.num_predict},
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            parsed = json.loads(raw.get("response", "").strip())
            verdict = str(parsed.get("verdict", "")).upper().strip()
            if verdict not in VALID_SLM_VERDICTS:
                raise ValueError(f"Invalid verdict: {verdict!r}")
            return {
                "scene_objects": parsed.get("scene_objects", []),
                "verdict": verdict,
                "reasoning": str(parsed.get("reasoning", "")).strip(),
                "provider": f"ollama:{self.model}",
                "slm_called": True,
                "slm_attempted": True,
                "slm_json_ok": True,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError, KeyError) as exc:
            return {
                "scene_objects": [{"candidate_id": primary["candidate_id"], "label": top1_cls, "confidence": 0.5}],
                "verdict": "AMBIGUOUS",
                "reasoning": f"Ollama fallback ({type(exc).__name__}): gray-zone d={d1}, m={margin:.3f}.",
                "provider": "deterministic_fallback",
                "slm_called": False,
                "slm_attempted": True,
                "slm_json_ok": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
