#!/usr/bin/env python3
"""Network-free unit tests for redesigned Stage-2 OllamaSLMCortex & deterministic Stage 1.5."""
from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from optic_nerve.slm_cortex import (
    OllamaSLMCortex,
    build_stage2_prompt,
    evaluate_stage15_deterministic,
    parse_stage2_response,
)


class _FakeHTTPResp:
    def __init__(self, body: dict) -> None:
        self._raw = json.dumps(body).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


class TestSlmCortexStage2(unittest.TestCase):
    def test_prompt_flags_single_candidate_and_geometric_evidence(self) -> None:
        cand = {
            "candidate_id": 7,
            "d_top1": 655,
            "margin_1_2": 0.12,
            "structural_dist": 195,
            "hw_ratio": 1.85,
            "fill_ratio": 0.56,
            "area_px": 2400,
            "hits": 8,
            "age_frames": 10,
            "active_rois_in_frame": 2,
            "top_3": [{"class": "posture_2", "dist_l1": 655}],
        }
        prompt = build_stage2_prompt(cand)
        self.assertIn("single_candidate_only=true", prompt)
        self.assertIn("structural_dist=195", prompt)
        self.assertIn("hits=8", prompt)
        self.assertIn("REJECT_NOISE", prompt)

    def test_parse_stage2_response_valid_fenced_and_truncated(self) -> None:
        p1, ok1 = parse_stage2_response('{"verdict":"REJECT_NOISE","confidence":0.91,"reason_code":"EPHEMERAL"}')
        self.assertTrue(ok1)
        self.assertEqual(p1["verdict"], "REJECT_NOISE")
        self.assertAlmostEqual(p1["confidence"], 0.91, places=3)

        p2, ok2 = parse_stage2_response('```json\n{"verdict":"identified","confidence":1.5,"reason_code":"COHERENT"}\n```')
        self.assertTrue(ok2)
        self.assertEqual(p2["verdict"], "IDENTIFIED")
        self.assertEqual(p2["confidence"], 1.0)

        # Truncated JSON or unknown verdict falls back safely to UNCERTAIN
        p3, ok3 = parse_stage2_response('{"verdict": "IDENTIF')
        self.assertFalse(ok3)
        self.assertEqual(p3["verdict"], "UNCERTAIN")

        p4, ok4 = parse_stage2_response('{"verdict": "BOGUS", "confidence": 0.4}')
        self.assertTrue(ok4)
        self.assertEqual(p4["verdict"], "UNCERTAIN")

    def test_evaluate_stage2_mocked_ollama_text_vision_and_timeout(self) -> None:
        cortex = OllamaSLMCortex(model="qwen2.5:1.5b", timeout_sec=2.0)
        cand = {
            "candidate_id": 12,
            "d_top1": 740,
            "margin_1_2": 0.08,
            "structural_dist": 310,
            "hw_ratio": 0.55,
            "fill_ratio": 0.25,
            "area_px": 410,
            "hits": 1,
            "age_frames": 1,
            "top_3": [{"class": "posture_2", "dist_l1": 740}],
        }

        captured_payloads = []

        def fake_urlopen(req, timeout=None):
            captured_payloads.append(json.loads(req.data.decode("utf-8")))
            return _FakeHTTPResp({"response": '{"verdict":"REJECT_NOISE","confidence":0.88,"reason_code":"EPHEMERAL_FLICKER"}'})

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            r_text = cortex.evaluate_stage2(cand, num_predict=64)
            self.assertEqual(r_text["verdict"], "REJECT_NOISE")
            self.assertTrue(r_text["valid_json"])
            self.assertFalse(r_text["used_vision"])
            self.assertEqual(captured_payloads[-1]["options"]["temperature"], 0.0)
            self.assertEqual(captured_payloads[-1]["options"]["num_predict"], 64)

            r_vis = cortex.evaluate_stage2(cand, roi_crop_b64="ZmFrZV9wbmc=", model="gemma4:26b")
            self.assertTrue(r_vis["used_vision"])
            self.assertEqual(captured_payloads[-1]["images"], ["ZmFrZV9wbmc="])

        with patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
            r_err = cortex.evaluate_stage2(cand)
            self.assertEqual(r_err["verdict"], "UNCERTAIN")
            self.assertFalse(r_err["valid_json"])
            self.assertIn("TimeoutError", r_err["reason_code"])

    def test_stage15_deterministic_separates_persistent_vs_ephemeral(self) -> None:
        eph = {"hits": 1, "age_frames": 1, "d_top1": 680, "margin_1_2": 0.10, "structural_dist": 210, "hw_ratio": 1.3, "fill_ratio": 0.5}
        per = {"hits": 12, "age_frames": 14, "d_top1": 640, "margin_1_2": 0.14, "structural_dist": 180, "hw_ratio": 1.9, "fill_ratio": 0.55}
        self.assertEqual(evaluate_stage15_deterministic(eph)["verdict"], "REJECT_NOISE")
        self.assertEqual(evaluate_stage15_deterministic(per)["verdict"], "IDENTIFIED")


if __name__ == "__main__":
    unittest.main()
