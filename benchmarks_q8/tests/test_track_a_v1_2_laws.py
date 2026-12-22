#!/usr/bin/env python3
"""
test_track_a_v1_2_laws.py — Verify all 4 evaluator contract laws on Track A v1.2.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

STAGE_DIR = Path(__file__).resolve().parent.parent
CORE_DIR = STAGE_DIR / "core_q8"
SOLVER_DIR = STAGE_DIR / "solvers"
for p in (str(CORE_DIR), str(SOLVER_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import blind_solver_track_a_v1_2 as solver_v12
import run_track_a_eval as harness


class TestTrackAV12Laws(unittest.TestCase):
    def test_01_law_blind_isolation(self) -> None:
        sig = inspect.signature(solver_v12.predict)
        for pname in sig.parameters:
            self.assertNotIn("gt", pname.lower())
        for fpath in (SOLVER_DIR / "blind_solver_track_a_v1_2.py", CORE_DIR / "manhattan_3vp_core_q8_v1_2.py"):
            src = fpath.read_text(encoding="utf-8")
            self.assertNotIn("gt_calib", src, f"gt_calib leaked in {fpath.name}")
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    self.assertNotIn("eval", (getattr(node, "module", "") or "").lower())

    def test_02_law_honest_rejection_and_baseline_compare(self) -> None:
        blank = np.full((480, 640, 3), 128, dtype=np.uint8)
        scenes = [
            {"name": "fake_valid_blank", "image_bgr": blank, "gt_calib": {"expect_degenerate": False, "f_px": 667.0, "dz_vec": [0, 0.8, 0.6], "k1_at_f720": 0.0}},
            {"name": "fake_gridless_blank", "image_bgr": blank, "gt_calib": {"expect_degenerate": True}},
        ]
        res = harness.evaluate_dataset(scenes, predictor_fn=solver_v12.predict)
        self.assertEqual(res["summary_full"]["valid_rejection_rate_pct"], 100.0)
        self.assertEqual(res["summary_full"]["gridless_honest_reject_rate_pct"], 100.0)
        self.assertIn("summary_baseline_k1_0", res)
        self.assertIn("delta_full_minus_baseline", res)

    def test_03_law_manifest_locked(self) -> None:
        ok, n, errs = harness.verify_baseline_manifest()
        self.assertTrue(ok, f"core_q8 manifest failed: {errs}")
        m = CORE_DIR / "CORE_Q8_SHA256.txt"
        self.assertTrue(m.exists(), "Missing CORE_Q8_SHA256.txt")
        lines = [ln.strip() for ln in m.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(lines), 3)
        for ln in lines:
            exp_h, rel = ln.split(None, 1)
            self.assertEqual(hashlib.sha256((CORE_DIR / rel.strip()).read_bytes()).hexdigest(), exp_h)
        with tempfile.TemporaryDirectory() as td:
            tb = Path(td) / "core_q8"
            shutil.copytree(harness.BASELINE_DIR, tb)
            p = tb / "manhattan_3vp_core_q8_v1_2.py"
            p.write_text(p.read_text(encoding="utf-8") + "\n ", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                harness.evaluate_dataset([], baseline_dir=tb)


if __name__ == "__main__":
    unittest.main(verbosity=2)
