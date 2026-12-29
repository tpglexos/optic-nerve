# Optic Nerve `v1.5.0` — Opt-In Pure-Integer DVR, 1-FPS Tracking & `DAY_COLOR` Extensions

`v1.5.0` adds `7` stdlib-only pure-integer Python modules and `4` test suites under [`benchmarks_q8/dvr_v1_5/`](benchmarks_q8/dvr_v1_5/) without modifying [`optic_nerve/`](optic_nerve/) or [`benchmarks_q8/core_q8/`](benchmarks_q8/core_q8/), and without adding any new `.so` binaries.

## Licensing & Architecture Boundary
- **Dual License intact:** `Part A: MIT` covers all Python source files, tests, documentation, and derived showcase media (`benchmarks_q8/dvr_v1_5/`, `benchmarks_q8/core_q8/`, `benchmarks_q8/media/`). `Part B: Proprietary Evaluation License` remains unchanged for the existing `optic_nerve/libgeo60.so` (`a5aa3228...`) and `optic_nerve/_core/*.so` binaries.
- **Core `v1.4.0` untouched:** `benchmarks_q8/core_q8/track_filter_q8.py` (`sha256: f5636bbb0d7f1d7791f5693c1401b0da67083470419543cf78e32439eca6066c`) is unchanged and verified by `benchmarks_q8/core_q8/CORE_Q8_SHA256.txt`. `optic_k_labeler_sidecar.py` reuses it directly via `PYTHONPATH` without duplicating code.
- **Pure-integer AST audit:** All `7` modules in `benchmarks_q8/dvr_v1_5/` (`dvr_track_gate_1fps_q8.py`, `stage15_dvr_prefilter_q8.py`, `stage15_v2_dvr_q8.py`, `optic_k_labeler_sidecar.py`, `two_stage_v14_q8.py`, `light_shift_veto_q8.py`, `sanctuary_detach_q8.py`) contain **`0` floats**, **`0` `/`**, **`0` `//`**, **`0` `%`**, and **`0` external dependencies**.

## New Modules in `benchmarks_q8/dvr_v1_5/`

| Module | Role | Key Symbols & Defaults |
| :--- | :--- | :--- |
| `stage15_dvr_prefilter_q8.py` | Opt-in Stage 1.5 DVR prefilter | `DEFAULT_OSD_IGNORE_RECTS_640X360`, `get_osd_ignore_rects`, `detect_is_ir_q8`, `IsIrFrameCache`, `prefilter_candidate_q8`, optional `Stage15NativeHost` |
| `stage15_v2_dvr_q8.py` | Opt-in Stage 1.5 v2 box merge, hot-zone grid & 2-class L1-SAD | `unpack_strong_count_safe`, `cc_merge_boxes_q8`, `HotZoneGrid20x12Q8` (`20×12`), `apply_cat_area_veto_q8` (`7500`), `classify_2cls_l1_sad_hflip_q8`, optional `Optic2ClsHflipNative` |
| `dvr_track_gate_1fps_q8.py` | Opt-in `1 fps` causal tracker, `G4` gate & 1D LUT mask resize | `CausalTracker1FpsQ8`, `majority_vote_track_q8` (`VETO_TRACK_MAX`), `bbox_iou_lt_q8`, `G4` (`IoU >= 150 && net_disp < 32`), `resize_nearest_mask_lut` |
| `optic_k_labeler_sidecar.py` | Opt-in semantic K-medoids sidecar (`labeler=None` default) | `OpticKLabelerSidecar` (`d1_max=2400, m_min=120`; `.strict` `m_min=450`), `step_track_with_optional_label`, env `OPTIC_NERVE_HUB_DIR` |
| `two_stage_v14_q8.py` | Experimental opt-in 2-stage DVR classifier (all flags `False` by default) | `stage_a_sa2_q8`, `veh_veto_geom_q8`, `classify_b_2cls_q8` (`5+5` frozen bank), `g_margin_gated_v14_q8`, `two_stage_v14_step_q8` |
| `light_shift_veto_q8.py` | Pure-integer `DAY_COLOR` light-shift veto | `census8_at_q8`, `day_light_shift_veto_q8` (`POPCNT_LUT` `256 B`, `0` `.bit_count()`) |
| `sanctuary_detach_q8.py` | Pure-integer `DAY_COLOR` exterior contact-shadow peel | `is_shadow_pixel_rgb_q8`, `sanctuary_detach_peel3_grid_q8`, `sanctuary_detach_peel3_mask_q8` |

### Opt-In Flags & `PYTHONPATH` Usage
- All experimental flags in `two_stage_v14_step_q8` (`ir_high_recall`, `veh_veto_geom`, `veh_veto_ir_only`, `day_light_shift_veto`, `stageb_av9_fallback`, `stageb_day_peel3`) default to `False`.
- To import `optic_k_labeler_sidecar.py` against the frozen `v1.4.0` track filter:
  ```bash
  PYTHONPATH=benchmarks_q8/core_q8:benchmarks_q8/dvr_v1_5 python3 -c "import optic_k_labeler_sidecar as s; print(s.CLASS_NAMES)"
  ```

## Honest Limits, Skips & Omissions
- **Tests that `SKIP` without optional local artifacts:**
  - `test_dvr_track_gate_1fps_q8.py`: `test_lut_parity_60` skips when the local reference extractor module is not present (`test_ast_pure_integer` and `test_veto_track_max_and_g4` run and pass).
  - `test_stage15_prefilter_q8.py`: `real_regression` skips when `OPTIC_NERVE_DVR_TEST_DATA` is unset (`test_ast_pure_integer` and `5` synthetic unit tests run and pass).
  - `test_stage15_v2_dvr_q8.py`: `test_regression_exp_bank_and_dataset_c` and `test_native_2cls_hflip` skip when experimental binary banks or optional native `.so` binaries are absent (`test_ast_pure_integer` and `4` unit blocks run and pass).
- **Sidecar public unit test:** `optic_k_labeler_sidecar.py` does **not** include a public unit test in this repository (verified here via cross-import smoke check with `PYTHONPATH=benchmarks_q8/core_q8:benchmarks_q8/dvr_v1_5` and pure-integer AST check).
- **No private assets redistributed:** Private DVR/CCTV footage, local CSV datasets, experimental `.npz`/`.bin` banks, and optional sidecar `.so` binaries are not redistributed in this repository.

## Fixed-Camera & Out-of-Domain Smoke Audit
A reproducible descriptive smoke audit over **clean raw videos** (zero `v1.0.0` HUD overlays) is recorded in [`benchmarks_q8/results/v15_open_assets_audit.json`](benchmarks_q8/results/v15_open_assets_audit.json) (`osd_rects=()` disabled for non-DVR clips, default thresholds):
- **`vtest.avi` (`79.5 s`, fixed cam, `temporal_median` bg, `sha256: 45cddc94...`):** `795` frames (`80` `1-fps` samples), `0.0%` IR, `cc_merge` `4072 → 3944` (`3.14%`), `peel3` `21.98%`, `light_shift_veto_q8` `47/3918` (`1.2%`), `CausalTracker1FpsQ8` `31` tracks (`27` `G4_live`, `1` `G4_blk`, `0` `veto_track_max_hits`), pure `v1.5.0` `p50 = 8.95 ms/f`. Raw AVI excluded from repo.
- **`EPFL passageway1-c0.avi` (`100.0 s`, `stride=5`, `sha256: a38c53da...`, numbers-only):** `500` eval frames (`100` `1-fps` samples), `0.0%` IR, `cc_merge` `1556 → 1412` (`9.25%`), `peel3` `17.24%`, `light_shift_veto_q8` `199/1301`, `37` tracks (`17` `G4_live`, `2` `G4_blk`, `12` `veto_track_max_hits`), `p50 = 6.96 ms/f`.
- **`EPFL terrace1-c0.avi` (`200.4 s`, `stride=5`, `sha256: b7efa4d8...`, numbers-only):** `1002` eval frames (`201` `1-fps` samples), `0.0%` IR, `cc_merge` `8704 → 7507` (`13.75%`), `peel3` `22.31%`, `light_shift_veto_q8` `3647/6850` (over-veto under outdoor sun/compression), `199` tracks (`96` `G4_live`, `9` `G4_blk`, `66` `veto_track_max_hits`), `p50 = 63.44 ms/f`. Zero EPFL frames/GIFs redistributed per `benchmarks_q8/LICENSE_AUDIT.md`.
- **Short handheld out-of-domain clips (`ema_warmup=12`):** `Bangkok_Traffic_During_Enduring_Partners_26_(1009429).webm` (`16.0–22.0 s`, Public Domain, `sha256: 1ac2a702...`, `6` `1-fps` samples, `6` `G4_live`, `350/1327` vetoes) and `19751858-hd_1080_1920_30fps.mp4` (`0.0–6.5 s`, Pexels, `sha256: b9bb352d...`, `7` `1-fps` samples, `6` `G4_live`, `391/1698` vetoes).
- **`demos_cc0_pd/` (`6` photos):** `6/6` `detect_is_ir_q8 == False`.
- Re-run locally against any clean raw video:
  ```bash
  PYTHONDONTWRITEBYTECODE=1 python3 benchmarks_q8/solvers/run_v15_open_assets_audit.py \
    --bg-mode temporal_median --video /path/to/vtest.avi --fps 10.0
  ```
