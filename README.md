# Optic Nerve `v1.5.0` — Pure-CPU Visual Perception & Pure-Integer `Q8` Geometry (`Geo60` + `OPTIC_3D`)

[![Version: v1.5.0](https://img.shields.io/badge/Version-v1.5.0-58A6FF?style=flat-square&labelColor=0D1117)](RELEASE_NOTES_v1.5.0.md)
[![dvr_v1_5: 0 floats / 0 / / 0 // / 0 %](https://img.shields.io/badge/dvr__v1__5-0%20floats%20%2F%200%20%2F%20%2F%200%20%2F%2F%20%2F%200%20%25-3FB950?style=flat-square&labelColor=0D1117)](#whats-new-in-v150--opt-in-pure-integer-dvr-1-fps-tracking--day_color-layer-benchmarks_q8dvr_v1_5)
[![Q8 Pure Integer](https://img.shields.io/badge/Core-Q8%20Pure%20Integer-3FB950?style=flat-square&labelColor=0D1117)](#v140--pure-integer-q8-spatial-geometry-layer-benchmarks_q8core_q8)
[![Dual License: MIT + Eval](https://img.shields.io/badge/Dual%20License-MIT%20%2B%20Eval-30363D?style=flat-square&labelColor=0D1117)](#reproducibility-dual-license--boundaries)

**100% CPU, zero-GPU visual perception (`174.2 FPS` headless 1-thread throughput), `64 B` cache-aligned `Geo60EvalResult` + `109.8 µs` structural gate, AST-audited pure-integer `Q8` monocular calibration in [`benchmarks_q8/core_q8/`](benchmarks_q8/core_q8/), and new opt-in pure-integer DVR prefiltering, `1 fps` causal tracking, and `DAY_COLOR` shadow/light-shift extensions in [`benchmarks_q8/dvr_v1_5/`](benchmarks_q8/dvr_v1_5/).**

> **Release Notes:** [`RELEASE_NOTES_v1.5.0.md`](RELEASE_NOTES_v1.5.0.md) (`dvr_v1_5` opt-in pure-integer extensions) · [`RELEASE_NOTES_v1.4.0.md`](RELEASE_NOTES_v1.4.0.md) (`Q8` geometry & benchmarks) · [`RELEASE_NOTES_v1.3.0.md`](RELEASE_NOTES_v1.3.0.md) (`7`-tuple spatiotemporal novelty & `Stage 1.5b` ONNX CPU classifier).

---

## What's New in `v1.5.0` — Opt-In Pure-Integer DVR, 1-FPS Tracking & `DAY_COLOR` Layer (`benchmarks_q8/dvr_v1_5/`)

`v1.5.0` adds `7` stdlib-only pure-integer Python modules (`0` floats, `0` `/`, `0` `//`, `0` `%`, `0` external dependencies) and `4` test suites in [`benchmarks_q8/dvr_v1_5/`](benchmarks_q8/dvr_v1_5/) **without** modifying [`optic_nerve/`](optic_nerve/) or [`benchmarks_q8/core_q8/`](benchmarks_q8/core_q8/) and without adding any `.so` binaries.

<p align="center">
  <img src="benchmarks_q8/media/v15_vtest_shadow_light_veto.gif" alt="Optic Nerve v1.5.0 Fixed-Camera Shadow Peel and Light-Shift Veto (vtest.avi)" width="900"/>
</p>

*Clean raw fixed-camera execution on `vtest.avi` (`25.0–49.0 s`, zero HUD overlays, raw AVI excluded from repo, 15-frame temporal-median probe bg, `osd_rects=disabled`, default `v1.5.0` thresholds; display-only filter `area >= 120 px`, audit JSON is unfiltered): `cc_merge_boxes_q8`, `day_light_shift_veto_q8`, and `sanctuary_detach_peel3_mask_q8` (`peel3`).*

| Fixed-Camera 1-FPS `HotZone 20×12` & `G4` Gate | `v1.5.0` Architecture & Licensing Boundary |
| :---: | :---: |
| ![Fixed-Camera 1-FPS HotZone and Causal G4 Gate on vtest.avi](benchmarks_q8/media/v15_vtest_1fps_track_gate.gif) | ![Optic Nerve v1.5.0 Architecture and Licensing Boundary](benchmarks_q8/media/v15_architecture_overview.png) |
| *Full `vtest.avi` (`79.5 s`, `1 fps` tracker over `80` samples, rendered at `3 s` stride; display `area >= 120 px`): `HotZoneGrid20x12Q8` cooldown cells + `CausalTracker1FpsQ8` `G4` gate.* | *Boundary between frozen `core_q8/` (`v1.4.0`), new opt-in `dvr_v1_5/` (`Part A: MIT`), unchanged `optic_nerve/` (`Part B: Eval`), and non-redistributed external artifacts.* |

### Fixed-Camera & Out-of-Domain Smoke Audit ([`v15_open_assets_audit.json`](benchmarks_q8/results/v15_open_assets_audit.json))

Descriptive smoke run (zero `v1.0.0` HUD overlays, `osd_rects=()`, default `v1.5.0` thresholds, no per-clip tuning, no invented ground-truth). Fixed-camera clips use a `15`-frame `temporal_median` probe background (eliminating frame-0 pedestrian ghosts); short handheld clips use `12`-frame `ema_warmup`. All `6` `demos_cc0_pd/` photos returned `is_ir=False` (`0%` false IR).

| Source Clip (Clean Raw) | Eval Frames (`1 fps`) | `is_ir` | `raw → merged` CCs | `peel3` Removed | `light_shift_veto` | `1 fps` `G4` (`live / blk`) | Pure `v1.5.0` `p50` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `vtest.avi` (`79.5 s`, fixed cam, raw AVI excluded) | `795` (`80`) | `0.0%` | `4072 → 3944` (`3.14%`) | `21.98%` | `47 / 3918` | `27 / 1` (`31` tracks) | `8.95 ms/f` |
| `EPFL passageway1-c0.avi` (`100.0 s`, `stride=5`)\*\* | `500` (`100`) | `0.0%` | `1556 → 1412` (`9.25%`) | `17.24%` | `199 / 1301` | `17 / 2` (`37` tracks) | `6.96 ms/f` |
| `EPFL terrace1-c0.avi` (`200.4 s`, `stride=5`)\*\* | `1002` (`201`) | `0.0%` | `8704 → 7507` (`13.75%`) | `22.31%` | `3647 / 6850` | `96 / 9` (`199` tracks) | `63.44 ms/f` |
| `Bangkok_Traffic_..._(1009429).webm` (`6.0 s`, *PD*, handheld) | `168` (`6`) | `0.0%` | `1543 → 1331` (`13.74%`) | `15.38%` | `350 / 1327` | `6 / 0` (`9` tracks) | `50.79 ms/f` |
| `19751858-hd_1080_1920_30fps.mp4` (`6.5 s`, *Pexels*\*, handheld) | `183` (`7`) | `0.0%` | `1906 → 1738` (`8.81%`) | `10.24%` | `391 / 1698` | `6 / 0` (`17` tracks) | `68.49 ms/f` |

*\*\*`EPFL CVLab POM` is reported **numbers-only**; zero EPFL frames, crops, or GIFs are redistributed (per [`benchmarks_q8/LICENSE_AUDIT.md`](benchmarks_q8/LICENSE_AUDIT.md)). \*Pexels `19751858` (`crop=1072:1920:4:0`, `360×640`) is not redistributed as video; subject to verification of current Pexels license terms.*

> **Honest Fixed-Camera & Out-of-Domain Findings:** On fixed-camera `vtest.avi`, `light_shift_veto_q8` stays quiet (`47/3918`, `1.2%`) and `CausalTracker1FpsQ8` tracks `31` targets (`27` `G4_live`, `1` `G4_blk`, `0` `veto_track_max_hits`). On `EPFL terrace1-c0.avi` (`360×288` outdoor terrace), strong sunlight/compression causes `light_shift_veto_q8` to over-veto (`3647/6850`), and `2-cls`/`5+5` classifier banks are not redistributed in this repository.

### `benchmarks_q8/dvr_v1_5/` Module Summary

| Module | Verified Key Symbols | Status / Notes |
| :--- | :--- | :--- |
| [`stage15_dvr_prefilter_q8.py`](benchmarks_q8/dvr_v1_5/stage15_dvr_prefilter_q8.py) | `get_osd_ignore_rects`, `detect_is_ir_q8`, `IsIrFrameCache`, `prefilter_candidate_q8`, `Stage15NativeHost` | Opt-in; `real_regression` skips without local DVR dataset |
| [`stage15_v2_dvr_q8.py`](benchmarks_q8/dvr_v1_5/stage15_v2_dvr_q8.py) | `unpack_strong_count_safe`, `cc_merge_boxes_q8`, `HotZoneGrid20x12Q8`, `apply_cat_area_veto_q8`, `classify_2cls_l1_sad_hflip_q8`, `Optic2ClsHflipNative` | Opt-in; experimental bank & native `.so` tests skip when absent |
| [`dvr_track_gate_1fps_q8.py`](benchmarks_q8/dvr_v1_5/dvr_track_gate_1fps_q8.py) | `CausalTracker1FpsQ8`, `majority_vote_track_q8`, `bbox_iou_lt_q8`, `resize_nearest_mask_lut` | Opt-in; `test_lut_parity_60` skips without local reference extractor |
| [`optic_k_labeler_sidecar.py`](benchmarks_q8/dvr_v1_5/optic_k_labeler_sidecar.py) | `OpticKLabelerSidecar`, `step_track_with_optional_label` (`labeler=None` default) | Reuses `core_q8/track_filter_q8.py` via `PYTHONPATH`; **no public unit test included** |
| [`two_stage_v14_q8.py`](benchmarks_q8/dvr_v1_5/two_stage_v14_q8.py) | `stage_a_sa2_q8`, `veh_veto_geom_q8`, `classify_b_2cls_q8`, `g_margin_gated_v14_q8`, `two_stage_v14_step_q8` | Experimental opt-in; all flags `False` by default |
| [`light_shift_veto_q8.py`](benchmarks_q8/dvr_v1_5/light_shift_veto_q8.py) | `census8_at_q8`, `day_light_shift_veto_q8` (`256 B` `POPCNT_LUT`) | Pure integer; covered by `test_two_stage_v14_q8.py` |
| [`sanctuary_detach_q8.py`](benchmarks_q8/dvr_v1_5/sanctuary_detach_q8.py) | `is_shadow_pixel_rgb_q8`, `sanctuary_detach_peel3_grid_q8`, `sanctuary_detach_peel3_mask_q8` | Pure integer; covered by `test_two_stage_v14_q8.py` |

### `v1.5.0` Verification Commands

```bash
# 1. Verify frozen v1.4.0 pure-integer Q8 kernels
(cd benchmarks_q8/core_q8 && sha256sum -c CORE_Q8_SHA256.txt)

# 2. Run all 4 v1.5.0 pure-integer & AST test suites (offline-safe; local-artifact checks SKIP cleanly)
PYTHONDONTWRITEBYTECODE=1 python3 benchmarks_q8/dvr_v1_5/test_two_stage_v14_q8.py
PYTHONDONTWRITEBYTECODE=1 python3 benchmarks_q8/dvr_v1_5/test_dvr_track_gate_1fps_q8.py
PYTHONDONTWRITEBYTECODE=1 python3 benchmarks_q8/dvr_v1_5/test_stage15_prefilter_q8.py
PYTHONDONTWRITEBYTECODE=1 python3 benchmarks_q8/dvr_v1_5/test_stage15_v2_dvr_q8.py

# 3. Smoke-check sidecar import against frozen core_q8/track_filter_q8.py
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=benchmarks_q8/core_q8:benchmarks_q8/dvr_v1_5 \
  python3 -c "import optic_k_labeler_sidecar as s; print('sidecar ok:', s.CLASS_NAMES)"

# 4. Re-run open-assets descriptive smoke audit against clean raw video windows
PYTHONDONTWRITEBYTECODE=1 python3 benchmarks_q8/solvers/run_v15_open_assets_audit.py \
  --video /path/to/Bangkok_Traffic_During_Enduring_Partners_26_\(1009429\).webm \
  --start 16.0 --end 22.0 --fps 30.0 --warmup-frames 12
```

---

## `v1.4.0` — Pure-Integer `Q8` Spatial Geometry Layer (`benchmarks_q8/core_q8/`)

Optic Nerve `v1.4.0` separates **floating-point visual front-ends** from **AST-audited pure-integer `Q8/Q16` geometric cores** (`scale = 256`, `0` floats, `0` `/` divisions, `0` `sqrt` calls, `0` external imports):

1. **Python Front-End (Floating-Point / OpenCV):** LSD line-segment extraction, `k1` radial warp, RANSAC hypothesis sampling, and optional `YOLOX-S` (`640×640` CPU) bounding-box detection (`~1.5–2.4 s/frame`).
2. **Pure-Integer `Q8` Cores (`Part A: MIT`, [`benchmarks_q8/core_q8/`](benchmarks_q8/core_q8/)):**
   - [`manhattan_3vp_core_q8_v1_2.py`](benchmarks_q8/core_q8/manhattan_3vp_core_q8_v1_2.py): Blind 3-VP Manhattan calibration (`f/h`, horizon `l_inf`, vertical axis `r_vert`, `k1` coupling guard, `k1_at_f` bound `max_k1_at_f_q8 = 90`, `no_warped_2vp_fake`, and `low_axis_support`). Audited integer `//` limited to 7 bounded helpers.
   - [`ground_ratios_q8.py`](benchmarks_q8/core_q8/ground_ratios_q8.py): Single-view Criminisi cross-ratio height (`h_p / Z_c` in dimensionless `Q8`, safe at `vz = 0`) and `mat3_q16` ground projection (`5.4–12.9 µs/obs`, `//` limited strictly to `_div_round_i64`).
   - [`track_filter_q8.py`](benchmarks_q8/core_q8/track_filter_q8.py): Downstream `side_border_crop` and `occlusion_jump` filtering without poisoning track history (`3.1–6.3 µs/obs`, **`0` `//` floor divisions**).

### Hero `Q8` Visual Demos (100% Synthetic, Zero Black Borders)

<p align="center">
  <img src="benchmarks_q8/media/demo_q8_sweep.gif" alt="Q8 Pure-Integer Radial Distortion Sweep Demo" width="640"/>
</p>

*Live `v1.2+Q8` blind solver sweeping radial barrel distortion (`k1: 0.00 → -0.18 → 0.00`, overscanned `1.6×` 3D Manhattan scene): green = GT horizon, cyan = predicted horizon (`0.23°–0.62°` error, `0` floats / `0` `/` in `core_q8`).*

![Synthetic 3D Manhattan Multiresolution Gate](benchmarks_q8/media/demo_synthetic_multires_grid.png)

### Public Benchmark Summary & Caveats ([`benchmarks_q8/BENCHMARKS.md`](benchmarks_q8/BENCHMARKS.md))
- **Track A (`YorkUrbanDB test-51`, uncalibrated `v1.1+Q8`):** `50/51` (`98.0%`) accepted; strict vertical error **`0.83°` p50 / `2.13°` p90** (`1.45°` mean); geodesic `SO(3)` **`1.47°` p50 / `4.59°` p90 / `2.48°` mean** (`5.96°` mean if rejected `P1020854` is penalized at `180°`). Contextual contrast only against Denis, Elder & Estrada (ECCV 2008, calibrated baseline).
- **Track A2 (`Group C` multi-camera, `n=36`):** `33/36` (`91.7%`) coverage; `C1_standard` focal error **`10.44%` p50**, `C3_tele_or_indoor` **`10.76%` p50 / `15.81%` p90**, `C2_wide_barrel` **`33.17%` p50 / `176.10%` p90** (1-VP frontal ill-conditioning). Clamped `k1_at_f min` from `-2.9927` to `-0.1857`. Rejects `20/20` (`100.0%`) of `Group B` (regression) and `31/46` (`67.4%` raw) of `Group B2` (conservative bound due to Wikimedia label noise; `8/8` on vegetation and diagonal paths).
- **Track B (`EPFL CVLab POM`, `360×288 @ 25 fps`):** Falsifiable horizon sweep on `passageway1_c0` places `v1.2+Q8` blind (`y = 44.2 px`) within `0.8 px` of the physical minimum (`y = 45 px`), cutting errors `73 → 0`, `CV p50` `9.96% → 2.85%`, and `|r|` `0.972 → 0.170` vs `calibration-passageway.txt` (`y = 80.9 px`). On `terrace1_c0`, `0.57` cells / `14.4 cm` p50 (vs `~10 cm` quantization floor for `25 cm` GT cells).
- **Track B2 (`EPFL terrace1` `c0+c1+c2` + `track_filter_q8`):** Mode A (`calib_gt`) fusion lifts Recall **`55.6% → 84.1%`** and F1 **`70.0% → 87.2%`** (`+62` rescues, `15.6 cm` p50, `0.381 ms/frame`; unfiltered `c0` baseline is `80.9%` F1). Mode B (`blind_v1_2` `c0+c1` OOS) lifts F1 **`74.3% → 85.0%`** (`61.9 cm` p50 under `Sim(2)` without common `k1`/homography).

| Track A Progression (`test-51`) | Track A2 Multi-Camera & Negatives |
| :---: | :---: |
| ![Track A Progression](benchmarks_q8/media/bar_track_a_progression.png) | ![Track A2 Multi-Camera](benchmarks_q8/media/bar_track_a2_multicam.png) |

| Track B Horizon Sweep (`passageway1`) | Track B2 Fusion vs. GT (`terrace1`) |
| :---: | :---: |
| ![Track B Horizon Sweep](benchmarks_q8/media/scatter_track_b_horizon_sweep.png) | ![Track B2 Fusion vs GT](benchmarks_q8/media/scatter_track_b2_fused_vs_gt.png) |

![Track B2 Filter Ablation](benchmarks_q8/media/bar_track_b2_ablation.png)

### Internal 4-Camera Fixed-Mount Validation (Footage Withheld for Privacy)
Dimensionless cross-ratio validation across `4` private fixed cameras (zero images or site configs published): `CR_3 / CR_2 = 1.357` (`v1.2+Q8` blind) / `1.441` (`ref`) vs `1.406` scaled geometry and `2.092` naive uniform baseline (`CR_4 / CR_2 = 1.325 / 1.345`, `n = 2` upright frames; positive `r(y2, h)` residual noted as an open pitch/focal check).

![Anonymous 4-Camera Q8 Ratios](benchmarks_q8/media/chart_internal_4cam_ratios.png)

### Public `CC0` / Public Domain Demo Strip ([`DEMOS_LICENSE.md`](benchmarks_q8/media/demos_cc0_pd/DEMOS_LICENSE.md))
No restricted datasets (`YorkUrbanDB`, `EPFL CVLab POM`) are redistributed; all `6` thumbnails below are verified `CC0` or `Public domain` from Wikimedia Commons (note: `gb2_night_motion_blur_03.jpg` illustrates label noise in `Group B2` where real background street grids trigger Manhattan lines):

| `gc_c1_standard_01` (`CC0`) | `gc_c1_standard_12` (`CC0`) | `gc_c2_wide_barrel_10` (`PD`) | `gc_c3_tele_or_indoor_03` (`PD`) | `gb_01_vegetation` (`CC0`) | `gb2_night_blur_03` (`CC0`*) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| ![c1_01](benchmarks_q8/media/demos_cc0_pd/gc_c1_standard_01.jpg) | ![c1_12](benchmarks_q8/media/demos_cc0_pd/gc_c1_standard_12.jpg) | ![c2_10](benchmarks_q8/media/demos_cc0_pd/gc_c2_wide_barrel_10.jpg) | ![c3_03](benchmarks_q8/media/demos_cc0_pd/gc_c3_tele_or_indoor_03.jpg) | ![gb_01](benchmarks_q8/media/demos_cc0_pd/gb_01_vegetation_foliage.jpg) | ![gb2_03](benchmarks_q8/media/demos_cc0_pd/gb2_night_motion_blur_03.jpg) |

```bash
# Main perception suite (66 tests)
python3 -B -W error -m unittest discover -s tests -p 'test_*.py' -v

# Pure-integer Q8 AST audits & contract law suites (25 tests) — see benchmarks_q8/REPRODUCE.md
python3 -B -W error -m unittest discover -s benchmarks_q8/tests -p 'test_*.py' -v
(cd benchmarks_q8/core_q8 && sha256sum -c CORE_Q8_SHA256.txt)
```

---

## `v1.3.0` / `v1.1.0` / `v1.0.0` — Legacy Perception Stack, `Geo60` Runtime & Showcases

- **Unified `64-byte` evaluation output (`Geo60EvalResult`):** cache-line-aligned single-pass C ABI struct bundling `128 B` classification, structural distance, `orientation_sector`, scale descriptors, and native contour high-frequency metrics.
- **Morphological pre-gate (`109.8 µs` p50) + hysteresis `TemporalTracker`:** cuts async local SLM dispatches from `11` down to `2` (`-81.8%`) on real outdoor CCTV (`vtest.avi`, `580` frames) while sustaining **`174.2 FPS`** (`5.74 ms` p50) headless on a single CPU thread.
- **Non-Blocking Async SLM Worker (`slm_cortex.py`, `temporal_tracker.py`):** offloads gray-zone Ollama HTTP queries onto a single background daemon thread fed by `queue.Queue(maxsize=8)` (`0 ms` HTTP stall).
- **Zero Duplicate Resize / `Lab`, Bounded `24/7` Memory & Pre-Rendered Static HUD:** shares `<= 256 px` frame with native retina stage, bounds retired history with `collections.deque(maxlen=256)`, and caches static HUD panels (`-50.9%` HUD latency).

<p align="center">
  <img src="assets/vtest_gate_demo.gif" alt="Optic Nerve v1.1.0 Real CCTV Gate Demo (vtest.avi)" width="760"/>
</p>

*Real outdoor CCTV gate execution (`vtest.avi`, `580` frames): `#3FB950` `FAST_IDENTIFIED`, `#58A6FF` `MORPH_CONFIRMED`, `#D29922` `SLM_DISPATCH` (`2/580`, `-81.8%`), and `#F85149` `MORPH_REJECTED` (`Gate p50: 109.8 µs`). Inspect keyframe strip: [`assets/vtest_gate_strip.png`](assets/vtest_gate_strip.png).*

### `v1.4.0` / `v1.3.0` Perception & `Q8` Showcases

| Street 3-VP Lock + Multi-Class Radar (PD) | 3-Cam `Q8` Triangulation & Occlusion Rescue |
| :---: | :---: |
| ![Bangkok street 3-VP lock and Q8 ground radar](docs/media/hero_bangkok_pd.gif) | ![Multi-camera Q8 triangulation and occlusion rescue](docs/media/multicam_triangulation_q8.gif) |
| *Blind 3-VP lock (`f=1097px`, `pitch=1.1°`), ground grid, `YOLOX-S` (`152 ms/f`) + `core_q8` (`15.0 µs/obs`, `0` floats).* | *Synced 3-cam synthetic room running `core_q8` (`20.5 µs/obs`, `0` floats) with cross-camera ray rescue behind occluding columns.* |

| Dense Crosswalk 1-VP Frontal + `Q8` Filter | Stage-by-Stage Real Pipeline (CC0 Scenes) |
| :---: | :---: |
| ![Crosswalk crowd perception and Q8 ground radar](docs/media/hero_crosswalk_radar.gif) | ![Pipeline stages on CC0 scenes](docs/media/pipeline_stages_cc0.gif) |
| *Vertical crop (`0` black bars), honest `low_sup=True` (`planar_2vp_implied_z`), `YOLOX-S` + `core_q8` (`0` floats).* | *Blind 3-VP Manhattan + radial undistortion (`v1.2`), horizon/ground grid, and `YOLOX-S` + `ground_ratios_q8`.* |

> **Sources & Licensing:** See [`docs/media/SHOWCASE_SOURCES.md`](docs/media/SHOWCASE_SOURCES.md) for source provenance, `SHA-256` hashes, and exact solver telemetry. `Pexels 19751858` is included strictly as a derived GIF (the raw `.mp4` is not redistributed); the Bangkok street clip is listed as Public Domain in the United States per Wikimedia Commons.
> Also inspect the outdoor stress test: [Outdoor Shadow & Wind-Sway Stress Video (`docs/media/outdoor_shadow_stress.mp4`)](docs/media/outdoor_shadow_stress.mp4)

### `v1.0.0` Architecture (`PART A — MIT` vs. `PART B — Blackbox`)

<p align="center">
  <img src="assets/geo60_ecosystem_arch.svg" alt="Geo60 Deterministic CPU Ecosystem Architecture" width="900"/>
</p>

```mermaid
flowchart LR
    subgraph PART_A["PART A — Open Python Framework (MIT)"]
        VIN["Video Frame"] --> GUARD_IN["OutdoorMotionGuard (<=256px / MOG2 / Lab)"]
        GUARD_IN --> GEO_IDX["Geo60_128Index (64B-Aligned Batch)"]
        GEO_IDX --> TRK["TemporalTracker (deque=256 + 128B Tie-Break)"]
        TRK -->|"JSONL v1.0 & HUD"| OUT["EventEmitter / TelemetryHUDRenderer"]
        TRK -->|"Gray-Zone (0ms)"| Q8["Bounded Queue (maxsize=8)"]
        Q8 --> SLM["OllamaSLMCortex (Daemon HTTP Worker)"]
        SLM -.->|"Async Verdict (non-blocking)"| TRK
    end

    subgraph PART_B["PART B — Blackbox Native Binaries (Proprietary Evaluation)"]
        RETINA["Retina & Cue Consensus (_core/*.so)"]
        LIBGEO["libgeo60.so (128B AVX2 Micro-VM)"]
    end

    GUARD_IN --> RETINA
    RETINA --> GEO_IDX
    GEO_IDX <-->|"C ABI (64B aligned)"| LIBGEO
    TRK <-.->|"geo60_distance_128"| LIBGEO
```

### Verified Benchmark: `v1.0.0` vs. `v0.9.0` (Single-Thread CPU, `640×480` Multi-Target Stress)

![Optic Nerve v1.0.0 CPU Throughput, Async Tail Latency, and Memory Benchmarks](docs/media/benchmark_v1.png)

Measured head-to-head in isolated `1`-thread CPU processes (`cv2.setNumThreads(1)`, `assets/cctv_bank_128.npz`, `PruneMode.CONSERVATIVE`):

| Benchmark Condition | `v0.9.0` | `v1.0.0` | **`v1.1.0` (Measured)** |
|---|---:|---:|---:|
| **Headless Perception (`1`-Thread CPU, `--no-slm`)** | `11.87 ms` (`84.3 FPS`) | `7.61 ms` (`131.4 FPS`) | **`5.74 ms` p50 (`174.2 FPS`)** |
| **Native Structural Morphological Gate (`Geo60EvalResult`)** | `—` | `—` | **`109.8 µs` p50** (single-pass C ABI) |
| **Real CCTV `vtest.avi` (`580` Frames, Async SLM Gate)** | `—` | `11` SLM dispatches | **`2` SLM dispatches (`-81.8%`)**, **`106.8 FPS`** |
| **Bounding / Memory & Crossing Tie-Break** | `500` tracks (`4,641 KiB`) | `256` capped (`2,412 KiB`) | **`256` capped (`0` ID swaps, `94.5%` jitter cut)** |

> **Outdoor Resilience Demo (`docs/media/outdoor_shadow_stress.mp4`):** [Watch `960×540` H.264 Outdoor Shadow, Wind-Sway & Lighting Stress Clip](docs/media/outdoor_shadow_stress.mp4) (`24 FPS`, `0.89 MiB`) showing cast-shadow trimming, stop-and-go persistence, `-26%` / `+9%` lighting swings, and wind-sway foliage expiry + healing.

Captured directly from `python3 -m optic_nerve --hud --prune-mode conservative --no-slm` on real fixed-camera outdoor CCTV (`vtest.avi`, `8.13 ms` median active vision / **`123.0 FPS`**, `35.6% → 1.6%` jitter reduction, `-95.5%`, `27` locked tracks, `366` skipped encoder calls over `580` frames):

https://github.com/tpglexos/optic-nerve/raw/main/docs/media/real_cctv_stress.mp4

[Watch / Download `real_cctv_stress.mp4` (`1280×720`, `1.86 MiB`)](docs/media/real_cctv_stress.mp4)

### Quickstart, Bank Builder & CLI Usage (`optic_nerve`)

```bash
pip install -r requirements.txt

# 1. Run with the 1280x720 real-time telemetry HUD & live 16x8 Geo60 bytecode inspector
python3 -m optic_nerve \
    --video video.mp4 \
    --hud \
    --save-video out_hud.mp4 \
    --prune-mode conservative \
    --no-slm

# 2. Headless JSONL v1.0 telemetry stream (with optical ray projection)
python3 -m optic_nerve \
    --source video.mp4 \
    --emit-events events.jsonl \
    --camera-id cam-01 \
    --hfov 70.0 \
    --no-slm

# 3. Explicit TRACKING-ONLY mode (zero classification, emits "unclassified")
python3 -m optic_nerve --video video.mp4 --tracking-only --emit-events events.jsonl --no-slm

# 4. Override native binary path via env var or CLI flag
GEO60_LIB_PATH=/path/to/libgeo60.so python3 -m optic_nerve --video video.mp4 --hud --save-video out.mp4 --no-slm

# 5. Build custom 128 B descriptor banks (one subfolder per SKU / physical geometry)
python3 -m optic_nerve.build_bank \
    --input-dir ./dataset \
    --output ./custom_bank_128.npz \
    --mask-mode auto \
    --morph-variants \
    --min-area 64
```

| `--mask-mode` | Behavior |
|---|---|
| `auto` *(default)* | Tries `alpha` → `bg_diff` (when `--bg-image` is passed) → `otsu`. |
| `alpha` | Uses RGBA alpha channel (`> 127`). Best for transparent cutouts. |
| `bg_diff` | Computes `absdiff` against `--bg-image` + Otsu + morphology. Recommended for light parts on light backgrounds. |
| `otsu` | Automatic polarity selection minimizing border touches. |

- **Temporal Stability & Optical Ray Telemetry (`JSONL v1.0`):** `--lock-votes 3`, `--recheck-interval 12`, Temporal Track Entropy Hold (`H_track`, `N=7`, `H > 0.70` / `< 0.45`), Outdoor Anti-Ghosting (`--bg-lr 0.0015`, `--ghost-static-frames 16`, `--sway-static-frames 22`, `heal_ghost_roi`), Cascaded `128 B` Uncertainty Gate (`--min-confidence 0.45`, `--max-topk-entropy 0.90`), and Pinhole Optical Ray Kinematics (`--camera-id`, `--hfov 70.0`).

---

## Reproducibility, Dual License & Boundaries

Dual licensed under an Open-Core model — see [LICENSE](LICENSE):
- **Part A — Python framework, `Q8` pure-integer kernels (`benchmarks_q8/core_q8/`, `benchmarks_q8/dvr_v1_5/`), HUD renderer, tests, docs & derived media:** MIT License (`Copyright (c) 2026 Tomás Perez Gorojovsky`).
- **Part B — Precompiled native binaries (`optic_nerve/libgeo60.so`, `optic_nerve/_bin/linux-x86_64/libgeo60.so`, `optic_nerve/_core/*.so`):** Proprietary Evaluation License — free for evaluation, research, and non-commercial use; reverse engineering is prohibited, and commercial deployment / custom domain cartridges are available under license upon request. **`v1.5.0` adds no new `.so` binaries.**

### Geo60 Ecosystem (`tpglexos`)

| Repository | Role | License |
| :--- | :--- | :--- |
| [**`optic-nerve`**](https://github.com/tpglexos/optic-nerve) | Pure-CPU CCTV perception, `64 B` gate & HUD | MIT + Eval Binary |
| [**`spatial-ray-solver`**](https://github.com/tpglexos/spatial-ray-solver) | Multi-sensor 3D ray fusion (`17.0 cm` RMSE) | MIT |
| [**`geo60-inline-inspection`**](https://github.com/tpglexos/geo60-inline-inspection) | Laser QA (`478 µs`, `97.12%` F1) & rotary telemetry | MIT + Eval Binary |
| [**`geo60-Blackbox`**](https://github.com/tpglexos/geo60-Blackbox) | Core `128 B` bytecode runtime binary | Eval Binary |
| [**`geo60-discrete-benchmark`**](https://github.com/tpglexos/geo60-discrete-benchmark) | Reproducible `50k` / MPEG-7 / Kimia benchmarks | MIT + Eval Binary |
| [**`lex-mcp-bridge`**](https://github.com/tpglexos/lex-mcp-bridge) | MCP tool bridge for edge perception | MIT |
