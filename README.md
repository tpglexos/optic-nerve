# Optic Nerve `v1.4.0` — Pure-CPU Visual Perception & Pure-Integer `Q8` Geometry (`Geo60` + `OPTIC_3D`)

[![Version: v1.4.0](https://img.shields.io/badge/Version-v1.4.0-58A6FF?style=flat-square&labelColor=0D1117)](RELEASE_NOTES_v1.4.0.md)
[![Q8 Pure Integer](https://img.shields.io/badge/Core-Q8%20Pure%20Integer-3FB950?style=flat-square&labelColor=0D1117)](#pure-integer-q8-spatial-geometry-layer-benchmarks_q8core_q8)
[![AST: 0 floats / 0 /](https://img.shields.io/badge/AST-0%20floats%20%2F%200%20%2F-3FB950?style=flat-square&labelColor=0D1117)](benchmarks_q8/REPRODUCE.md)
[![Tests: 91/91](https://img.shields.io/badge/Tests-91%2F91%20OK-3FB950?style=flat-square&labelColor=0D1117)](#verification--unit-tests)
[![ABI: 64B Cache-Aligned](https://img.shields.io/badge/ABI-64B%20Cache--Aligned-58A6FF?style=flat-square&labelColor=0D1117)](https://github.com/tpglexos/optic-nerve)
[![Compute: CPU-Only / AVX2](https://img.shields.io/badge/Compute-CPU--Only%20%2F%20AVX2-3FB950?style=flat-square&labelColor=0D1117)](#verified-benchmark-v100-vs-v090-single-thread-cpu-640x480-multi-target-stress)
[![Throughput: 174.2 FPS](https://img.shields.io/badge/Throughput-174.2%20FPS%20%7C%20109.8%20%C2%B5s%20Gate-D29922?style=flat-square&labelColor=0D1117)](#whats-new-in-v110)
[![License: MIT + Eval Binary](https://img.shields.io/badge/License-MIT%20%2B%20Eval%20Binary-30363D?style=flat-square&labelColor=0D1117)](#license)

**100% CPU, zero-GPU visual perception (`174.2 FPS` headless 1-thread throughput), single-pass `Geo60EvalResult` (`64 B`) + `109.8 µs` structural morphological gate, non-blocking async SLM arbiter (`11 → 2` SLM dispatches on real CCTV), `128 B` / `192 B` fixed-point classification powered natively by `libgeo60.so`, and AST-audited pure-integer `Q8` monocular calibration & multi-camera ground metrology in [`benchmarks_q8/`](benchmarks_q8/).**

> **Release Notes:** See [`RELEASE_NOTES_v1.4.0.md`](RELEASE_NOTES_v1.4.0.md) (`Q8` geometry & benchmarks) and [`RELEASE_NOTES_v1.3.0.md`](RELEASE_NOTES_v1.3.0.md) (`7`-tuple spatiotemporal novelty & `Stage 1.5b` ONNX CPU classifier).

## What's New in `v1.1.0` – `v1.4.0`

- **Unified `64-byte` evaluation output (`Geo60EvalResult`):** cache-line-aligned single-pass C ABI struct bundling `128 B` classification, structural distance, `orientation_sector`, scale descriptors, and native contour high-frequency metrics.
- **Morphological pre-gate (`109.8 µs` p50) + hysteresis `TemporalTracker`:** cuts async local SLM dispatches from `11` down to `2` (`-81.8%`) on real outdoor CCTV (`vtest.avi`, `580` frames) while sustaining **`174.2 FPS`** (`5.74 ms` p50) headless on a single CPU thread.
- **Explicit Open-Core Dual License:** MIT for Python orchestration, HUD renderer, and tests + free evaluation runtime binary (`libgeo60.so`).

<p align="center">
  <img src="assets/vtest_gate_demo.gif" alt="Optic Nerve v1.1.0 Real CCTV Gate Demo (vtest.avi)" width="760"/>
</p>

*Real outdoor CCTV gate execution (`vtest.avi`, `580` frames): `#3FB950` `FAST_IDENTIFIED`, `#58A6FF` `MORPH_CONFIRMED`, `#D29922` `SLM_DISPATCH` (`2/580`, `-81.8%`), and `#F85149` `MORPH_REJECTED` (`Gate p50: 109.8 µs`). Inspect keyframe strip: [`assets/vtest_gate_strip.png`](assets/vtest_gate_strip.png).*

### `v1.4.0` Perception & Pure-Integer `Q8` Showcases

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

---

## Architecture & Boundary (`PART A — MIT` vs. `PART B — Blackbox`)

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

---

## What's New in `v1.0.0` (Real-Time Async & Zero-Copy Pipeline Upgrade)

1. **Non-Blocking Async SLM Worker (`slm_cortex.py`, `temporal_tracker.py`):** Offloads gray-zone Ollama HTTP queries onto a single background daemon thread fed by `queue.Queue(maxsize=8)`. The perception loop never blocks (`0 ms` HTTP stall, dropping cleanly when saturated) and applies completed verdicts asynchronously onto active tracks.
2. **Zero Duplicate Resize / `Lab` & Batched Aligned FFI (`__main__.py`, `outdoor_guard.py`, `geo60_adapter.py`, `_geo60_ffi.py`):**
   - Shares the pre-downscaled `<= 256 px` frame with the native retina stage, uses `cv2.threshold(..., THRESH_BINARY)` for MOG2 mask binarization, and caches a single per-frame `BGR2LAB` plane lazily for outdoor cast-shadow rejection and ghost healing.
   - Replaces per-candidate `np.where` / `.copy()` overhead on binary `{0, 255}` `uint8` masks with direct in-place encoding into preallocated `64 B`-aligned `AlignedBank` rows and a single batched `geo60_search_batch_128` call per frame (`encode_and_search_batch`).
3. **24/7 Bounded Memory & Crossing Track Tie-Breaking (`temporal_tracker.py`):**
   - Bounds retired track history with `collections.deque(maxlen=256)` while preserving exact cumulative `jitter_summary()` counters for continuous 24/7 operation.
   - Combines linear velocity prediction `(cx + vx, cy + vy)` with native `geo60_distance_128` appearance tie-breaking during crossing trajectories (keeping `128 B` re-encoding active whenever active tracks are in proximity).
4. **Pre-Rendered Static HUD Template (`hud_renderer.py`):** Pre-renders static borders, cards, legends, region outlines, and fixed telemetry labels once into `_static_canvas`, resizes directly into the preallocated `1280×720` work canvas, and caches the locked inspector panels across unchanged frames (`-50.9%` HUD latency).
5. **Native Bundled `Geo60 128 B` Engine (`libgeo60.so`) & Contracts Preserved:** Keeps full compatibility with `--geo60-lib`, `GEO60_LIB_PATH`, custom `--geo60-plugin`, `--tracking-only`, `JSONL v1.0` optical rays, and `python3 -m optic_nerve.build_bank`.

---

## Verified Benchmark: `v1.0.0` vs. `v0.9.0` (Single-Thread CPU, `640×480` Multi-Target Stress)

![Optic Nerve v1.0.0 CPU Throughput, Async Tail Latency, and Memory Benchmarks](docs/media/benchmark_v1.png)

Measured head-to-head in isolated `1`-thread CPU processes (`cv2.setNumThreads(1)`, `assets/cctv_bank_128.npz`, `PruneMode.CONSERVATIVE`):

| Benchmark Condition | `v0.9.0` | `v1.0.0` | **`v1.1.0` (Measured)** |
|---|---:|---:|---:|
| **Headless Perception (`1`-Thread CPU, `--no-slm`)** | `11.87 ms` (`84.3 FPS`) | `7.61 ms` (`131.4 FPS`) | **`5.74 ms` p50 (`174.2 FPS`)** |
| **Native Structural Morphological Gate (`Geo60EvalResult`)** | `—` | `—` | **`109.8 µs` p50** (single-pass C ABI) |
| **Real CCTV `vtest.avi` (`580` Frames, Async SLM Gate)** | `—` | `11` SLM dispatches | **`2` SLM dispatches (`-81.8%`)**, **`106.8 FPS`** |
| **Bounding / Memory & Crossing Tie-Break** | `500` tracks (`4,641 KiB`) | `256` capped (`2,412 KiB`) | **`256` capped (`0` ID swaps, `94.5%` jitter cut)** |

> **Outdoor Resilience Demo (`docs/media/outdoor_shadow_stress.mp4`):** [Watch `960×540` H.264 Outdoor Shadow, Wind-Sway & Lighting Stress Clip](docs/media/outdoor_shadow_stress.mp4) (`24 FPS`, `0.89 MiB`) showing cast-shadow trimming, stop-and-go persistence, `-26%` / `+9%` lighting swings, and wind-sway foliage expiry + healing.

### Real CCTV Stress Capture (`vtest.avi`, `1280×720` HUD, Pure CPU)

Captured directly from `python3 -m optic_nerve --hud --prune-mode conservative --no-slm` on real fixed-camera outdoor CCTV (`vtest.avi`, `8.13 ms` median active vision / **`123.0 FPS`**, `35.6% → 1.6%` jitter reduction, `-95.5%`, `27` locked tracks, `366` skipped encoder calls over `580` frames).

Full-resolution H.264 capture (`1280×720`, `13.5 s`, `1.86 MiB`) for frame-by-frame inspection:

https://github.com/tpglexos/optic-nerve/raw/main/docs/media/real_cctv_stress.mp4

[Watch / Download `real_cctv_stress.mp4` (`1280×720`, `1.86 MiB`)](docs/media/real_cctv_stress.mp4)

---

## Quickstart & Real-Time Telemetry HUD (`--hud`)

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
```

---

## Building Custom `128 B` Descriptor Banks (`optic_nerve.build_bank`)

Organize reference photos with **one subfolder per SKU / physical geometry**:

```bash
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

---

## Temporal Stability, Outdoor Hardening & Optical Ray Telemetry (`JSONL v1.0`)

- **Track-Level Class Lock & Adaptive Cadence:** `--lock-votes 3`, `--recheck-interval 12`.
- **Temporal Track Entropy Hold (`H_track`, `N=7`):** Freezes stable labels during crossing/occlusion spikes (`H > 0.70`) until stabilized (`< 0.45`), emitting `entropy_spike: true`.
- **Outdoor Anti-Ghosting & Wind-Sway Expiry:** Strict MOG2 cast-shadow rejection (`> 200`), conservative learning rate (`--bg-lr 0.0015`), inter-frame delta ghost expiry (`--ghost-static-frames 16`), and wind-sway foliage expiry (`--sway-static-frames 22`) with automatic background healing (`heal_ghost_roi`).
- **Cascaded `128 B` Uncertainty Gate:** `--min-confidence 0.45` (`dist_scale = 1350.0`) + `--max-topk-entropy 0.90` (`tau = 85.0`) rejecting out-of-domain clutter as `"unknown"`.
- **Pinhole Optical Ray Kinematics (`--camera-id`, `--hfov 70.0`):** Every track event (`track_created`, `track_classified`, `track_lost`) includes `camera_id`, `ray_azimuth_deg`, `ray_elevation_deg`, `angular_vel_deg_s`, and `entropy_spike`.

---

## Pure-Integer `Q8` Spatial Geometry Layer (`benchmarks_q8/core_q8/`)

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

---

## Verification & Unit Tests

```bash
# Main perception suite (66 tests)
python3 -B -W error -m unittest discover -s tests -p 'test_*.py' -v

# Pure-integer Q8 AST audits & contract law suites (25 tests) — see benchmarks_q8/REPRODUCE.md
python3 -B -W error -m unittest discover -s benchmarks_q8/tests -p 'test_*.py' -v
(cd benchmarks_q8/core_q8 && sha256sum -c CORE_Q8_SHA256.txt)
```

---

## License

Dual licensed under an Open-Core model — see [LICENSE](LICENSE):
- **Part A — Python framework, `Q8` pure-integer kernels (`benchmarks_q8/core_q8/`), HUD renderer, tests, docs & derived media:** MIT License (`Copyright (c) 2026 Tomás Perez Gorojovsky`).
- **Part B — Precompiled native binaries (`optic_nerve/libgeo60.so`, `optic_nerve/_bin/linux-x86_64/libgeo60.so`, `optic_nerve/_core/*.so`):** Proprietary Evaluation License — free for evaluation, research, and non-commercial use; reverse engineering is prohibited, and commercial deployment / custom domain cartridges are available under license upon request.

---

## Geo60 Ecosystem (`tpglexos`)

| Repository | Role | License |
| :--- | :--- | :--- |
| [**`optic-nerve`**](https://github.com/tpglexos/optic-nerve) | Pure-CPU CCTV perception, `64 B` gate & HUD | MIT + Eval Binary |
| [**`spatial-ray-solver`**](https://github.com/tpglexos/spatial-ray-solver) | Multi-sensor 3D ray fusion (`17.0 cm` RMSE) | MIT |
| [**`geo60-inline-inspection`**](https://github.com/tpglexos/geo60-inline-inspection) | Laser QA (`478 µs`, `97.12%` F1) & rotary telemetry | MIT + Eval Binary |
| [**`geo60-Blackbox`**](https://github.com/tpglexos/geo60-Blackbox) | Core `128 B` bytecode runtime binary | Eval Binary |
| [**`geo60-discrete-benchmark`**](https://github.com/tpglexos/geo60-discrete-benchmark) | Reproducible `50k` / MPEG-7 / Kimia benchmarks | MIT + Eval Binary |
| [**`lex-mcp-bridge`**](https://github.com/tpglexos/lex-mcp-bridge) | MCP tool bridge for edge perception | MIT |
