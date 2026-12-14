# Optic Nerve `v1.1.0` — Pure-CPU Visual Perception & Temporal Tracking (Native `Geo60 128 B` AVX2)

[![ABI: 64B Cache-Aligned](https://img.shields.io/badge/ABI-64B%20Cache--Aligned-58A6FF?style=flat-square&labelColor=0D1117)](https://github.com/tpglexos/optic-nerve)
[![Compute: CPU-Only / AVX2](https://img.shields.io/badge/Compute-CPU--Only%20%2F%20AVX2-3FB950?style=flat-square&labelColor=0D1117)](#verified-benchmark-v100-vs-v090-single-thread-cpu-640x480-multi-target-stress)
[![Throughput: 174.2 FPS](https://img.shields.io/badge/Throughput-174.2%20FPS%20%7C%20109.8%20%C2%B5s%20Gate-D29922?style=flat-square&labelColor=0D1117)](#whats-new-in-v110)
[![License: MIT + Eval Binary](https://img.shields.io/badge/License-MIT%20%2B%20Eval%20Binary-30363D?style=flat-square&labelColor=0D1117)](#license)

**100% CPU, zero-GPU visual perception (`174.2 FPS` headless 1-thread throughput), single-pass `Geo60EvalResult` (`64 B`) + `109.8 µs` structural morphological gate, non-blocking async SLM arbiter (`11 → 2` SLM dispatches on real CCTV), and 128-byte fixed-point geometric classification powered natively by `libgeo60.so` (AVX2 Slot-0 Micro-VM) with a built-in `1280×720` live telemetry `--hud`.**

## What's New in `v1.1.0`

- **Unified `64-byte` evaluation output (`Geo60EvalResult`):** cache-line-aligned single-pass C ABI struct bundling `128 B` classification, structural distance, `orientation_sector`, scale descriptors, and native contour high-frequency metrics.
- **Morphological pre-gate (`109.8 µs` p50) + hysteresis `TemporalTracker`:** cuts async local SLM dispatches from `11` down to `2` (`-81.8%`) on real outdoor CCTV (`vtest.avi`, `580` frames) while sustaining **`174.2 FPS`** (`5.74 ms` p50) headless on a single CPU thread.
- **Explicit Open-Core Dual License:** MIT for Python orchestration, HUD renderer, and tests + free evaluation runtime binary (`libgeo60.so`).

<p align="center">
  <img src="assets/vtest_gate_demo.gif" alt="Optic Nerve v1.1.0 Real CCTV Gate Demo (vtest.avi)" width="760"/>
</p>

*Real outdoor CCTV gate execution (`vtest.avi`, `580` frames): `#3FB950` `FAST_IDENTIFIED`, `#58A6FF` `MORPH_CONFIRMED`, `#D29922` `SLM_DISPATCH` (`2/580`, `-81.8%`), and `#F85149` `MORPH_REJECTED` (`Gate p50: 109.8 µs`). Inspect keyframe strip: [`assets/vtest_gate_strip.png`](assets/vtest_gate_strip.png).*

![Optic Nerve v1.0.0 Real-Time Telemetry HUD & Async SLM Preview](docs/media/optic_nerve_hero.gif)

> **Live Pipeline Capture (`1`-thread CPU, `libgeo60.so` AVX2, `assets/cctv_bank_128.npz`, `250 ms` simulated slow SLM worker):**  
> Shows crossing-trajectory ID preservation with `128 B` tie-breaking, Class Lock (`87.9%–90.0%` Geo60 skips), and non-blocking async gray-zone resolution with `0 ms` FPS stall.  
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

Captured directly from `python3 -m optic_nerve --hud --prune-mode conservative --no-slm` on real fixed-camera outdoor CCTV (`vtest.avi`, `8.13 ms` median active vision / **`123.0 FPS`**, `35.6% → 1.6%` jitter reduction, `-95.5%`, `27` locked tracks, `366` skipped encoder calls over `580` frames):

![Real CCTV Pedestrian Crossing, Lamppost Occlusion & Class Lock](docs/media/real_cctv_crossing.gif)
*Crossing & occlusion (`f495..f549`, `854×480`, `2.71 MiB`): multi-pedestrian trajectory retention without ID switch (`ENTROPY HOLD`), green `Class Lock`, and live `16×8` `Geo60Bytecode` + `TOP-3 L1 RANKING` updates.*

![Real CCTV Multi-Track Lock Startup Sequence](docs/media/real_cam_secondary.gif)
*Multi-track startup & lock (`f025..f077`, `854×480`, `2.50 MiB`): initial detection from warmup background (`10.75 ms` median / `93.0 FPS`), concurrent `Class Lock` engagement (`-92.6%` jitter), and lamppost crossing hold.*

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

## Verification & Unit Tests

```bash
python3 -B -W error -m unittest discover -s tests -p 'test_*.py' -v
```

---

## License

Dual licensed under an Open-Core model — see [LICENSE](LICENSE):
- **Python framework, HUD renderer, tests & docs:** MIT License (`Copyright (c) 2026 Tomás Perez Gorojovsky`).
- **Precompiled native binaries (`optic_nerve/libgeo60.so`, `optic_nerve/_bin/linux-x86_64/libgeo60.so`, `optic_nerve/_core/*.so`):** Proprietary Evaluation License — free for evaluation, research, and non-commercial use; reverse engineering is prohibited, and commercial deployment / custom domain cartridges are available under license upon request.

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
