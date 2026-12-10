# Optic Nerve (`v0.8.3`)

**Pure-CPU, fixed-point integer (`uint8` / Q8) visual perception and temporal tracking front-end for `Geo60-512`.**
Runs fixed-camera motion detection, strict cast-shadow suppression, wind-sway ghost rejection, shape matching, and multi-frame tracking at **71.4 FPS active / 720+ FPS idle** on CPU alone — no GPU, no neural networks, no `GrabCut`, and no `Watershed`.
Designed for edge devices, embedded CCTV, industrial inspection, and deterministic pipelines consuming a **27.5 KiB** `Geo60-512` descriptor bank (fits entirely in L1d cache).

![Optic Nerve v0.8.3 CCTV Demo](assets/demo_preview.gif)

> **Platform Requirements (Precompiled Binaries):** The compiled `_core` extensions (`cpython-312-x86_64-linux-gnu.so`) target **Linux `x86_64` + Python `3.12`** (pure CPU; no GPU required). Windows, macOS, ARM64, and other Python minor versions are not supported by these prebuilt `.so` binaries.

---

## Architecture

```text
  Fixed-Camera Frame (BGR)
            │
            ▼
  ┌─────────────────────────────────────────┐
  │ Q8 Temporal EMA Background + MOG2(>200) │ ──▶ active_frac < 0.004 ──▶ IDLE GATE (720+ FPS, 0 calls)
  │ + Adaptive BG LR & Cast-Shadow Guard    │
  └───────────────────┬─────────────────────┘
                      │ active motion
                      ▼
  ┌─────────────────────────────────────────┐
  │ 5-Lane Integer Consensus (_core)        │  chroma + luma + edge + thermal + motion (Q8 sum == 256, >> 8)
  │ + Inter-Frame Delta & Shadow Trimming   │  zeros static background; rejects cast shadows & H.264 noise
  └───────────────────┬─────────────────────┘
                      │ 256×256 binary silhouette(s)
                      ▼
  ┌─────────────────────────────────────────┐
  │ Geo60-512 Blackbox Adapter + Uncertainty│  512 B uint8 in Z_240 + exact circular L1 search (< 0.15 ms)
  │ Cascaded Gate (dist_L1 -> H_top5 τ=400) │  rejects out-of-domain clutter as "unknown" (< 1 µs)
  └───────────────────┬─────────────────────┘
                      │ Top-K classes, confidence & H_top5
                      ▼
  ┌─────────────────────────────────────────┐
  │ Temporal Tracker (Class Lock & H_track) │  --lock-votes 3 / --recheck-interval 12 (>80% fewer encodes)
  │ + ENTROPY_SPIKE Hold & Wind-Sway Expiry │  H_track > 0.70 hold; STATIC_SWAY_GHOST expiry + BG heal
  └───────────────────┬─────────────────────┘
                      │ matured track (>= 5 frames)
                      ▼
  ┌─────────────────────────────────────────┐
  │ Reflex Gate / JSONL v1.0 / Optional SLM │  FAST_IDENTIFIED | LOCKED | ENTROPY_SPIKE | TRACKING_ONLY
  └─────────────────────────────────────────┘  Gray zone -> optional local Ollama SLM (at most 1 call/track)
```

---

## Verified Benchmarks (`v0.8.3`, Pure CPU, Single Thread)

Measured on real outdoor fixed-camera footage (`vtest.avi`, `768×576`, `10 FPS`) with a **strict out-of-sample temporal split** (`assets/cctv_bank_512.npz` built exclusively from frames `450–780`; evaluated on frames `15–449`, zero data leakage) plus a synthetic 4-class industrial conveyor & OOD stress suite:

| Metric | Measured (`v0.8.3`) | Notes |
| :--- | ---: | :--- |
| **Idle Gate Throughput** | **723.9 FPS** (`1.38 ms`) | `0 / 15` false alarms under cloud lighting drift + sensor noise |
| **Active Vision Throughput (`vtest.avi`)** | **71.4 FPS** (`14.00 ms`) | Pure CPU, single thread, full outdoor guard + Geo60-512 + tracker |
| **Temporal Jitter Reduction (`vtest.avi`)** | **37.0% → 2.6%** (`-93.0%`) | Class Lock (`lock_votes=3`) + `H_track` entropy hold (`N=7`) |
| **Descriptor Bank Footprint** | **27.48 KiB** disk / **32.50 KiB** RAM | `65` prototypes × `512 B uint8` (`pedestrian`, `vehicle`, `animal`) |
| **Encoder Call Reduction (Locked Tracks)** | **>80%** (`-85.7%` on 35-frame tracks) | `--lock-votes 3`, `--recheck-interval 12` (local or remote plugin) |
| **JSONL Event Spam Reduction** | **-92%** (`16` events / `435` frames) | Zero per-frame spam; schema `v1.0` compatible with `LEX MCP Bridge` |

---

## Temporal Stability & Outdoor Noise Rejection (`v0.8.3`)

To eliminate class flickering, persistent post-departure *ghost blobs*, wind-blown foliage triggers, and amorphous clutter misclassifications in outdoor fixed-camera scenes, `optic_nerve/outdoor_guard.py`, `geo60_adapter.py`, and `temporal_tracker.py` run four pure-CPU guards (`< 1 ms/frame` at `<= 256 px`):

1. **Track-Level Class Lock & Adaptive Cadence (`--lock-votes 3`, `--recheck-interval 12`):**
   Once a track accumulates `lock_votes` consistent confident classifications (excluding `"unknown"`), `locked_label` freezes permanently for that track and Geo60 encoder calls throttle to `1` every `recheck_interval` frames — cutting local or remote encoder calls by **>80%** while preventing mid-track class mutation during partial occlusions.
2. **Temporal Track Entropy Hold (`H_track`, sliding window `N = 7`):**
   Computes normalized Shannon entropy over the track's last `7` raw labels. When $H_{\text{track}} > 0.70$ (`ENTROPY_SPIKE`, e.g., during pedestrian crossings or momentary occlusion), the tracker freezes its last stable label and suppresses both event mutations and SLM wakeups until $H_{\text{track}} < 0.45$.
3. **Wind-Sway Ghost Expiration & Background Healing (`--sway-static-frames 22`, `--ghost-static-frames 16`, `--bg-lr 0.0015`):**
   - **Strict Cast-Shadow Rejection:** Runs `MOG2(detectShadows=True)` binarized strictly at `fg_mask > 200` (discarding shadow value `127` before morphology), reinforced by Lab chroma constancy (disable with `--no-shadow-reject`).
   - **Conservative Active BG Learning (`--bg-lr`):** Slows Q8 background adaptation and protects live track ROIs while a pedestrian pauses, accelerating automatically when the scene is idle (`0` active tracks).
   - **Wind-Sway Expiry (`STATIC_SWAY_GHOST`):** Any track active for `>= 22` frames whose net displacement and max travel from its origin stay `< 0.028` (normalized coordinates) expires as `STATIC_SWAY_GHOST` **regardless of high `motion_energy`** from wind-blown leaves/grass, immediately invoking `heal_ghost_roi(...)` to re-absorb that patch into the background. Objects that walked into the scene (`max_travel_dist >= 0.05`) and paused briefly are preserved.
4. **Cascaded Uncertainty Gate (`dist_L1` → `H_top5` with $\tau = 400.0$):**
   Controlled by `--min-confidence` (default `0.45`) and `--max-topk-entropy` (default `0.90`). Computes calibrated confidence from `dist_l1` and normalized Top-5 softmin Shannon entropy ($p_i \propto e^{-d_i / \tau}$, $\tau = 400.0$) in **`< 1 µs`**. Out-of-domain clutter (trash, bushes, partial shadows) failing either gate is emitted as `"unknown"` and adds zero votes toward `locked_label`.

### Core CLI Flags (`python3 -m optic_nerve`)

| Flag | Default | Purpose |
| :--- | :--- | :--- |
| `--source` | *(required)* | Fixed-camera video path (`.mp4` / `.avi`) |
| `--bank` | `assets/cctv_bank_512.npz` | Geo60-512 `.npz` descriptor bank (optional in tracking-only mode) |
| `--geo60-plugin` | `None` | Encoder plugin `'module:fn'` or `'/path/to/plugin.py[:fn]'` |
| `--lock-votes` | `3` | Confident matching votes required to freeze `locked_label` (`0` = off) |
| `--recheck-interval` | `12` | Frames between encoder rechecks once a track is locked |
| `--min-confidence` | `0.45` | Minimum Geo60 confidence `[0..1]`; below emits `"unknown"` |
| `--max-topk-entropy` | `0.90` | Maximum Top-5 softmin entropy (`tau=400.0`); above emits `"unknown"` |
| `--bg-lr` | `0.0015` | Conservative background learning rate while tracks are active |
| `--ghost-static-frames` | `16` | Immobile + low-`absdiff` frames before `GHOST_EXPIRED` + BG heal |
| `--sway-static-frames` | `22` | Zero-translation frames (`<0.028`) before `STATIC_SWAY_GHOST` + BG heal |
| `--no-shadow-reject` | `False` | Opt-out of strict `MOG2 (>200)` cast-shadow suppression |
| `--emit-events` | `None` | JSONL `v1.0` output path or `'-'` for stdout streaming |
| `--camera-id` | `"cam-01"` | Camera identifier attached to every track event for multi-camera solvers |
| `--hfov` | `70.0` | Horizontal field of view (degrees) for pinhole optical ray projection |

---

## Blackbox Packaging & Geo60-512 Plugin Contract

Following the blackbox release methodology of `Geo60`:
- `optic_nerve/_core/` ships `cue_consensus` and `fast_retina` as stripped compiled native extensions (`.so`) accompanied by public `.pyi` type stubs.
- `optic_nerve/geo60_adapter.py` treats `Geo60-512` strictly as a pluggable blackbox returning `(512,) uint8` in $\mathbb{Z}_{240}$ (`[0..239]`). Attach an external `Geo60-512` binary encoder (local or remote) via `--geo60-plugin module.path:callable`, `--geo60-plugin /path/to/plugin.py[:callable]`, or `GEO60_ENCODER_ENTRYPOINT`.

### Running Without `--geo60-plugin` (Tracking-Only Mode)

Out-of-the-box — when no `--geo60-plugin` is supplied (or the provided path does not exist) — Optic Nerve enters an explicit, transparent **Tracking-Only Mode** instead of emitting placeholder guesses:

- **Startup banner on `stderr`:**
  ```text
  [OPTIC NERVE] Running in TRACKING-ONLY mode (no --geo60-plugin loaded). Blobs will be emitted as "unclassified".
  ```
- **What runs out-of-the-box (pure CPU):** Q8 temporal EMA background model + idle gate short-circuit, cast-shadow & wind-sway ghost rejection, 5-lane integer consensus motion detection, multi-object centroid/IoU tracking, video overlays, and versioned JSONL (`schema_version: "1.0"`) edge events compatible with `LEX MCP Bridge`.
- **Deterministic neutral labels (zero random tags):** All `track_created`, `track_classified`, and `track_lost` events emit `label: "unclassified"` (`class: "unclassified"` / `final_class: "unclassified"`), `confidence: 0.0`, `confidence_tier: "TRACKING_ONLY"`, and `mode: "tracking_only"`.
- **Activating geometric classification:**
  ```bash
  optic-nerve \
    --source path/to/camera.mp4 \
    --bank assets/cctv_bank_512.npz \
    --geo60-plugin /path/to/geo60_plugin.py:encode_mask \
    --emit-events events.jsonl \
    --no-slm
  ```

---

## Building Custom Descriptor Banks (`python3 -m optic_nerve.build_bank`)

Compile your own compact, binary-compatible `.npz` descriptor bank (industrial parts, conveyor QA, inventory, microscopy, thermal silhouettes) from a folder with **one immediate subfolder per class** (`dataset/<class_name>/*.png|jpg`):

```bash
python3 -m optic_nerve.build_bank \
  --input-dir ./dataset \
  --output ./custom_bank_512.npz \
  --geo60-plugin /path/to/plugin.py:encode_mask \
  --mask-mode bg_diff \
  --bg-image ./bg_empty.png \
  --morph-variants \
  --min-area 64
```

### Mask Extraction Modes (`--mask-mode`)

| Mode | When to Use | Behavior |
| :--- | :--- | :--- |
| `auto` *(default)* | Mixed datasets | Tries `alpha` (if real transparency exists) → `bg_diff` (if `--bg-image` is provided) → `otsu` |
| `alpha` | Pre-cut RGBA PNG sprites | Uses alpha channel (`> 127`) directly as foreground mask |
| `bg_diff` | Fixed camera / conveyor / lightbox | Computes `absdiff` against `--bg-image <empty_bg.png>` + Otsu + `3×3` morphology |
| `otsu` | Centered high-contrast crops | Grayscale Otsu with automatic border-touching polarity selection (works on light or dark BG) |

### Best Practices & Quality Diagnostics
- **One folder per physical SKU/geometry:** Do not mix unrelated shapes under a single class directory.
- **Light objects on light backgrounds:** Use `--mask-mode bg_diff` (with an empty `--bg-image`) or `--mask-mode alpha` instead of `otsu` to avoid clipped silhouettes.
- **Morphological variants (`--morph-variants`, enabled by default; disable with `--no-morph-variants`):** Encodes original + `3×3` eroded + `3×3` dilated masks per sample (cropped with a `4 px` margin onto a centered `256×256` canvas, rejecting crops `< --min-area`) to absorb real-time segmentation jitter.
- **Interpreting the console quality report:** `build_bank` prints per-class image/prototype counts, **intra-class circular L1 dispersion**, **minimum inter-class L1 separation**, and final `.npz` size in `KiB`. Ideally `min_inter_class_l1` should be well above every class's `intra_l1_mean`; automatic `[WARN]` alerts flag ambiguous class pairs (`min_inter_class_l1 < 25`) or overlapping classes where `intra_l1_mean >= min_inter_class_l1`.

---

## Edge Event Payloads (JSONL, `schema_version: "1.0"`)

Optic Nerve emits zero-dependency **JSONL** events to a file (`--emit-events events.jsonl`) or `stdout` (`--emit-events -`) for direct piping to MQTT, ZeroMQ, webhooks, `LEX MCP Bridge`, or an external **3D spatial ray solver**.

Event types: `track_created`, `track_classified` (emitted on maturation, stabilized class/tier change, or `ENTROPY_SPIKE` hold entry with frozen label), `track_lost`, and periodic `heartbeat`. Every track event includes additive pinhole projection and kinematics fields (`camera_id`, `ray_azimuth_deg`, `ray_elevation_deg`, `angular_vel_deg_s`, and `entropy_spike`, rounded to 4 decimals) computed from `--hfov` and the frame aspect ratio:

- `camera_id`: camera identifier (`--camera-id`, default `"cam-01"`).
- `ray_azimuth_deg`: horizontal pinhole bearing in degrees (positive to the right of optical center).
- `ray_elevation_deg`: vertical pinhole elevation in degrees (positive above optical center).
- `angular_vel_deg_s`: `[d_azimuth_dt, d_elevation_dt]` in `deg/s` (`[0.0, 0.0]` on the first frame of a track).
- `entropy_spike`: `true` when the track is in `ENTROPY_SPIKE` hold ($H_{\text{track}} > 0.70$), `false` otherwise.

```json
{
  "schema_version": "1.0",
  "node_id": "cam-01",
  "event_type": "track_classified",
  "timestamp_ms": 1733765400000,
  "frame_idx": 24,
  "payload": {
    "track_id": 1,
    "class": "pedestrian",
    "label": "pedestrian",
    "confidence": 0.8485,
    "confidence_tier": "FAST_IDENTIFIED",
    "dist_l1": 985,
    "geo60_margin": 0.241,
    "bbox": [0.412, 0.305, 0.084, 0.219],
    "slm_invoked": false,
    "latency_ms": 9.82,
    "camera_id": "cam-01",
    "ray_azimuth_deg": -3.7261,
    "ray_elevation_deg": 4.9412,
    "angular_vel_deg_s": [12.4105, -0.825],
    "entropy_spike": false
  }
}
```

---

## License

- **Public wrapper, CLI, tracker, outdoor guard, bank builder, adapter, stubs, and tests (`optic_nerve/*.py`, `_core/*.pyi`, `tests/`):** [MIT License](LICENSE).
- **Compiled blackbox binaries (`optic_nerve/_core/*.so`) and precomputed bank (`assets/cctv_bank_512.npz`):** All Rights Reserved — provided strictly for non-commercial evaluation and reproducible benchmarking (see [LICENSE](LICENSE)).

---

## Quickstart

```bash
# 1. Install minimal dependencies (pure CPU)
pip install -r requirements.txt

# 2. Run the autonomous test suite (15 tests, zero warnings)
python3 -B -W error -m unittest discover -s tests -p 'test_*.py' -v

# 3. Run on a fixed-camera video clip (tracking-only out-of-the-box, or add --geo60-plugin)
python3 -m optic_nerve \
  --source path/to/camera.mp4 \
  --bank assets/cctv_bank_512.npz \
  --out output_annotated.mp4 \
  --no-slm

# 4. Compile a custom domain bank (.npz) from class-organized photos
python3 -m optic_nerve.build_bank \
  --input-dir ./dataset \
  --output ./custom_bank_512.npz \
  --geo60-plugin /path/to/plugin.py:encode_mask
```
