# Optic Nerve `v0.9.0` — Pure-CPU Visual Perception & Temporal Tracking (Native `Geo60 128 B` AVX2)

**100% CPU, zero-GPU visual perception, anti-ghost outdoor tracking, and 128-byte fixed-point geometric classification powered natively by `libgeo60.so` (AVX2 Slot-0 Micro-VM).**

![Optic Nerve Real CCTV Demo](assets/demo_preview.gif)

---

## What's New in `v0.9.0` (Migration from `512 B` $\mathbb{Z}_{240}$ → `128 B` `libgeo60.so`)

1. **Native Bundled `Geo60 128 B` Engine (`libgeo60.so`):** Works out-of-the-box on Linux `x86_64` with the hardened blackbox `libgeo60.so` binary (`64`-byte aligned contiguous banks, runtime-dispatched AVX2 `_mm256_sad_epu8` + scalar fallback). Override anytime via `--geo60-lib`, `GEO60_LIB_PATH`, or custom `--geo60-plugin`.
2. **4× Smaller Reference Banks (`8.12 KiB` RAM / `8.88 KiB` Disk):** Migrated `assets/cctv_bank_128.npz` (`65` prototypes × `128 B`, fitting comfortably inside L1d cache) and `python3 -m optic_nerve.build_bank` to the `128 B` contract — zero external plugin required to build custom `.npz` banks.
3. **Slot-0 Micro-VM Early Pruning (`--prune-mode`):** Supports `off`, `conservative` (default), `moderate`, and `aggressive` symmetric pruning via `geo60_search_top1_128` / `geo60_search_batch_128`.
4. **Calibrated `128 B` Confidence, Entropy & Reflex Gates:** All thresholds recalibrated to the `128 B` weighted integer L1 scale (`dist_scale = 1350.0`, `tau = 85.0`, `DIST_STRONG_MAX = 620`, `DIST_REJECT_MIN = 820`, `DIST_LOW_SIGNAL_MIN = 900`).
5. **Backward-Compatible `TRACKING-ONLY` Mode & JSONL `v1.0`:** Pass `--tracking-only` (or a missing `--geo60-plugin`) to emit `"unclassified"` with `confidence: 0.0`, zero random labels, and full pinhole optical ray kinematics (`ray_azimuth_deg`, `ray_elevation_deg`, `angular_vel_deg_s`, `entropy_spike`).

---

## Verified Benchmark: `v0.9.0` (`128 B` AVX2) vs. `v0.8.3` (`512 B` $\mathbb{Z}_{240}$)

Measured head-to-head on real fixed-camera CCTV (`vtest.avi`, 200 frames, single-thread CPU, `--no-slm`, `65`-prototype CCTV bank):

| Metric | `v0.8.3` (`512 B` $\mathbb{Z}_{240}$) | **`v0.9.0` (`128 B` `libgeo60.so` AVX2)** | Improvement |
|---|---:|---:|---:|
| **Bank Footprint (RAM / Disk)** | `32.50 KiB` / `27.48 KiB` | **`8.12 KiB` / `8.88 KiB`** | **`4.0×` smaller RAM** |
| **Per-Blob Geo60 Stage (Encode + Top-3)** | `5.901 ms` (`5.520` + `0.380`) | **`2.264 ms`** (`1.883` + `0.381`; Top-1 `0.105 ms`) | **`2.61×` faster (`2.93×` encode)** |
| **End-to-End Active Frame Latency (1-core)** | `66.77 ms` (`15.0 FPS`) | **`49.63 ms` (`20.1 FPS`)** | **`-25.7%` latency (`+34.5%` FPS)** |
| **Geo60 Encoder Calls (Class Lock)** | `275` (`52.3%` skipped) | **`179` (`69.0%` skipped)** | **`-34.9%` fewer calls** |
| **Locked Tracks / Jitter Reduction** | `10` locked (`-87.5%` jitter) | **`13` locked (`-89.7%` jitter)** | **`+30%` more locked tracks** |

---

## Quickstart

```bash
pip install -r requirements.txt

# 1. Run out-of-the-box with bundled 128B libgeo60.so + assets/cctv_bank_128.npz
python3 -m optic_nerve \
    --source video.mp4 \
    --prune-mode conservative \
    --emit-events events.jsonl \
    --out annotated.mp4 \
    --no-slm

# 2. Run in explicit TRACKING-ONLY mode (zero classification, emits "unclassified")
python3 -m optic_nerve --source video.mp4 --tracking-only --emit-events events.jsonl --no-slm

# 3. Override native binary path via env var or CLI flag
GEO60_LIB_PATH=/path/to/libgeo60.so python3 -m optic_nerve --source video.mp4 --no-slm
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

The builder prints per-class intra-L1 dispersion, minimum inter-class `128 B` Micro-VM distance, and automatic `[WARN]` alerts for ambiguous classes (`min_inter < 25`) or intra/inter overlap (`intra_mean >= min_inter`).

---

## Temporal Stability, Outdoor Hardening & Optical Ray Telemetry (`JSONL v1.0`)

- **Track-Level Class Lock & Adaptive Cadence:** `--lock-votes 3`, `--recheck-interval 12`.
- **Temporal Track Entropy Hold (`H_track`, `N=7`):** Freezes stable labels during crossing/occlusion spikes (`H > 0.70`) until stabilized (`< 0.45`), emitting `entropy_spike: true`.
- **Outdoor Anti-Ghosting & Wind-Sway Expiry:** Strict MOG2 cast-shadow rejection (`> 200`), conservative learning rate (`--bg-lr 0.0015`), inter-frame delta ghost expiry (`--ghost-static-frames 16`), and wind-sway foliage expiry (`--sway-static-frames 22`) with automatic background healing (`heal_ghost_roi`).
- **Cascaded `128 B` Uncertainty Gate:** `--min-confidence 0.45` (`dist_scale = 1350.0`) + `--max-topk-entropy 0.90` (`tau = 85.0`) rejecting out-of-domain clutter as `"unknown"`.
- **Pinhole Optical Ray Kinematics (`--camera-id`, `--hfov 70.0`):** Every track event (`track_created`, `track_classified`, `track_lost`) includes `camera_id`, `ray_azimuth_deg`, `ray_elevation_deg`, `angular_vel_deg_s`, and `entropy_spike` (ready to feed a 3D multi-camera spatial ray solver).

---

## Verification & Unit Tests

```bash
python3 -B -W error -m unittest discover -s tests -p 'test_*.py' -v
```

---

## License

See [LICENSE](LICENSE). The bundled `libgeo60.so` blackbox binary is subject to the Geo60 Proprietary Evaluation License.
