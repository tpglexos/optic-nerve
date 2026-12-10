# Optic Nerve (`v0.8.3`)

**Pure-CPU, fixed-point integer (`uint8` / Q8) visual perception and temporal tracking front-end for `Geo60-512`.**
Runs fixed-camera motion detection, shadow suppression, shape matching, and multi-frame tracking at **72 FPS active / 720+ FPS idle** on CPU alone — no GPU, no neural networks, no `GrabCut`, and no `Watershed`.
Designed for edge devices, embedded CCTV, and deterministic pipelines consuming a **27.5 KiB** `Geo60-512` descriptor bank (fits entirely in L1d cache).

![Optic Nerve v0.7.1 CCTV Demo](assets/demo_preview.gif)

> **Platform Requirements (Precompiled Binaries):** The compiled `_core` extensions (`cpython-312-x86_64-linux-gnu.so`) target **Linux `x86_64` + Python `3.12`** (pure CPU; no GPU required). Windows, macOS, ARM64, and other Python minor versions are not supported by these prebuilt `.so` binaries.

---

## Architecture

```text
  Fixed-Camera Frame (BGR)
            │
            ▼
  ┌─────────────────────────────┐
  │  Q8 Temporal EMA Background │ ──▶ active_frac < 0.004 ──▶ IDLE GATE (1.38 ms / 723.9 FPS, 0 calls)
  │  + Integer Cast-Shadow Supp.│
  └─────────────┬───────────────┘
                │ active motion
                ▼
  ┌─────────────────────────────┐
  │ 5-Lane Integer Consensus    │  chroma + luma + edge + thermal + motion (Q8 sum == 256, >> 8)
  │ + Spatial Motion Gate (_core)│  zeros static background; rejects parked vehicles & H.264 noise
  └─────────────┬───────────────┘
                │ 256×256 binary silhouette(s)
                ▼
  ┌─────────────────────────────┐
  │ Geo60-512 Blackbox Adapter  │  512 B uint8 in Z_240 + exact circular L1 search (0.12 ms)
  └─────────────┬───────────────┘
                │ Top-3 classes + margin_1_2
                ▼
  ┌─────────────────────────────┐
  │ Temporal Tracker (N=7 Vote) │  centroid/IoU association + 1/dist_L1 weighted majority voting
  └─────────────┬───────────────┘
                │ matured track (>= 5 frames)
                ▼
  ┌─────────────────────────────┐
  │ Reflex Gate / Optional SLM  │  FAST_IDENTIFIED | FAST_LOW_SIGNAL | FAST_AMBIGUOUS (0 ms)
  └─────────────────────────────┘  Gray zone -> optional local Ollama SLM (at most 1 call/track)
```

---

## Verified Benchmarks (`v0.7.1`, Pure CPU, Single Thread)

Measured on real outdoor fixed-camera footage (`vtest.avi`, `768×576`, `10 FPS`) with a **strict temporal split** (`cctv_bank_512.npz` built exclusively from frames `450–780`; evaluated out-of-sample on frames `15–199`, zero data leakage) plus a 60-frame chaotic-background fixed-camera stress suite:

| Metric | Measured (`v0.7.1`) | Notes |
| :--- | ---: | :--- |
| **Idle Gate Throughput** | **723.9 FPS** (`1.381 ms`) | `0 / 15` false alarms under cloud lighting drift + sensor noise |
| **Active Vision Throughput (`vtest.avi`)** | **72.3 FPS** (`13.82 ms`) | `fast_retina 10.89 ms` + `Geo60-512 2.41 ms` + `L1 match 0.120 ms` |
| **Descriptor Bank Footprint** | **27.48 KiB** disk / **32.50 KiB** RAM | `65` prototypes × `512 B uint8` (`pedestrian`, `vehicle`, `animal`) |
| **Matured Track Accuracy (`vtest.avi`)** | **90.0%** (`9 / 10` tracks) | Out-of-sample `pedestrian` tracks (`0` persistent parked-van tracks) |
| **Temporal Jitter Reduction** | **24.7% → 11.0%** (`-55.3%`) | `N = 7` inverse-distance weighted majority voting |
| **SLM Gate Efficiency** | **5 calls / 185 frames** | `5 / 10` matured tracks resolved in `0 ms` by deterministic reflex gate |

---

## Blackbox Packaging & Geo60-512 Plugin Contract

Following the blackbox release methodology of `Geo60`:
- `optic_nerve/_core/` ships `cue_consensus` and `fast_retina` as stripped compiled native extensions (`.so`) accompanied by public `.pyi` type stubs.
- `optic_nerve/geo60_adapter.py` treats `Geo60-512` strictly as a pluggable blackbox returning `(512,) uint8` in $\mathbb{Z}_{240}$ (`[0..239]`). Attach an external `Geo60-512` binary encoder via `--geo60-plugin module.path:callable`, `--geo60-plugin /path/to/plugin.py[:callable]`, or `GEO60_ENCODER_ENTRYPOINT`.

### Running Without `--geo60-plugin` (Tracking-Only Mode)

Out-of-the-box — when no `--geo60-plugin` is supplied (or the provided path does not exist) — Optic Nerve enters an explicit, transparent **Tracking-Only Mode** instead of emitting misleading placeholder classifications:

- **Startup banner on `stderr`:**
  ```text
  [OPTIC NERVE] Running in TRACKING-ONLY mode (no --geo60-plugin loaded). Blobs will be emitted as "unclassified".
  ```
- **What runs out-of-the-box (pure CPU):** Q8 temporal EMA background model + idle gate short-circuit, cast-shadow suppression, 5-lane integer consensus motion detection, multi-object centroid/IoU tracking, video overlays, and versioned JSONL (`schema_version: "1.0"`) edge events compatible with `LEX MCP Bridge`.
- **Deterministic neutral labels (zero random tags):** All `track_created`, `track_classified`, and `track_lost` events emit `label: "unclassified"` (`class: "unclassified"` / `final_class: "unclassified"`), `confidence: 0.0`, `confidence_tier: "TRACKING_ONLY"`, and `mode: "tracking_only"` (without matching placeholder vectors against the bank or invoking the SLM).
- **Activating geometric classification:** Pass a compiled `Geo60-512` encoder binary or your own custom plugin implementing `encode(mask_256: np.ndarray) -> np.ndarray` (shape `(512,)`, dtype `uint8`, values in `[0..239]`):
  ```bash
  # Plug in a compiled Geo60-512 encoder or custom 512-byte Z_240 plugin
  optic-nerve \
    --source path/to/camera.mp4 \
    --bank assets/cctv_bank_512.npz \
    --geo60-plugin my_encoder_module:encode_mask_512 \
    --emit-events events.jsonl
  ```

### Building Custom Descriptor Banks (`python3 -m optic_nerve.build_bank`)

Compile your own domain-specific `.npz` bank (industrial parts, inventory, microscopy, thermal silhouettes) from a folder organized with one immediate subfolder per class (`dataset/<class_name>/*.png|jpg`):

```bash
python3 -m optic_nerve.build_bank \
  --input-dir ./dataset \
  --output ./custom_bank_512.npz \
  --geo60-plugin /path/to/plugin.py:encode_mask \
  --mask-mode auto \
  --morph-variants \
  --min-area 64
```

- **Mask extraction modes (`--mask-mode`):** `alpha` (RGBA transparency), `bg_diff` (with `--bg-image <empty_bg.png>`), `otsu` (auto-polarity border check for light or dark backgrounds), or `auto` (`alpha` → `bg_diff` → `otsu`).
- **Morphological variants (`--morph-variants`, default on):** Encodes original + `3×3` eroded + `3×3` dilated masks per sample to absorb live segmentation jitter.
- **Quality diagnostics:** Prints per-class image/prototype counts, intra-class circular L1 dispersion, final `.npz` size in KiB, and warns (`[WARN]`) if any two distinct classes have minimum inter-class L1 distance `< 25`.

### Outdoor Anti-Ghosting, Wind-Sway, Class Lock & Confidence Gate (`v0.8.2–v0.8.3`)

To prevent persistent *ghost blobs*, wind-swaying foliage false alarms, class flickering, and amorphous-noise misclassifications in outdoor scenes, `optic_nerve/outdoor_guard.py`, `geo60_adapter.py`, and `TemporalTracker` apply lightweight pure-CPU guards (`< 1 ms/frame` at `<= 256 px`):

1. **Strict Cast-Shadow Rejection:** Runs `MOG2(detectShadows=True)` binarized strictly at `fg_mask > 200` (discarding shadow value `127` before morphology), reinforced by Lab chroma constancy to trim attached shadows and reject pure cast-shadow blobs (disable with `--no-shadow-reject`).
2. **Conservative Active Learning Rate (`--bg-lr`, default `0.0015`):** Uses a slow adaptive learning rate + selective Q8 background protection inside live non-ghost track ROIs so a briefly stopped pedestrian is not absorbed into the background, while accelerating adaptation automatically when the scene is idle (`0` active tracks).
3. **Inter-Frame Delta & Anti-Foliage Wind-Sway Ghost Expiry (`--ghost-static-frames 16`, `--sway-static-frames 22`):**
   - Newly uncovered static regions with near-zero internal `absdiff` expire (`GHOST_EXPIRED`) and heal immediately into the background model.
   - Tracks oscillating in place (wind-blown foliage/grass with high `motion_energy` but net displacement & max travel `< 0.028` for `>= 22` frames) expire as `STATIC_SWAY_GHOST` and heal immediately via `heal_ghost_roi(...)`, while objects that walked in (`max_travel_dist >= 0.05`) and paused are preserved.
4. **Track-Level Class Lock & Temporal Entropy Hold (`--lock-votes 3`, `--recheck-interval 12`):** Once a track accumulates `3` matching confident classifications, `locked_label` is frozen and Geo60 encoder calls throttle to 1 per `12` frames (`>85%` fewer local/remote calls). Over a sliding `N = 7` label window, if normalized Shannon entropy $H_{\text{track}} > 0.70$ (`ENTROPY_SPIKE` during crossings/occlusions), the tracker freezes its last stable label and suppresses event changes / SLM wakeups until $H_{\text{track}} < 0.45$.
5. **Confidence + Top-K Shannon Entropy Gate (`--min-confidence 0.45`, `--max-topk-entropy 0.90`):** Rejects amorphous out-of-domain silhouettes (trash, bushes, partial shadows) as `"unknown"` (zero lock votes) whenever `confidence < 0.45` or Top-5 softmin entropy ($p_i \propto e^{-d_i / \tau}$) exceeds `0.90`.

---

## Edge Event Payloads (JSONL, `schema_version: "1.0"`)

Optic Nerve can act as a standalone edge perception node emitting zero-dependency **JSONL** events to a file (`--emit-events events.jsonl`) or `stdout` (`--emit-events -`) for direct piping to MQTT, ZeroMQ, webhooks, or MCP servers.

Event types: `track_created`, `track_classified` (emitted only on maturation or stabilized class/tier change — zero per-frame spam), `track_lost`, and periodic `heartbeat`.

```json
{
  "schema_version": "1.0",
  "node_id": "cam-01",
  "event_type": "track_classified",
  "timestamp_ms": 1733765400000,
  "frame_idx": 21,
  "payload": {
    "track_id": 1,
    "class": "pedestrian",
    "confidence_tier": "FAST_IDENTIFIED",
    "dist_l1": 1842,
    "geo60_margin": 0.241,
    "bbox": [0.412, 0.305, 0.084, 0.219],
    "slm_invoked": false,
    "latency_ms": 9.82
  }
}
```

```bash
# Stream JSONL events to a file (or pass "-" for stdout piping)
python3 -m optic_nerve \
  --source path/to/camera.mp4 \
  --bank assets/cctv_bank_512.npz \
  --emit-events events.jsonl \
  --node-id cam-01 \
  --heartbeat-frames 50 \
  --no-slm
```

---

## License

- **Public wrapper, CLI, tracker, adapter, stubs, and tests (`optic_nerve/*.py`, `_core/*.pyi`, `tests/`):** [MIT License](LICENSE).
- **Compiled blackbox binaries (`optic_nerve/_core/*.so`) and precomputed bank (`assets/cctv_bank_512.npz`):** All Rights Reserved — provided strictly for non-commercial evaluation and reproducible benchmarking (see [LICENSE](LICENSE)).

---

## Quickstart

```bash
# 1. Install minimal dependencies (pure CPU)
pip install -r requirements.txt

# 2. Run the autonomous smoke test suite
python3 -m tests.test_smoke

# 3. Run on a fixed-camera video clip (SLM disabled by default for maximum speed)
python3 -m optic_nerve \
  --source path/to/camera.mp4 \
  --bank assets/cctv_bank_512.npz \
  --out output_annotated.mp4 \
  --no-slm

# 4. Optional: enable local Ollama SLM cortex for gray-zone tracks only
python3 -m optic_nerve \
  --source path/to/camera.mp4 \
  --bank assets/cctv_bank_512.npz \
  --out output_annotated.mp4 \
  --slm --slm-model qwen2.5:1.5b
```
