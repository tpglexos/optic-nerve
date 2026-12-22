# Optic Nerve `v1.3.0` — Release Notes

**Release Date:** `2026-12-20`  
**Base:** Frozen from validated `optic_nerve_v1_1_dev` (`66/66` unit tests OK, `29`-window multiday DVR baseline verified, `0` `LexStateStore` errors).

## Key Improvements over `v1.2.0`

### 1. Multiday `7`-Tuple Spatiotemporal Novelty & Noise Exclusion (`optic_nerve/novelty_table.py`)
- Extended `SpatialTemporalNoveltyTable` to pure-integer **`7`-tuple keys**:  
  `(cam_id, sector_bin, h_bucket, dur_bucket, hour_bucket, is_ir_mode, semantic_class_id)` via deterministic `SEMANTIC_CLASS_TO_ID` / `encode_semantic_class_id()`.
- Preserved full backward compatibility with `4`-tuple and `6`-tuple JSON seeds (including `load_json()` and fallback lookup on legacy `6`-tuple tables).
- Added `exclude_noise_classes: bool = False` (enabled by default in `EventRunnerConfig.indoor_residential(...)`): when `True`, `SHADOW_OR_GLARE` and `STATIC_ARTIFACT` return non-alert **`novelty_bucket = "EXCLUDED"`** (`novelty_score_q8 = 0`, verified compatible with `LexStateStore.ingest_jsonl_line()`) without mutating `_counts_q4`.
- **Measured impact (`29` clips, `249,616` frames, `17/12` vs `19/12`):** `VEHICLE_DETECTED` (`19/12 → 17/12`) improved from `0/22` (`0.0%`) `NOVEL` under `6`-tuple to **`22/22` (`100.0%`) `NOVEL`** under `7`-tuple.

### 2. Additive DNN Traceability in `JSONL v1.0` (`optic_nerve/event_runner.py`)
- Emits optional fields `det_bbox`, `dnn_frame_idx`, `dnn_ts_ms`, and `dnn_slot` for the winning DNN snapshot (`F1`/`F2`/`F3`, or `null` when DNN is disabled/unmatched).
- Keeps `schema_version: "1.0"`, `timestamp_ms` (`first_ts_ms`), `bbox` (`last_bbox` normalized), and `dnn_frame_slot` intact; `100%` compatible with `LexStateStore.ingest_jsonl_line()`.
- Verified `dt = 0–1 s` exact OSD alignment and pixel-exact `det_bbox` replay directly from JSONL with zero re-inference.

### 3. Stationary Vehicle Out-of-Order Dedup Fix & Configurable `CAM 2` Upper-Glass Guard (`optic_nerve/stage15b_dnn.py`)
- **Fixed concurrent-track parked-vehicle leak (`#03/#04`):** `DnnSpatialDedupCache.check_and_record_with_reason()` now uses `abs(ts - t0)` and monotonic `max(ts, t0)` refresh so overlapping tracks whose shorter sibling closes first no longer bypass `window_s` / `stationary_vehicle_window_s` due to negative `ts - t0`.
- **Site-configurable exclusion zones (`exclude_det_zones_norm`):** supports `(cx_min, cx_max, cy_max, y2_max, h_max)` normalized boxes in `Stage15bConfig`.
- **Residential presets (`Stage15bConfig.residential_cam(cam_id)` & `EventRunnerConfig.indoor_residential(cam_id)`):**
  - `CAM 1`: `PERSON_DETECTED` + `VEHICLE_DETECTED`, `stationary_vehicle_window_s=90.0`.
  - `CAM 2`: `PERSON_DETECTED` + configurable upper-zone bleed guard (`exclude_det_zones_norm`) to filter exterior reflections while preserving full-body indoor circulation.
  - `CAM 3–4`: `PERSON_DETECTED`, no exclusion zone.

## Multiday Seed Reference
- Initial `7`-tuple seed (built from `17/12` + `19/12`, `1,242` clean non-noise events across `560` `7`-tuple cells, `exclude_noise_classes=True`):  
  `v130_release_audit/novelty_table_17_19_7tuple.json`
- *Note:* `novelty_table_17_19_7tuple.json` was generated prior to enabling the `CAM 2` upper-glass filter; under `v1.3.0`, exterior glass bleed on `CAM 2` is filtered at Stage 1.5b before scoring/recording.

## Verification
- Unit suite: `66/66 OK` (`PYTHONDONTWRITEBYTECODE=1`).
- Real `CAM 2` spotcheck (`3` clips, `19,632` frames): `M1/M2/M4` filtered (`excluded_zone`), `M3/E3` preserved (`PERSON_DETECTED`), `LexStateStore` `130/130 OK` (`0` errors).
- Binary & source integrity sealed in `SHA256SUMS.txt`.
