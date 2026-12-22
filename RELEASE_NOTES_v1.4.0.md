# Optic Nerve `v1.4.0` — Pure-Integer `Q8` Calibration & Multi-Camera Benchmarks

`v1.4.0` integrates the `v1.3.0` perception stack (`stage15_ir`, `stage15b_dnn`, `spatial_ray_solver`, `cctv_night`, `novelty_table`, `event_runner`, `inline_inspection`, and updated `libgeo60.so`) with three AST-audited pure-integer `Q8` geometry kernels and reproducible Track A/A2/B/B2 benchmarks in `benchmarks_q8/`.

## Licensing & Architecture Boundary
- **Dual License:** `Part A: MIT` covers Python code, tests, docs, media, and the three pure-integer `Q8` kernels in `benchmarks_q8/core_q8/`; `Part B: Proprietary Evaluation License` applies to `libgeo60.so` and `_core/*.so`.
- **Front-end vs. `Q8` cores:** Front-end Python code handles image/video I/O, LSD segments, `k1` radial warp, RANSAC, and optional `YOLOX-S` CPU detection; the three `Q8` kernels contain `0` floats, `0` `/` divisions, `0` `sqrt` calls, and `0` external imports (`//` restricted to audited integer helpers in `manhattan_3vp_core_q8_v1_2.py` [7 functions] and `ground_ratios_q8.py` [1 function]; `0` `//` in `track_filter_q8.py`).

## New in `benchmarks_q8/`
- **Core kernels (`SHA-256` verified in `benchmarks_q8/core_q8/CORE_Q8_SHA256.txt`):**
  - `manhattan_3vp_core_q8_v1_2.py`: 3-VP Manhattan estimation with `k1_at_f_bound` (`max_k1_at_f_q8 = 90`, `~0.352`), `no_warped_2vp_fake`, and `low_axis_support` flagging.
  - `ground_ratios_q8.py`: projective cross-ratio height (`h_p / Z_c`, dimensionless `Q8`, safe at `vz = 0`), optional ground projection, and `feet_occluded`.
  - `track_filter_q8.py`: division-free `side_border_crop` and `occlusion_jump` filtering without poisoning track history.
- **Public datasets & redistribution:** No restricted datasets (`YorkUrbanDB`, `EPFL CVLab POM`) or private footage are redistributed; only URLs, licenses, `SHA-256` manifests, pure derived charts, synthetic renders, and 6 `CC0`/Public Domain Wikimedia demos (`benchmarks_q8/media/demos_cc0_pd/DEMOS_LICENSE.md`).

## Key Benchmark Results & Caveats
Full tables and methodology live in `benchmarks_q8/BENCHMARKS.md`.
- **Track A (`YorkUrbanDB` `test-51`, uncalibrated `v1.1+Q8`):** `50/51` (`98.0%`) accepted; `vert p50/p90/mean = 0.83° / 2.09° / 1.45°`; geodesic `SO(3) p50/p90/mean = 1.47° / 4.59° / 2.48°` (`5.96°` mean if rejected `P1020854` is penalized at `180°`). Contextual contrast only against Denis, Elder & Estrada (ECCV 2008, calibrated baseline without a closed-form `Frame Error` equation).
- **Track A2 (`v1.2+Q8` multi-camera & hard negatives):**
  - `Group C` (`36` photos, `30` with EXIF `f35`): `33/36` (`91.7%`) coverage; `C1_standard` `f_err p50 = 10.44%`, `C3_tele_or_indoor` `p50 = 10.76% / p90 = 15.81%`, `C2_wide_barrel` `p50 = 33.17% / p90 = 176.10%` (1-VP frontal ill-conditioning on `03`/`06`). Clamped `k1_at_f min` from `-2.9927` (`v1.1`) to `-0.1857`.
  - `Group B (20)` regression (non-blind): `20/20` (`100.0%`) rejected.
  - `Group B2 (46)` fresh negatives: `31/46` (`67.4%`) rejected raw (conservative bound due to Wikimedia label noise; `dense_vegetation 8/8`, `diagonal_stairs_paths 8/8`).
- **Synthetic 3D Manhattan multiresolution gate (`480p / 720p / 1080p`, overscanned `1.6x`):** `7/7` valid accepted, `2/2` gridless rejected; `5/7` valid scenes at `1.00%–3.83%` focal error (`0.05°–0.68°` horizon), `480p Wide Barrel` at `9.37%`, and `720p Barrel (f=1050, k1=-0.20)` falling back to `k1=0` (`38.75%`) because `|k1_at_f| = 0.425 > 0.352`.
- **Track B1 (`EPFL CVLab POM`, `360×288 @ 25 fps`):**
  - `terrace1_c0` blind `v1.2+Q8` single frame: `f = 430.88` vs Tsai `438.30 px` (`1.69%`), `k1 = -0.1200` vs `-0.1004`; ground error `p50 = 0.57 cells / 14.4 cm` (`Sim(2)` global, vs `~10 cm` quantization floor for `25 cm` cells).
  - `passageway1_c0` horizon check: `v1.2 blind` (`y = 44.2 px`) sits `0.8 px` from the physical sweep minimum (`y = 45 px`), reducing clipping errors `73 → 0`, `CV p50` `9.96% → 2.85%`, and `|r|` `0.972 → 0.170` vs `calibration-passageway.txt` (`y = 80.9 px`).
  - Separated CPU cost: `YOLOX-S` `~1.5–2.4 s/frame` vs `ground_ratios_q8` (`~5.4–12.9 µs/obs`) and `track_filter_q8` (`~3.1–6.3 µs/obs`).
- **Track B2 (`EPFL terrace1` `c0/c1/c2` + `track_filter_q8`):**
  - `c1` blind: `f = 423.00` vs `424.55 px` (`0.37%`); `c2` blind: honest `Err(no_valid_orthogonal_3vp_triplet)`.
  - Mode A (`calib_gt` vs `gt_terrace1.txt`): `c0` unfiltered (`Recall 73.4% / Prec 90.2% / F1 80.9%`), `c0` filtered (`55.6% / 94.4% / 70.0%`), `Fused c0+c1+c2` (`84.1% / 90.5% / 87.2%`, `p50 = 0.62 cells / 15.6 cm`, `62` rescued `(frame, pid)` pairs; fusion overhead `0.381 ms/frame`).
  - Mode B (`blind_v1_2` `c0+c1` out-of-sample): `F1 74.3% → 85.0%` (`61.9 cm p50` under `Sim(2)` without common `k1`/homography).
- **Internal 4-camera sanity check (footage withheld):** Ratios-only chart in `benchmarks_q8/media/chart_internal_4cam_ratios.png` (`0` real images); cross-camera dimensionless height ratio `CR_3/CR_2 = 1.357` (blind) / `1.441` (ref) vs `1.406` expected and `2.092` naive baseline (`CR_4/CR_2 = 1.325 / 1.345`, `n = 2` upright frames). Positive `r(y2, h)` residual noted as an open pitch/focal check.

## Breaking / Hygiene Changes
- Removed hardcoded local paths in `optic_nerve/stage15b_dnn.py` (`YOLOX_S_MODEL_PATH`) and optional integration tests (`LEX_MCP_BRIDGE_ROOT`, `OPTIC_NERVE_LEGACY_SEED6_JSON`).
