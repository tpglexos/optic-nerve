# Benchmarks & Methodological Caveats (`OPTIC_3D` `Q8` Stack)

> Every metric below is backed by the JSON summaries in [`results/`](results/). Third-party dataset images/videos are **not** bundled; see [`LICENSE_AUDIT.md`](LICENSE_AUDIT.md) and [`REPRODUCE.md`](REPRODUCE.md).

---

## 1. Architecture Boundary & CPU Cost Breakdown
| Stage | Implementation | Arithmetic | Measured CPU Cost |
| :--- | :--- | :--- | :--- |
| **Detector (`YOLOX-S 640×640`)** | OpenCV `cv2.dnn` CPU | `float32` | **`1,473–1,537 ms/frame`** (`terrace1`), `~1.5–2.4 s/frame` |
| **Blind 3-VP Front-End** | LSD + radial warp + RANSAC | `float64` + `Q8` core | **`~4.0–6.1 s/image`** (`v1.2` full) / `~0.8–1.0 s` (`k1=0`) |
| **`ground_ratios_q8.py`** | Pure integer `Q8/Q16` | `0` floats, `0` `/`, `1` `//` helper | **`5.4–12.9 µs/obs`** |
| **`track_filter_q8.py`** | Pure integer `Q8` | `0` floats, `0` `/`, **`0` `//`** | **`3.1–6.3 µs/obs`** |
| **Multi-Camera Ground Fusion** | `Sim(2)` + greedy match | Python | **`0.381 ms/frame`** |

---

## 2. Track A — `YorkUrbanDB test-51` (Blind Uncalibrated vs. GT `Y-down`)
![Track A Progression](media/bar_track_a_progression.png)

- **GT convention fix (`Y-down`):** `YorkUrbanDB` stores `vp_orthogonal` in Y-up coordinates (`vp_cv = diag(1, -1, 1) @ vp_orthogonal`, `pp_0based = (306.551, 250.454)`, `f_gt = 674.918 px`).
- **Why `v1.0.1` showed `strict_vert ≈ 89°`:** `v1.0.1` picked an arbitrary axis order (`min_vp_axis p50 = 2.51°`, `p90 = 9.93°`), whereas `v1.1+Q8` selects the vertical axis explicitly (`n_col1_match = 50/50`):
  - **Coverage:** `80.4%` (`41/51` in `v1.0.1`) → **`98.0%` (`50/51` in `v1.1+Q8`)**.
  - **Strict vertical error (`n=50`):** **`0.83°` p50 / `2.13°` p90** (`1.45°` mean; `k1=0` baseline: `0.88°` p50 / `3.44°` p90, `47/51`).
  - **`SO(3)` geodesic error (`n=50`):** **`1.47°` p50 / `4.59°` p90 / `2.48°` mean**. Including the single rejected scene (`P1020854`) penalized at `180°` yields **`5.96°` mean** (`4.85°` p90).
  - **Contextual contrast vs. Denis, Elder & Estrada (ECCV 2008, Fig. 5a):** ECCV 2008 baselines (`~4–5°` Edge-Based Newton/EM) operated on **calibrated** intrinsics, whereas `v1.1+Q8` runs **blind & uncalibrated** (`f_rel p50 = 5.70%`, `p90 = 21.10%`).

---

## 3. Track A2 — `Group C` Multi-Camera (`n=36`) & Hard Negatives (`Group B` / `B2`)
![Track A2 Multi-Camera & Negatives](media/bar_track_a2_multicam.png)

| Subset | `v1.2+Q8` Coverage / Rej | `f_rel p50` / `p90` | Key Finding & Caveat |
| :--- | :---: | :---: | :--- |
| **`Group C` Total (`36`)** | `91.7%` (`33/36`) | `15.4%` / `149.8%` | `EXIF f_gt` available on `30/36` (`27` accepted) |
| **`C1_standard` (`16`)** | `87.5%` (`14/16`) | **`10.44%`** / `46.25%` | `k1_at_f` bound blocks `P1040826`-style collapse (`-2.9927 → -0.1857`) |
| **`C2_wide_barrel` (`12`)** | `91.7%` (`11/12`) | `33.17%` / **`176.1%`** | Wide-angle tail remains noisy (`EXIF f_gt` nominal without crop/warp) |
| **`C3_tele_or_indoor` (`8`)** | `100.0%` (`8/8`) | **`10.76%`** / `15.81%` | Tight indoor/telephoto focal recovery |
| **`Group B` Regression (`20`)** | **`100.0%` rejected** | — | Zero false positives (improved from `19/20` in `v1.1`) |
| **`Group B2` Raw (`46`)** | **`67.4%` raw rejected** (`31/46`) | — | `100%` on `dense_vegetation` (`8/8`) & `diagonal_stairs_paths` (`8/8`); some `curved_facades_arches` & `night_motion_blur` scenes contain real Manhattan background buildings (label noise) |

---

## 4. Track B — `EPFL CVLab POM` Falsifiable Horizon Test (`passageway1` & `terrace1`)
![Track B Horizon Sweep](media/scatter_track_b_horizon_sweep.png)

- **`passageway1_c0` (`360×288`, `k1=0`):**
  - Dataset homography `H_gnd` implies `y_hor = 80.9 px`, producing **`CV p50 = 9.96%`**, `|r(depth, h)| = 0.972`, and **`73` degenerate errors** (`person_height_above_max`).
  - A physical sweep `y_hor ∈ [40..90] px` finds the global minimum at **`y_hor = 45 px`** (`CV 2.25%`, `slope 0.26 Q8/100`, `2` errs), matching **`v1.2+Q8` blind (`y_hor = 44.2 px`, `CV 2.85%`, `|r| = 0.170`, `0` errs)**.
- **`terrace1_c0` (`360×288`, Tsai `k1`):** `v1.2+Q8` blind recovers `f = 430.9 px` (`1.69%` vs `438.3 px`) and `y_hor = 26.2 px` (vs `24.0 px`). Ground error vs `gt_terrace1.txt`: **`0.57` cells (`14.4 cm` p50)** against a **`~10 cm` quantization floor** (`25 cm` GT grid cells), `Recall = 73.4%`, `Precision = 90.2%`.

---

## 5. Track B2 — Multi-Camera Fusion (`terrace1 c0+c1+c2`) & `track_filter_q8`
![Track B2 Fusion vs GT](media/scatter_track_b2_fused_vs_gt.png)
![Track B2 Ablation](media/bar_track_b2_ablation.png)

- **Important baseline note:** Unfiltered `c0` achieves `F1 = 80.9%` (`Recall = 73.4%`, `Precision = 90.2%`), while `track_filter_q8` raises single-camera `c0` Precision to `94.4%` at `F1 = 70.0%` (`Recall = 55.6%`) by dropping border/jump frames (`CV p90: 4.77% → 2.57%` on `c0`, `6.80% → 3.34%` on `c1`; `c1` slope `7.10 → 1.38 Q8/100`).
- **Mode A (`Calib GT`, `c0+c1+c2`):** Multi-camera fusion recovers occluded/cropped detections (`+62` rescues over `c0`), boosting **Recall `55.6% → 84.1%`** and **F1 `70.0% → 87.2%`** (`Precision = 90.5%`, **`15.6 cm` p50 / `31.8 cm` p90**).
- **Mode B (`Blind OOS`, `v1.2` `c0+c1`, `36` dev / `12` holdout frames):** `c2` is honestly rejected by `v1.2` (`no_valid_orthogonal_3vp_triplet`); fusing blind `c0+c1` via `Sim(2)` raises **Recall `60.2% → 78.7%`** and **F1 `74.3% → 85.0%`** at **`61.9 cm` p50** (expected penalty of blind 2-view `Sim(2)` without `H_gnd`).

---

## 6. Standalone 9-Scene Multiresolution Synthetic Gate (`tests/synthetic_track_a_v1_0_1_multires.py`)
- **Result (`7/7` valid 3D Manhattan accepted, `2/2` gridless rejected = `100.0%`):** `mean_f_rel_err = 8.37%` (vs `22.73%` at `k1=0`, `-14.36%`), `mean_hor_err = 1.70°` (vs `3.99°`, `-2.29°`).
- **Honest `k1_at_f` bound behavior (`syn_720p_barrel_m020_f1050`):** At `f = 1050 px, h = 720, k1 = -0.20`, the physical distortion parameter is `|k1_at_f| = 0.20 * (1050/720)^2 = 0.425 > 0.352` (`max_k1_at_f_q8 = 90 Q8`). By design, `v1.2+Q8` rejects `k1 = -0.20` and falls back to `k1 = 0` (`f_est = 1456.88`, `+38.75%`, `hor_err = 8.27°`), demonstrating the algebraic bound guard without masking it.

---

## 6. Internal 4-Camera Fixed-Mount Validation (Privacy-Withheld)
Evaluated offline on `4` fixed indoor/porch cameras (videos and site-specific configs withheld for privacy; see anonymous numeric chart [`media/chart_internal_4cam_ratios.png`](media/chart_internal_4cam_ratios.png)):
- Cross-camera dimensionless human height ratio **`CR_3 / CR_2 = 1.36` (`v1.2+Q8` blind) / `1.44` (`ref`)** matches the scaled multi-zone geometry (**`1.41`**, `-3.5%` / `+2.5%`) and refutes naive uniform-tile scaling (**`2.09`**, `-35.1%` / `-31.1%`).
- **Open limit:** Positive within-camera depth correlation `r(y2, h)` (`+0.44` to `+0.88`) persists under steep downward tilts and overhead framing, and steps `s >= 1` clip the upper body (`0` uncropped step observations).
