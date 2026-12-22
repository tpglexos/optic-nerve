# Showcase Media Sources & Telemetry

This document records the provenance, licensing status, preprocessing parameters, and real solver telemetry for the derived showcase GIFs in `docs/media/`. Raw `.mp4`/`.webm` source videos are excluded from the repository.

---

## 1. `docs/media/hero_bangkok_pd.gif`

- **Source:** Wikimedia Commons — `File:Bangkok_Traffic_During_Enduring_Partners_26_(1009429).webm`
- **License / Status:** Public Domain in the United States (DVIDS / U.S. military public release as documented on Wikimedia Commons).
- **Source File Metadata:** `1920x1080`, `30 fps`, AV1 (`duration = 23.533 s`)
- **Source SHA-256:** `1ac2a7029d369a92f737ee96e051c67a97ce30ac31325354cb6facd66fc529de`
- **Trimmed Window:** `16.0 s – 22.0 s` (cleanly after scene cut at `14.674 s`, stable camera segment)
- **Crop:** None (`1920x1080`)
- **Derived GIF:** `840x420`, `44` frames (`stride=4`, `~9.1 fps`, quantized 64-color palette), `3.589 MiB`
- **Real Solver Telemetry (`v1.2+Q8` + `YOLOX-S` + `core_q8`):**
  - Calibration frame: `calib_frame = 90` (frames `0` and `60` deviated toward foreground bamboo/sign edges with `f_est = 4931.72 px` / `4455.0 px`; frame `90` locked cleanly onto the street/curb/viaduct horizon)
  - `f_est_px = 1096.88`, `k1_est_at_f720 = 0.0`, `horizon_y_px = 561.42`
  - `vert_axis_source = q8_3vp_idx0`, `low_axis_support = false`, `pitch_deg = 1.12`, `roll_deg = 1.57`, `n_inliers = [209, 37, 71]`
  - Detections & Tracking: `2` unique persons, `24` unique vehicles; `track_filter_q8` counts: `clean = 24`, `feet_occluded = 45`, `side_border_crop = 6`, `occlusion_jump = 0`
  - Latency: `YOLOX-S = 152.1 ms/frame` vs. `Q8 core = 15.0 us/obs` (`0` floats)

---

## 2. `docs/media/hero_crosswalk_radar.gif`

- **Source:** Pexels (`19751858-hd_1080_1920_30fps.mp4`) — derived GIF only; raw `.mp4` excluded from repo, subject to verification of current Pexels license terms before public redistribution.
- **Source File Metadata:** `1080x1920`, `30 fps`, H.264 (`duration = 7.000 s`, `210` frames)
- **Source SHA-256:** `b9bb352ddbf924c7334a218bae8dbf331d86ebe6a489a45dce23f55a2f0377bc`
- **Trimmed Window:** `0.0 s – 6.5 s`
- **Crop:** `crop=1072:1920:4:0` (removed 4 px black side bars; zero residual black borders)
- **Derived GIF:** `800x608`, `38` frames (`stride=5`, `~9.1 fps`, quantized 64-color palette), `3.246 MiB`
- **Real Solver Telemetry (`v1.2+Q8` + `YOLOX-S` + `core_q8`):**
  - Calibration frame: `calib_frame = 0`
  - `f_est_px = 2085.0`, `k1_est_at_f720 = 0.0`, `horizon_y_px = 577.21`
  - `vert_axis_source = planar_2vp_implied_z`, `low_axis_support = true` (honestly flagged 1-VP frontal facade with `0` Z-axis lines), `pitch_deg = 10.4`, `roll_deg = 0.0`, `n_inliers = [176, 26, 0]`
  - Detections & Tracking: `169` unique persons, `21` unique vehicles; `track_filter_q8` counts: `clean = 370`, `feet_occluded = 67`, `side_border_crop = 9`, `occlusion_jump = 0`
  - Latency: `YOLOX-S = 158.4 ms/frame` vs. `Q8 core = 6.7 us/obs` (`0` floats)
