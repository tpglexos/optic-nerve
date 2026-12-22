# License & Redistribution Audit (`github_release_staging`)

## 1. Existing Repository (`optic_nerve_v1_3_0_release/`)
- **Current Layout:** `optic_nerve/`, `tests/`, `docs/`, `assets/`, `LICENSE`, `README.md` (currently still titled `Optic Nerve v1.0.0`), `RELEASE_NOTES_v1.3.0.md` (at `1.3.0`), `pyproject.toml`, `requirements.txt`, `SHA256SUMS.txt` (`38` entries).
- **Dual License (`LICENSE`):**
  - **Part A (MIT License, `Copyright (c) 2026 Tomás Perez Gorojovsky`):** Applies to Python source (`optic_nerve/*.py`, `tests/*.py`), config (`pyproject.toml`, `requirements.txt`), documentation (`README.md`), and demo media (`docs/media/*`).
  - **Part B (Proprietary Evaluation License):** Applies exclusively to `optic_nerve/_bin/linux-x86_64/libgeo60.so` and `optic_nerve/_core/*.so` (free for blackbox evaluation/benchmark reproduction; reverse engineering and commercial redistribution prohibited).
- **Compatibility for `OPTIC_3D` additions:** Adding the 3 pure-integer `Q8` Python modules (`core_q8/`), standalone tests (`tests/`), manifests (`manifests/`), and derived charts (`media/`) fits cleanly under **Part A (MIT)** without altering Part B binaries or `v1.3.0` contracts.

---

## 2. Third-Party Datasets Audited

### A. York Urban DB (`YorkUrbanDB_Readme.doc` + `DenisElderEstradaECCV08.pdf`)
- **Literal excerpts (`YorkUrbanDB_Readme.doc`):**
  > *"This public database is further broken down into 45 indoor and 57 outdoor scenes which conform to the 'Manhattan Assumption'..."*  
  > *"If you use this database, please cite the ECCV conference paper."*
- **Literal excerpt (`DenisElderEstradaECCV08.pdf`):**
  > *"...is available for public use through our website at http://www.elderlab.yorku.ca/YorkUrbanDB, in the hope that it will encourage more..."*
- **Ruling:** **Academic / research evaluation with citation only.** Neither `YorkUrbanDB_Readme.doc` nor `DenisElderEstradaECCV08.pdf` grants a permissive open-source redistribution license (no MIT/BSD/CC0/CC-BY clause).  
  → **DO NOT redistribute `YorkUrbanDB.zip` or `.jpg` images in GitHub.** Include only the citation, official URL, and SHA-256 checksums (`manifests/DATASET_MANIFEST.md`).

### B. EPFL CVLab POM (`DATASET_MANIFEST_B.md` & `DATASET_MANIFEST_B2.md`)
- **Source:** `https://www.epfl.ch/labs/cvlab/data/data-pom-index-php/`
- **Literal notice:**
  > *© 2008–2009 CVLab - EPFL. All rights reserved* (academic / research use).
- **Ruling:** **Academic / research evaluation only.**  
  → **DO NOT redistribute `.avi` videos, `.xml` calibration files, or `gt_*.txt` in GitHub.** Include only manifests, download URLs, and SHA-256 checksums (`manifests/DATASET_MANIFEST_B.md`, `manifests/DATASET_MANIFEST_B2.md`, `EPFL_*_SHA256SUMS.txt`).

### C. Wikimedia Commons (`Group B`, `Group C`, `Group B2` — `102` images total)
Exact per-group license breakdown parsed from `DATASET_MANIFEST.md` and `DATASET_MANIFEST_A2.md`:

| Group | Total | `CC0` | `Public domain` | `CC BY` (Attribution, non-SA) | `CC BY-SA` (ShareAlike) | Safe for MIT/Apache bundle without copyleft? |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Group B`** (`group_b_hard_negatives`) | `20` | `5` | `1` | `0` | `14` | **`6/20`** (`CC0` / `Public domain` only) |
| **`Group C`** (`group_c_multicam`) | `36` | `5` | `3` | `8` | `20` | **`8/36`** (`CC0` / `Public domain` without attribution burden; `16/36` incl. `CC BY` w/ notice) |
| **`Group B2`** (`group_b2_hard_negatives`) | `46` | `4` | `1` | `4` | `37` | **`5/46`** (`CC0` / `Public domain` only) |
| **Total** | **`102`** | **`14`** | **`5`** | **`12`** | **`71`** | **`19/102`** (`CC0` / `Public domain`) |

- **Policy applied in `github_release_staging/`:**
  - **Zero `CC BY-SA` images** are copied (ShareAlike copyleft conflicts with MIT/Apache repository bundling).
  - **Zero `CC BY` images** are copied by default (to keep the repository free of third-party attribution obligations); all `102` images remain reproducible via their Wikimedia URLs and SHA-256 manifests in `manifests/`.
  - **`6` verified `CC0` / `Public domain` demo images** are staged in `media/demos_cc0_pd/` (documented in `media/demos_cc0_pd/DEMOS_LICENSE.md`).

### D. Private Fixed-Mount Validation
- **Strictly excluded:** Zero private recordings, frames, crops, timestamps, or site-specific geometry files are staged.
- An optional, fully anonymized numeric-only summary chart (`optional_internal_charts/chart_internal_4cam_ratios.png`, labeled `Cam A–D`, zero pixels/dates/meters) is kept separate for maintainer review.
