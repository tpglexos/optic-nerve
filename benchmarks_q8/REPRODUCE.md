# Reproducing `OPTIC_3D` Pure-Integer `Q8` Tests & Public Benchmarks

All commands below run offline inside `github_release_staging/` with Python 3.12+, `numpy`, and `opencv-python` (no GPU, no network, no `pip install` needed beyond base deps).

## 1. Verify Pure-Integer `Q8` Core Hashes & AST Audits + Law Suites (`25/25`)
```bash
cd github_release_staging

# Verify SHA-256 integrity of the 3 pure-integer Q8 cores
sha256sum -c core_q8/CORE_Q8_SHA256.txt

# Run all 25 AST audits & contract law tests
PYTHONDONTWRITEBYTECODE=1 python3 -B -W error -m unittest discover -s tests -p 'test_*.py' -v
```

Expected AST guarantees:
- `core_q8/manhattan_3vp_core_q8_v1_2.py`: `0` floats, `0` `/`, `0` `sqrt`, `0` external imports; `//` restricted to 7 audited integer helpers.
- `core_q8/ground_ratios_q8.py`: `0` floats, `0` `/`, `0` `sqrt`, `0` external imports; `//` restricted to `_div_round_i64`.
- `core_q8/track_filter_q8.py`: `0` floats, `0` `/`, **`0` `//`**, `0` `sqrt`, `0` external imports.

## 2. Run the Standalone 9-Scene Multiresolution Synthetic Gate (`480p / 720p / 1080p`)
```bash
PYTHONDONTWRITEBYTECODE=1 python3 tests/synthetic_track_a_v1_0_1_multires.py
```
Expected: `7/7` valid 3D Manhattan scenes accepted (`valid_rejection_rate = 0.0%`), `2/2` gridless scenes rejected (`100.0%`).

## 3. Re-Fetch Third-Party Datasets (Not Bundled)
- **York Urban DB (Track A):** Download from `https://www.elderlab.yorku.ca/resources/york-urban-dataset-yorkurbandb/` and verify against `manifests/DATASET_MANIFEST.md`.
- **EPFL CVLab POM (Track B / B2):** Download `passageway1-c0`, `terrace1-c0/c1/c2`, calibration, and GT from `https://www.epfl.ch/labs/cvlab/data/data-pom-index-php/` and verify with `sha256sum -c manifests/EPFL_POM_SHA256SUMS.txt` and `manifests/EPFL_TERRACE_MULTICAM_SHA256SUMS.txt`.
- **Wikimedia Commons (`Group B`, `Group C`, `Group B2`):** Fetch via the MediaWiki URLs in `manifests/DATASET_MANIFEST.md` and `manifests/DATASET_MANIFEST_A2.md`, and verify with `GROUP_B_SHA256SUMS.txt`, `GROUP_C_SHA256SUMS.txt`, and `GROUP_B2_SHA256SUMS.txt`.
