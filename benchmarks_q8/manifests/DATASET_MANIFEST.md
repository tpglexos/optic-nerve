# `OPTIC_3D` Track A — `DATASET_MANIFEST.md`

**Estado:** `COMPLETE_VERIFIED` *(escrito antes de ejecutar la corrida ciega `v1.0.1`).*

## Grupo A — Manhattan Calibrado (`YorkUrbanDB` Oficial) — `VERIFIED_READY`
- **Origen:** carga manual oficial desde Elder Laboratory, York University (`https://www.elderlab.yorku.ca/resources/york-urban-dataset-yorkurbandb/`).
- **Cita / licencia requerida:** Denis, P., Elder, J.H., Estrada, F. (2008), *Efficient edge-based methods for estimating Manhattan frames in urban imagery*, Proc. ECCV II, vol. 5303, pp. 197–210 (uso académico/investigación con cita).
- **Cantidad:** **`102` imágenes** (`45` interiores + `57` exteriores; split oficial `51` train / `51` test en `ECCV_TrainingAndTestImageNumbers.mat`), `0` archivos faltantes.
- **Resolución / cámara:** todas `640×480` RGB JPEG (`Panasonic Lumix DMC-LC80`).
- **Intrínsecos oficiales (`cameraParameters.mat`):** `focal = 6.05317 mm`, `pixelSize = 0.00896875 mm` → **`f_gt_px = 674.918 px`** (`HFOV ≈ 50.8°`); `pp` 1-based = `(307.551, 251.454)` → 0-based = **`(306.551, 250.454)`**.
- **Distorsión radial:** el paper ECCV 2008 asume cámara pinhole sin skew y razón de aspecto unitaria (no modela distorsión radial; imágenes originales `640×480` sin rectificación explícita).
- **Convención VP de referencia (`*GroundTruthVP_Orthogonal_CamParams.mat`):** matriz `[3×3]` ortonormal donde **en `102/102` escenas** la columna `1` (`|vy| ∈ [0.944, 1.000]`) es el vector vertical (gravedad) y las columnas `0` y `2` son las direcciones horizontales Manhattan.
- **Baselines reportados en el paper (Fig. 5a, cámara **calibrada**):** MW (`~11–12°`), Edge-Based Newton MW Params (`~7°`), Edge-Based Newton (`~4–5°`, `< 2 s` MATLAB), Edge-Based EM (`~4–5°`, `20–30 s`).
- **Hashes `SHA-256` del paquete oficial:**
  - `YorkUrbanDB.zip` (`93 MiB`, `616` archivos): `09c922b9a87b6c9385fa8a8b20b9900fb39d43928baa963bd4790ab5a8d0afc5`
  - `DenisElderEstradaECCV08.pdf` (`2.7 MiB`): `fa6dbed03491c1d1f5257fa91addabae630353bad11b0cb70ba2db9f76643559`
  - `YorkUrbanDB_Readme.doc` (`40 KiB`): `07e7f1bd6f979b4440b4b1f0a8e58ff4b56ec89a0d835ea8dbee3a809657867b`

## Grupo B — Negativos Duros No-Manhattan (`group_b_hard_negatives/`) — `VERIFIED_READY`
- **Origen:** Wikimedia Commons API (`https://commons.wikimedia.org/w/api.php`, TLS verificado).
- **Cantidad total:** **`20` imágenes JPEG** (`10.57 MiB`).
- **Distribución:** `curved_facades_arches` = `5`, `diagonal_paths` = `5`, `organic_interiors` = `5`, `vegetation_foliage` = `5`
- **Manifiesto de integridad:** `group_b_hard_negatives/GROUP_B_SHA256SUMS.txt` (`20/20 OK`).

| # | Archivo | Categoría | Res (`W×H`) | Licencia | Autor | Fuente | `SHA-256` (prefijo 16) |
| ---: | :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| `1` | `gb_01_vegetation_foliage.jpg` | `vegetation_foliage` | `1280×1703` | `CC0` | Krishna k. sahh | [Wikimedia](https://commons.wikimedia.org/wiki/File:Looking_up_into_a_dense_green_forest_canopy.jpg) | `23b73a0936eeafba` |
| `2` | `gb_02_vegetation_foliage.jpg` | `vegetation_foliage` | `1280×1703` | `CC0` | Krishna k. sahh | [Wikimedia](https://commons.wikimedia.org/wiki/File:Dense_forest_canopy_and_understory_at_Shivapuri_hills.jpg) | `1bd0c49f7926f6c3` |
| `3` | `gb_03_vegetation_foliage.jpg` | `vegetation_foliage` | `720×1280` | `CC0` | Agness Abubakar Saidi | [Wikimedia](https://commons.wikimedia.org/wiki/File:Forest_canopy_view_from_the_base_of_a_tree.jpg) | `61641f47703e1c9b` |
| `4` | `gb_04_vegetation_foliage.jpg` | `vegetation_foliage` | `1280×1703` | `CC0` | Krishna k. sahh | [Wikimedia](https://commons.wikimedia.org/wiki/File:Moss-covered_tree_trunks_in_a_dense_forest_understory.jpg) | `2d2aed81f3bea347` |
| `5` | `gb_05_vegetation_foliage.jpg` | `vegetation_foliage` | `1280×1707` | `CC BY-SA 4.0` | Teame01 | [Wikimedia](https://commons.wikimedia.org/wiki/File:Forest_Canopy_Portal.jpg) | `90309859c3215cad` |
| `6` | `gb_06_curved_facades_arches.jpg` | `curved_facades_arches` | `1280×843` | `CC BY-SA 3.0` | Colin | [Wikimedia](https://commons.wikimedia.org/wiki/File:Vatican_Museums_Spiral_Staircase_Looking_Up_2012.jpg) | `48952a8fec73c9ce` |
| `7` | `gb_07_curved_facades_arches.jpg` | `curved_facades_arches` | `1280×854` | `CC0` | Wilfredo Rodríguez (Wilfredor) | [Wikimedia](https://commons.wikimedia.org/wiki/File:Spiral_staircase_in_the_Vatican_Museums_from_bottom_02.jpg) | `feea50e7a6e85b25` |
| `8` | `gb_08_curved_facades_arches.jpg` | `curved_facades_arches` | `1280×960` | `CC BY-SA 4.0` | Petar Milošević | [Wikimedia](https://commons.wikimedia.org/wiki/File:Wooden_spiral_stairs_(Neboti%C4%8Dnik,_Ljubljana).jpg) | `b692f7c17b10a7dc` |
| `9` | `gb_09_curved_facades_arches.jpg` | `curved_facades_arches` | `1280×1707` | `CC BY-SA 4.0` | Grendelkhan | [Wikimedia](https://commons.wikimedia.org/wiki/File:Spiral_staircase_at_Melville_Castle.jpg) | `f4bfff9c604bcf5e` |
| `10` | `gb_10_curved_facades_arches.jpg` | `curved_facades_arches` | `1280×853` | `CC BY-SA 3.0` | Jorge Royan | [Wikimedia](https://commons.wikimedia.org/wiki/File:India_-_Painting_a_staircase_-_0063.jpg) | `a531671cbcb4a1e2` |
| `11` | `gb_11_diagonal_paths.jpg` | `diagonal_paths` | `1280×853` | `CC BY-SA 4.0` | Rohit Sharma | [Wikimedia](https://commons.wikimedia.org/wiki/File:Bamboo-Lined_Forest_Trail_in_Tadoba_Andhari_National_Park.jpg) | `81d5255330e662b9` |
| `12` | `gb_12_diagonal_paths.jpg` | `diagonal_paths` | `1280×853` | `CC BY-SA 4.0` | Pudelek | [Wikimedia](https://commons.wikimedia.org/wiki/File:Hiking_trail_to_Biskupsk%C3%A1_kupa,_Czechia.jpg) | `3f5a95e1442faf78` |
| `13` | `gb_13_diagonal_paths.jpg` | `diagonal_paths` | `1280×1920` | `Public domain` | Mount Rainier National Park from Ashfo | [Wikimedia](https://commons.wikimedia.org/wiki/File:Sunrise_Meadows_(14585088049).jpg) | `e408be65d12bbb5b` |
| `14` | `gb_14_diagonal_paths.jpg` | `diagonal_paths` | `1280×865` | `CC BY-SA 4.0` | Basile Morin | [Wikimedia](https://commons.wikimedia.org/wiki/File:Wooden_staircase_steps_in_the_forest_of_Hallasan_Park_Eorimok_Trail_at_dusk_on_Jeju_Island_in_South_Korea.jpg) | `58616406559a75b2` |
| `15` | `gb_15_diagonal_paths.jpg` | `diagonal_paths` | `1280×960` | `CC BY-SA 3.0` | Diego Delso | [Wikimedia](https://commons.wikimedia.org/wiki/File:The_Crystal_Forest-Petrified_Forest_National_Park-Arizona1259.JPG) | `d79f98efa3532ae1` |
| `16` | `gb_16_organic_interiors.jpg` | `organic_interiors` | `1280×853` | `CC BY-SA 3.0` | [Tycho] talk , http://shansov.net | [Wikimedia](https://commons.wikimedia.org/wiki/File:Phong_Nha-Ke_Bang_cave3.jpg) | `9c9e04b438735e36` |
| `17` | `gb_17_organic_interiors.jpg` | `organic_interiors` | `1280×1624` | `CC BY-SA 2.0` | Doug Knuth from Woodstock, IL | [Wikimedia](https://commons.wikimedia.org/wiki/File:Son_Doong_Cave_5.jpg) | `db07dd007d8dc8fc` |
| `18` | `gb_18_organic_interiors.jpg` | `organic_interiors` | `1280×1927` | `CC BY-SA 4.0` | Rafael Rodrigues Camargo | [Wikimedia](https://commons.wikimedia.org/wiki/File:Chuveir%C3%A3o_na_Caverna_Timimina.jpg) | `d0f3f5458b17d59f` |
| `19` | `gb_19_organic_interiors.jpg` | `organic_interiors` | `1280×914` | `CC BY-SA 4.0` | JOSE HUMBERTO MATIAS DE PAULA | [Wikimedia](https://commons.wikimedia.org/wiki/File:Catedral_II.jpg) | `c5c6a4fb02916150` |
| `20` | `gb_20_organic_interiors.jpg` | `organic_interiors` | `1280×831` | `CC BY-SA 3.0` | Dey.sandip | [Wikimedia](https://commons.wikimedia.org/wiki/File:Cave_26,_Ajanta.jpg) | `cc35714c4e8aa2ce` |
