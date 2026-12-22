# `DATASET_MANIFEST_B.md` — Track B Fixed-CCTV Pedestrian Pilot (`EPFL CVLab POM`)

## 1. Verificación de Disponibilidad, TLS y Licencia (Previo a Descarga)
| Dataset Candidato | Estado HTTP / TLS | Registro / Login | Selección |
| :--- | :---: | :---: | :--- |
| **EPFL CVLab POM (`passageway1`, `terrace1`)** | **`200 OK` / `ssl_verify=0`** | **No** (descarga directa académica) | **SELECCIONADO** (compacto `114 MiB`, homografías + Tsai `k1` + GT) |
| EPFL Wildtrack (`Wildtrack_dataset_full.zip`) | `200 OK` / `ssl_verify=0` | No | Disponible, pero **`6.81 GB`** (desproporcionado para piloto) |
| PETS 2009 (`cvg.reading.ac.uk`) | `000` (caído / timeout) | — | No accesible |
| Oxford Town Centre (`exposing.ai`) | `200 OK` (metadata únicamente) | — | Sin enlace directo al video |
| VIRAT (`viratdata.org`) | `200 OK` | Sí / multi-GB | Requiere registro / fuera de alcance piloto |
| `MOTChallengeEvalKit` (GitHub) | `404` | — | No disponible |

## 2. Archivos Descargados (`datasets_public_raw/track_b_epfl_pom/`)
- **Fuente oficial:** `https://www.epfl.ch/labs/cvlab/data/data-pom-index-php/` (`documents.epfl.ch`, HTTPS estricto).
- **Licencia:** uso académico / investigación CVLab EPFL (*© 2008–2009 CVLab - EPFL. All rights reserved*).

| Archivo | Tamaño | Resolución / FPS | Rol |
| :--- | :---: | :---: | :--- |
| `passageway1-c0.avi` | `35 MiB` | `360×288 @ 25 fps` (`2500` frames) | Pasillo interior recto (cámara nivelada `y_hor ≈ 81 px`) |
| `calibration-passageway.txt` | `2.0 KiB` | Homografías suelo + cabeza en `360×288` | Referencia GT (`H_gnd`, `H_head`) |
| `gt_passageway1.txt` | `98 KiB` | `2477` frames, `13` personas (`25 cm/celda`) | Ventana activa máxima |
| `terrace1-c0.avi` | `79 MiB` | `360×288 @ 25 fps` (`5010` frames) | Terraza elevada exterior c/baldosas + distorsión Tsai `k1` |
| `calibration-terrace.txt` | `1.7 KiB` | Homografía suelo en `360×288` (`y_hor ≈ 24 px`) | Referencia GT (`H_gnd`) |
| `terrace-tsai.zip` | `1.8 KiB` | XML Tsai `720×576` (`focal=20.16 mm`, `kappa1=5.72e-4`) | `f_gt = 438.3 px @ 360×288`, `k1_at_f = -0.2325` |
| `gt_terrace1.txt` | `139 KiB` | `5010` frames, `9` personas (`25 cm/celda`) | Ventana activa máxima |

- **Verificación de integridad:** `EPFL_POM_SHA256SUMS.txt` (**`7/7 OK`**).
