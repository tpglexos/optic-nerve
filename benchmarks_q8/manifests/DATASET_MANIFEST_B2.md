# `DATASET_MANIFEST_B2.md` — Track B2 Multi-Camera Expansion (`terrace1-c1/c2`)

- **Fuente oficial:** `https://www.epfl.ch/labs/cvlab/data/data-pom-index-php/` (`documents.epfl.ch`, HTTPS estricto `ssl_verify=0`, sin registro).
- **Licencia:** uso académico / investigación CVLab EPFL (*© 2008–2009 CVLab - EPFL. All rights reserved*).
- **Nota:** `DATASET_MANIFEST_B.md` y `EPFL_POM_SHA256SUMS.txt` permanecen **intactos**; los archivos nuevos tienen su manifiesto propio `EPFL_TERRACE_MULTICAM_SHA256SUMS.txt`.

| Archivo | Tamaño | Resolución / FPS / Frames | Sincronía vs `c0` | Calibración Tsai (`terrace-tsai.zip`) | `H_gnd` (`calibration-terrace.txt`) |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `terrace1-c1.avi` | `79 MiB` (`82,289,204 B`) | `360×288 @ 25 fps` (`5010` frames) | Exacta (`5010 == 5010`) | `terrace-tsai-c1.xml` (`focal=19.53 mm`, `kappa1=5.184e-4`, `f_360=424.5 px`, `k1_at_h=-0.0970`) | Marco común (`y_hor ≈ 2.1 px`) |
| `terrace1-c2.avi` | `82 MiB` (`85,208,752 B`) | `360×288 @ 25 fps` (`5010` frames) | Exacta (`5010 == 5010`) | `terrace-tsai-c2.xml` (`focal=19.90 mm`, `kappa1=3.512e-4`, `f_360=432.7 px`, `k1_at_h=-0.0632`) | Marco común (`y_hor ≈ 10.1 px`) |

- **Verificación de integridad:** `EPFL_TERRACE_MULTICAM_SHA256SUMS.txt` (`2/2 OK`).
