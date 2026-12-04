# EarthCARE–Himawari cloud product validation

This toolkit evaluates Himawari AHI cloud mask, cloud-top height and cloud phase against collocated EarthCARE profiles over East Asia (100–150°E, 20–50°N). It also includes trained models that estimate the probability and magnitude of retrieval errors for a Himawari scan using operational satellite inputs alone.

The study uses NOAA Enterprise cloud products, daytime JAXA P-Tree retrievals and EarthCARE lidar, radar–lidar and imager products. The matchup inventory spans March 2025 to October 2026. The main evaluation period runs from 1 June 2025 through 31 May 2026. Product baselines, the Himawari-8 substitution period and cloud reference definitions are listed in [Product versions](docs/PRODUCT_VERSIONS.md).

## Getting started

Run these commands in a Bash shell with Python 3.12 installed.

```bash
git clone https://github.com/gluonmass-max/earthcare-himawari-cloudval.git
cd earthcare-himawari-cloudval
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python code/b1_fulldisk.py --help
```

| To do this | Start here |
| --- | --- |
| Apply the released models to one Himawari-9 scan | [Full-disk example](examples/predict_fulldisk.md) includes the NOAA download, scan-line timing, land mask, inference command and output fields. |
| Build per-frame matchups and reproduce the analyses | [Reproduction guide](docs/REPRODUCE.md) gives the processing order and data prerequisites. It starts with one month of EarthCARE profiles. |
| Check an existing copy of the matchup data | [Manifest and verification](data/README_zenodo.md) explains how to check all 5,447 Parquet files against their SHA-256 digests. |

## What is included

| Path | Contents |
| --- | --- |
| [code/](code/) | 64 Python scripts and 16 Bash wrappers for acquisition, collocation, evaluation, model fitting, full-disk inference and plotting. |
| [models/](models/) | Six trained model files and two land masks. Both the full and the `no_geo_no_jx` feature sets have two B1 classifiers and one B2 quantile model. |
| [data/MANIFEST_matchup.tsv](data/MANIFEST_matchup.tsv) | One row per matchup file with its filename, byte count and SHA-256 digest. The 5,447 listed files total 2,174,533,209 bytes. |
| [docs/](docs/) and [examples/](examples/) | Product and processing notes, reproduction commands, and a worked inference example. |

Raw satellite products, ERA5 fields, the matchup Parquet files and generated result tables and figures must be obtained or generated separately. The public NOAA inputs suffice for the full-disk example. Rebuilding the matchup data also requires EarthCARE access, and some diagnostics use P-Tree or ERA5.

## Interpreting the model outputs

**B1** estimates the probability that the NOAA cloud mask disagrees with the EarthCARE reference and, for retrieved cloud tops, the probability of an absolute height error above 2 km. **B2** estimates the median signed height error (NOAA minus reference) and the width of a nominal 90% prediction interval. Subtract the median error from the NOAA height to obtain a corrected estimate, using consistent units.

The full-disk example uses `no_geo_no_jx`, which omits latitude, longitude and JAXA retrievals as model features. It retains viewing geometry, land/sea information and measurements from the two scans on either side of the target. The models were evaluated over East Asia at EarthCARE overpass times. Predictions elsewhere on the disk are spatial extrapolations.

## Citation and licence

The accompanying manuscript is *EarthCARE Evaluation of Operational Himawari-9 Cloud Products over East Asia: Detection Sensitivity, Height-Error Diagnostics and Pixel-Level Uncertainty*. Use the repository’s [citation metadata](CITATION.cff) to cite this software and record the commit used for an analysis.

The code is released under the MIT License. The distributed model and data files are licensed under CC BY 4.0. See [LICENSE](LICENSE).
