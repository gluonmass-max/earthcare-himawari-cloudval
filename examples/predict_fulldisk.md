# Estimate retrieval errors for one Himawari-9 scan

This example applies the released `no_geo_no_jx` models to the 05:00 UTC scan on 15 January 2026. Start in the repository root with the [Python environment](../README.md#getting-started) active. The target inputs are the public NOAA Enterprise CMSK, CHGT and CPHS full-disk products at 04:40, 04:50, 05:00, 05:10 and 05:20 UTC (15 files). The timing step also downloads Himawari Standard Data segments. Cartopy may download coastlines the first time it draws the map.

## Prepare the inputs

```bash
mkdir -p out/ahi_timing
cp models/landmask_global_0p05.npz out/
python code/ahi_timing.py build out/ahi_timing/line_times_20250615_0600.json --date 20250615 --slot 0600
python code/dl_ahi.py data/ahi --slots 202601150440,202601150450,202601150500,202601150510,202601150520 --workers 3
```

The June 2025 scan supplies the reference scan-line timing table used by the study. The January 2026 scans supply the observations for inference. Check that the downloader reports all 15 files as downloaded or already present.

## Run inference

```bash
python code/b1_fulldisk.py 20260115 0500 \
    --models models/b1_nogeojx --variant no_geo_no_jx \
    --b2 models/b2_nogeojx_no_geo_no_jx.joblib \
    --timing out/ahi_timing/line_times_20250615_0600.json \
    --ahi data/ahi --step 2 --out out/fulldisk_20260115_0500
```

`--models` is the filename prefix for the detection and height classifiers. `--b2` is the quantile-model filename. With `--step 2`, the output grid is 2,750 × 2,750 pixels. Use `--step 1` for the native 5,500 × 5,500 grid.

## Read the output

The output prefix produces a compressed NumPy archive (`.npz`) and maps in PNG and PDF format.

| Array | Meaning |
| --- | --- |
| `lat`, `lon` | Pixel-centre coordinates in degrees. |
| `cloudprob` | NOAA input cloud probability. |
| `own_proxy` | NOAA cloud probability for a pixel classified as clear, or one minus that probability for a pixel classified as cloudy. |
| `p_det` | Estimated probability of cloud-mask disagreement with the EarthCARE reference. |
| `p_cth` | Estimated probability of an absolute cloud-top height error above 2 km, where NOAA reports a height. |
| `b2_q50_km` | Predicted median signed height error in kilometres. Subtract this from the NOAA height in kilometres for the corrected estimate. |
| `b2_width_km` | Width of the nominal 90% conformalized height-error interval in kilometres. |

The training and evaluation domain was 100–150°E, 20–50°N at EarthCARE overpass times. Interpret the rest of the disk as an extrapolation. For this model, the last neighbouring scan arrives 20 minutes after the target slot.
