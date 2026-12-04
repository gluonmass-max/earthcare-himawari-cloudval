# Reproducing the library and the paper

Run the commands from the repository root with the [Python environment](../README.md#getting-started) active. For inference with the released models, go directly to the [full-disk example](../examples/predict_fulldisk.md). For the acquisition and collocation steps below, install the HTTP and SFTP dependencies used by the downloaders.

```bash
python -m pip install aiohttp paramiko
mkdir -p out/ahi_timing out/exp/main out/exp/m123
cp models/landmask_0p02.npz out/
```

## 0. Data access for rebuilding matchups

| what | where |
|---|---|
| ESA MAAP token | `.secrets/maap_token` or `MAAP_TOKEN`; MAAP client secret in `MAAP_CLIENT_SECRET` (documented by ESA) |
| JAXA P-Tree | two lines (user, password) in `.secrets/ptree` |
| CDS (ERA5) | `.secrets/cds_key` |

## 1. Build the collocation library (per month)

```bash
python code/catalog_earthcare.py data/catalog --start 2025-06-01 --end 2025-07-01 --bbox 100,20,150,50
python code/dl_earthcare.py data/catalog/frames_2025-06-01_2025-07-01.csv data/earthcare --products ATL_TC__2A,ATL_CTH_2A,AC__TC__2B
python code/frame_lengths.py data/earthcare                                 # -> out/frame_lengths.csv
python code/ahi_timing.py build out/ahi_timing/line_times_20250615_0600.json --date 20250615 --slot 0600
python code/match_ec_ahi.py data/matchup --month 202506 --ec data/earthcare --timing out/ahi_timing/line_times_20250615_0600.json
python code/ptree_slots.py data/matchup out/ptree_slots_202506.csv --month 202506
python code/dl_ptree.py data/ptree --frames-csv out/ptree_slots_202506.csv --before 0 --after 0
python code/match_ec_ptree.py data/matchup --month 202506 --ptree data/ptree --day-only
python code/match_ec_ahi_jitter.py data/matchup --month 202506             # ±1/±2 slot columns (rewrites in place)
python code/atl_column_detail.py data/matchup --month 202506 --ec data/earthcare
# Yellow-Sea sub-box only:
python code/ys_frames.py data/earthcare/ATL_CTH_2A out/ys_frames.csv --box 117,127,32,41
tail -n +2 out/ys_frames.csv | cut -d, -f1 > data/ys_frames.txt
python code/dl_earthcare.py data/catalog/frames_2025-06-01_2025-07-01.csv data/earthcare --products ATL_EBD_2A,MSI_CM__2A,AM__CTH_2B --frames "$(paste -sd, data/ys_frames.txt)"
python code/ebd_tau.py data/earthcare out/ebd_tau.csv --frames $(paste -sd, data/ys_frames.txt)
python code/match_ec_msi.py data/matchup --ec data/earthcare --frames $(paste -sd, data/ys_frames.txt)
```

The Bash wrappers record the original batch runs. They refer to the processing machine’s `scripts/` layout and some expect existing logs or snapshots. Use the direct `code/` commands above in this checkout. Finish each Parquet-writing step before starting the next one on the same month.

## 2. Experiments

Build or obtain matchups for the full analysis window before running the commands below. The main window is 1 June 2025 through 31 May 2026. Recompute `out/frame_lengths.csv` and the Yellow Sea frame list over the assembled period. The temperature-profile analysis also needs monthly ERA5 fields in `data/era5/`. B1 and B2 fitting use XGBoost with CUDA in the study configuration.

```bash
M="--start 2025-06-01 --end 2026-06-01"; YS=$(paste -sd, data/ys_frames.txt)
python code/stats_full.py        data/matchup out/exp/full_main $M
python code/exp_refdef.py        data/matchup out/exp/main/refdef $M
python code/exp_sensitivity.py   data/matchup out/exp/main/sens   $M
python code/budget_m1.py         data/matchup out/exp/m123/m1 --stratify ec_class          # full library
python code/cot50.py             data/earthcare data/matchup out/exp/m123/m2 --frames $YS   # Yellow Sea, full library
python code/cot50_surface.py     data/earthcare data/matchup out/exp/m123/m2surf
python code/tau_star.py          data/earthcare data/matchup out/exp/m123/m3_tau_star.csv --frames $YS
python code/exp_a2_aerosol.py    data/matchup out/exp/main/a2 $M
python code/exp_a7_subpixel.py   data/matchup out/exp/main/a7                 # note: uses the full library
python code/exp_a3_errorchain.py data/matchup out/exp/main/a3 --era5 data/era5 $M
python code/exp_44_multilayer.py data/matchup out/exp/main/s44 $M
python code/exp_45_phase.py      data/matchup out/exp/main/s45 $M
python code/exp_a4_reliability.py data/matchup out/exp/a4_main $M
python code/exp_a6_h8h9.py       data/matchup out/exp/a6
python code/exp_season_baseline.py data/matchup out/exp/season --window 20
python code/exp_a1_threetier.py  data/matchup out/exp/a1                      # frames with MSI columns
python code/exp_b1_transfer.py   data/matchup out/exp/b1_main $M              # GPU; ~1 h for 3 variants
python code/exp_b1_transfer.py   data/matchup out/exp/b1_nogeojx $M --variants no_geo_no_jx
python code/b1_importance_nogeo.py data/matchup out/exp/b1_nogeojx $M --variant no_geo_no_jx
python code/exp_b2_cqr.py        data/matchup out/exp/b2_main $M
python code/exp_b2_cqr.py        data/matchup out/exp/b2_nogeojx $M --variants no_geo_no_jx
RS4_TEST_FROM=202601 python code/exp_b1_transfer.py data/matchup out/exp/b1_xyear $M        # cross-year: train < 2026-01, test >= 2026-01
RS4_TEST_FROM=202601 python code/exp_b2_cqr.py      data/matchup out/exp/b2_xyear $M
```

Keep the output prefixes shown above if you intend to use the bundled plotting and table scripts.

## 3. Full-disk application

Follow the [full-disk example](../examples/predict_fulldisk.md) to use the bundled models and generate `out/fulldisk_20260115_0500.npz`. To replot the saved arrays with the training region outlined, run:

```bash
python code/fig13_replot.py --npz out/fulldisk_20260115_0500.npz --out figures/figS7_fulldisk
```

## 4. Figures and tables

Run these scripts after their input products and experiment summaries are available. Some rely on study-specific output paths. Consult the individual scripts for the exact files each figure reads.

```bash
python code/fig1_study_area.py; python code/fig2_workflow.py
python code/fig03_detection.py; python code/fig6_cth_bias_case.py
python code/fig7_taustar_errorchain.py --a3 out/exp/main/a3_summary.csv
python code/fig06_physics.py --a3 out/exp/main/a3_ice_vs_Tref.csv
python code/fig10_selfreported.py
python code/fig08_transfer.py --prefix1 b1_nogeojx --prefix2 b2_nogeojx --variant no_geo_no_jx --npz out/fulldisk_20260115_0500.npz
python code/fig3_collocation_budget.py; python code/fig4_cot50_surface.py; python code/fig8_multilayer.py
python code/fig9_phase.py; python code/fig11_msi_overlap.py; python code/fig12_b1b2.py; python code/fig_monthly_stability.py
python code/make_tables.py
```
