# Products, versions and periods

| Product | Version / baseline | Period in the library | Notes |
|---|---|---|---|
| EarthCARE ATL_TC_2A | BA (to Sept 2025), BB (Oct 2025), BC (Nov 2025 – Jul 2026), BD (Aug – Oct 2026), BE (41 frames, 22–26 Oct 2026) | 11 Mar 2025 – 26 Oct 2026 | first full-mission reprocessing (BA) completed Dec 2025; second reprocessing (baseline CA) announced for Dec 2026 |
| EarthCARE ATL_CTH_2A | BA–BD | same | `baseline` column in the parquet refers to ATL_CTH |
| EarthCARE AC__TC__2B | BA, BC | same | radar–lidar synergy; absent for a few frames |
| EarthCARE ATL_EBD_2A | BA–BD | 613 Yellow-Sea frames (117–127°E, 32–41°N); 605 with valid optical depth | extinction at 355 nm |
| EarthCARE MSI_CM__2A, AM__CTH_2B | BA–BD | 608 Yellow-Sea frames | same-platform passive imager |
| NOAA Enterprise CMSK / CHGT / CPHS | v1r1 (`AHI-CMSK_v1r1_h09_s…`) | all | Himawari-8 files (`h08`) 12 Oct – 25 Nov 2025 |
| JAXA P-Tree CLP | v010 (`NC_H09_…_L2CLP010_FLDK.02401_02401.nc`) | daytime slots | 0.05° grid; JAXA upgraded CLP after the study period |
| ERA5 | pressure levels (29: 1000–50 hPa), T and Z; single levels | main period, 05/06/17/18 UTC, 100–150°E, 20–50°N | from CDS, with 2025-11/12 pressure-level files rebuilt from the NSF NCAR AWS mirror (verified identical to 2e-4 K) |

Reference definitions used in the paper: cloudy column = any ATL_TC liquid/supercooled/ice bin; reference top = uppermost ATL_TC cloud bin; reference phase = class of that bin; multilayer = ≥ 2 AC__TC hydrometeor layers with a clear gap ≥ 1 km; day = solar zenith angle < 85°.
