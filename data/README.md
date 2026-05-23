# Data Files

All coordinates are in WGS-84 (EPSG:4326). Ground truth positions were computed via
PPK (Post-Processed Kinematic) GNSS using RTKLIB and validated with CSRS-PPP.

## Flight data

| File | Flight | AGL | PPK quality | n images |
|------|--------|-----|-------------|---------|
| `vuelo2_geotagged_ppk.csv` | V2 | 45 m | Fixed (100%) | 20 |
| `vuelo3_geotagged_ppk.csv` | V3 | 100 m | Float | 20 |

### `vuelo2_geotagged_ppk.csv`
Primary ablation dataset. 20 nadir images at 45 m AGL over suburban Santiago, Chile.
GSD ≈ 1.4 cm/px. All positions PPK Fixed; σE = 18 mm, σN = 21 mm.

Columns: `filename, latitude_deg, longitude_deg, altitude_m_ellipsoidal,
altitude_m_orthometric, roll_deg, pitch_deg, yaw_deg, flight_yaw_deg,
Q_ppk, ns_ppk, sdn_ppk, sde_ppk, sdu_ppk`

### `vuelo3_geotagged_ppk.csv`
Secondary flight at 100 m AGL (same area). PPK Float quality; used only in the
cross-flight experiment (see `docs/cross_flight_analysis.md`).

## Camera calibration

| File | Description |
|------|-------------|
| `camera_intrinsics_vuelo2.csv` | Per-image intrinsics (fx, fy, cx, cy, k1, k2, p1, p2) from Agisoft |
| `camera_intrinsics_summary.json` | Median intrinsics used in the pipeline |

Camera: DJI Zenmuse P1, 35 mm lens, 8192×5460 px.

## Auxiliary

| File | Description |
|------|-------------|
| `garmin_waypoints.csv` | Field waypoints from Garmin GPS (cross-check reference) |
| `altitude_validation.csv` | XMP vs PPK altitude comparison for all images |

## Raw imagery

Raw JPG images are **not included** in this repository (each flight ~5 GB).
They are distributed via Google Drive with restricted access.

To request access, contact the authors at the email listed in the paper,
or open a GitHub issue. The folder structure expected after download:

```
images/
  confi_vuelo_2/    ← 20 JPGs for Flight 2 (45 m AGL)
  confi_vuelo_3/    ← 20 JPGs for Flight 3 (100 m AGL)
```
