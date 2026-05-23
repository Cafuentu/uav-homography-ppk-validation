# Homography-Based UAV Pose Recovery: Ablation Study on Real PPK Data

This repository contains the code, data, and results for the paper:

> **An Ablation Study of Classical vs. Deep Learning Feature Matching for UAV Navigation**
> Camilo Fuentealba, Leonardo Cament, Pablo Barrios, Martin Adams, Marcos Diaz, Du Yong Kim
> Submitted to FUSION 2026

We evaluate 8 pipeline configurations for image-based UAV pose recovery using
homography decomposition. Ground truth is centimetric-accuracy PPK-GNSS positions.
The pipeline is fully classical (no neural network training required) except for
the XFeat configurations, which use a pre-trained detector loaded via PyTorch Hub.

---

## Key Results

All configurations use PROSAC with 3 px reprojection threshold.
Pose validity is determined by the n_z > 0.95 criterion (nadir component of
the recovered rotation normal, empirically validated against PPK error).

| Config | Valid / 20 | Median Dxy (valid) | Median time |
|--------|:----------:|:------------------:|:-----------:|
| ORB + BF + PR | 7 / 20 | 6.50 m | 1.6 s |
| ORB + BF + GMS + PR | 7 / 20 | 6.53 m | 1.5 s |
| ORB + FLANN + PR | 6 / 20 | 3.51 m | 1.6 s |
| ORB + FLANN + GMS + PR | 11 / 20 | 7.05 m | 1.6 s |
| ORB + Hamming + PR | 4 / 20 | 4.77 m | 1.6 s |
| ORB + Hamming + GMS + PR | 7 / 20 | 6.49 m | 1.6 s |
| **XFeat + BF + PR** | **15 / 20** | **3.58 m** | 20 s |
| **XFeat + BF + GMS + PR** | 11 / 20 | **2.62 m** | 19 s |

Best coverage: XFeat + BF + PR (15/20, 3.58 m median error, CPU)
Best precision when valid: XFeat + BF + GMS + PR (2.62 m, 11/20)

---

## Position Relative to Existing Work

Most UAV localization papers report results on simulated data, orthorectified tiles,
or proprietary datasets without centimetric ground truth. This work differs in three ways:

1. **Real, unsimulated data**: 40 raw nadir images from two flights over suburban
   Santiago, Chile, with positions validated to ±2 cm via PPK-GNSS.
2. **Systematic ablation on 8 configurations**: Same pipeline, same data, same
   evaluation metric — direct apples-to-apples comparison across feature
   extractors and matchers.
3. **Honest failure analysis**: Cross-flight localization (45 m vs. 100 m AGL)
   fails for all configurations. The root cause (GSD mismatch, not algorithm
   choice) and the empirical refutation of the pre-scaling fix are both
   documented transparently in `docs/cross_flight_analysis.md`.

---

## Repository Structure

```
.
├── src/                        # Core pipeline library
│   ├── camera.py               # Camera model and intrinsics loading
│   ├── config.py               # 8 ablation configurations
│   ├── features.py             # ORB and XFeat extractors
│   ├── homography.py           # Homography estimation and decomposition
│   ├── matching.py             # BF / FLANN / Hamming matchers + GMS filter
│   ├── metrics.py              # Pose error computation (PPK ground truth)
│   ├── pipeline.py             # End-to-end pipeline runner
│   ├── pose.py                 # Pose dataclass and coordinate transforms
│   └── visualization.py       # Result plots
│
├── notebooks/
│   ├── 01_pipeline_ablation.ipynb   # Full 8-config ablation (main result)
│   ├── 02_generate_figures.py       # Reproduce all paper figures
│   └── exploratory/
│       ├── 03_cross_flight.py       # Cross-flight ablation (negative result)
│       ├── 04_debug_cross_flight.py # Match diagnostics
│       ├── 05_verify_d1_hypothesis.py  # SVD d1/d2 analysis
│       └── 06_test_prescale.py      # Pre-scaling hypothesis test
│
├── data/
│   ├── vuelo2_geotagged_ppk.csv     # Flight 2: 45 m AGL, PPK Fixed, 20 images
│   ├── vuelo3_geotagged_ppk.csv     # Flight 3: 100 m AGL, PPK Float, 20 images
│   ├── camera_intrinsics_vuelo2.csv # Per-image calibration (Agisoft)
│   ├── camera_intrinsics_summary.json
│   ├── garmin_waypoints.csv
│   ├── altitude_validation.csv
│   └── README.md                    # Data field descriptions
│
├── results/
│   ├── ablation_results.csv         # Full per-pair results (8 configs × 20 pairs)
│   ├── ablation_summary.csv         # Per-config aggregate metrics
│   ├── ablation_table.tex           # LaTeX table (as in paper)
│   ├── cross_flight_*.csv           # Cross-flight experiment results
│   ├── prescale_extraction_test.csv
│   ├── d1_verdict.json
│   ├── prescale_verdict.json
│   └── figures/                     # All plots (abl*, cf*, fig*)
│
├── docs/
│   └── cross_flight_analysis.md    # Detailed negative result write-up
│
├── images/                         # NOT in repo — see below
├── requirements.txt
├── LICENSE
└── .gitignore
```

---

## Raw Imagery

Raw JPG images are **not included** in this repository (each flight ≈ 5 GB).
They are distributed via Google Drive with restricted access.

To request access, open a GitHub issue or email the corresponding author.
Place the downloaded folders at:

```
images/
  confi_vuelo_2/    ← 20 JPGs for Flight 2 (45 m AGL)
  confi_vuelo_3/    ← 20 JPGs for Flight 3 (100 m AGL)
```

---

## Setup

```bash
pip install -r requirements.txt
```

XFeat is loaded automatically from PyTorch Hub on first use:

```python
torch.hub.load('verlab/accelerated_features', 'XFeat', pretrained=True)
```

This requires internet access the first time. Subsequent runs use the cached model.

---

## Running the Ablation

Open `notebooks/01_pipeline_ablation.ipynb` in Jupyter.
The notebook runs all 8 configurations on Flight 2 pairs and saves results to
`results/ablation_results.csv`. Requires the raw imagery in `images/confi_vuelo_2/`.

To reproduce figures only (no raw images needed — uses pre-computed results):

```bash
python notebooks/02_generate_figures.py
```

---

## Citation

If you use this code or data, please cite:

```bibtex
@unpublished{fuentealba2026fusion,
  author = {Fuentealba, Camilo and Cament, Leonardo and Barrios, Pablo
            and Adams, Martin and Diaz, Marcos and Kim, Du Yong},
  title  = {An Ablation Study of Classical vs.\ Deep Learning Feature
            Matching for {UAV} Navigation},
  year   = {2026},
  note   = {Submitted to FUSION 2026}
}
```

---

## License

MIT — see [LICENSE](LICENSE).
