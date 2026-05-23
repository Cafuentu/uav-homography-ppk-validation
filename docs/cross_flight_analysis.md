# Cross-Flight Localization: Negative Result

## Motivation

After validating the pipeline on single-flight pairs (V2 → V2, 45 m AGL), a natural
next question is whether a low-altitude query image can be localized against a
high-altitude reference image from a different flight. This would decouple map
acquisition altitude from operational altitude — a useful property for applications
where the reference map was built with a wider-coverage, higher-altitude survey.

## Setup

| Role | Flight | AGL | PPK quality | GSD |
|------|--------|-----|-------------|-----|
| Reference | V3 | 100 m | Float | 3.1 cm/px |
| Query | V2 | 45 m | Fixed | 1.4 cm/px |

- All 8 pipeline configurations were tested on all 20 cross-flight image pairs.
- The same PROSAC + 3 px reprojection threshold was used as in the ablation.
- Results are in `results/cross_flight_results.csv` and `results/cross_flight_summary.csv`.

## Result

**All 8 configurations fail**: n_z validity fraction ranges from 0% to 5% across
configurations (vs. 30–75% for same-flight pairs). No configuration produces
reliable pose estimates.

## Root Cause Analysis

### Scale mismatch

The GSD ratio between V3 and V2 is 3.1 / 1.4 ≈ 2.22. A feature found at pixel
coordinate (u, v) in the query corresponds to a different spatial location than the
same pixel in the reference. SIFT-family detectors are scale-invariant within a
limited range (typically 3–4 octaves), but the homography model itself requires
consistent pixel-to-world scaling.

### Pre-scaling hypothesis (refuted)

A natural fix is to pre-scale the query image by the GSD ratio before matching,
so both images have the same effective GSD. This was tested empirically in
`notebooks/exploratory/06_test_prescale.py`:

- Query images were upscaled by ×2.22 before feature extraction.
- The result showed **no improvement** in match quality or pose validity.

The failure mode is visible in `results/figures/cf07_prescale_extraction_test.png`:
after pre-scaling, the feature distributions remain geometrically inconsistent.

### SVD decomposition check (d1 criterion)

The `d1` criterion from Faugeras–Lustman (1988) requires the largest singular value
of the homography's SVD decomposition to satisfy d1/d2 > 1 (well-separated singular
values). For cross-flight pairs, d1/d2 ≈ 1.0 in most cases, confirming that the
estimated homography is numerically degenerate — a symptom of scale inconsistency
rather than a separate failure mode.

Results in `results/d1_verdict.json` and `results/cross_flight_svd_analysis.csv`.

## Why This Matters

The negative result constrains the deployment assumptions of this pipeline:

1. **Reference and query must share similar GSD** (within ~1.5×).
2. **Multi-altitude localization requires explicit scale compensation** in the
   feature or homography stage, not just image pre-scaling.
3. **Potential directions** (see paper Future Work):
   - Train a scale-aware feature extractor on multi-altitude pairs.
   - Estimate scale as an additional parameter alongside the homography.
   - Use an orthorectified reference tile at the query GSD.

## Scripts

| Script | Purpose |
|--------|---------|
| `notebooks/exploratory/03_cross_flight.py` | Main cross-flight ablation |
| `notebooks/exploratory/04_debug_cross_flight.py` | Match visualization and diagnostics |
| `notebooks/exploratory/05_verify_d1_hypothesis.py` | SVD d1/d2 analysis |
| `notebooks/exploratory/06_test_prescale.py` | Pre-scaling hypothesis test |
