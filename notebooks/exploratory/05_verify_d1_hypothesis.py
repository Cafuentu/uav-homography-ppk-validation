"""
Verificacion matematica hipotesis D1 cross-flight.

H1: sigma1/sigma3 de las homografias ~ d_ref/d_query = 100/45 = 2.22
H2: n_z ~ d_query/d_ref = 0.45
H3: re-escalar query x(d_query/d_ref) restaura n_z -> ~1.0

Fase A: SVD de 6 homografias (3 pares x 2 extractores)
Fase B: re-escalado empirico del par CLOSE/ORB
Outputs:
  results/cross_flight_svd_analysis.csv
  results/d1_verdict.json
  results/cross_flight_rescale_verification.json
  results/figures_ablation/cf05_svd_d1_verification.png
  results/figures_ablation/cf06_rescale_verification.png  (solo si D1)
"""
import sys, json, time as _time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent  # repo root
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.camera import load_intrinsics
from src.features import ORBExtractor, XFeatExtractor
from src.homography import estimate_homography, decompose_homography, select_nadir_solution
from src.matching import (
    _flann_lsh_knn, _bf_l2_knn,
    lowe_ratio_filter, _to_cv_keypoints,
)

plt.rcParams.update({
    'font.size': 11, 'axes.titlesize': 11,
    'figure.dpi': 100, 'savefig.dpi': 200, 'savefig.bbox': 'tight',
    'font.family': 'DejaVu Sans',
})

FIGURES = ROOT / 'results' / 'figures'
FIGURES.mkdir(parents=True, exist_ok=True)
intrinsics = load_intrinsics(ROOT / 'notebooks' / 'camera_intrinsics_summary.json')
K = intrinsics.to_K()

ALT_REF   = 100.0   # V3 XMP rel_altitude [m]
ALT_QUERY =  45.0   # V2 XMP rel_altitude [m]
SCALE_RATIO    = ALT_REF / ALT_QUERY      # 2.222  (sigma1/sigma3 predicted)
PREDICTED_NZ   = ALT_QUERY / ALT_REF      # 0.450  (n_z predicted by D1)
TOLERANCE_FRAC = 0.40                     # +/- 40% tolerance for D1 test

print(f'Prediction D1:  sigma1/sigma3 = {SCALE_RATIO:.3f}')
print(f'Prediction D1:  n_z           = {PREDICTED_NZ:.3f}')

# ── Load pairs ──────────────────────────────────────────────────────────────────
df_pairs = pd.read_csv(ROOT / 'results' / 'cross_flight_pairs.csv')
ppk_v2   = pd.read_csv(ROOT / 'data' / 'vuelo2_geotagged_ppk.csv')
ppk_v3   = pd.read_csv(ROOT / 'data' / 'vuelo3_geotagged_ppk.csv')

df_sorted = df_pairs.sort_values('distance_m').reset_index(drop=True)
sel = df_sorted.iloc[[0, len(df_sorted)//2, len(df_sorted)-1]].reset_index(drop=True)
LABELS = ['CLOSE', 'MIDDLE', 'FAR']

print(f'\nSelected pairs:')
for lab, (_, row) in zip(LABELS, sel.iterrows()):
    print(f'  {lab:7s}: dist={row["distance_m"]:.1f}m  '
          f'q={row["query_file"].split("_")[2]}  r={row["ref_file"].split("_")[2]}')

# ── Build extractors ────────────────────────────────────────────────────────────
print('\nBuilding extractors...')
orb_ext   = ORBExtractor(nfeatures=2000)
xfeat_ext = XFeatExtractor(top_k=2000)
print('Extractors ready.')


# ── Core: compute H + SVD ──────────────────────────────────────────────────────
def match_and_H(img_ref_gray, img_query_gray, ext_name, lowe=0.85):
    """Returns H, mask, inlier_pts_ref, inlier_pts_query, n_lowe."""
    if ext_name == 'orb':
        kp_r, desc_r, _ = orb_ext.extract(img_ref_gray)
        kp_q, desc_q, _ = xfeat_ext.extract(img_query_gray) if False else orb_ext.extract(img_query_gray)
        raw = _flann_lsh_knn(desc_r, desc_q, {})
    else:
        kp_r, desc_r, _ = xfeat_ext.extract(img_ref_gray)
        kp_q, desc_q, _ = xfeat_ext.extract(img_query_gray)
        raw = _bf_l2_knn(desc_r, desc_q)

    good = lowe_ratio_filter(raw, lowe)
    n_lowe = len(good)

    if n_lowe < 8:
        return None, None, None, None, n_lowe

    pts_r = kp_r[np.array([m.queryIdx for m in good])]
    pts_q = kp_q[np.array([m.trainIdx for m in good])]
    pts_r_u = intrinsics.undistort_points(pts_r)
    pts_q_u = intrinsics.undistort_points(pts_q)

    H, mask, _ = estimate_homography(pts_r_u, pts_q_u, threshold=3.0)
    if H is None or mask is None:
        return None, None, None, None, n_lowe

    inl = mask.ravel().astype(bool)
    return H, mask, pts_r_u[inl], pts_q_u[inl], n_lowe


def svd_and_nz(H):
    """Singular values + best n_z from cv2.decomposeHomographyMat."""
    _, S, _ = np.linalg.svd(H)
    s1, s2, s3 = S
    ratio = s1 / s3 if s3 > 1e-9 else float('nan')

    retval, _, _, Ns = cv2.decomposeHomographyMat(H, K)
    best_nz = max((float(N.ravel()[2]) for N in Ns if float(N.ravel()[2]) > 0), default=float('nan'))

    return s1, s2, s3, ratio, best_nz


# ── PHASE A: SVD of 6 homographies ─────────────────────────────────────────────
print('\n' + '='*70)
print('PHASE A: SVD analysis')
print('='*70)

rows_svd = []
H_cache  = {}   # (label, ext) -> {'H', 'img_r', 'img_q', 'pts_r', 'pts_q'}

for lab, (_, pair) in zip(LABELS, sel.iterrows()):
    q_idx = int(pair['query_v2_idx'])
    r_idx = int(pair['ref_v3_idx'])

    path_r = ROOT / 'images' / 'confi_vuelo_3' / ppk_v3.iloc[r_idx]['FileName']
    path_q = ROOT / 'images' / 'confi_vuelo_2' / ppk_v2.iloc[q_idx]['FileName']
    img_r  = cv2.imread(str(path_r))
    img_q  = cv2.imread(str(path_q))
    assert img_r is not None, f'Cannot load {path_r}'
    assert img_q is not None, f'Cannot load {path_q}'

    img_r_g = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)
    img_q_g = cv2.cvtColor(img_q, cv2.COLOR_BGR2GRAY)

    for ext in ('orb', 'xfeat'):
        t0 = _time.perf_counter()
        print(f'  {lab:7s} | {ext:5s} ... ', end='', flush=True)

        H, mask, pts_r_inl, pts_q_inl, n_lowe = match_and_H(img_r_g, img_q_g, ext)

        if H is None:
            print(f'H FAILED (lowe={n_lowe})')
            rows_svd.append({'pair': lab, 'extractor': ext,
                             'n_lowe': n_lowe, 'n_inliers': 0,
                             'sigma1': float('nan'), 'sigma2': float('nan'),
                             'sigma3': float('nan'), 'ratio_s1_s3': float('nan'),
                             'observed_nz': float('nan')})
            continue

        s1, s2, s3, ratio, nz = svd_and_nz(H)
        n_inl = int(mask.sum())
        elapsed = _time.perf_counter() - t0
        print(f'lowe={n_lowe}  inl={n_inl}  s1/s3={ratio:.3f}  nz={nz:.3f}  ({elapsed:.1f}s)')

        rows_svd.append({'pair': lab, 'extractor': ext,
                         'n_lowe': n_lowe, 'n_inliers': n_inl,
                         'sigma1': s1, 'sigma2': s2, 'sigma3': s3,
                         'ratio_s1_s3': ratio, 'observed_nz': nz})

        H_cache[(lab, ext)] = {
            'H': H, 'img_r': img_r, 'img_q': img_q,
            'pts_r': pts_r_inl, 'pts_q': pts_q_inl,
            'img_r_g': img_r_g, 'img_q_g': img_q_g,
        }

df_svd = pd.DataFrame(rows_svd)
df_svd.to_csv(ROOT / 'results' / 'cross_flight_svd_analysis.csv', index=False)
print(f'\nSaved: cross_flight_svd_analysis.csv')
print(df_svd[['pair','extractor','n_inliers','sigma1','sigma2','sigma3',
              'ratio_s1_s3','observed_nz']].to_string(index=False))

# ── D1 verdict ─────────────────────────────────────────────────────────────────
valid = df_svd.dropna(subset=['ratio_s1_s3'])
ratios = valid['ratio_s1_s3'].values
nzs    = valid['observed_nz'].values

med_ratio = float(np.median(ratios)) if len(ratios) > 0 else float('nan')
med_nz    = float(np.median(nzs))   if len(nzs)    > 0 else float('nan')

d1_confirmed = (not np.isnan(med_ratio) and
                abs(med_ratio - SCALE_RATIO) < TOLERANCE_FRAC * SCALE_RATIO)

print(f'\n{"="*70}')
print('D1 TEST:')
print(f'  sigma1/sigma3 median observed: {med_ratio:.3f}')
print(f'  sigma1/sigma3 predicted D1:    {SCALE_RATIO:.3f}')
print(f'  Tolerance (+/-{TOLERANCE_FRAC*100:.0f}%):             '
      f'[{SCALE_RATIO*(1-TOLERANCE_FRAC):.3f}, {SCALE_RATIO*(1+TOLERANCE_FRAC):.3f}]')
print(f'  n_z median observed:           {med_nz:.3f}')
print(f'  n_z predicted D1:              {PREDICTED_NZ:.3f}')
print(f'\n  VERDICT: {"D1 CONFIRMED" if d1_confirmed else "D1 REFUTED"}')
print('='*70)

verdict = {
    'd1_confirmed':         d1_confirmed,
    'median_ratio_s1_s3':  med_ratio,
    'expected_ratio':      SCALE_RATIO,
    'median_nz_observed':  med_nz,
    'predicted_nz_D1':     PREDICTED_NZ,
}
with open(ROOT / 'results' / 'd1_verdict.json', 'w') as f:
    json.dump(verdict, f, indent=2)
print('Saved: d1_verdict.json')

# ── FIGURE: SVD analysis ────────────────────────────────────────────────────────
print('\nGenerating cf05_svd_d1_verification.png ...')
n_bars = len(df_svd)
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

x = np.arange(n_bars)
colors = ['#1f77b4' if e == 'orb' else '#d62728' for e in df_svd['extractor']]
xlabels = [f"{r['pair']}\n{r['extractor']}" for _, r in df_svd.iterrows()]

# Panel 1: sigma1/sigma3
ax = axes[0]
bars = ax.bar(x, df_svd['ratio_s1_s3'].fillna(0), color=colors,
              edgecolor='black', alpha=0.8)
ax.axhline(SCALE_RATIO, color='#2ca02c', ls='--', lw=2.5,
           label=f'D1 prediction: {SCALE_RATIO:.2f}')
ax.axhline(1.0, color='#ff7f0e', ls=':', lw=2,
           label='No anisotropy: 1.0')
ax.fill_between([-0.5, n_bars-0.5],
                SCALE_RATIO*(1-TOLERANCE_FRAC), SCALE_RATIO*(1+TOLERANCE_FRAC),
                alpha=0.12, color='#2ca02c', label=f'+/-{TOLERANCE_FRAC*100:.0f}% band')
ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=9)
ax.set_ylabel(r'$\sigma_1 / \sigma_3$', fontsize=12)
ax.set_title('Singular value anisotropy of cross-flight homographies', fontsize=11)
ax.legend(fontsize=9); ax.grid(True, axis='y', alpha=0.3)

# Panel 2: n_z observed vs predicted
ax = axes[1]
ax.bar(x - 0.22, df_svd['observed_nz'].fillna(0), width=0.4, color=colors,
       edgecolor='black', alpha=0.8, label='Observed n_z')
ax.bar(x + 0.22,
       np.where(df_svd['sigma3'].notna() & df_svd['sigma1'].notna(),
                df_svd['sigma3'] / df_svd['sigma1'], 0),
       width=0.4, color='lightgray', edgecolor='black', alpha=0.9,
       label='Predicted n_z (1 / (s1/s3))')
ax.axhline(PREDICTED_NZ, color='#2ca02c', ls='--', lw=2.5,
           label=f'D1 pure: {PREDICTED_NZ:.2f}')
ax.axhline(0.95, color='red', ls=':', lw=2, label='Filter threshold 0.95')
ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=9)
ax.set_ylabel(r'$n_z$', fontsize=12)
ax.set_title('Observed vs predicted n_z — D1 hypothesis', fontsize=11)
ax.legend(fontsize=9); ax.grid(True, axis='y', alpha=0.3); ax.set_ylim(0, 1.1)

# Blue/red legend patches
import matplotlib.patches as mpatches
blue = mpatches.Patch(facecolor='#1f77b4', edgecolor='black', label='ORB')
red  = mpatches.Patch(facecolor='#d62728', edgecolor='black', label='XFeat')
for ax in axes:
    handles, lbls = ax.get_legend_handles_labels()
    ax.legend(handles=handles + [blue, red], labels=lbls + ['ORB', 'XFeat'],
              fontsize=8, loc='upper right')

verdict_str = 'D1 CONFIRMED' if d1_confirmed else 'D1 REFUTED'
fig.suptitle(
    f'Hypothesis D1 verification — Cross-flight scale anisotropy\n'
    f'sigma1/sigma3 median={med_ratio:.2f}  |  predicted={SCALE_RATIO:.2f}  '
    f'|  VERDICT: {verdict_str}',
    fontsize=12, y=1.01)
plt.tight_layout()
out1 = FIGURES / 'cf05_svd_d1_verification.png'
plt.savefig(out1); plt.close()
print(f'  Saved: {out1.name}  {out1.stat().st_size // 1024} KB')


# ── PHASE B: rescale verification (only if D1 confirmed) ─────────────────────
if d1_confirmed:
    print('\n' + '='*70)
    print('PHASE B: empirical rescale verification (CLOSE / ORB)')
    print('='*70)

    key = ('CLOSE', 'orb')
    if key not in H_cache:
        print('  SKIP: CLOSE/ORB not in cache (H failed)')
    else:
        cache = H_cache[key]
        orig_row = df_svd[(df_svd['pair']=='CLOSE') & (df_svd['extractor']=='orb')].iloc[0]

        # Rescale query image: multiply dimensions by d_query/d_ref = 0.45
        # so the apparent scale of features matches the ref image
        FACTOR = ALT_QUERY / ALT_REF   # 0.45 — shrink query to ref's apparent scale
        h_q, w_q = cache['img_q'].shape[:2]
        new_w, new_h = int(w_q * FACTOR), int(h_q * FACTOR)
        img_q_scaled = cv2.resize(cache['img_q'], (new_w, new_h),
                                   interpolation=cv2.INTER_AREA)
        img_q_scaled_g = cv2.cvtColor(img_q_scaled, cv2.COLOR_BGR2GRAY)

        print(f'  Query original:  {cache["img_q"].shape[:2]}')
        print(f'  Query rescaled:  {img_q_scaled.shape[:2]}  (factor={FACTOR:.3f})')

        # Adjust K for scaled query: cx, cy, fx, fy all scaled
        K_q_scaled = K.copy()
        K_q_scaled[0, :] *= FACTOR   # fx, cx
        K_q_scaled[1, :] *= FACTOR   # fy, cy

        # Re-run matching with rescaled query
        H_new, mask_new, pts_r_new, pts_q_new, n_lowe_new = match_and_H(
            cache['img_r_g'], img_q_scaled_g, 'orb')

        print(f'  Lowe matches (rescaled): {n_lowe_new}')

        if H_new is not None:
            s1_n, s2_n, s3_n, ratio_new, nz_new = svd_and_nz(H_new)
            n_inl_new = int(mask_new.sum())

            print(f'\n  {"Metric":<22} {"Original":>12} {"Rescaled":>12}')
            print(f'  {"-"*50}')
            print(f'  {"sigma1/sigma3":<22} {orig_row["ratio_s1_s3"]:>12.3f} {ratio_new:>12.3f}')
            print(f'  {"n_z":<22} {orig_row["observed_nz"]:>12.3f} {nz_new:>12.3f}')
            print(f'  {"n_inliers":<22} {int(orig_row["n_inliers"]):>12d} {n_inl_new:>12d}')

            print(f'\n  D1 predicted sigma1/sigma3 after rescale: ~1.0')
            print(f'  D1 predicted n_z after rescale:           ~1.0')

            if nz_new > 0.95:
                fase_b = 'D1_VERIFIED_EMPIRICALLY'
                print(f'\n  PHASE B VERDICT: D1 VERIFIED - n_z={nz_new:.3f} > 0.95')
            elif ratio_new < 1.5:
                fase_b = 'D1_PARTIAL'
                print(f'\n  PHASE B VERDICT: D1 PARTIAL - ratio corrected but nz={nz_new:.3f} < 0.95')
            else:
                fase_b = 'D1_NOT_VERIFIED'
                print(f'\n  PHASE B VERDICT: D1 NOT VERIFIED (ratio={ratio_new:.2f} still high)')

            res_b = {
                'factor': FACTOR,
                'sigma1_orig': float(orig_row['sigma1']),
                'sigma3_orig': float(orig_row['sigma3']),
                'ratio_orig': float(orig_row['ratio_s1_s3']),
                'nz_orig': float(orig_row['observed_nz']),
                'inliers_orig': int(orig_row['n_inliers']),
                'sigma1_rescaled': float(s1_n),
                'sigma3_rescaled': float(s3_n),
                'ratio_rescaled': float(ratio_new),
                'nz_rescaled': float(nz_new),
                'inliers_rescaled': n_inl_new,
                'n_lowe_rescaled': n_lowe_new,
                'verdict': fase_b,
            }
            with open(ROOT / 'results' / 'cross_flight_rescale_verification.json', 'w') as f:
                json.dump(res_b, f, indent=2)
            print('  Saved: cross_flight_rescale_verification.json')

            # Figure B: before vs after comparison
            print('\nGenerating cf06_rescale_verification.png ...')
            fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

            metrics = ['sigma1/sigma3', 'n_z', 'n_inliers']
            orig_vals   = [orig_row['ratio_s1_s3'], orig_row['observed_nz'], orig_row['n_inliers']]
            scaled_vals = [ratio_new, nz_new, n_inl_new]
            pred_vals   = [1.0, 1.0, None]   # expected after perfect rescale

            # Bar chart sigma1/sigma3 and n_z
            ax = axes[0]
            x2 = np.arange(2)
            labels2 = [r'$\sigma_1/\sigma_3$', r'$n_z$']
            orig2   = [orig_row['ratio_s1_s3'], orig_row['observed_nz']]
            scal2   = [ratio_new, nz_new]
            preds2  = [1.0, 0.95]
            preds2_labels = ['ideal ~1.0', 'threshold 0.95']

            bars1 = ax.bar(x2 - 0.2, orig2, 0.38, label='Original (no rescale)',
                           color='#d62728', edgecolor='black', alpha=0.85)
            bars2 = ax.bar(x2 + 0.2, scal2, 0.38, label=f'Rescaled x{FACTOR:.2f}',
                           color='#2ca02c', edgecolor='black', alpha=0.85)
            for xi, (p, lab) in enumerate(zip(preds2, preds2_labels)):
                ax.hlines(p, xi-0.45, xi+0.45, colors='navy', ls='--', lw=2)
            ax.axhline(0.95, color='red', ls=':', lw=1.5, label='n_z threshold 0.95')
            ax.set_xticks(x2); ax.set_xticklabels(labels2, fontsize=13)
            ax.set_title('Before vs After rescale: sigma1/sigma3 and n_z', fontsize=11)
            ax.legend(fontsize=9); ax.grid(True, axis='y', alpha=0.3)
            ax.set_ylim(0, max(max(orig2), max(scal2)) * 1.25)
            for bar, val in zip(list(bars1) + list(bars2), orig2 + scal2):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03,
                        f'{val:.2f}', ha='center', va='bottom', fontsize=10)

            # Inlier count
            ax = axes[1]
            ax.bar([0, 1], [orig_row['n_inliers'], n_inl_new],
                   color=['#d62728', '#2ca02c'], edgecolor='black', alpha=0.85, width=0.4)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(['Original', f'Rescaled x{FACTOR:.2f}'], fontsize=11)
            ax.set_ylabel('PROSAC inlier count', fontsize=12)
            ax.set_title('Inlier count before vs after rescale', fontsize=11)
            ax.grid(True, axis='y', alpha=0.3)
            for xi, val in enumerate([orig_row['n_inliers'], n_inl_new]):
                ax.text(xi, val + 0.3, str(int(val)), ha='center', va='bottom', fontsize=12)

            verdict_b = res_b['verdict'].replace('_', ' ')
            fig.suptitle(
                f'Phase B — Rescale verification (CLOSE pair, ORB-FLANN)\n'
                f'VERDICT: {verdict_b}',
                fontsize=12, y=1.01)
            plt.tight_layout()
            out2 = FIGURES / 'cf06_rescale_verification.png'
            plt.savefig(out2); plt.close()
            print(f'  Saved: {out2.name}  {out2.stat().st_size // 1024} KB')
        else:
            print('  H computation failed on rescaled query.')
            res_b = {'verdict': 'H_FAILED_ON_RESCALED', 'n_lowe_rescaled': n_lowe_new}
            with open(ROOT / 'results' / 'cross_flight_rescale_verification.json', 'w') as f:
                json.dump(res_b, f, indent=2)

else:
    # ── PHASE C: inlier distribution if D1 refuted ──────────────────────────
    print('\n' + '='*70)
    print('PHASE C: D1 refuted — investigating inlier distribution (D2)')
    print('='*70)
    for (lab, ext), cache in H_cache.items():
        pts = cache['pts_r']
        if pts is None or len(pts) == 0:
            continue
        sx = float(np.std(pts[:, 0]))
        sy = float(np.std(pts[:, 1]))
        aspect = sx / sy if sy > 1e-3 else float('inf')
        h_r, w_r = cache['img_r'].shape[:2]
        spread_frac = (sx * sy) / (w_r * h_r)
        degen = aspect > 3.0 or aspect < 0.33
        print(f'  {lab:7s}/{ext:5s}: n={len(pts)}  '
              f'sigma_x={sx:.0f}  sigma_y={sy:.0f}  aspect={aspect:.2f}  '
              f'{"DEGENERATE STRIPE" if degen else "OK"}')


# ── Final report ────────────────────────────────────────────────────────────────
print('\n' + '='*70)
print('FINAL REPORT: D1 HYPOTHESIS VERIFICATION')
print('='*70)
print(f'\nPhase A — SVD:')
print(f'  sigma1/sigma3  median observed: {med_ratio:.3f}')
print(f'  sigma1/sigma3  predicted D1:   {SCALE_RATIO:.3f}')
print(f'  n_z            median observed: {med_nz:.3f}')
print(f'  n_z            predicted D1:   {PREDICTED_NZ:.3f}')
print(f'  Verdict Phase A: {"D1 CONFIRMED" if d1_confirmed else "D1 REFUTED"}')

if d1_confirmed:
    try:
        with open(ROOT / 'results' / 'cross_flight_rescale_verification.json') as f:
            rb = json.load(f)
        print(f'\nPhase B — Rescale CLOSE/ORB (factor={rb.get("factor", "?")}):')
        print(f'  sigma1/sigma3: {rb.get("ratio_orig","?"):.2f} -> {rb.get("ratio_rescaled","?"):.2f}')
        print(f'  n_z:           {rb.get("nz_orig","?"):.3f} -> {rb.get("nz_rescaled","?"):.3f}')
        print(f'  inliers:       {rb.get("inliers_orig","?")} -> {rb.get("inliers_rescaled","?")}')
        print(f'  Verdict Phase B: {rb.get("verdict","?")}')
    except Exception:
        pass

print(f'\nFiles generated:')
for p in [ROOT/'results'/'cross_flight_svd_analysis.csv',
          ROOT/'results'/'d1_verdict.json',
          FIGURES/'cf05_svd_d1_verification.png']:
    if p.exists():
        print(f'  {p.name}  {p.stat().st_size // 1024} KB')
if d1_confirmed and (FIGURES/'cf06_rescale_verification.png').exists():
    p = FIGURES/'cf06_rescale_verification.png'
    print(f'  {p.name}  {p.stat().st_size // 1024} KB')

print('\nVERIFICACION COMPLETA.')
print(f'Veredicto D1: {"CONFIRMADO" if d1_confirmed else "REFUTADO"}.')
print('Listo para escribir explicacion rigurosa en el paper.')
