"""
Verificacion empirica: pre-escalar query x2.22 ANTES de extraccion
para resolver degeneracion en cross-flight v3(100m)->v2(45m).

3 pares (CLOSE, MIDDLE, FAR) x 2 modos (baseline, prescaled).

Outputs:
  results/prescale_extraction_test.csv
  results/prescale_verdict.json
  results/figures_ablation/cf07_prescale_extraction_test.png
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
from src.features import ORBExtractor
from src.matching import _flann_lsh_knn, lowe_ratio_filter
from src.homography import decompose_homography, select_nadir_solution

plt.rcParams.update({
    'font.size': 11, 'axes.titlesize': 11,
    'figure.dpi': 100, 'savefig.dpi': 200, 'savefig.bbox': 'tight',
    'font.family': 'DejaVu Sans',
})

FIGURES = ROOT / 'results' / 'figures'
FIGURES.mkdir(parents=True, exist_ok=True)
intrinsics = load_intrinsics(ROOT / 'notebooks' / 'camera_intrinsics_summary.json')
K = intrinsics.to_K()

ALT_REF   = 100.0
ALT_QUERY =  45.0
SCALE_FACTOR = ALT_REF / ALT_QUERY    # 2.222 — upscale query to match ref's apparent scale

# ── Load data ──────────────────────────────────────────────────────────────────
df_pairs = pd.read_csv(ROOT / 'results' / 'cross_flight_pairs.csv')
ppk_v2   = pd.read_csv(ROOT / 'data' / 'vuelo2_geotagged_ppk.csv')
ppk_v3   = pd.read_csv(ROOT / 'data' / 'vuelo3_geotagged_ppk.csv')

df_sorted = df_pairs.sort_values('distance_m').reset_index(drop=True)
sel       = df_sorted.iloc[[0, len(df_sorted)//2, len(df_sorted)-1]].reset_index(drop=True)
LABELS    = ['CLOSE', 'MIDDLE', 'FAR']

print(f'Pre-scale factor: {SCALE_FACTOR:.3f}')
print(f'Selected pairs:')
for lab, (_, row) in zip(LABELS, sel.iterrows()):
    print(f'  {lab:7s}: dist={row["distance_m"]:.1f}m  '
          f'q={row["query_file"].split("_")[2]}  r={row["ref_file"].split("_")[2]}')

# ── Build extractor ────────────────────────────────────────────────────────────
print('\nBuilding ORB extractor...')
orb_ext = ORBExtractor(nfeatures=2000)
print('Ready.')


# ── Core pipeline ──────────────────────────────────────────────────────────────
def run_pipeline(img_ref_g, img_query_g, prescale: float, label: str, mode: str):
    """
    ORB-FLANN-LOWE-PROSAC pipeline with optional pre-scale on query.

    prescale=1.0  : baseline (no change)
    prescale=2.22 : upscale query image before extraction so features
                    are detected at the same apparent ground resolution
                    as the reference (100m FOV).

    Keypoints extracted on the scaled query are divided by `prescale`
    before PROSAC so the resulting H maps ref pixels -> original query pixels.
    """
    NAN = float('nan')

    h_q_orig, w_q_orig = img_query_g.shape

    if abs(prescale - 1.0) > 0.01:
        new_w = int(w_q_orig * prescale)
        new_h = int(h_q_orig * prescale)
        img_q_proc = cv2.resize(img_query_g, (new_w, new_h),
                                interpolation=cv2.INTER_CUBIC)
    else:
        img_q_proc = img_query_g

    t0 = _time.perf_counter()

    # Feature extraction
    kp_r, desc_r, _ = orb_ext.extract(img_ref_g)
    kp_q, desc_q, _ = orb_ext.extract(img_q_proc)

    # Matching (FLANN-LSH kNN)
    raw  = _flann_lsh_knn(desc_r, desc_q, {})
    good = lowe_ratio_filter(raw, 0.85)
    n_lowe = len(good)

    if n_lowe < 8:
        return {'pair': label, 'mode': mode, 'prescale': prescale,
                'n_kp_ref': len(kp_r), 'n_kp_query': len(kp_q),
                'n_matches_lowe': n_lowe, 'n_inliers': 0,
                'inlier_ratio': NAN, 'sigma1': NAN, 'sigma3': NAN,
                'cond_number': NAN, 'n_z': NAN,
                'inl_sigma_x': NAN, 'inl_sigma_y': NAN, 'inl_aspect': NAN,
                'reason': 'too_few_matches'}

    # Point arrays: kp_q is in scaled coords → map back to original
    pts_r = kp_r[np.array([m.queryIdx for m in good])]   # ref coords (unchanged)
    pts_q_scaled = kp_q[np.array([m.trainIdx for m in good])]
    pts_q_orig = pts_q_scaled / prescale   # original query coords

    # Undistort both sets (same K, distortion=0)
    pts_r_u = intrinsics.undistort_points(pts_r)
    pts_q_u = intrinsics.undistort_points(pts_q_orig)

    # PROSAC homography
    H, mask, reproj_mean = _estimate_H_prosac(pts_r_u, pts_q_u, threshold=3.0)

    if H is None or mask is None:
        return {'pair': label, 'mode': mode, 'prescale': prescale,
                'n_kp_ref': len(kp_r), 'n_kp_query': len(kp_q),
                'n_matches_lowe': n_lowe, 'n_inliers': 0,
                'inlier_ratio': NAN, 'sigma1': NAN, 'sigma3': NAN,
                'cond_number': NAN, 'n_z': NAN,
                'inl_sigma_x': NAN, 'inl_sigma_y': NAN, 'inl_aspect': NAN,
                'reason': 'H_failed'}

    inl       = mask.ravel().astype(bool)
    n_inl     = int(inl.sum())
    inl_ratio = n_inl / n_lowe

    # Inlier spatial distribution (in ref image coords)
    inl_pts_r = pts_r_u[inl]
    sx = float(np.std(inl_pts_r[:, 0])) if n_inl > 1 else 0.
    sy = float(np.std(inl_pts_r[:, 1])) if n_inl > 1 else 0.
    aspect = sx / sy if sy > 1e-3 else float('inf')

    # SVD of H
    _, S, _ = np.linalg.svd(H)
    s1, s2, s3 = S
    cond = s1 / s3 if s3 > 1e-12 else float('inf')

    # Decompose H -> n_z
    solutions = decompose_homography(H, K)
    selected  = select_nadir_solution(solutions)
    n_plane   = selected[2]
    nz        = float(n_plane.ravel()[2])

    elapsed = (_time.perf_counter() - t0) * 1000

    return {'pair': label, 'mode': mode, 'prescale': prescale,
            'n_kp_ref': len(kp_r), 'n_kp_query': len(kp_q),
            'n_matches_lowe': n_lowe, 'n_inliers': n_inl,
            'inlier_ratio': inl_ratio,
            'sigma1': s1, 'sigma2': s2, 'sigma3': s3,
            'cond_number': cond, 'n_z': nz,
            'inl_sigma_x': sx, 'inl_sigma_y': sy, 'inl_aspect': aspect,
            'time_ms': elapsed, 'reason': 'ok'}


def _estimate_H_prosac(pts_ref, pts_query, threshold=3.0):
    """Thin wrapper around cv2.findHomography (PROSAC)."""
    if len(pts_ref) < 4:
        return None, None, float('nan')
    H, mask = cv2.findHomography(
        pts_ref.reshape(-1, 1, 2).astype(np.float64),
        pts_query.reshape(-1, 1, 2).astype(np.float64),
        cv2.USAC_PROSAC, threshold,
    )
    if H is None or mask is None:
        return None, None, float('nan')
    # Reproj mean on inliers
    inl = mask.ravel().astype(bool)
    if inl.sum() > 0:
        proj = cv2.perspectiveTransform(
            pts_ref[inl].reshape(-1, 1, 2).astype(np.float64), H
        ).reshape(-1, 2)
        reproj = float(np.mean(np.linalg.norm(proj - pts_query[inl], axis=1)))
    else:
        reproj = float('nan')
    return H, mask, reproj


# ── Run experiment ─────────────────────────────────────────────────────────────
print('\n' + '='*70)
print('Running 3 pairs x 2 modes...')
print('='*70)

rows = []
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

    print(f'\n{lab}:')
    for prescale, mode in [(1.0, 'baseline'), (SCALE_FACTOR, 'prescaled')]:
        t0 = _time.perf_counter()
        res = run_pipeline(img_r_g, img_q_g, prescale, lab, mode)
        elapsed = _time.perf_counter() - t0
        nz_str    = f'{res["n_z"]:.3f}'   if not (isinstance(res["n_z"], float) and np.isnan(res["n_z"])) else 'nan'
        cond_str  = f'{res["cond_number"]:.2e}' if not (isinstance(res["cond_number"], float) and np.isnan(res["cond_number"])) else 'nan'
        flag = ' *** PASSES n_z>0.95 ***' if isinstance(res['n_z'], float) and res['n_z'] > 0.95 else ''
        print(f'  [{mode:9s}] lowe={res["n_matches_lowe"]:4d}  '
              f'inl={res["n_inliers"]:3d} ({100*res.get("inlier_ratio",0):.0f}%)  '
              f'cond={cond_str}  n_z={nz_str}  '
              f'sx/sy={res.get("inl_sigma_x",0):.0f}/{res.get("inl_sigma_y",0):.0f}'
              f'{flag}  ({elapsed:.1f}s)')
        rows.append(res)

df_comp = pd.DataFrame(rows)
df_comp.to_csv(ROOT / 'results' / 'prescale_extraction_test.csv', index=False)
print(f'\nSaved: prescale_extraction_test.csv  ({len(df_comp)} rows)')


# ── Analysis ───────────────────────────────────────────────────────────────────
print('\n' + '='*70)
print('VERDICT — PRE-SCALE EXTRACTION')
print('='*70)

n_pass_baseline  = 0
n_pass_prescaled = 0
n_improved       = 0
n_pairs          = 0

for lab in LABELS:
    sub = df_comp[df_comp['pair'] == lab]
    if len(sub) < 2:
        continue
    n_pairs += 1

    base = sub[sub['mode'] == 'baseline'].iloc[0]
    pre  = sub[sub['mode'] == 'prescaled'].iloc[0]

    def v(row, k):
        val = row.get(k, float('nan'))
        return float(val) if val is not None else float('nan')

    nz_b  = v(base, 'n_z');     nz_p  = v(pre, 'n_z')
    inl_b = v(base, 'n_inliers'); inl_p = v(pre, 'n_inliers')
    rat_b = v(base, 'inlier_ratio'); rat_p = v(pre, 'inlier_ratio')
    cond_b = v(base, 'cond_number'); cond_p = v(pre, 'cond_number')

    if nz_b > 0.95: n_pass_baseline += 1
    if nz_p > 0.95: n_pass_prescaled += 1

    # Improved = at least 2 of: inliers x1.5, n_z x1.5 & >0.5, cond /10
    c1 = inl_p > inl_b * 1.5 if not np.isnan(inl_p + inl_b) else False
    c2 = nz_p > nz_b * 1.5 and nz_p > 0.5 if not np.isnan(nz_p + nz_b) else False
    c3 = cond_p < cond_b * 0.1 if not np.isnan(cond_p + cond_b) else False
    score = int(c1) + int(c2) + int(c3)
    if score >= 2:
        n_improved += 1

    print(f'\n{lab}:')
    print(f'  {"Metric":<22} {"Baseline":>12} {"Pre-scaled":>12} {"Change"}')
    print(f'  {"-"*58}')
    def arrow(a, b, bigger_is_better=True):
        if np.isnan(a) or np.isnan(b): return '?'
        return ('up' if b > a else 'dn') if bigger_is_better else ('dn' if b > a else 'up')
    print(f'  {"n_inliers":<22} {int(inl_b) if not np.isnan(inl_b) else "nan":>12} '
          f'{int(inl_p) if not np.isnan(inl_p) else "nan":>12}  {arrow(inl_b,inl_p)}')
    print(f'  {"inlier_ratio":<22} {rat_b:>11.1%} {rat_p:>11.1%}  {arrow(rat_b,rat_p)}')
    print(f'  {"n_z":<22} {nz_b:>12.3f} {nz_p:>12.3f}  {arrow(nz_b,nz_p)}')
    print(f'  {"cond_number":<22} {cond_b:>12.2e} {cond_p:>12.2e}  {arrow(cond_b,cond_p,False)}')
    print(f'  {"inl sigma_x/y (px)":<22} '
          f'{v(base,"inl_sigma_x"):.0f}/{v(base,"inl_sigma_y"):.0f}  '
          f'  {v(pre,"inl_sigma_x"):.0f}/{v(pre,"inl_sigma_y"):.0f}')
    flag_p = '  *** PASSES 0.95 ***' if nz_p > 0.95 else ''
    print(f'  Score: {score}/3 criteria improved{flag_p}')

print(f'\n{"="*70}')
print(f'n_z > 0.95:  baseline={n_pass_baseline}/{n_pairs}  prescaled={n_pass_prescaled}/{n_pairs}')

if n_pass_prescaled == n_pairs:
    verdict = 'SOLUTION VERIFIED'
    detail  = (f'Pre-scaling x{SCALE_FACTOR:.2f} restores n_z > 0.95 in all {n_pairs} pairs. '
               'Root cause confirmed: scale mismatch disrupts ORB descriptor matching.')
elif n_pass_prescaled >= max(1, n_pairs//2):
    verdict = 'SOLUTION PARTIAL'
    detail  = (f'Pre-scaling works in {n_pass_prescaled}/{n_pairs} pairs. '
               'Consistent improvement but not universal.')
elif n_improved >= 1:
    verdict = 'INSUFFICIENT'
    detail  = (f'Pre-scaling improves {n_improved}/{n_pairs} pairs on composite score '
               'but does not restore n_z > 0.95. Scale is a contributing but not sole factor.')
else:
    verdict = 'REFUTED'
    detail  = 'Pre-scaling produces no meaningful improvement. Scale mismatch is not the root cause.'

print(f'\nVERDICT: {verdict}')
print(f'DETAIL:  {detail}')
print('='*70)

res_verdict = {
    'verdict': verdict, 'detail': detail,
    'scale_factor': SCALE_FACTOR,
    'n_pass_baseline': n_pass_baseline,
    'n_pass_prescaled': n_pass_prescaled,
    'n_improved': n_improved, 'n_pairs': n_pairs,
}
with open(ROOT / 'results' / 'prescale_verdict.json', 'w') as f:
    json.dump(res_verdict, f, indent=2)
print('Saved: prescale_verdict.json')


# ── Figure ─────────────────────────────────────────────────────────────────────
print('\nGenerating cf07_prescale_extraction_test.png ...')

metrics_plot = [
    ('n_inliers',    'Number of inliers',          False),
    ('inlier_ratio', 'Inlier ratio',                False),
    ('n_z',          'n_z  (validity criterion)',   True),
]
fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))

for ax, (metric, ylabel, add_threshold) in zip(axes, metrics_plot):
    x = np.arange(len(LABELS))
    w = 0.35
    base_vals = []
    pre_vals  = []
    for lab in LABELS:
        sub = df_comp[df_comp['pair'] == lab]
        bv = float(sub[sub['mode']=='baseline' ].iloc[0].get(metric, 0) or 0) if len(sub) >= 2 else 0
        pv = float(sub[sub['mode']=='prescaled'].iloc[0].get(metric, 0) or 0) if len(sub) >= 2 else 0
        base_vals.append(bv); pre_vals.append(pv)

    bars1 = ax.bar(x - w/2, base_vals, w, label='Baseline (no prescale)',
                   color='#E53935', edgecolor='black', alpha=0.85)
    bars2 = ax.bar(x + w/2, pre_vals,  w, label=f'Pre-scaled (x{SCALE_FACTOR:.2f})',
                   color='#43A047', edgecolor='black', alpha=0.85)

    for bar, val in zip(list(bars1) + list(bars2), base_vals + pre_vals):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01*max(base_vals+pre_vals),
                    f'{val:.2f}' if metric != 'n_inliers' else str(int(val)),
                    ha='center', va='bottom', fontsize=9)

    if add_threshold:
        ax.axhline(0.95, color='red', ls='--', lw=2, label='Threshold 0.95')
        ax.set_ylim(0, 1.1)

    ax.set_xticks(x); ax.set_xticklabels(LABELS)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(ylabel, fontsize=11)
    ax.legend(fontsize=8, loc='upper left')
    ax.grid(True, axis='y', alpha=0.3)

fig.suptitle(
    f'Pre-scale extraction verification (ORB-FLANN, x{SCALE_FACTOR:.2f})  —  '
    f'VERDICT: {verdict}',
    fontsize=12, y=1.01)
plt.tight_layout()
out = FIGURES / 'cf07_prescale_extraction_test.png'
plt.savefig(out); plt.close()
print(f'  Saved: {out.name}  {out.stat().st_size // 1024} KB')


# ── Summary ────────────────────────────────────────────────────────────────────
print('\n' + '='*70)
print('VERIFICACION PRE-ESCALADO COMPLETA.')
print('='*70)
for lab in LABELS:
    sub = df_comp[df_comp['pair'] == lab]
    if len(sub) < 2: continue
    b = sub[sub['mode']=='baseline' ].iloc[0]
    p = sub[sub['mode']=='prescaled'].iloc[0]
    def sv(row, k): return row.get(k, float('nan'))
    print(f'  {lab:7s}: '
          f'n_z {sv(b,"n_z"):.3f} -> {sv(p,"n_z"):.3f}  '
          f'inl {int(sv(b,"n_inliers"))} -> {int(sv(p,"n_inliers"))}  '
          f'cond {sv(b,"cond_number"):.1e} -> {sv(p,"cond_number"):.1e}  '
          f'{"PASSES" if sv(p,"n_z")>0.95 else "fails"}')
print(f'\nVeredicto: {verdict}')
print('Listo para decidir como escribir el hallazgo en el paper.')
