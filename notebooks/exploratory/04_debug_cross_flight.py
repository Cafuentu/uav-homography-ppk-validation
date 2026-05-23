"""
Debug visual cross-flight v3->v2.
Genera evidencia para decidir escenario A/B/C/D.

Outputs:
  results/figures_ablation/cf03_overlap_visual_check.png
  results/figures_ablation/cf04_debug_matches.png
  results/cross_flight_debug.csv
"""
import sys
import time as _time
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
from src.matching import (
    _bf_hamming_knn, _flann_lsh_knn, _bf_l2_knn,
    lowe_ratio_filter, _to_cv_keypoints,
)
from src.homography import estimate_homography, decompose_homography, select_nadir_solution

plt.rcParams.update({
    'font.size': 11, 'axes.titlesize': 11,
    'figure.dpi': 100, 'savefig.dpi': 150, 'savefig.bbox': 'tight',
    'font.family': 'DejaVu Sans',
})

FIGURES = ROOT / 'results' / 'figures'
FIGURES.mkdir(parents=True, exist_ok=True)
K = np.array([[3692.14, 0., 2698.15],
              [0., 3692.14, 1548.90],
              [0., 0., 1.]], dtype=np.float64)

# ── Load pairs & results ───────────────────────────────────────────────────────
df_pairs   = pd.read_csv(ROOT / 'results' / 'cross_flight_pairs.csv')
df_results = pd.read_csv(ROOT / 'results' / 'cross_flight_results.csv')

df_sorted = df_pairs.sort_values('distance_m').reset_index(drop=True)
# 3 representative pairs: closest, median-distance, farthest
idx_close = 0
idx_mid   = len(df_sorted) // 2
idx_far   = len(df_sorted) - 1
sel = df_sorted.iloc[[idx_close, idx_mid, idx_far]].reset_index(drop=True)

LABELS = ['CLOSE (best-case)', 'MID (median dist)', 'FAR (worst-case)']
print('Selected pairs:')
for i, (_, row) in enumerate(sel.iterrows()):
    print(f'  {LABELS[i]:22s}: dist={row["distance_m"]:.1f}m  '
          f'q={row["query_file"].split("_")[2]}  r={row["ref_file"].split("_")[2]}')

# ── Load images (downscaled for display) ─────────────────────────────────────
SCALE = 0.25  # display scale factor (full-res for matching)

def load_bgr(path, scale=1.0):
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f'Cannot load: {path}')
    if scale != 1.0:
        h, w = img.shape[:2]
        img = cv2.resize(img, (int(w * scale), int(h * scale)),
                         interpolation=cv2.INTER_AREA)
    return img

IMG_V2 = ROOT / 'images' / 'confi_vuelo_2'
IMG_V3 = ROOT / 'images' / 'confi_vuelo_3'

pairs_data = []
for _, row in sel.iterrows():
    pairs_data.append({
        'q_file':  row['query_file'],
        'r_file':  row['ref_file'],
        'dist':    row['distance_m'],
        'img_q':   load_bgr(IMG_V2 / row['query_file']),
        'img_r':   load_bgr(IMG_V3 / row['ref_file']),
    })
print(f'Loaded {len(pairs_data)} image pairs.')

# ── FIGURE 1: Overlap visual check ─────────────────────────────────────────────
print('\nGenerating cf03_overlap_visual_check.png ...')
fig, axes = plt.subplots(3, 2, figsize=(18, 18))

for ri, (label, pd_row) in enumerate(zip(LABELS, pairs_data)):
    img_r_rgb = cv2.cvtColor(pd_row['img_r'], cv2.COLOR_BGR2RGB)
    img_q_rgb = cv2.cvtColor(pd_row['img_q'], cv2.COLOR_BGR2RGB)

    # Display REF downscaled
    disp_r = cv2.resize(img_r_rgb, None, fx=SCALE, fy=SCALE)
    disp_q = cv2.resize(img_q_rgb, None, fx=SCALE, fy=SCALE)

    axes[ri, 0].imshow(disp_r)
    axes[ri, 0].set_title(
        f'{label}\nREF v3 @ ~100m AGL | {pd_row["r_file"].split("_")[2]}\n'
        f'footprint ~148x83m', fontsize=10)
    axes[ri, 0].axis('off')

    axes[ri, 1].imshow(disp_q)
    axes[ri, 1].set_title(
        f'{label}\nQUERY v2 @ ~45m AGL | {pd_row["q_file"].split("_")[2]}\n'
        f'footprint ~67x37m  |  GPS dist={pd_row["dist"]:.1f}m', fontsize=10)
    axes[ri, 1].axis('off')

plt.suptitle('Cross-flight visual overlap check — V3 (100m ref) vs V2 (45m query)',
             fontsize=13, y=1.001)
plt.tight_layout()
out1 = FIGURES / 'cf03_overlap_visual_check.png'
plt.savefig(out1)
plt.close()
print(f'  Saved: {out1.name}  {out1.stat().st_size // 1024} KB')


# ── Build extractors ───────────────────────────────────────────────────────────
print('\nBuilding extractors...')
orb_ext   = ORBExtractor(nfeatures=2000)
xfeat_ext = XFeatExtractor(top_k=2000)
print('Extractors ready.')


# ── Core debug function ────────────────────────────────────────────────────────
def debug_pair(img_ref_bgr, img_query_bgr, extractor_name, label):
    """
    Run feature extraction + matching on a cross-flight pair.
    Returns dict with diagnostics + (kp_ref_cv, kp_q_cv, good, mask) for viz.
    """
    img_r_gray = cv2.cvtColor(img_ref_bgr,   cv2.COLOR_BGR2GRAY)
    img_q_gray = cv2.cvtColor(img_query_bgr, cv2.COLOR_BGR2GRAY)

    t0 = _time.perf_counter()

    if extractor_name == 'orb':
        kp_r, desc_r, _ = orb_ext.extract(img_r_gray)
        kp_q, desc_q, _ = orb_ext.extract(img_q_gray)
        raw = _flann_lsh_knn(desc_r, desc_q, {})
    else:  # xfeat
        kp_r, desc_r, _ = xfeat_ext.extract(img_r_gray)
        kp_q, desc_q, _ = xfeat_ext.extract(img_q_gray)
        raw = _bf_l2_knn(desc_r, desc_q)

    t_feat = (_time.perf_counter() - t0) * 1000

    n_kp_r, n_kp_q = len(kp_r), len(kp_q)
    n_raw = len(raw)

    good = lowe_ratio_filter(raw, 0.85)
    n_lowe = len(good)

    result = {
        'label': label, 'extractor': extractor_name,
        'n_kp_ref': n_kp_r, 'n_kp_query': n_kp_q,
        'n_matches_raw': n_raw, 'n_matches_lowe': n_lowe,
        'n_inliers': 0, 'inlier_ratio': 0.0,
        'n_z': float('nan'), 'feat_ms': t_feat,
    }

    kp_r_cv = _to_cv_keypoints(kp_r)
    kp_q_cv = _to_cv_keypoints(kp_q)

    if n_lowe < 4:
        return result, kp_r_cv, kp_q_cv, good, None

    # Estimate homography with PROSAC
    intrinsics = load_intrinsics(ROOT / 'notebooks' / 'camera_intrinsics_summary.json')
    pts_r = kp_r[np.array([m.queryIdx for m in good])]
    pts_q = kp_q[np.array([m.trainIdx for m in good])]
    pts_r_u = intrinsics.undistort_points(pts_r)
    pts_q_u = intrinsics.undistort_points(pts_q)

    H, mask, reproj_mean = estimate_homography(pts_r_u, pts_q_u, threshold=3.0)
    n_inl = int(mask.sum()) if mask is not None else 0
    result['n_inliers']    = n_inl
    result['inlier_ratio'] = n_inl / n_lowe if n_lowe > 0 else 0.0
    result['reproj_mean']  = reproj_mean

    if H is not None and n_inl >= 4:
        solutions = decompose_homography(H, K)
        selected  = select_nadir_solution(solutions)
        n_plane   = selected[2]
        result['n_z'] = float(n_plane[2])
    else:
        mask = None

    return result, kp_r_cv, kp_q_cv, good, mask


# ── Run debug on 3 pairs × 2 extractors ──────────────────────────────────────
print('\nRunning matching debug (3 pairs x 2 extractors)...')
debug_results = []
viz_rows = []   # (label, extractor, img_r, img_q, kp_r, kp_q, good, mask, result)

for label, pd_row in zip(LABELS, pairs_data):
    for ext_name in ['orb', 'xfeat']:
        print(f'  {label[:5]} | {ext_name:5s} ... ', end='', flush=True)
        t0 = _time.perf_counter()
        result, kp_r_cv, kp_q_cv, good, mask = debug_pair(
            pd_row['img_r'], pd_row['img_q'], ext_name, label)
        elapsed = _time.perf_counter() - t0
        result['total_s'] = elapsed
        debug_results.append(result)
        viz_rows.append((label, ext_name,
                         pd_row['img_r'], pd_row['img_q'],
                         kp_r_cv, kp_q_cv, good, mask, result))
        print(f'kp=({result["n_kp_ref"]},{result["n_kp_query"]})  '
              f'raw={result["n_matches_raw"]}  '
              f'lowe={result["n_matches_lowe"]}  '
              f'inl={result["n_inliers"]}  '
              f'n_z={result["n_z"]:.3f}  '
              f'({elapsed:.1f}s)', flush=True)

df_debug = pd.DataFrame(debug_results)
df_debug.to_csv(ROOT / 'results' / 'cross_flight_debug.csv', index=False)


# ── FIGURE 2: Matches visualized ──────────────────────────────────────────────
print('\nGenerating cf04_debug_matches.png ...')
N_rows = len(viz_rows)
fig, axes = plt.subplots(N_rows, 1, figsize=(22, 7 * N_rows))
if N_rows == 1:
    axes = [axes]

for ax, (label, ext_name, img_r, img_q, kp_r_cv, kp_q_cv,
         good, mask, result) in zip(axes, viz_rows):

    img_r_rgb = cv2.cvtColor(img_r, cv2.COLOR_BGR2RGB)
    img_q_rgb = cv2.cvtColor(img_q, cv2.COLOR_BGR2RGB)

    n_inl  = result['n_inliers']
    n_lowe = result['n_matches_lowe']
    n_z    = result['n_z']

    if len(good) == 0:
        ax.text(0.5, 0.5,
                f'{label} | {ext_name.upper()}\n'
                f'NO MATCHES after Lowe filter\n'
                f'n_kp_ref={result["n_kp_ref"]}  n_kp_query={result["n_kp_query"]}',
                ha='center', va='center', transform=ax.transAxes,
                fontsize=14, color='red',
                bbox=dict(facecolor='#fff3cd', boxstyle='round'))
        ax.axis('off')
        continue

    # Show at most 60 inliers + 40 outliers for clarity
    inlier_idx  = [i for i, v in enumerate(mask.ravel()) if v] if mask is not None else []
    outlier_idx = [i for i, v in enumerate(mask.ravel()) if not v] if mask is not None else list(range(len(good)))

    shown_in  = [good[i] for i in inlier_idx[:60]]
    shown_out = [good[i] for i in outlier_idx[:40]]
    shown     = shown_in + shown_out
    match_mask = ([1] * len(shown_in) + [0] * len(shown_out)) if mask is not None else None

    # Downsample images for drawMatches (keep kp positions accurate)
    ds = 0.3
    h_r, w_r = img_r_rgb.shape[:2]
    h_q, w_q = img_q_rgb.shape[:2]
    img_r_ds = cv2.resize(img_r_rgb, (int(w_r * ds), int(h_r * ds)))
    img_q_ds = cv2.resize(img_q_rgb, (int(w_q * ds), int(h_q * ds)))

    # Scale keypoints accordingly
    def scale_kps(kps, s):
        return [cv2.KeyPoint(kp.pt[0] * s, kp.pt[1] * s,
                             max(kp.size * s, 1.0)) for kp in kps]

    kp_r_ds = scale_kps(kp_r_cv, ds)
    kp_q_ds = scale_kps(kp_q_cv, ds)

    img_matches = cv2.drawMatches(
        img_r_ds, kp_r_ds, img_q_ds, kp_q_ds,
        shown, None,
        matchColor=(0, 220, 0),
        singlePointColor=(200, 80, 80),
        matchesMask=match_mask,
        flags=cv2.DrawMatchesFlags_DEFAULT,
    )

    ax.imshow(img_matches)
    nz_str = f'{n_z:.3f}' if not np.isnan(n_z) else 'nan'
    ax.set_title(
        f'{label} | {ext_name.upper()} | '
        f'raw={result["n_matches_raw"]}  lowe={n_lowe}  '
        f'inliers={n_inl}/{n_lowe} ({100*result["inlier_ratio"]:.0f}%)  '
        f'n_z={nz_str}   '
        f'[green=inlier, gray/red=outlier]',
        fontsize=10.5, pad=6)
    ax.axis('off')

plt.suptitle('Cross-flight matching debug: ORB-FL vs XFeat-BF  |  V3 (100m) -> V2 (45m)',
             fontsize=13, y=1.001)
plt.tight_layout()
out2 = FIGURES / 'cf04_debug_matches.png'
plt.savefig(out2)
plt.close()
print(f'  Saved: {out2.name}  {out2.stat().st_size // 1024} KB')


# ── Diagnostic analysis ────────────────────────────────────────────────────────
print('\n' + '=' * 70)
print('DIAGNOSTICO CROSS-FLIGHT')
print('=' * 70)

for ext in ['orb', 'xfeat']:
    sub = df_debug[df_debug['extractor'] == ext]
    print(f'\n  {ext.upper()}:')
    print(f'    kp_ref  median: {sub["n_kp_ref"].median():.0f}')
    print(f'    kp_query median: {sub["n_kp_query"].median():.0f}')
    print(f'    matches_raw median: {sub["n_matches_raw"].median():.0f}')
    print(f'    matches_lowe median: {sub["n_matches_lowe"].median():.0f}')
    print(f'    inliers median: {sub["n_inliers"].median():.0f}')
    print(f'    inlier_ratio median: {sub["inlier_ratio"].median():.3f}')
    nz_valid = sub['n_z'].dropna()
    if len(nz_valid) > 0:
        print(f'    n_z median: {nz_valid.median():.3f}  (threshold: 0.95)')
    else:
        print(f'    n_z: all NaN (homography always failed)')

# Determine scenario
orb_s = df_debug[df_debug['extractor'] == 'orb']
xf_s  = df_debug[df_debug['extractor'] == 'xfeat']

orb_lowe  = orb_s['n_matches_lowe'].median()
orb_inl   = orb_s['n_inliers'].median()
xf_lowe   = xf_s['n_matches_lowe'].median()
xf_inl    = xf_s['n_inliers'].median()
orb_nz    = orb_s['n_z'].dropna()
xf_nz     = xf_s['n_z'].dropna()

print('\n' + '=' * 70)
print('VEREDICTO:')
print('=' * 70)

if xf_lowe < 5 and orb_lowe < 5:
    verdict = 'B: Escala 2x rompe descriptores - no se encuentran correspondencias'
elif orb_lowe > 20 and orb_inl < 8:
    if len(orb_nz) > 0 and orb_nz.median() < 0.5:
        verdict = ('D: Hay matches pero PROSAC falla + n_z bajo sistematico.\n'
                   '   Modelo planar H no aplica para camaras a distinta altitud.\n'
                   '   La homografia tiene grado de libertad de escala adicional\n'
                   '   que rompe la descomposicion clasica.')
    else:
        verdict = ('C: Hay matches pero geometricamente inconsistentes.\n'
                   '   Las correspondencias son en su mayoria falsas (outliers).')
elif xf_lowe > 20 and xf_inl < 4:
    verdict = ('C/D: XFeat halla matches pero PROSAC los rechaza.\n'
               '     Geometria de la escena no sigue modelo planar cross-altitude.')
else:
    verdict = 'MIXTO/DESCONOCIDO - inspeccionar figuras manualmente'

print(f'\n  {verdict}')

print('\n' + '=' * 70)
print('RECOMENDACION PARA EL PAPER:')
print('=' * 70)
if 'D' in verdict or 'd' in verdict.lower():
    print('  -> Hallazgo negativo valido: el pipeline (H + descomposicion)')
    print('     asume camaras coplamares al suelo a la misma altitud.')
    print('     Cross-altitude introduce escala libre que rompe H->pose.')
    print('  -> SOLUCION posible: normalizar escala de imagen v2 al factor')
    print('     (alt_v2/alt_v3) antes de matching, o usar H con escala')
    print('     conocida en la descomposicion.')
    print('  -> Para el paper: documentar como LIMITACION del metodo y')
    print('     trabajo futuro.')
elif 'B' in verdict:
    print('  -> Los descriptores no son invariantes a la diferencia de escala.')
    print('  -> Probar escalar la imagen v2 x(100/45)=2.22 antes de extraer.')
    print('     Si con eso funciona -> el problema es escala de descriptor.')
elif 'C' in verdict:
    print('  -> Las correspondencias son falsas. Probar con ratio test mas')
    print('     estricto (0.70) o aumentar nfeatures.')

print('\n' + '=' * 70)
print('DEBUG CROSS-FLIGHT COMPLETO.')
print('=' * 70)
print(f'  cf03_overlap_visual_check.png  {out1.stat().st_size // 1024} KB')
print(f'  cf04_debug_matches.png         {out2.stat().st_size // 1024} KB')
print(f'  cross_flight_debug.csv         {len(df_debug)} filas')
print()
print('Listo para decision humana sobre como proceder.')
