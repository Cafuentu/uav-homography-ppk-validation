"""
Corrected figures for Praga V2 paper.
  abl07a_boxplot_dxy_precision.png  -- Clean boxplot (no overloaded labels)
  abl07b_bars_coverage.png          -- Coverage bar chart
  abl09_top3_trajectories.png       -- Real estimated poses, fig03 style
"""
import sys
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import pymap3d as pm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

ROOT = Path(__file__).resolve().parent.parent  # repo root
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / 'results'
FIGURES = RESULTS / 'figures'
FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.size': 12, 'axes.labelsize': 13, 'axes.titlesize': 13,
    'legend.fontsize': 10, 'xtick.labelsize': 11, 'ytick.labelsize': 11,
    'figure.dpi': 100, 'savefig.dpi': 200, 'savefig.bbox': 'tight',
})

# ── Load ablation data ─────────────────────────────────────────────────────────
df  = pd.read_csv(RESULTS / 'ablation_results.csv')
ppk = pd.read_csv(ROOT / 'data' / 'vuelo2_geotagged_ppk.csv')

df['dxy'] = pd.to_numeric(df['delta_xy'], errors='coerce')
df['nz']  = pd.to_numeric(df['n_z'],      errors='coerce')

CONFIG_ORDER = [
    'ORB-BF-PR', 'ORB-BF-GMS-PR',
    'ORB-FL-PR', 'ORB-FL-GMS-PR',
    'ORB-HN-PR', 'ORB-HN-GMS-PR',
    'XF-BF-PR',  'XF-BF-GMS-PR',
]

# Valid runs: n_z > 0.95
df_valid = df[(df['success'] == True) & (df['nz'] > 0.95) & df['dxy'].notna()].copy()

# Per-config stats (n_z > 0.95)
stats = {}
for cfg in CONFIG_ORDER:
    vals = df_valid[df_valid['config_name'] == cfg]['dxy'].values
    stats[cfg] = {
        'median': np.median(vals) if len(vals) else np.nan,
        'std':    np.std(vals)    if len(vals) else np.nan,
        'n':      len(vals),
    }

# Top 3 by median
top3_cfgs = sorted(
    [c for c in CONFIG_ORDER if not np.isnan(stats[c]['median'])],
    key=lambda c: stats[c]['median'],
)[:3]
print(f'Top-3 configs: {top3_cfgs}')
for c in top3_cfgs:
    print(f'  {c}: median={stats[c]["median"]:.2f}m  n={stats[c]["n"]}/20')

# DGF1 reference (from batch_pose_experiment.ipynb)
DGF1 = (-33.4572725, -70.6617187, 581.458)   # lat, lon, h

# PPK trajectory in ENU from DGF1
e_ppk, n_ppk, _ = pm.geodetic2enu(
    ppk['cam_lat'].values, ppk['cam_lon'].values, ppk['cam_h'].values,
    *DGF1,
)
ppk = ppk.copy()
ppk['e'] = e_ppk
ppk['n'] = n_ppk
ppk['img_num'] = ppk['FileName'].str.extract(r'_(\d{4})_')[0]
ppk = ppk.sort_values('img_num').reset_index(drop=True)

# ============================================================
# FIGURE 1 — abl07a: clean boxplot (precision, no overload)
# ============================================================
print('\n[1/3] abl07a_boxplot_dxy_precision.png ...')

sorted_cfgs = sorted(
    CONFIG_ORDER,
    key=lambda c: stats[c]['median'] if not np.isnan(stats[c]['median']) else 1e9,
)
data_boxes = [df_valid[df_valid['config_name'] == c]['dxy'].values for c in sorted_cfgs]

# Color scheme: rank-based green for top3, XFeat blue, ORB orange
def box_color(cfg):
    if cfg == top3_cfgs[0]:   return '#4CAF50'   # top 1: green
    if cfg in top3_cfgs[1:3]: return '#8BC34A'   # top 2-3: light green
    if 'XF' in cfg:            return '#2196F3'   # XFeat: blue
    return '#FF9800'                               # ORB: orange

colors_sorted = [box_color(c) for c in sorted_cfgs]

fig, ax = plt.subplots(figsize=(12, 6.5))
bp = ax.boxplot(
    data_boxes,
    showfliers=True,
    showmeans=False,
    patch_artist=True,
    medianprops=dict(color='black', linewidth=2.5),
    whiskerprops=dict(color='#333', linewidth=1.2),
    capprops=dict(color='#333', linewidth=1.5),
    flierprops=dict(marker='o', markerfacecolor='#aaa',
                    markeredgecolor='#888', markersize=4, alpha=0.5),
)
for patch, color in zip(bp['boxes'], colors_sorted):
    patch.set_facecolor(color)
    patch.set_alpha(0.78)
    patch.set_edgecolor('black')

# Simple tick labels: name + n/20
tick_labels = [f"{c}\n({stats[c]['n']}/20)" for c in sorted_cfgs]
ax.set_xticklabels(tick_labels, fontsize=10, rotation=25, ha='right')

# Clip y-axis so extreme outliers don't crush the scale
cap = 40.0
ax.set_ylim(-1, cap)
n_clipped = sum(1 for c in sorted_cfgs
                for v in df_valid[df_valid['config_name'] == c]['dxy'].values
                if v > cap)
ax.text(0.99, 0.97,
        f'{n_clipped} outliers > {cap:.0f} m not shown',
        transform=ax.transAxes, fontsize=9, style='italic',
        ha='right', va='top',
        bbox=dict(boxstyle='round', fc='lightyellow', alpha=0.85))

ax.set_ylabel(r'$\Delta_{xy}$ [m]', fontsize=14)
ax.set_xlabel('Pipeline configuration (sorted by median Δxy)', fontsize=12)
ax.set_title(r'Horizontal pose error per configuration  ($n_z > 0.95$)',
             fontsize=13, pad=12)
ax.grid(True, axis='y', alpha=0.3)

legend_handles = [
    mpatches.Patch(fc='#4CAF50', ec='black', label='Best (rank 1)'),
    mpatches.Patch(fc='#8BC34A', ec='black', label='Top 3 (rank 2–3)'),
    mpatches.Patch(fc='#2196F3', ec='black', label='XFeat extractor'),
    mpatches.Patch(fc='#FF9800', ec='black', label='ORB extractor'),
]
ax.legend(handles=legend_handles, loc='upper left', fontsize=10)

plt.tight_layout()
out1 = FIGURES / 'abl07a_boxplot_dxy_precision.png'
plt.savefig(out1)
plt.close()
print(f'  Saved: {out1.name}  {out1.stat().st_size//1024} KB')

# ============================================================
# FIGURE 2 — abl07b: coverage bar chart
# ============================================================
print('\n[2/3] abl07b_bars_coverage.png ...')

coverage = []
for cfg in CONFIG_ORDER:
    sub = df[df['config_name'] == cfg]
    n_valid = int(((sub['nz'] > 0.95) & sub['dxy'].notna()).sum())
    coverage.append({'config': cfg, 'n': n_valid, 'rate': 100.0 * n_valid / 20})

cov_df = pd.DataFrame(coverage).sort_values('rate', ascending=False)

bar_colors = [box_color(c) for c in cov_df['config'].values]

fig, ax = plt.subplots(figsize=(12, 5.5))
bars = ax.bar(range(len(cov_df)), cov_df['rate'].values,
              color=bar_colors, edgecolor='black', linewidth=0.8, alpha=0.85)

for bar, row in zip(bars, cov_df.itertuples()):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1.5,
        f'{row.n}/20\n({row.rate:.0f}%)',
        ha='center', va='bottom', fontsize=10, fontweight='bold',
    )

ax.set_xticks(range(len(cov_df)))
ax.set_xticklabels(cov_df['config'].values, fontsize=10, rotation=20, ha='right')
ax.set_ylabel('Valid pairs ($n_z > 0.95$) [%]', fontsize=13)
ax.set_xlabel('Pipeline configuration (sorted by coverage)', fontsize=12)
ax.set_title('Validity coverage per pipeline configuration',
             fontsize=13, pad=12)
ax.set_ylim(0, 108)
ax.axhline(50, color='gray', ls=':', lw=1.2, alpha=0.5, label='50% line')
ax.grid(True, axis='y', alpha=0.25)

legend_handles = [
    mpatches.Patch(fc='#4CAF50', ec='black', label='Best precision (rank 1)'),
    mpatches.Patch(fc='#8BC34A', ec='black', label='Top-3 precision'),
    mpatches.Patch(fc='#2196F3', ec='black', label='XFeat extractor'),
    mpatches.Patch(fc='#FF9800', ec='black', label='ORB extractor'),
]
ax.legend(handles=legend_handles, loc='upper right', fontsize=10)

plt.tight_layout()
out2 = FIGURES / 'abl07b_bars_coverage.png'
plt.savefig(out2)
plt.close()
print(f'  Saved: {out2.name}  {out2.stat().st_size//1024} KB')

# ============================================================
# FIGURE 3 — abl09: Re-run top-3 and plot estimated trajectories
# ============================================================
print(f'\n[3/3] abl09_top3_trajectories.png ...')
print(f'      Re-running top-3 configs × 20 pairs = 60 experiments.')
print(f'      (XFeat configs ~8-10 min; ORB ~30s)')

from src.camera   import load_intrinsics
from src.config   import PIPELINE_CONFIGS_PRAGA_V2
from src.features import ORBExtractor, XFeatExtractor
from src.matching import (
    _bf_hamming_knn, _bf_hamming_match,
    _bf_l2_knn, _bf_l2_match,
    _flann_lsh_knn, _flann_lsh_match,
    _hnsw_knn, _hnsw_match,
    _to_cv_keypoints, gms_filter, lowe_ratio_filter,
)
from src.homography import (estimate_homography, decompose_homography,
                             select_nadir_solution)
from src.pose import (Pose6DOF, build_R_cam_from_flight,
                      recover_relative_pose, recover_absolute_pose)

xmp        = pd.read_csv(ROOT / 'data' / 'camera_intrinsics_vuelo2.csv')
intrinsics = load_intrinsics(ROOT / 'notebooks' / 'camera_intrinsics_summary.json')
flight_dir = ROOT / 'images' / 'confi_vuelo_2'
jpgs       = sorted(flight_dir.glob('*.JPG'))

print('  Building extractors...', flush=True)
orb_ext   = ORBExtractor(nfeatures=2000)
xfeat_ext = XFeatExtractor(top_k=2000)
extractors = {'orb': orb_ext, 'xfeat': xfeat_ext}
print('  Extractors ready.', flush=True)

cfg_lookup = {c['name']: c for c in PIPELINE_CONFIGS_PRAGA_V2}


def run_pair_capture(cfg, jpgs, idx_ref, idx_query, ppk_df, xmp_df,
                     intrinsics, extractors, dgf1):
    """Like run_single_config but also returns estimated ENU position."""
    path_ref   = jpgs[idx_ref   - 1]
    path_query = jpgs[idx_query - 1]
    sub_ref    = path_ref.name.split('_')[2]
    sub_query  = path_query.name.split('_')[2]

    p_r = ppk_df[ppk_df['FileName'].str.contains(f'_{sub_ref}_',   regex=False)].iloc[0]
    x_r = xmp_df[xmp_df['filename'].str.contains(f'_{sub_ref}_',   regex=False)].iloc[0]
    p_q = ppk_df[ppk_df['FileName'].str.contains(f'_{sub_query}_', regex=False)].iloc[0]
    x_q = xmp_df[xmp_df['filename'].str.contains(f'_{sub_query}_', regex=False)].iloc[0]

    pose_ref = Pose6DOF(lat=float(p_r['cam_lat']), lon=float(p_r['cam_lon']),
                        h=float(p_r['cam_h']),
                        yaw=float(x_r['flight_yaw']), pitch=-90.0, roll=0.0)
    pose_ref.R_cam   = build_R_cam_from_flight(float(x_r['flight_yaw']))
    pose_ref.c_world = np.array(pm.geodetic2ecef(pose_ref.lat, pose_ref.lon, pose_ref.h))

    pose_q_gt = Pose6DOF(lat=float(p_q['cam_lat']), lon=float(p_q['cam_lon']),
                         h=float(p_q['cam_h']),
                         yaw=float(x_q['flight_yaw']), pitch=-90.0, roll=0.0)
    pose_q_gt.R_cam   = build_R_cam_from_flight(float(x_q['flight_yaw']))
    pose_q_gt.c_world = np.array(pm.geodetic2ecef(pose_q_gt.lat, pose_q_gt.lon, pose_q_gt.h))

    d = (float(x_r['rel_altitude']) + float(x_q['rel_altitude'])) / 2

    gt_e, gt_n, _ = pm.geodetic2enu(pose_q_gt.lat, pose_q_gt.lon, pose_q_gt.h, *dgf1)
    ref_e, ref_n, _ = pm.geodetic2enu(pose_ref.lat, pose_ref.lon, pose_ref.h, *dgf1)

    nan_result = {
        'pair_id': f'{sub_ref}-{sub_query}',
        'success': False, 'n_z': float('nan'), 'dxy': float('nan'),
        'gt_e': gt_e, 'gt_n': gt_n,
        'ref_e': ref_e, 'ref_n': ref_n,
        'est_e': float('nan'), 'est_n': float('nan'),
    }

    try:
        img_ref   = cv2.imread(str(path_ref),   cv2.IMREAD_GRAYSCALE)
        img_query = cv2.imread(str(path_query), cv2.IMREAD_GRAYSCALE)

        ext = extractors[cfg['extractor']]
        kp_ref,   desc_ref,   _ = ext.extract(img_ref)
        kp_query, desc_query, _ = ext.extract(img_query)

        if len(kp_ref) < 8 or len(kp_query) < 8:
            return nan_result

        matcher  = cfg['matcher']
        m_params = cfg.get('matcher_params', {})
        ftype    = cfg.get('filter', 'lowe')

        if ftype == 'lowe':
            if matcher == 'bf_hamming':
                raw = _bf_hamming_knn(desc_ref, desc_query)
            elif matcher == 'bf_l2':
                raw = _bf_l2_knn(desc_ref, desc_query)
            elif matcher == 'flann_lsh':
                raw = _flann_lsh_knn(desc_ref, desc_query, m_params)
            else:
                raw = _hnsw_knn(desc_ref, desc_query, m_params)
            good = lowe_ratio_filter(raw, cfg.get('lowe_ratio', 0.85))
        else:
            if matcher == 'bf_hamming':
                raw = _bf_hamming_match(desc_ref, desc_query)
            elif matcher == 'bf_l2':
                raw = _bf_l2_match(desc_ref, desc_query)
            elif matcher == 'flann_lsh':
                raw = _flann_lsh_match(desc_ref, desc_query, m_params)
            else:
                raw = _hnsw_match(desc_ref, desc_query, m_params)
            kp_ref_cv   = _to_cv_keypoints(kp_ref)
            kp_query_cv = _to_cv_keypoints(kp_query)
            good = gms_filter(kp_ref_cv, kp_query_cv, raw,
                              img_ref.shape, img_query.shape,
                              cfg.get('gms_params', {}))

        if len(good) < 8:
            return nan_result

        pts_ref_m   = kp_ref  [np.array([m.queryIdx for m in good])]
        pts_query_m = kp_query[np.array([m.trainIdx for m in good])]
        pts_ref_u   = intrinsics.undistort_points(pts_ref_m)
        pts_query_u = intrinsics.undistort_points(pts_query_m)

        H, mask, _ = estimate_homography(pts_ref_u, pts_query_u,
                                          threshold=cfg.get('reproj_threshold', 3.0))
        n_inliers = int(mask.sum()) if mask is not None else 0
        if H is None or n_inliers < 4:
            return nan_result

        K         = intrinsics.to_K()
        solutions = decompose_homography(H, K)
        selected  = select_nadir_solution(solutions)
        r_rel, t_scaled, n_plane = recover_relative_pose(H, K, solutions, selected)
        n_z       = float(n_plane[2])
        pose_est  = recover_absolute_pose(pose_ref, r_rel, t_scaled, d=d)

        est_e, est_n, _ = pm.geodetic2enu(pose_est.lat, pose_est.lon, pose_est.h, *dgf1)
        dxy = float(np.sqrt((est_e - gt_e)**2 + (est_n - gt_n)**2))

        return {
            'pair_id': f'{sub_ref}-{sub_query}',
            'success': True, 'n_z': n_z, 'dxy': dxy,
            'gt_e': gt_e, 'gt_n': gt_n,
            'ref_e': ref_e, 'ref_n': ref_n,
            'est_e': est_e, 'est_n': est_n,
        }
    except Exception as ex:
        return nan_result


# Re-run top 3
import time as _time
pose_results = {}
n_pairs = len(jpgs) - 1
for cfg_name in top3_cfgs:
    cfg = cfg_lookup[cfg_name]
    t0  = _time.perf_counter()
    rows = []
    print(f'  [{cfg_name}]', end=' ', flush=True)
    for i in range(1, n_pairs + 1):
        r = run_pair_capture(cfg, jpgs, i, i + 1, ppk, xmp,
                             intrinsics, extractors, DGF1)
        rows.append(r)
        print('.', end='', flush=True)
    elapsed = _time.perf_counter() - t0
    print(f'  {elapsed:.1f}s', flush=True)
    pose_results[cfg_name] = pd.DataFrame(rows)

# ── Plot: 3 subplots, fig03 style ─────────────────────────────────────────────
COLORS = {'GT': '#1f77b4', 'VALID': '#4CAF50', 'INVALID': '#d62728'}
GT_COLOR = '#1f77b4'

e_c = ppk['e'].mean()
n_c = ppk['n'].mean()
ZOOM = 85

# Take-off coords (from batch_pose_experiment.ipynb)
TAKEOFF_E = float(ppk['e'].iloc[0]) - 7.3    # approx: first image is not take-off
# Better: use known coordinates
# From the verified batch notebook: TAKEOFF_E=-103.6, TAKEOFF_N=-46.9 relative to DGF1
TAKEOFF_E = -103.6
TAKEOFF_N = -46.9
GARMIN_E  = -103.6
GARMIN_N  = -46.9

fig, axes = plt.subplots(1, 3, figsize=(19, 7.5), sharex=True, sharey=True)

for ax_idx, (ax, cfg_name) in enumerate(zip(axes, top3_cfgs)):
    pr = pose_results[cfg_name]

    # ── PPK trajectory ─────────────────────────────────────────────────────
    ax.plot(ppk['e'], ppk['n'], '-', color=GT_COLOR, lw=2, alpha=0.7, zorder=5)
    for i, (row_ppk) in ppk.iterrows():
        ax.scatter(row_ppk['e'], row_ppk['n'], s=130, c=GT_COLOR,
                   edgecolors='black', lw=0.8, zorder=6)
        ax.text(row_ppk['e'], row_ppk['n'], str(i + 1),
                fontsize=7.5, ha='center', va='center',
                color='white', fontweight='bold', zorder=7)

    # ── Estimated poses ────────────────────────────────────────────────────
    n_inside_valid = 0
    n_inside_inval = 0
    n_outside = 0

    for _, row in pr.iterrows():
        est_e = row['est_e']
        est_n = row['est_n']
        gt_e  = row['gt_e']
        gt_n  = row['gt_n']

        if pd.isna(est_e) or pd.isna(est_n):
            continue

        is_valid = (bool(row['success']) and
                    not pd.isna(row['n_z']) and
                    row['n_z'] > 0.95)
        color    = COLORS['VALID'] if is_valid else COLORS['INVALID']

        in_zoom = (abs(est_e - e_c) <= ZOOM and abs(est_n - n_c) <= ZOOM)

        if in_zoom:
            ax.plot([gt_e, est_e], [gt_n, est_n], '-', color=color,
                    alpha=0.4, lw=1.3, zorder=3)
            ax.scatter(est_e, est_n, s=120, c=color,
                       edgecolors='black', lw=1.0, alpha=0.85, zorder=8)
            if is_valid:
                n_inside_valid += 1
            else:
                n_inside_inval += 1
        else:
            # Arrow from GT toward estimated, truncated at ZOOM border
            dx  = est_e - gt_e
            dy  = est_n - gt_n
            mag = np.sqrt(dx**2 + dy**2) + 1e-9
            # Arrow tip: 70% of way to zoom border
            scale = min(ZOOM * 0.65 / mag, 0.85)
            tip_e = gt_e + dx * scale
            tip_n = gt_n + dy * scale
            ax.annotate('',
                        xy=(tip_e, tip_n), xytext=(gt_e, gt_n),
                        arrowprops=dict(arrowstyle='->', color=color,
                                        lw=1.8, mutation_scale=12, alpha=0.7),
                        zorder=4)
            n_outside += 1

    # ── Reference markers ──────────────────────────────────────────────────
    ax.scatter(TAKEOFF_E, TAKEOFF_N, s=280, marker='s',
               c='saddlebrown', edgecolors='black', lw=1.5, zorder=20)
    ax.annotate('Take-off', (TAKEOFF_E, TAKEOFF_N), xytext=(6, 6),
                textcoords='offset points', fontsize=9,
                color='saddlebrown', fontweight='bold')

    ax.scatter(GARMIN_E, GARMIN_N + 3.5, s=260, marker='*',
               c='hotpink', edgecolors='black', lw=1.2, zorder=20)

    ax.scatter(0, 0, s=300, marker='^', c='purple',
               edgecolors='black', lw=1.5, zorder=20)
    ax.annotate('DGF1', (0, 0), xytext=(6, -12),
                textcoords='offset points', fontsize=9,
                color='purple', fontweight='bold')

    # ── Limits, labels, title ──────────────────────────────────────────────
    ax.set_xlim(e_c - ZOOM, e_c + ZOOM)
    ax.set_ylim(n_c - ZOOM, n_c + ZOOM)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('East [m] from DGF1', fontsize=11)
    if ax_idx == 0:
        ax.set_ylabel('North [m] from DGF1', fontsize=11)

    med = stats[cfg_name]['median']
    n_nz = stats[cfg_name]['n']
    ax.set_title(
        f'{cfg_name}\n'
        rf'$\tilde{{\Delta}}_{{xy}}$ = {med:.2f} m  |  {n_nz}/20 valid',
        fontsize=12,
    )

    stats_txt = (f'In zoom: {n_inside_valid} valid, {n_inside_inval} invalid\n'
                 f'Outside zoom: {n_outside} (arrows)')
    ax.text(0.02, 0.02, stats_txt, transform=ax.transAxes,
            fontsize=8.5, ha='left', va='bottom',
            bbox=dict(boxstyle='round', fc='white', alpha=0.92, ec='gray'))

    # Legend on first subplot only
    if ax_idx == 0:
        legend_handles = [
            Line2D([0], [0], color=GT_COLOR, lw=2, marker='o', markersize=8,
                   markeredgecolor='black', markerfacecolor=GT_COLOR,
                   label='PPK (ground truth)'),
            Line2D([0], [0], marker='o', color='w',
                   markerfacecolor=COLORS['VALID'], markersize=11,
                   markeredgecolor='black',
                   label=r'Estimated ($n_z > 0.95$)'),
            Line2D([0], [0], marker='o', color='w',
                   markerfacecolor=COLORS['INVALID'], markersize=11,
                   markeredgecolor='black',
                   label=r'Estimated ($n_z \leq 0.95$)'),
            Line2D([0], [0], color=COLORS['INVALID'], lw=1.8,
                   alpha=0.7, marker='>', markersize=8,
                   label='Outside zoom (arrow)'),
            Line2D([0], [0], marker='s', color='w', markersize=11,
                   markerfacecolor='saddlebrown', markeredgecolor='black',
                   label='Take-off'),
            Line2D([0], [0], marker='^', color='w', markersize=11,
                   markerfacecolor='purple', markeredgecolor='black',
                   label='DGF1'),
        ]
        ax.legend(handles=legend_handles, loc='lower right',
                  fontsize=8.5, framealpha=0.92)

fig.suptitle('Top-3 pipelines — Estimated poses vs PPK ground truth (Praga V2)',
             fontsize=14, y=1.01)
plt.tight_layout()
out3 = FIGURES / 'abl09_top3_trajectories.png'
plt.savefig(out3)
plt.close()
print(f'  Saved: {out3.name}  {out3.stat().st_size//1024} KB')

# ── Final report ───────────────────────────────────────────────────────────────
print()
print('=' * 70)
print('CORRECTED FIGURES REPORT')
print('=' * 70)
for out, label in [
    (out1, 'abl07a: Clean boxplot (precision, n_z>0.95, outliers capped at 40m)'),
    (out2, 'abl07b: Coverage bars (n valid / 20 per config)'),
    (out3, 'abl09: Top-3 real estimated trajectories vs PPK GT (fig03 style)'),
]:
    kb = out.stat().st_size // 1024
    print(f'  OK  {out.name:<42}  {kb:4d} KB  --  {label}')

all_figs = sorted(FIGURES.glob('abl*.png'))
print(f'\nAll ablation figures: {len(all_figs)}')
for f in all_figs:
    print(f'  {f.name}  {f.stat().st_size//1024} KB')
