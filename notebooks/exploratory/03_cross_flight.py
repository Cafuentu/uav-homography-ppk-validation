"""
Cross-flight pose estimation: v3 (100m AGL, PPK Float) -> v2 (45m AGL, PPK Fixed)
Runs the 3 best ablation configs on overlapping cross-flight pairs.

Outputs:
  results/cross_flight_pairs.csv
  results/cross_flight_results.csv
  results/cross_flight_summary.csv
  results/figures_ablation/cf01_pair_geometry.png
  results/figures_ablation/cf02_estimated_poses.png
"""
import sys
import time as _time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent  # repo root
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import pymap3d as pm

from src.camera import load_intrinsics
from src.config import PIPELINE_CONFIGS_PRAGA_V2
from src.features import ORBExtractor, XFeatExtractor
from src.homography import (estimate_homography, decompose_homography,
                             select_nadir_solution)
from src.matching import (
    _bf_hamming_knn, _bf_hamming_match,
    _bf_l2_knn, _bf_l2_match,
    _flann_lsh_knn, _flann_lsh_match,
    _hnsw_knn, _hnsw_match,
    _to_cv_keypoints, gms_filter, lowe_ratio_filter,
)
from src.metrics import pose_error
from src.pose import (Pose6DOF, recover_relative_pose, recover_absolute_pose,
                      build_R_cam_from_flight)

plt.rcParams.update({
    'font.size': 12, 'axes.labelsize': 13, 'axes.titlesize': 13,
    'legend.fontsize': 10, 'xtick.labelsize': 11, 'ytick.labelsize': 11,
    'figure.dpi': 100, 'savefig.dpi': 200, 'savefig.bbox': 'tight',
    'font.family': 'DejaVu Sans',
})

# ── Constants ──────────────────────────────────────────────────────────────────
DGF1_LAT, DGF1_LON, DGF1_H = -33.4572725, -70.6617187, 581.458
RESULTS = ROOT / 'results'
FIGURES = RESULTS / 'figures'
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

# Top-3 configs by Dxy median from ablation (n_z > 0.95 criterion)
CROSS_CONFIG_NAMES = ('XF-BF-GMS-PR', 'ORB-FL-PR', 'XF-BF-PR')
CROSS_CONFIGS = [c for c in PIPELINE_CONFIGS_PRAGA_V2
                 if c['name'] in CROSS_CONFIG_NAMES]
assert len(CROSS_CONFIGS) == 3, f"Expected 3 configs, got {len(CROSS_CONFIGS)}"

CONFIG_COLORS = {'XF-BF-GMS-PR': '#2ca02c', 'ORB-FL-PR': '#e377c2',
                 'XF-BF-PR': '#98df8a'}

# ── XMP extraction ─────────────────────────────────────────────────────────────
def extract_xmp(jpg_path: Path) -> dict:
    """Extract DJI XMP fields from a JPEG file."""
    with open(jpg_path, 'rb') as f:
        data = f.read()
    start = data.find(b'<x:xmpmeta')
    end   = data.find(b'</x:xmpmeta>') + len(b'</x:xmpmeta>')
    if start < 0 or end < start:
        return {'flight_yaw': float('nan'), 'rel_altitude': float('nan')}
    xmp_str = data[start:end].decode('utf-8', errors='replace')
    root = ET.fromstring(xmp_str)
    def get_attr(tag):
        for elem in root.iter():
            val = elem.get('{http://www.dji.com/drone-dji/1.0/}' + tag)
            if val is not None:
                return float(val)
        return float('nan')
    return {'flight_yaw':   get_attr('FlightYawDegree'),
            'rel_altitude': get_attr('RelativeAltitude')}


# ── Load data ──────────────────────────────────────────────────────────────────
print('Loading data...')
ppk_v2 = pd.read_csv(ROOT / 'data' / 'vuelo2_geotagged_ppk.csv')
ppk_v3 = pd.read_csv(ROOT / 'data' / 'vuelo3_geotagged_ppk.csv')
xmp_v2 = pd.read_csv(ROOT / 'data' / 'camera_intrinsics_vuelo2.csv')
intrinsics = load_intrinsics(ROOT / 'notebooks' / 'camera_intrinsics_summary.json')

jpgs_v2 = sorted((ROOT / 'images' / 'confi_vuelo_2').glob('*.JPG'))
jpgs_v3 = sorted((ROOT / 'images' / 'confi_vuelo_3').glob('*.JPG'))
jpg_v3_by_name = {p.name: p for p in jpgs_v3}
jpg_v2_by_name = {p.name: p for p in jpgs_v2}

print(f'  V2 (45m, PPK Fixed):  {len(ppk_v2)} rows, {len(jpgs_v2)} JPGs')
print(f'  V3 (100m, PPK Float): {len(ppk_v3)} rows, {len(jpgs_v3)} JPGs')

# Build V3 XMP DataFrame
xmp_v3_rows = []
for jpg in jpgs_v3:
    d = extract_xmp(jpg)
    d['filename'] = jpg.name
    xmp_v3_rows.append(d)
xmp_v3 = pd.DataFrame(xmp_v3_rows)
print(f'\nV3 XMP:')
print(xmp_v3[['filename', 'flight_yaw', 'rel_altitude']].to_string(index=False))

# ── ENU positions ──────────────────────────────────────────────────────────────
e_v2, n_v2, _ = pm.geodetic2enu(
    ppk_v2['cam_lat'].values, ppk_v2['cam_lon'].values, ppk_v2['cam_h'].values,
    DGF1_LAT, DGF1_LON, DGF1_H)
e_v3, n_v3, _ = pm.geodetic2enu(
    ppk_v3['cam_lat'].values, ppk_v3['cam_lon'].values, ppk_v3['cam_h'].values,
    DGF1_LAT, DGF1_LON, DGF1_H)
ppk_v2 = ppk_v2.copy(); ppk_v2['e'] = e_v2; ppk_v2['n'] = n_v2
ppk_v3 = ppk_v3.copy(); ppk_v3['e'] = e_v3; ppk_v3['n'] = n_v3

print(f'\nV2 E: [{e_v2.min():.1f}, {e_v2.max():.1f}]  '
      f'N: [{n_v2.min():.1f}, {n_v2.max():.1f}]')
print(f'V3 E: [{e_v3.min():.1f}, {e_v3.max():.1f}]  '
      f'N: [{n_v3.min():.1f}, {n_v3.max():.1f}]')

# ── Pair identification ────────────────────────────────────────────────────────
# Zenmuse L1 at 100m AGL: fx=3692px, image_width=5472px
# half_fov_h = arctan(5472/2/3692) = 36.5 deg → footprint_half = 100*tan(36.5) ≈ 74m
# Use circular footprint approximation with 74m radius
FOOTPRINT_RADIUS_V3 = 74.0  # metres

n_q = len(ppk_v2)
n_r = len(ppk_v3)
dist_mat = np.hypot(
    e_v2[:, None] - e_v3[None, :],
    n_v2[:, None] - n_v3[None, :]
)
overlap_mat = dist_mat < FOOTPRINT_RADIUS_V3

print(f'\nFootprint radius (V3 @ 100m): {FOOTPRINT_RADIUS_V3} m')
print(f'V2 queries with >=1 V3 ref in footprint: '
      f'{overlap_mat.any(axis=1).sum()}/{n_q}')
print(f'V3 refs covering >=1 V2 query: {overlap_mat.any(axis=0).sum()}/{n_r}')
print(f'Total overlapping pairs: {overlap_mat.sum()}')

# For each V2 query, pick nearest V3 ref within footprint
cross_pairs = []
for i in range(n_q):
    valid_refs = np.where(overlap_mat[i])[0]
    if len(valid_refs) == 0:
        continue
    j_best = valid_refs[np.argmin(dist_mat[i, valid_refs])]
    cross_pairs.append({
        'query_v2_idx': i,
        'ref_v3_idx':   j_best,
        'distance_m':   dist_mat[i, j_best],
        'query_file':   ppk_v2.iloc[i]['FileName'],
        'ref_file':     ppk_v3.iloc[j_best]['FileName'],
        'e_q': e_v2[i], 'n_q': n_v2[i],
        'e_r': e_v3[j_best], 'n_r': n_v3[j_best],
    })

df_pairs = pd.DataFrame(cross_pairs)
df_pairs.to_csv(RESULTS / 'cross_flight_pairs.csv', index=False)
print(f'\nPairs saved: {len(df_pairs)}')
print(df_pairs[['query_file', 'ref_file', 'distance_m']].to_string(index=False))


# ── Figure 1: pair geometry ────────────────────────────────────────────────────
print('\nGenerating cf01_pair_geometry.png ...')
fig, ax = plt.subplots(figsize=(11, 9))

# V3 footprint circles
for j, (e, n) in enumerate(zip(e_v3, n_v3)):
    circle = plt.Circle((e, n), FOOTPRINT_RADIUS_V3,
                         fill=True, facecolor='#FFA50022',
                         edgecolor='orange', linestyle='--', lw=1.5, zorder=1)
    ax.add_patch(circle)

# V3 references
ax.scatter(e_v3, n_v3, s=200, color='orange', marker='s',
           edgecolor='black', lw=1.5, zorder=5, label=f'V3 refs (100m, n={n_r})')
for j, (e, n) in enumerate(zip(e_v3, n_v3)):
    ax.annotate(f'R{j+1}', (e, n), fontsize=9, ha='center', va='center',
                fontweight='bold', zorder=6)

# V2 trajectory
ax.plot(e_v2, n_v2, '-', color='steelblue', lw=1.5, alpha=0.5, zorder=3)
ax.scatter(e_v2, n_v2, s=80, color='steelblue', edgecolor='white',
           lw=0.8, zorder=4, label=f'V2 queries (45m, n={n_q})')

# Pairing lines
for _, row in df_pairs.iterrows():
    ax.plot([row['e_q'], row['e_r']], [row['n_q'], row['n_r']],
            '-', color='green', alpha=0.35, lw=1.2, zorder=2)

# Highlight paired V2 queries
paired_q = df_pairs['query_v2_idx'].values
ax.scatter(e_v2[paired_q], n_v2[paired_q], s=120, color='lime',
           edgecolor='darkgreen', lw=1.2, zorder=7,
           label=f'V2 paired ({len(df_pairs)}/{n_q})')

ax.set_xlabel('East [m] from DGF1', fontsize=13)
ax.set_ylabel('North [m] from DGF1', fontsize=13)
ax.set_title(
    f'Cross-flight pair identification\n'
    f'V3 footprint radius = {FOOTPRINT_RADIUS_V3} m  |  '
    f'{len(df_pairs)}/{n_q} V2 queries paired',
    fontsize=13, pad=12)
ax.legend(loc='upper right', fontsize=10)
ax.set_aspect('equal')
ax.grid(True, alpha=0.3)
plt.tight_layout()
out1 = FIGURES / 'cf01_pair_geometry.png'
plt.savefig(out1)
plt.close()
print(f'  Saved: {out1.name}  {out1.stat().st_size // 1024} KB')


# ── Build extractors ───────────────────────────────────────────────────────────
print('\nBuilding extractors...')
orb_ext   = ORBExtractor(nfeatures=2000)
xfeat_ext = XFeatExtractor(top_k=2000)
extractors = {'orb': orb_ext, 'xfeat': xfeat_ext}
print('Extractors ready.')


# ── Core cross-flight function ─────────────────────────────────────────────────
def run_cross_flight_pair(config, path_ref, path_query,
                           p_r, x_r_dict, p_q, x_q_row,
                           intrinsics, extractors):
    """
    One cross-flight pose estimation (V3 ref -> V2 query).

    d = V3 ref altitude (~100m): scale convention matches homography
    definition H = K(R + t/d * n^T)K^{-1} relative to ref camera.
    """
    NAN = float('nan')
    t_start = _time.perf_counter()
    cfg_name = config['name']
    ref_sub = path_ref.name.split('_')[2]
    q_sub   = path_query.name.split('_')[2]
    pair_id = f'v3_{ref_sub}-v2_{q_sub}'

    def _fail(reason, **kw):
        base = dict(
            config_name=cfg_name, pair_id=pair_id, success=False, reason=reason,
            n_kp_ref=NAN, n_kp_query=NAN,
            n_matches_raw=NAN, n_matches_filtered=NAN,
            n_inliers_prosac=NAN, inlier_ratio=NAN,
            reproj_error_mean=NAN, reproj_error_median=NAN,
            n_z=NAN, delta_xy=NAN, delta_z=NAN,
            delta_yaw_deg=NAN, delta_rot_so3_deg=NAN,
            time_extraction_ms=NAN, time_matching_ms=NAN,
            time_filtering_ms=NAN, time_estimation_ms=NAN,
            time_total_ms=(_time.perf_counter() - t_start) * 1000,
            est_e=NAN, est_n=NAN,
        )
        base.update(kw)
        return base

    try:
        # Reference pose (V3, PPK Float)
        pose_ref = Pose6DOF(
            lat=float(p_r['cam_lat']), lon=float(p_r['cam_lon']),
            h=float(p_r['cam_h']),
            yaw=float(x_r_dict['flight_yaw']), pitch=-90.0, roll=0.0,
        )
        pose_ref.R_cam   = build_R_cam_from_flight(float(x_r_dict['flight_yaw']))
        pose_ref.c_world = np.array(pm.geodetic2ecef(
            pose_ref.lat, pose_ref.lon, pose_ref.h))

        # Query GT pose (V2, PPK Fixed)
        pose_query_gt = Pose6DOF(
            lat=float(p_q['cam_lat']), lon=float(p_q['cam_lon']),
            h=float(p_q['cam_h']),
            yaw=float(x_q_row['flight_yaw']), pitch=-90.0, roll=0.0,
        )
        pose_query_gt.R_cam   = build_R_cam_from_flight(float(x_q_row['flight_yaw']))
        pose_query_gt.c_world = np.array(pm.geodetic2ecef(
            pose_query_gt.lat, pose_query_gt.lon, pose_query_gt.h))

        # Scale: ref camera altitude (V3 ~100m AGL from XMP)
        d = float(x_r_dict['rel_altitude'])

        # Load images (grayscale)
        img_ref   = cv2.imread(str(path_ref),   cv2.IMREAD_GRAYSCALE)
        img_query = cv2.imread(str(path_query), cv2.IMREAD_GRAYSCALE)
        if img_ref is None or img_query is None:
            return _fail('image_load_failed')

        # Feature extraction
        t0 = _time.perf_counter()
        ext = extractors[config['extractor']]
        kp_ref,   desc_ref,   _ = ext.extract(img_ref)
        kp_query, desc_query, _ = ext.extract(img_query)
        t_ext = (_time.perf_counter() - t0) * 1000
        n_kp_ref, n_kp_query = len(kp_ref), len(kp_query)

        if n_kp_ref < 8 or n_kp_query < 8:
            return _fail('too_few_keypoints',
                         n_kp_ref=n_kp_ref, n_kp_query=n_kp_query)

        # Raw matching
        matcher  = config['matcher']
        m_params = config.get('matcher_params', {})
        ftype    = config.get('filter', 'lowe')

        t0 = _time.perf_counter()
        if ftype == 'lowe':
            if   matcher == 'bf_hamming': raw = _bf_hamming_knn(desc_ref, desc_query)
            elif matcher == 'bf_l2':      raw = _bf_l2_knn(desc_ref, desc_query)
            elif matcher == 'flann_lsh':  raw = _flann_lsh_knn(desc_ref, desc_query, m_params)
            elif matcher == 'hnsw':       raw = _hnsw_knn(desc_ref, desc_query, m_params)
            else: raise ValueError(f"Unknown matcher '{matcher}'")
        else:  # gms
            if   matcher == 'bf_hamming': raw = _bf_hamming_match(desc_ref, desc_query)
            elif matcher == 'bf_l2':      raw = _bf_l2_match(desc_ref, desc_query)
            elif matcher == 'flann_lsh':  raw = _flann_lsh_match(desc_ref, desc_query, m_params)
            elif matcher == 'hnsw':       raw = _hnsw_match(desc_ref, desc_query, m_params)
            else: raise ValueError(f"Unknown matcher '{matcher}'")
        t_match = (_time.perf_counter() - t0) * 1000
        n_raw = len(raw)

        # Filtering
        t0 = _time.perf_counter()
        if ftype == 'lowe':
            good = lowe_ratio_filter(raw, config.get('lowe_ratio', 0.85))
        else:
            kp_ref_cv   = _to_cv_keypoints(kp_ref)
            kp_query_cv = _to_cv_keypoints(kp_query)
            good = gms_filter(kp_ref_cv, kp_query_cv, raw,
                              img_ref.shape, img_query.shape,
                              config.get('gms_params', {}))
        t_filt = (_time.perf_counter() - t0) * 1000
        n_filt = len(good)

        if n_filt < 8:
            return _fail('too_few_matches',
                         n_kp_ref=n_kp_ref, n_kp_query=n_kp_query,
                         n_matches_raw=n_raw, n_matches_filtered=n_filt)

        # Point extraction + undistortion
        pts_ref_m = kp_ref  [np.array([m.queryIdx for m in good])]
        pts_q_m   = kp_query[np.array([m.trainIdx for m in good])]
        pts_ref_u = intrinsics.undistort_points(pts_ref_m)
        pts_q_u   = intrinsics.undistort_points(pts_q_m)

        # Homography (PROSAC) + decomposition
        t0 = _time.perf_counter()
        H, mask, reproj_mean = estimate_homography(
            pts_ref_u, pts_q_u,
            threshold=config.get('reproj_threshold', 3.0))
        n_inl = int(mask.sum()) if mask is not None else 0

        if H is None or n_inl < 4:
            return _fail('homography_failed',
                         n_kp_ref=n_kp_ref, n_kp_query=n_kp_query,
                         n_matches_raw=n_raw, n_matches_filtered=n_filt,
                         n_inliers_prosac=n_inl)

        if mask is not None and mask.sum() >= 1:
            pts_in = pts_ref_u[mask].reshape(-1, 1, 2).astype(np.float64)
            proj   = cv2.perspectiveTransform(pts_in, H).reshape(-1, 2)
            gt_in  = pts_q_u[mask].astype(np.float64)
            reproj_med = float(np.median(np.linalg.norm(proj - gt_in, axis=1)))
        else:
            reproj_med = NAN

        K         = intrinsics.to_K()
        solutions = decompose_homography(H, K)
        selected  = select_nadir_solution(solutions)
        r_rel, t_rel_scaled, n_plane = recover_relative_pose(
            H, K, solutions, selected)
        n_z      = float(n_plane[2])
        pose_est = recover_absolute_pose(pose_ref, r_rel, t_rel_scaled, d=d)
        t_est = (_time.perf_counter() - t0) * 1000

        errors = pose_error(pose_est, pose_query_gt)
        t_total = (_time.perf_counter() - t_start) * 1000

        est_e, est_n, _ = pm.geodetic2enu(
            pose_est.lat, pose_est.lon, pose_est.h,
            DGF1_LAT, DGF1_LON, DGF1_H)

        return dict(
            config_name=cfg_name, pair_id=pair_id, success=True, reason='ok',
            n_kp_ref=n_kp_ref, n_kp_query=n_kp_query,
            n_matches_raw=n_raw, n_matches_filtered=n_filt,
            n_inliers_prosac=n_inl,
            inlier_ratio=n_inl / n_filt if n_filt > 0 else NAN,
            reproj_error_mean=reproj_mean, reproj_error_median=reproj_med,
            n_z=n_z,
            delta_xy=errors['delta_xy'], delta_z=errors['delta_z'],
            delta_yaw_deg=errors['delta_yaw'], delta_rot_so3_deg=errors['delta_rot'],
            time_extraction_ms=t_ext, time_matching_ms=t_match,
            time_filtering_ms=t_filt, time_estimation_ms=t_est,
            time_total_ms=t_total,
            est_e=float(est_e), est_n=float(est_n),
        )

    except Exception as ex:
        import traceback
        traceback.print_exc()
        return _fail(f'error:{type(ex).__name__}:{ex}')


# ── Run experiment ─────────────────────────────────────────────────────────────
N_pairs = len(df_pairs)
total = len(CROSS_CONFIGS) * N_pairs
print(f'\nRunning {len(CROSS_CONFIGS)} configs x {N_pairs} pairs = {total} experiments...')
t_exp_start = _time.perf_counter()
rows = []

for cfg in CROSS_CONFIGS:
    cfg_name = cfg['name']
    t_cfg = _time.perf_counter()
    print(f'  [{cfg_name:16s}]', end=' ', flush=True)

    for _, pair in df_pairs.iterrows():
        q_idx = int(pair['query_v2_idx'])
        r_idx = int(pair['ref_v3_idx'])

        path_ref   = ROOT / 'images' / 'confi_vuelo_3' / ppk_v3.iloc[r_idx]['FileName']
        path_query = ROOT / 'images' / 'confi_vuelo_2' / ppk_v2.iloc[q_idx]['FileName']

        p_r = ppk_v3.iloc[r_idx]
        p_q = ppk_v2.iloc[q_idx]

        ref_sub  = ppk_v3.iloc[r_idx]['FileName'].split('_')[2]
        x_r_dict = xmp_v3[xmp_v3['filename'].str.contains(
            f'_{ref_sub}_', regex=False)].iloc[0].to_dict()

        q_sub  = ppk_v2.iloc[q_idx]['FileName'].split('_')[2]
        x_q_row = xmp_v2[xmp_v2['filename'].str.contains(
            f'_{q_sub}_', regex=False)].iloc[0]

        row = run_cross_flight_pair(
            cfg, path_ref, path_query,
            p_r, x_r_dict, p_q, x_q_row,
            intrinsics, extractors,
        )
        row['gps_distance_m'] = pair['distance_m']
        rows.append(row)
        print('.' if row['success'] and not pd.isna(row.get('n_z', float('nan'))) else 'F',
              end='', flush=True)

    elapsed = _time.perf_counter() - t_cfg
    print(f'  {elapsed:.1f}s', flush=True)

t_exp = _time.perf_counter() - t_exp_start
print(f'\nTotal: {total} runs in {t_exp:.1f}s ({t_exp/60:.1f} min)')

df_cf = pd.DataFrame(rows)
df_cf.to_csv(RESULTS / 'cross_flight_results.csv', index=False)
print(f'Saved: cross_flight_results.csv ({len(df_cf)} rows x {len(df_cf.columns)} cols)')


# ── Summary stats ──────────────────────────────────────────────────────────────
print('\n' + '=' * 72)
print('CROSS-FLIGHT SUMMARY')
print('=' * 72)

NZ_THR = 0.95
summary_rows = []
for cfg in CROSS_CONFIGS:
    cfg_name = cfg['name']
    sub = df_cf[df_cf['config_name'] == cfg_name].copy()
    sub['dxy'] = pd.to_numeric(sub['delta_xy'], errors='coerce')
    sub['nz']  = pd.to_numeric(sub['n_z'],      errors='coerce')

    n_total   = len(sub)
    n_succ    = int(sub['success'].sum())
    sub_valid = sub[(sub['success'] == True) & (sub['nz'] > NZ_THR) & sub['dxy'].notna()]
    n_valid   = len(sub_valid)

    dxy_med_all   = sub[sub['success'] == True]['dxy'].median()
    dxy_med_nz    = sub_valid['dxy'].median() if n_valid > 0 else float('nan')
    dxy_mean_nz   = sub_valid['dxy'].mean()   if n_valid > 0 else float('nan')
    nz_med_valid  = sub_valid['nz'].median()  if n_valid > 0 else float('nan')
    inl_med       = sub[sub['success'] == True]['n_inliers_prosac'].median()
    t_med         = sub[sub['success'] == True]['time_total_ms'].median()

    row_s = {
        'config': cfg_name, 'N_pairs': n_total,
        'N_success': n_succ, 'N_valid_nz': n_valid,
        'coverage_%': 100.0 * n_valid / n_total,
        'Dxy_med_all': dxy_med_all, 'Dxy_med_nz': dxy_med_nz,
        'Dxy_mean_nz': dxy_mean_nz, 'nz_med_valid': nz_med_valid,
        'inliers_med': inl_med, 'time_med_ms': t_med,
    }
    summary_rows.append(row_s)

    qual = ('Decente (< 10m)' if not np.isnan(dxy_med_nz) and dxy_med_nz < 10
            else 'Razonable (10-30m)' if not np.isnan(dxy_med_nz) and dxy_med_nz < 30
            else 'Pobre (> 30m)' if not np.isnan(dxy_med_nz)
            else 'N/A')
    print(f'\n  {cfg_name}:')
    print(f'    N total={n_total}  success={n_succ}  valid(nz>{NZ_THR})={n_valid}  '
          f'coverage={100*n_valid/n_total:.0f}%')
    print(f'    Dxy_med(all)={dxy_med_all:.2f}m  '
          f'Dxy_med(nz>{NZ_THR})={dxy_med_nz:.2f}m  '
          f'nz_med={nz_med_valid:.3f}')
    print(f'    Inliers_med={inl_med:.0f}  t_med={t_med:.0f}ms  -> {qual}')

df_summary = pd.DataFrame(summary_rows)
df_summary.to_csv(RESULTS / 'cross_flight_summary.csv', index=False)
print(f'\nSaved: cross_flight_summary.csv')

# Best config
best_row = df_summary.dropna(subset=['Dxy_med_nz']).sort_values('Dxy_med_nz').iloc[0]
print(f'\nBest config: {best_row["config"]}  '
      f'Dxy_med(nz)={best_row["Dxy_med_nz"]:.2f}m  '
      f'coverage={best_row["coverage_%"]:.0f}%')


# ── Figure 2: estimated poses ──────────────────────────────────────────────────
print('\nGenerating cf02_estimated_poses.png ...')

fig, axes = plt.subplots(1, 3, figsize=(20, 8), sharey=True)

for ax_idx, (ax, cfg) in enumerate(zip(axes, CROSS_CONFIGS)):
    cfg_name = cfg['name']
    sub = df_cf[(df_cf['config_name'] == cfg_name)].copy()
    sub['dxy'] = pd.to_numeric(sub['delta_xy'], errors='coerce')
    sub['nz']  = pd.to_numeric(sub['n_z'],      errors='coerce')

    # V3 refs (orange squares)
    ax.scatter(e_v3, n_v3, s=200, color='orange', marker='s',
               edgecolor='black', lw=1.5, zorder=5, label='V3 refs (100m)')
    for j, (e, n) in enumerate(zip(e_v3, n_v3)):
        ax.annotate(f'R{j+1}', (e, n), fontsize=8, ha='center',
                    va='center', fontweight='bold', zorder=6)

    # V2 GT trajectory (blue)
    ax.plot(e_v2, n_v2, '-', color='steelblue', lw=1.5, alpha=0.5, zorder=3)
    ax.scatter(e_v2, n_v2, s=60, color='steelblue', edgecolor='white',
               lw=0.8, zorder=4, label='V2 GT (45m)')
    for i, (e, n) in enumerate(zip(e_v2, n_v2)):
        ax.text(e, n, str(i + 1), fontsize=7, ha='center', va='center',
                color='white', fontweight='bold', zorder=5)

    # Estimated poses
    n_plotted_ok = 0
    n_plotted_fail = 0
    for _, row in sub.iterrows():
        est_e_val = row.get('est_e', float('nan'))
        est_n_val = row.get('est_n', float('nan'))
        is_valid  = (bool(row['success']) and
                     not pd.isna(row['nz']) and row['nz'] > NZ_THR and
                     not pd.isna(row['dxy']))

        if pd.isna(est_e_val) or pd.isna(est_n_val):
            continue

        if is_valid:
            ax.scatter(est_e_val, est_n_val, s=120, c='#4CAF50',
                       marker='o', edgecolors='darkgreen', lw=1.5, zorder=8)
            n_plotted_ok += 1
        else:
            ax.scatter(est_e_val, est_n_val, s=120, c='red',
                       marker='x', linewidths=2, zorder=8)
            n_plotted_fail += 1

    s = df_summary[df_summary['config'] == cfg_name].iloc[0]
    dxy_str = (f'{s["Dxy_med_nz"]:.2f} m'
               if not np.isnan(s['Dxy_med_nz']) else 'N/A')
    ax.set_title(
        f'{cfg_name}\n'
        f'Dxy med = {dxy_str}  |  valid = {int(s["N_valid_nz"])}/{N_pairs}',
        fontsize=12, pad=8)
    ax.set_xlabel('East [m] from DGF1', fontsize=11)
    if ax_idx == 0:
        ax.set_ylabel('North [m] from DGF1', fontsize=11)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

    if ax_idx == 2:
        ok_handle = Line2D([0], [0], marker='o', color='w',
                           markerfacecolor='#4CAF50',
                           markeredgecolor='darkgreen', markersize=10,
                           label=f'Estimated (n_z>{NZ_THR})')
        fail_handle = Line2D([0], [0], marker='x', color='red',
                             markerfacecolor='red', markersize=10,
                             label=f'Failed/n_z<={NZ_THR}')
        v2_handle = Line2D([0], [0], marker='o', color='steelblue',
                           markersize=8, label='V2 GT (45m)')
        r_handle  = Line2D([0], [0], marker='s', color='orange',
                           markeredgecolor='black', markersize=10,
                           label='V3 ref (100m)')
        ax.legend(handles=[ok_handle, fail_handle, v2_handle, r_handle],
                  loc='upper right', fontsize=9, framealpha=0.9)

fig.suptitle(
    'Cross-flight pose estimation: V3 (100m ref, PPK Float) -> V2 (45m query, PPK Fixed)\n'
    'Estimated query positions vs PPK ground truth',
    fontsize=13, y=1.01)
plt.tight_layout()
out2 = FIGURES / 'cf02_estimated_poses.png'
plt.savefig(out2)
plt.close()
print(f'  Saved: {out2.name}  {out2.stat().st_size // 1024} KB')


# ── Final report ───────────────────────────────────────────────────────────────
print()
print('=' * 72)
print('EXPERIMENTO CROSS-FLIGHT COMPLETO.')
print('=' * 72)
print(f'  Pares identificados: {N_pairs}')
print(f'  Total corridas: {total}')
print(f'  Duracion: {t_exp:.1f}s ({t_exp/60:.1f} min)')
print()
print('RESULTADOS POR CONFIG:')
for _, s in df_summary.iterrows():
    dxy_str = f'{s["Dxy_med_nz"]:.2f}m' if not np.isnan(s['Dxy_med_nz']) else 'N/A'
    qual = ('Decente (<10m)' if not np.isnan(s['Dxy_med_nz']) and s['Dxy_med_nz'] < 10
            else 'Razonable (10-30m)' if not np.isnan(s['Dxy_med_nz']) and s['Dxy_med_nz'] < 30
            else 'Pobre (>30m)' if not np.isnan(s['Dxy_med_nz']) else 'N/A')
    print(f'   {s["config"]:16s}: Dxy med(nz) = {dxy_str:8s}  '
          f'valid = {int(s["N_valid_nz"])}/{N_pairs}  '
          f'coverage = {s["coverage_%"]:.0f}%  -> {qual}')
print()
print(f'  Ganador: {best_row["config"]} con Dxy = {best_row["Dxy_med_nz"]:.2f} m mediana')
print()
print('FIGURAS:')
for f_path in [out1, out2]:
    print(f'  {f_path.name}  {f_path.stat().st_size // 1024} KB')
print()
print('Listo para integrar al paper Praga V2.')
