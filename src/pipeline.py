"""Single-experiment runner: chains all pipeline stages end-to-end."""

from __future__ import annotations
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import pymap3d as pm

from .camera import CameraIntrinsics
from .config import PipelineConfig
from .features import ORBExtractor, XFeatExtractor
from .homography import estimate_homography, decompose_homography, select_nadir_solution, estimate_d_from_H
from .matching import (
    match_and_filter,
    _bf_hamming_knn, _bf_hamming_match,
    _bf_l2_knn, _bf_l2_match,
    _flann_lsh_knn, _flann_lsh_match,
    _hnsw_knn, _hnsw_match,
    _to_cv_keypoints, gms_filter, lowe_ratio_filter,
)
from .metrics import pose_error
from .pose import Pose6DOF, recover_relative_pose, recover_absolute_pose, build_R_cam_from_flight

_NAN = float('nan')


def _load_gray(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f'Cannot open image: {path}')
    return img


def _make_extractor(cfg: PipelineConfig):
    if cfg.extractor == 'ORB':
        return ORBExtractor(nfeatures=cfg.nfeatures)
    if cfg.extractor == 'XFeat':
        return XFeatExtractor(top_k=cfg.nfeatures)
    raise ValueError(f"Unknown extractor: '{cfg.extractor}'")


def _nan_result(
    img_ref: str, img_query: str,
    cfg_name: str, decomp: str, alt_mode: str,
    reason: str, **timings,
) -> dict:
    return dict(
        img_ref=img_ref, img_query=img_query,
        config=cfg_name, decomp_method=decomp, altitude_mode=alt_mode,
        success=False, reason=reason,
        n_kp_ref=_NAN, n_kp_query=_NAN,
        n_matches=_NAN, n_inliers=_NAN,
        reproj_error=_NAN,
        delta_xy=_NAN, delta_z=_NAN, delta_3d=_NAN,
        delta_yaw=_NAN, delta_pitch=_NAN, delta_roll=_NAN, delta_rot=_NAN,
        t_extract=timings.get('t_extract', _NAN),
        t_match=timings.get('t_match', _NAN),
        t_homog=timings.get('t_homog', _NAN),
        t_decomp=timings.get('t_decomp', _NAN),
        t_pose=timings.get('t_pose', _NAN),
        t_total=timings.get('t_total', _NAN),
    )


def run_single_experiment(
    img_ref_path:    str | Path,
    img_query_path:  str | Path,
    pose_ref:        Pose6DOF,
    pose_query_gt:   Pose6DOF,
    intrinsics:      CameraIntrinsics,
    config:          PipelineConfig,
    decomp_method:   str,
    altitude_mode:   str,
    d_known:         float = 44.97,
    d_per_image:     float | None = None,
    flight_yaw_ref:  float | None = None,
    seed:            int   = 42,
) -> dict:
    """Run one full pose estimation experiment.

    All stages are wrapped in try/except; failures return a dict with
    success=False and all metrics as NaN. No exceptions propagate outward.

    Args:
        img_ref_path:   Path to reference image.
        img_query_path: Path to query image.
        pose_ref:       Ground-truth pose of reference image (from PPK).
        pose_query_gt:  Ground-truth pose of query image (for error computation).
        intrinsics:     Camera intrinsic model.
        config:         PipelineConfig (A1 or A2).
        decomp_method:  'opencv' or 'leo'.
        altitude_mode:  'constant'  → d = d_known (XMP RelativeAltitude mean).
                        'per_image' → d = d_per_image (XMP RelativeAltitude this image).
                        'estimated' → d = estimate_d_from_H(H, K).
        d_known:        Mean RelativeAltitude [m]. Default 44.97 m (Vuelo 2).
        d_per_image:    Per-image RelativeAltitude [m]. Required for per_image mode.
        flight_yaw_ref: FlightYawDegree of reference image [degrees]. If provided
                        and pose_ref.R_cam is None, builds R_cam and c_world on
                        pose_ref using build_R_cam_from_flight.
        seed:           RNG seed for reproducibility.

    Returns:
        dict with identifiers, metrics, timings, and flags.
    """
    np.random.seed(seed)
    cv2.setRNGSeed(seed)

    # Construir R_cam y c_world en pose_ref si no vienen precalculados
    if pose_ref.R_cam is None:
        if flight_yaw_ref is None:
            raise ValueError(
                "pose_ref.R_cam es None y flight_yaw_ref no fue proporcionado. "
                "Pasar flight_yaw_ref=XMP_flight_yaw o precomputar pose_ref.R_cam "
                "con build_R_cam_from_flight(flight_yaw)."
            )
        pose_ref.R_cam   = build_R_cam_from_flight(flight_yaw_ref)
        pose_ref.c_world = np.array(pm.geodetic2ecef(pose_ref.lat, pose_ref.lon, pose_ref.h))

    img_ref_str   = Path(img_ref_path).name
    img_query_str = Path(img_query_path).name
    t_start       = time.perf_counter()
    timings: dict = {}

    try:
        # ── 1. Load images ─────────────────────────────────────────────────
        img_ref   = _load_gray(img_ref_path)
        img_query = _load_gray(img_query_path)

        # ── 2. Feature extraction ──────────────────────────────────────────
        t0 = time.perf_counter()
        extractor = _make_extractor(config)
        kp_ref,   desc_ref,   _ = extractor.extract(img_ref)
        kp_query, desc_query, _ = extractor.extract(img_query)
        timings['t_extract'] = time.perf_counter() - t0

        n_kp_ref   = len(kp_ref)
        n_kp_query = len(kp_query)

        if len(desc_ref) < 8 or len(desc_query) < 8:
            return _nan_result(img_ref_str, img_query_str,
                               config.name, decomp_method, altitude_mode,
                               'too_few_keypoints', **timings)

        # ── 3. Matching ────────────────────────────────────────────────────
        t0 = time.perf_counter()
        good_matches = match_and_filter(
            desc_ref, desc_query,
            mode=config.matcher_mode,
            threshold=config.lowe_threshold,
        )
        timings['t_match'] = time.perf_counter() - t0

        n_matches = len(good_matches)
        if n_matches < 8:
            return _nan_result(img_ref_str, img_query_str,
                               config.name, decomp_method, altitude_mode,
                               'too_few_matches',
                               n_kp_ref=n_kp_ref, n_kp_query=n_kp_query,
                               n_matches=n_matches, **timings)

        pts_ref_m   = kp_ref  [np.array([m.queryIdx for m in good_matches])]
        pts_query_m = kp_query[np.array([m.trainIdx for m in good_matches])]

        # Undistort matched points (no-op for dist_coeffs=[0])
        pts_ref_u   = intrinsics.undistort_points(pts_ref_m)
        pts_query_u = intrinsics.undistort_points(pts_query_m)

        # ── 4. Homography estimation ───────────────────────────────────────
        t0 = time.perf_counter()
        H, mask, reproj = estimate_homography(
            pts_ref_u, pts_query_u,
            threshold=config.ransac_threshold,
            confidence=config.ransac_confidence,
        )
        timings['t_homog'] = time.perf_counter() - t0

        n_inliers = int(mask.sum()) if mask is not None else 0
        if H is None or n_inliers < 4:
            return _nan_result(img_ref_str, img_query_str,
                               config.name, decomp_method, altitude_mode,
                               'homography_failed',
                               n_kp_ref=n_kp_ref, n_kp_query=n_kp_query,
                               n_matches=n_matches, n_inliers=n_inliers,
                               **timings)

        # ── 5. Homography decomposition ────────────────────────────────────
        t0 = time.perf_counter()
        K = intrinsics.to_K()
        solutions = decompose_homography(H, K, method=decomp_method)
        selected  = select_nadir_solution(solutions)
        R_rel, t_rel_scaled, n_plane = recover_relative_pose(H, K, solutions, selected)
        timings['t_decomp'] = time.perf_counter() - t0

        # ── 6. Resolve d from altitude_mode ───────────────────────────────
        if altitude_mode == 'constant':
            d = d_known
        elif altitude_mode == 'per_image':
            if d_per_image is None:
                return _nan_result(img_ref_str, img_query_str,
                                   config.name, decomp_method, altitude_mode,
                                   'per_image mode requires d_per_image', **timings)
            d = d_per_image
        elif altitude_mode == 'estimated':
            d = estimate_d_from_H(H, intrinsics.to_K())
        else:
            return _nan_result(img_ref_str, img_query_str,
                               config.name, decomp_method, altitude_mode,
                               f'unknown altitude_mode: {altitude_mode}', **timings)

        # ── 7. Absolute pose recovery ──────────────────────────────────────
        t0 = time.perf_counter()
        pose_est = recover_absolute_pose(pose_ref, R_rel, t_rel_scaled, d=d)
        timings['t_pose'] = time.perf_counter() - t0

        # ── 8. Error metrics ───────────────────────────────────────────────
        errors = pose_error(pose_est, pose_query_gt)
        timings['t_total'] = time.perf_counter() - t_start

        return dict(
            img_ref=img_ref_str, img_query=img_query_str,
            config=config.name, decomp_method=decomp_method,
            altitude_mode=altitude_mode,
            success=True, reason='ok',
            n_kp_ref=n_kp_ref, n_kp_query=n_kp_query,
            n_matches=n_matches, n_inliers=n_inliers,
            reproj_error=reproj,
            **errors,
            **timings,
        )

    except NotImplementedError as e:
        timings['t_total'] = time.perf_counter() - t_start
        return _nan_result(img_ref_str, img_query_str,
                           config.name, decomp_method, altitude_mode,
                           f'not_implemented: {e}', **timings)
    except Exception as e:
        timings['t_total'] = time.perf_counter() - t_start
        return _nan_result(img_ref_str, img_query_str,
                           config.name, decomp_method, altitude_mode,
                           f'error: {type(e).__name__}: {e}', **timings)


def run_single_config(
    config: dict,
    jpgs: list,
    idx_ref: int,
    idx_query: int,
    ppk_df,
    xmp_df,
    intrinsics: CameraIntrinsics,
    extractors: dict,
) -> dict:
    """Run one pose estimation experiment from a Praga V2 config dict.

    Args:
        config:      One entry from PIPELINE_CONFIGS_PRAGA_V2.
        jpgs:        Sorted list of image Paths (1-based via idx_ref/idx_query).
        idx_ref:     1-based index of reference image in jpgs.
        idx_query:   1-based index of query image in jpgs.
        ppk_df:      PPK DataFrame (columns: FileName, cam_lat, cam_lon, cam_h).
        xmp_df:      XMP DataFrame (columns: filename, flight_yaw, rel_altitude).
        intrinsics:  CameraIntrinsics object.
        extractors:  Pre-built dict {'orb': ORBExtractor, 'xfeat': XFeatExtractor}.

    Returns:
        dict with config_name, pair_id, success, keypoint counts, match counts,
        inlier counts, reproj errors, n_z, pose errors, and per-stage timings.
    """
    t_total_start = time.perf_counter()
    NAN = float('nan')

    path_ref   = jpgs[idx_ref   - 1]
    path_query = jpgs[idx_query - 1]
    sub_ref    = path_ref.name.split('_')[2]
    sub_query  = path_query.name.split('_')[2]
    pair_id    = f'{sub_ref}-{sub_query}'
    cfg_name   = config['name']

    timings: dict = {k: NAN for k in (
        'time_extraction_ms', 'time_matching_ms',
        'time_filtering_ms', 'time_estimation_ms', 'time_total_ms',
    )}

    def _fail(reason: str, **override) -> dict:
        timings['time_total_ms'] = (time.perf_counter() - t_total_start) * 1000
        row = dict(
            config_name=cfg_name, pair_id=pair_id,
            success=False, reason=reason,
            n_kp_ref=NAN, n_kp_query=NAN,
            n_matches_raw=NAN, n_matches_filtered=NAN,
            n_inliers_prosac=NAN, inlier_ratio=NAN,
            reproj_error_mean=NAN, reproj_error_median=NAN,
            n_z=NAN,
            delta_xy=NAN, delta_z=NAN,
            delta_yaw_deg=NAN, delta_rot_so3_deg=NAN,
            **timings,
        )
        row.update(override)
        return row

    try:
        # ── PPK + XMP row lookup ───────────────────────────────────────────
        p_r = ppk_df[ppk_df['FileName'].str.contains(f'_{sub_ref}_',   regex=False)].iloc[0]
        x_r = xmp_df[xmp_df['filename'].str.contains(f'_{sub_ref}_',   regex=False)].iloc[0]
        p_q = ppk_df[ppk_df['FileName'].str.contains(f'_{sub_query}_', regex=False)].iloc[0]
        x_q = xmp_df[xmp_df['filename'].str.contains(f'_{sub_query}_', regex=False)].iloc[0]

        # ── Poses ──────────────────────────────────────────────────────────
        pose_ref = Pose6DOF(
            lat=float(p_r['cam_lat']), lon=float(p_r['cam_lon']),
            h=float(p_r['cam_h']),
            yaw=float(x_r['flight_yaw']), pitch=-90.0, roll=0.0,
        )
        pose_ref.R_cam   = build_R_cam_from_flight(float(x_r['flight_yaw']))
        pose_ref.c_world = np.array(pm.geodetic2ecef(
            pose_ref.lat, pose_ref.lon, pose_ref.h))

        pose_query_gt = Pose6DOF(
            lat=float(p_q['cam_lat']), lon=float(p_q['cam_lon']),
            h=float(p_q['cam_h']),
            yaw=float(x_q['flight_yaw']), pitch=-90.0, roll=0.0,
        )
        pose_query_gt.R_cam   = build_R_cam_from_flight(float(x_q['flight_yaw']))
        pose_query_gt.c_world = np.array(pm.geodetic2ecef(
            pose_query_gt.lat, pose_query_gt.lon, pose_query_gt.h))

        d = (float(x_r['rel_altitude']) + float(x_q['rel_altitude'])) / 2

        # ── Load images ────────────────────────────────────────────────────
        img_ref   = _load_gray(path_ref)
        img_query = _load_gray(path_query)

        # ── Feature extraction ─────────────────────────────────────────────
        t0  = time.perf_counter()
        ext = extractors[config['extractor']]
        kp_ref,   desc_ref,   _ = ext.extract(img_ref)
        kp_query, desc_query, _ = ext.extract(img_query)
        timings['time_extraction_ms'] = (time.perf_counter() - t0) * 1000

        n_kp_ref   = len(kp_ref)
        n_kp_query = len(kp_query)
        if n_kp_ref < 8 or n_kp_query < 8:
            return _fail('too_few_keypoints',
                         n_kp_ref=n_kp_ref, n_kp_query=n_kp_query)

        # ── Raw matching ───────────────────────────────────────────────────
        matcher  = config['matcher']
        m_params = config.get('matcher_params', {})
        ftype    = config.get('filter', 'lowe')

        t0 = time.perf_counter()
        if ftype == 'lowe':
            if matcher == 'bf_hamming':
                raw = _bf_hamming_knn(desc_ref, desc_query)
            elif matcher == 'bf_l2':
                raw = _bf_l2_knn(desc_ref, desc_query)
            elif matcher == 'flann_lsh':
                raw = _flann_lsh_knn(desc_ref, desc_query, m_params)
            elif matcher == 'hnsw':
                raw = _hnsw_knn(desc_ref, desc_query, m_params)
            else:
                raise ValueError(f"Unknown matcher '{matcher}'")
        else:  # gms
            if matcher == 'bf_hamming':
                raw = _bf_hamming_match(desc_ref, desc_query)
            elif matcher == 'bf_l2':
                raw = _bf_l2_match(desc_ref, desc_query)
            elif matcher == 'flann_lsh':
                raw = _flann_lsh_match(desc_ref, desc_query, m_params)
            elif matcher == 'hnsw':
                raw = _hnsw_match(desc_ref, desc_query, m_params)
            else:
                raise ValueError(f"Unknown matcher '{matcher}'")
        timings['time_matching_ms'] = (time.perf_counter() - t0) * 1000
        n_raw = len(raw)

        # ── Filtering ──────────────────────────────────────────────────────
        t0 = time.perf_counter()
        if ftype == 'lowe':
            good = lowe_ratio_filter(raw, config.get('lowe_ratio', 0.85))
        else:
            kp_ref_cv   = _to_cv_keypoints(kp_ref)
            kp_query_cv = _to_cv_keypoints(kp_query)
            good = gms_filter(
                kp_ref_cv, kp_query_cv, raw,
                img_ref.shape, img_query.shape,
                config.get('gms_params', {}),
            )
        timings['time_filtering_ms'] = (time.perf_counter() - t0) * 1000
        n_filtered = len(good)

        if n_filtered < 8:
            return _fail('too_few_matches',
                         n_kp_ref=n_kp_ref, n_kp_query=n_kp_query,
                         n_matches_raw=n_raw, n_matches_filtered=n_filtered)

        # ── Point extraction + undistortion ────────────────────────────────
        pts_ref_m   = kp_ref  [np.array([m.queryIdx for m in good])]
        pts_query_m = kp_query[np.array([m.trainIdx for m in good])]
        pts_ref_u   = intrinsics.undistort_points(pts_ref_m)
        pts_query_u = intrinsics.undistort_points(pts_query_m)

        # ── Homography (PROSAC) + decomposition + pose ─────────────────────
        t0 = time.perf_counter()
        H, mask, reproj_mean = estimate_homography(
            pts_ref_u, pts_query_u,
            threshold=config.get('reproj_threshold', 3.0),
        )
        n_inliers = int(mask.sum()) if mask is not None else 0

        if H is None or n_inliers < 4:
            timings['time_estimation_ms'] = (time.perf_counter() - t0) * 1000
            return _fail('homography_failed',
                         n_kp_ref=n_kp_ref, n_kp_query=n_kp_query,
                         n_matches_raw=n_raw, n_matches_filtered=n_filtered,
                         n_inliers_prosac=n_inliers)

        if mask is not None and mask.sum() >= 1:
            pts_in  = pts_ref_u[mask].reshape(-1, 1, 2).astype(np.float64)
            proj    = cv2.perspectiveTransform(pts_in, H).reshape(-1, 2)
            gt_in   = pts_query_u[mask].astype(np.float64)
            reproj_median = float(np.median(np.linalg.norm(proj - gt_in, axis=1)))
        else:
            reproj_median = NAN

        K         = intrinsics.to_K()
        solutions = decompose_homography(H, K)
        selected  = select_nadir_solution(solutions)
        r_rel, t_rel_scaled, n_plane = recover_relative_pose(H, K, solutions, selected)
        n_z       = float(n_plane[2])
        pose_est  = recover_absolute_pose(pose_ref, r_rel, t_rel_scaled, d=d)
        timings['time_estimation_ms'] = (time.perf_counter() - t0) * 1000

        # ── Error metrics ──────────────────────────────────────────────────
        errors = pose_error(pose_est, pose_query_gt)
        timings['time_total_ms'] = (time.perf_counter() - t_total_start) * 1000

        return dict(
            config_name=cfg_name, pair_id=pair_id, success=True, reason='ok',
            n_kp_ref=n_kp_ref, n_kp_query=n_kp_query,
            n_matches_raw=n_raw, n_matches_filtered=n_filtered,
            n_inliers_prosac=n_inliers,
            inlier_ratio=n_inliers / n_filtered if n_filtered > 0 else NAN,
            reproj_error_mean=reproj_mean, reproj_error_median=reproj_median,
            n_z=n_z,
            delta_xy=errors['delta_xy'], delta_z=errors['delta_z'],
            delta_yaw_deg=errors['delta_yaw'], delta_rot_so3_deg=errors['delta_rot'],
            **timings,
        )

    except Exception as e:
        return _fail(f'error: {type(e).__name__}: {e}')
