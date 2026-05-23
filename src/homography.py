"""Homography estimation (PROSAC) and decomposition."""

from __future__ import annotations
import numpy as np
import cv2


def estimate_homography(
    pts_ref: np.ndarray,
    pts_query: np.ndarray,
    method: str = 'PROSAC',
    threshold: float = 3.0,
    confidence: float = 0.999,
) -> tuple[np.ndarray | None, np.ndarray | None, float]:
    """Estimate homography H (ref → query) using PROSAC.

    Args:
        pts_ref:    Reference keypoints, shape (N, 2), float32.
        pts_query:  Query keypoints, shape (N, 2), float32.
        method:     Estimator name (only 'PROSAC' implemented).
        threshold:  RANSAC reprojection threshold in pixels.
        confidence: RANSAC confidence level.

    Returns:
        Tuple of:
            H:      3x3 homography matrix, or None if estimation failed.
            mask:   Boolean inlier mask, shape (N,), or None.
            reproj: Mean reprojection error over inliers (px), or inf.
    """
    if len(pts_ref) < 4:
        return None, None, float('inf')

    H, mask = cv2.findHomography(
        pts_ref, pts_query,
        method=cv2.USAC_PROSAC,
        ransacReprojThreshold=threshold,
        confidence=confidence,
        maxIters=10000,
    )
    if H is None or mask is None:
        return None, None, float('inf')

    mask_bool = mask.ravel().astype(bool)
    if mask_bool.sum() < 4:
        return None, mask_bool, float('inf')

    # Mean reprojection error on inliers
    pts_in   = pts_ref[mask_bool].reshape(-1, 1, 2).astype(np.float64)
    proj     = cv2.perspectiveTransform(pts_in, H).reshape(-1, 2)
    gt       = pts_query[mask_bool].astype(np.float64)
    reproj   = float(np.mean(np.linalg.norm(proj - gt, axis=1)))

    return H, mask_bool, reproj


def decompose_homography(
    H: np.ndarray,
    K: np.ndarray,
    method: str = 'opencv',
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Decompose homography into (R, t, n) candidate solutions.

    Args:
        H:      3x3 homography matrix.
        K:      3x3 camera intrinsic matrix.
        method: 'opencv' uses cv2.decomposeHomographyMat.
                'leo'    raises NotImplementedError (TBD).

    Returns:
        List of (R, t, n) tuples, each:
            R: 3x3 rotation matrix.
            t: (3,) translation vector (unit scale).
            n: (3,) plane normal in camera frame.

    Raises:
        NotImplementedError: If method == 'leo'.
        ValueError: If method is unknown.
    """
    if method == 'leo':
        raise NotImplementedError('Leo method TBD — awaiting paper equations.')

    if method != 'opencv':
        raise ValueError(f"Unknown decomposition method: '{method}'")

    n_sol, Rs, ts, ns = cv2.decomposeHomographyMat(H, K)
    solutions = []
    for i in range(n_sol):
        solutions.append((Rs[i], ts[i].ravel(), ns[i].ravel()))
    return solutions


def select_nadir_solution(
    solutions: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select the physically valid nadir (downward-looking) solution.

    For a nadir camera, the scene plane normal points upward (toward the camera),
    so we pick the solution with the largest positive n_z component in the
    camera frame (+Z forward convention → ground at +Z).

    Args:
        solutions: List of (R, t, n) from decompose_homography.

    Returns:
        The (R, t, n) tuple with maximum n_z.
    """
    best     = max(solutions, key=lambda s: s[2][2])  # maximize n_z
    return best


def estimate_d_from_H(H: np.ndarray, K: np.ndarray) -> float:
    """Estimate distance to ground plane from homography without external info.

    Uses the second singular value of K^-1 @ H @ K, which equals 1 for a
    pure rotation and absorbs the scale d for a planar scene.

    Args:
        H: 3x3 homography matrix.
        K: 3x3 camera intrinsic matrix.

    Returns:
        Estimated distance d in the same units as the scene (meters).
    """
    M = np.linalg.inv(K) @ H @ K
    sigma = np.linalg.svd(M, compute_uv=False)
    return float(sigma[1])
