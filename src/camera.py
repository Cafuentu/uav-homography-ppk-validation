"""Camera intrinsics management for the pose estimation pipeline."""

from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import cv2


@dataclass
class CameraIntrinsics:
    """Pinhole camera model with optional distortion.

    Args:
        fx: Focal length in pixels (x-axis).
        fy: Focal length in pixels (y-axis).
        cx: Principal point x in pixels.
        cy: Principal point y in pixels.
        width: Image width in pixels.
        height: Image height in pixels.
        dist_coeffs: OpenCV distortion coefficients [k1,k2,p1,p2,k3].
    """
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    dist_coeffs: list[float] = field(default_factory=lambda: [0.0] * 5)

    def to_K(self) -> np.ndarray:
        """Return 3x3 camera matrix K.

        Returns:
            np.ndarray: Shape (3, 3), dtype float64.
        """
        return np.array([
            [self.fx,      0., self.cx],
            [    0., self.fy, self.cy],
            [    0.,      0.,     1.],
        ], dtype=np.float64)

    def hfov_deg(self) -> float:
        """Horizontal field of view in degrees."""
        return 2.0 * np.degrees(np.arctan(self.width / (2.0 * self.fx)))

    def vfov_deg(self) -> float:
        """Vertical field of view in degrees."""
        return 2.0 * np.degrees(np.arctan(self.height / (2.0 * self.fy)))

    def undistort_points(self, points_px: np.ndarray) -> np.ndarray:
        """Undistort pixel coordinates using the stored distortion model.

        Args:
            points_px: Shape (N, 2), pixel coordinates (x, y).

        Returns:
            np.ndarray: Shape (N, 2), undistorted pixel coordinates.
        """
        pts = points_px.astype(np.float64).reshape(-1, 1, 2)
        K   = self.to_K()
        D   = np.asarray(self.dist_coeffs, dtype=np.float64)
        out = cv2.undistortPoints(pts, K, D, P=K)
        return out.reshape(-1, 2)


def load_intrinsics(path: str | Path) -> CameraIntrinsics:
    """Load CameraIntrinsics from a camera_intrinsics_summary.json file.

    Args:
        path: Path to the JSON summary produced by inspect_camera_intrinsics.ipynb.

    Returns:
        CameraIntrinsics: Loaded camera model.
    """
    with open(path, 'r') as f:
        data = json.load(f)
    K = np.asarray(data['K'])
    return CameraIntrinsics(
        fx=K[0, 0], fy=K[1, 1],
        cx=K[0, 2], cy=K[1, 2],
        width=data['image_width'],
        height=data['image_height'],
        dist_coeffs=data['dist_coeffs'],
    )
