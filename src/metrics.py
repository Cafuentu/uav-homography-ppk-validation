"""Pose error metrics between estimated and ground-truth Pose6DOF."""

from __future__ import annotations
import numpy as np
import pymap3d as pm

from .pose import Pose6DOF


def rotation_geodesic(R1: np.ndarray, R2: np.ndarray) -> float:
    """Geodesic angle between two rotation matrices on SO(3).

    Args:
        R1: 3x3 rotation matrix.
        R2: 3x3 rotation matrix.

    Returns:
        Angle in degrees in [0, 180].
    """
    trace = np.trace(R1 @ R2.T)
    cos_angle = (trace - 1.0) / 2.0
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


def _euler_to_R(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """ZYX Euler angles to rotation matrix.

    Args:
        yaw_deg:   Rotation about Z [degrees].
        pitch_deg: Rotation about Y [degrees].
        roll_deg:  Rotation about X [degrees].

    Returns:
        np.ndarray: 3x3 rotation matrix.
    """
    y = np.radians(yaw_deg)
    p = np.radians(pitch_deg)
    r = np.radians(roll_deg)
    Rz = np.array([[np.cos(y), -np.sin(y), 0.],
                   [np.sin(y),  np.cos(y), 0.],
                   [       0.,         0., 1.]])
    Ry = np.array([[ np.cos(p), 0., np.sin(p)],
                   [        0., 1.,        0.],
                   [-np.sin(p), 0., np.cos(p)]])
    Rx = np.array([[1.,        0.,         0.],
                   [0., np.cos(r), -np.sin(r)],
                   [0., np.sin(r),  np.cos(r)]])
    return Rz @ Ry @ Rx


def pose_error(est: Pose6DOF, gt: Pose6DOF) -> dict:
    """Compute pose error between estimated and ground-truth poses.

    Args:
        est: Estimated Pose6DOF.
        gt:  Ground-truth Pose6DOF.

    Returns:
        dict with keys:
            delta_xy    [m]   — horizontal position error.
            delta_z     [m]   — vertical (height) error (signed: est - gt).
            delta_3d    [m]   — 3D Euclidean position error.
            delta_yaw   [deg] — yaw difference (signed).
            delta_pitch [deg] — pitch difference (signed).
            delta_roll  [deg] — roll difference (signed).
            delta_rot   [deg] — geodesic rotation error on SO(3).
    """
    # Position error via ENU (use gt as origin)
    e, n, u = pm.geodetic2enu(
        est.lat, est.lon, est.h,
        gt.lat,  gt.lon,  gt.h,
    )
    delta_xy = float(np.sqrt(e**2 + n**2))
    delta_z  = float(u)                        # signed: positive = est higher
    delta_3d = float(np.sqrt(e**2 + n**2 + u**2))

    # Angular errors
    delta_yaw   = float(_angle_diff(est.yaw,   gt.yaw))
    delta_pitch = float(_angle_diff(est.pitch,  gt.pitch))
    delta_roll  = float(_angle_diff(est.roll,   gt.roll))

    # Geodesic rotation error
    R_est = _euler_to_R(est.yaw, est.pitch, est.roll)
    R_gt  = _euler_to_R(gt.yaw,  gt.pitch,  gt.roll)
    delta_rot = rotation_geodesic(R_est, R_gt)

    return dict(
        delta_xy=delta_xy,
        delta_z=delta_z,
        delta_3d=delta_3d,
        delta_yaw=delta_yaw,
        delta_pitch=delta_pitch,
        delta_roll=delta_roll,
        delta_rot=delta_rot,
    )


def _angle_diff(a: float, b: float) -> float:
    """Signed angular difference a - b, wrapped to [-180, 180]."""
    d = (a - b + 180.) % 360. - 180.
    return d
