"""Absolute pose recovery from relative homography decomposition.

Implements the pipeline described in FUSION 2026 Sec. V, eqs. 5-12.
NOTE: R_nadir equation (eq. 8) has open observations from reviewer —
      implemented as-is from the paper draft; TBD: validate with Leo.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pymap3d as pm


@dataclass
class Pose6DOF:
    """6-DOF camera pose in geodetic + Euler representation.

    Args:
        lat:   Latitude  [degrees, WGS84].
        lon:   Longitude [degrees, WGS84].
        h:     Ellipsoidal height [meters].
        yaw:   Heading   [degrees, 0=North, CW].
        pitch: Pitch     [degrees, positive = nose up].
        roll:  Roll      [degrees, positive = right wing down].
    """
    lat:   float
    lon:   float
    h:     float
    yaw:     float                  = 0.0
    pitch:   float                  = 0.0
    roll:    float                  = 0.0
    R_cam:   Optional[np.ndarray]   = field(default=None, repr=False)
    c_world: Optional[np.ndarray]   = field(default=None, repr=False)
    # ECEF coordinates are derived on demand
    _X: float = field(default=float('nan'), init=False, repr=False)
    _Y: float = field(default=float('nan'), init=False, repr=False)
    _Z: float = field(default=float('nan'), init=False, repr=False)

    @property
    def X(self) -> float:
        if np.isnan(self._X):
            self._X, self._Y, self._Z = pm.geodetic2ecef(self.lat, self.lon, self.h)
        return self._X

    @property
    def Y(self) -> float:
        _ = self.X
        return self._Y

    @property
    def Z(self) -> float:
        _ = self.X
        return self._Z

    def to_enu_origin(self) -> tuple[float, float, float]:
        """Return ENU origin (lat0, lon0, h0) = self position."""
        return self.lat, self.lon, self.h


def build_R_cam_from_flight(
    flight_yaw_deg: float,
    pitch_deg: float = -90.0,
    roll_deg: float = 0.0,
) -> np.ndarray:
    """Build R_cam (world → camera) from the drone body yaw (flight_yaw).

    DESIGN DECISION (May 2026):
    Use flight_yaw from XMP instead of gimbal_yaw because:
    - DJI XMP suffers gimbal lock when pitch ≈ -90° (nadir camera).
    - At gimbal lock the firmware alternates between two equivalent
      representations: (yaw, roll=0°) ↔ (yaw±180°, roll=180°).
    - flight_yaw is the drone body yaw, free of gimbal lock ambiguity.
    - For Zenmuse L1 in stabilised nadir mode, gimbal and body are
      aligned in yaw (constant offset ≈ 0°).

    Args:
        flight_yaw_deg: Drone body yaw [degrees], XMP FlightYawDegree.
        pitch_deg:      Camera pitch [degrees]. Default -90 (nadir).
        roll_deg:       Camera roll  [degrees]. Default  0 (stabilised).

    Returns:
        np.ndarray: 3×3 rotation matrix (world → camera frame).
    """
    psi   = np.radians(flight_yaw_deg)
    theta = np.radians(pitch_deg + 90.0)  # pitch=-90 → theta=0
    phi   = np.radians(roll_deg)

    Rz = np.array([[ np.cos(psi), -np.sin(psi), 0.],
                   [ np.sin(psi),  np.cos(psi), 0.],
                   [          0.,           0., 1.]])
    Ry = np.array([[ np.cos(theta), 0., np.sin(theta)],
                   [            0., 1.,            0.],
                   [-np.sin(theta), 0., np.cos(theta)]])
    Rx = np.array([[1.,          0.,           0.],
                   [0.,  np.cos(phi), -np.sin(phi)],
                   [0.,  np.sin(phi),  np.cos(phi)]])

    R_nadir_base = np.array([[1.,  0.,  0.],
                              [0., -1.,  0.],
                              [0.,  0., -1.]])

    return Rz @ Ry @ Rx @ R_nadir_base


def build_R_cam_from_gimbal(
    yaw_deg: float,
    pitch_deg: float = -90.0,
    roll_deg: float = 0.0,
) -> np.ndarray:
    """DEPRECATED — use build_R_cam_from_flight with flight_yaw.

    gimbal_yaw from DJI XMP suffers gimbal lock ambiguity near pitch=-90°.
    """
    import warnings
    warnings.warn(
        "build_R_cam_from_gimbal sufre gimbal lock con cámara nadir DJI. "
        "Usar build_R_cam_from_flight(flight_yaw_deg) en su lugar.",
        DeprecationWarning,
        stacklevel=2,
    )
    return build_R_cam_from_flight(yaw_deg, pitch_deg, roll_deg)


def _R_from_euler_nadir(yaw_deg: float) -> np.ndarray:
    """Rotation matrix for a nadir camera from yaw angle.

    Assumes gimbal holds pitch=-90° (pure nadir), roll≈0°.
    Body-to-world rotation (NED → camera): eq. 8 FUSION 2026.
    TBD: validate with Leo once reviewer comments are resolved.

    Args:
        yaw_deg: Camera yaw in degrees (GimbalYaw from XMP).

    Returns:
        np.ndarray: 3x3 rotation matrix (world → camera frame).
    """
    yaw = np.radians(yaw_deg)
    cy, sy = np.cos(yaw), np.sin(yaw)
    # Nadir rotation: camera Z points down, X points East at yaw=0
    # R_nadir = Rz(yaw) applied to a downward-pointing camera
    R = np.array([
        [ cy, sy, 0.],
        [ sy,-cy, 0.],
        [ 0.,  0.,-1.],
    ])
    return R


def recover_relative_pose(
    H: np.ndarray,
    K: np.ndarray,
    solutions: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    selected: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the selected relative pose from homography decomposition.

    Args:
        H:        3x3 homography matrix (ref → query).
        K:        3x3 camera intrinsics.
        solutions: All candidate (R, t, n) from decompose_homography.
        selected:  The chosen (R, t, n) from select_nadir_solution.

    Returns:
        R_rel:        3x3 relative rotation (ref → query).
        t_rel_scaled: (3,) unit-scale translation vector.
        n_plane:      (3,) plane normal in ref camera frame.
    """
    R_rel, t_rel_scaled, n_plane = selected
    return R_rel, t_rel_scaled, n_plane


def recover_absolute_pose(
    pose_ref: Pose6DOF,
    R_rel: np.ndarray,
    t_rel_scaled: np.ndarray,
    d: float,
) -> Pose6DOF:
    """Recover absolute pose of the query image from relative pose.

    Implements eqs. 9-12 of FUSION 2026 Sec. V.

    Args:
        pose_ref:     Known absolute pose of the reference image (PPK GT).
        R_rel:        3x3 relative rotation matrix (ref → query).
        t_rel_scaled: (3,) unit-scale translation from homography decomposition.
        d:            Distance from camera to ground plane [m].
                      Caller resolves altitude_mode before passing d:
                        'constant'  → XMP RelativeAltitude mean (44.97 m)
                        'per_image' → XMP RelativeAltitude per image
                        'estimated' → estimate_d_from_H(H, K)

    Returns:
        Pose6DOF: Estimated absolute pose of the query image.
    """
    t_abs = t_rel_scaled * d  # translation in ref camera frame (homography convention)

    # ── Build R_cam_ref if not precomputed ────────────────────────────────────
    R_cam_ref = pose_ref.R_cam
    if R_cam_ref is None:
        R_cam_ref = build_R_cam_from_flight(pose_ref.yaw)

    # ── Camera B center in ENU ────────────────────────────────────────────────
    # Homography gives: t_abs = -R_cam_B @ c_B_enu  (camera matrix convention)
    # R_cam_B = R_rel @ R_cam_ref  →  c_B_enu = -R_cam_B^T @ t_abs
    #                                           = -R_cam_ref^T @ R_rel^T @ t_abs
    t_enu = -(R_cam_ref.T @ (R_rel.T @ t_abs))  # ENU displacement of B from A

    # ── Absolute position of query ────────────────────────────────────────────
    lat0, lon0, h0 = pose_ref.lat, pose_ref.lon, pose_ref.h
    x_ref, y_ref, z_ref = pm.geodetic2ecef(lat0, lon0, h0)

    dx, dy, dz = pm.enu2uvw(t_enu[0], t_enu[1], t_enu[2], lat0, lon0)
    lat_q, lon_q, h_q = pm.ecef2geodetic(
        x_ref + dx, y_ref + dy, z_ref + dz
    )

    # ── Absolute orientation of query ─────────────────────────────────────────
    # R_cam_B = R_rel @ R_cam_A  (full rotation matrix of query camera)
    R_cam_B = R_rel @ R_cam_ref

    # Extract Euler angles: R_cam_B = Rz(yaw) @ Ry(pitch+90) @ Rx(roll) @ R_nadir_base
    # Remove R_nadir_base: M = R_cam_B @ R_nadir_base = Rz(yaw) @ Ry(pitch+90) @ Rx(roll)
    R_nadir_base = np.array([[1., 0., 0.], [0., -1., 0.], [0., 0., -1.]])
    M = R_cam_B @ R_nadir_base

    # ZYX decomposition of M
    yaw_q   = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    theta_q = float(np.degrees(np.arcsin(np.clip(-M[2, 0], -1., 1.))))
    pitch_q = theta_q - 90.0  # theta = pitch + 90
    roll_q  = float(np.degrees(np.arctan2(M[2, 1], M[2, 2])))

    return Pose6DOF(
        lat=float(lat_q), lon=float(lon_q), h=float(h_q),
        yaw=yaw_q, pitch=pitch_q, roll=roll_q,
    )
