"""Visualization utilities for the pose estimation paper."""

from __future__ import annotations
from pathlib import Path

import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd


def draw_matches(
    img_ref: np.ndarray,
    img_query: np.ndarray,
    kp_ref: np.ndarray,
    kp_query: np.ndarray,
    matches,
    max_draw: int = 200,
    title: str = '',
) -> np.ndarray:
    """Draw matched keypoints side by side.

    Args:
        img_ref:   Reference image (grayscale or BGR).
        img_query: Query image.
        kp_ref:    (N, 2) reference keypoints.
        kp_query:  (M, 2) query keypoints.
        matches:   List of cv2.DMatch.
        max_draw:  Maximum number of matches to draw.
        title:     Window/figure title.

    Returns:
        np.ndarray: Side-by-side image with drawn matches.
    """
    kp_ref_cv   = [cv2.KeyPoint(float(p[0]), float(p[1]), 1.) for p in kp_ref]
    kp_query_cv = [cv2.KeyPoint(float(p[0]), float(p[1]), 1.) for p in kp_query]
    out = cv2.drawMatches(
        img_ref, kp_ref_cv,
        img_query, kp_query_cv,
        matches[:max_draw], None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    return out


def plot_error_boxplots(
    df: pd.DataFrame,
    save_path: str | Path | None = None,
    dpi: int = 150,
) -> plt.Figure:
    """Boxplots of 4 error metrics grouped by config (A1 vs A2).

    Args:
        df:        Results DataFrame with columns config, delta_xy, delta_z,
                   delta_yaw, delta_rot.
        save_path: If given, save figure there.
        dpi:       Figure resolution.

    Returns:
        matplotlib Figure.
    """
    metrics = [
        ('delta_xy',  'Δxy [m]',  'Posición horizontal'),
        ('delta_z',   'Δz [m]',   'Posición vertical'),
        ('delta_yaw', 'Δyaw [°]', 'Yaw'),
        ('delta_rot', 'Δrot [°]', 'Rotación geodésica'),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(14, 5))
    configs = sorted(df['config'].unique())

    for ax, (col, ylabel, title) in zip(axes, metrics):
        data = [df[df['config'] == c][col].dropna().values for c in configs]
        bp   = ax.boxplot(data, labels=configs, patch_artist=True,
                          medianprops=dict(color='black', linewidth=2))
        colors = ['#4472C4', '#ED7D31']
        for patch, color in zip(bp['boxes'], colors[:len(configs)]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis='y', alpha=0.3)

    fig.suptitle('Errores de pose — Parte A', fontsize=13, fontweight='bold')
    plt.tight_layout()
    if save_path:
        fig.savefig(str(save_path), dpi=dpi, bbox_inches='tight')
    return fig


def plot_error_timeline(
    df: pd.DataFrame,
    metric: str = 'delta_xy',
    save_path: str | Path | None = None,
    dpi: int = 150,
) -> plt.Figure:
    """Error vs. image pair index (temporal order).

    Args:
        df:        Results DataFrame.
        metric:    Column name to plot.
        save_path: Optional save path.
        dpi:       Figure resolution.

    Returns:
        matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=(12, 4))
    for cfg, grp in df.groupby('config'):
        grp_sorted = grp.sort_values('img_ref')
        ax.plot(range(len(grp_sorted)), grp_sorted[metric], 'o-',
                label=cfg, alpha=0.8)
    ax.set_xlabel('Par de imágenes (orden temporal)')
    ax.set_ylabel(metric)
    ax.set_title(f'{metric} por par — todos los configs')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        fig.savefig(str(save_path), dpi=dpi, bbox_inches='tight')
    return fig


def plot_error_vs_inliers(
    df: pd.DataFrame,
    save_path: str | Path | None = None,
    dpi: int = 150,
) -> plt.Figure:
    """Scatter: delta_xy vs. n_inliers, colored by config.

    Args:
        df:        Results DataFrame.
        save_path: Optional save path.
        dpi:       Figure resolution.

    Returns:
        matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = {'A1': '#4472C4', 'A2': '#ED7D31'}
    for cfg, grp in df.groupby('config'):
        ax.scatter(grp['n_inliers'], grp['delta_xy'],
                   c=colors.get(cfg, 'gray'), label=cfg, alpha=0.7)
    ax.set_xlabel('n_inliers')
    ax.set_ylabel('Δxy [m]')
    ax.set_title('Error posición horizontal vs. inliers')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        fig.savefig(str(save_path), dpi=dpi, bbox_inches='tight')
    return fig
