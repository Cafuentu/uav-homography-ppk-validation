"""Pipeline configuration dataclasses and canonical experimental configs."""

from __future__ import annotations
from dataclasses import dataclass


@dataclass
class PipelineConfig:
    """Full configuration for one pipeline variant.

    Args:
        name:            Short identifier, e.g. 'A1' or 'A2'.
        extractor:       'ORB' or 'XFeat'.
        nfeatures:       Max features for the extractor.
        matcher_mode:    'binary' (Hamming/LSH) or 'float' (L2/KDTree).
        lowe_threshold:  Ratio test threshold.
        ransac_method:   OpenCV estimator constant (cv2.USAC_PROSAC etc.).
        ransac_threshold: Reprojection error threshold [px].
        ransac_confidence: RANSAC confidence level.
    """
    name:              str
    extractor:         str
    nfeatures:         int
    matcher_mode:      str
    lowe_threshold:    float
    ransac_method:     int   = 0   # filled at runtime (cv2.USAC_PROSAC)
    ransac_threshold:  float = 3.0
    ransac_confidence: float = 0.999

    def __post_init__(self) -> None:
        import cv2
        if self.ransac_method == 0:
            self.ransac_method = cv2.USAC_PROSAC


# ── Canonical configs ──────────────────────────────────────────────────────

CONFIG_A1 = PipelineConfig(
    name             = 'A1',
    extractor        = 'ORB',
    nfeatures        = 2000,
    matcher_mode     = 'binary',
    lowe_threshold   = 0.75,
    ransac_threshold = 3.0,
    ransac_confidence= 0.999,
)

CONFIG_A2 = PipelineConfig(
    name             = 'A2',
    extractor        = 'XFeat',
    nfeatures        = 2000,
    matcher_mode     = 'float',
    lowe_threshold   = 0.85,
    ransac_threshold = 3.0,
    ransac_confidence= 0.999,
)

ALL_CONFIGS: dict[str, PipelineConfig] = {
    'A1': CONFIG_A1,
    'A2': CONFIG_A2,
}


# ── Praga 2026 v2 ablation study — 8 configurations ──────────────────────────
# All use PROSAC + Lowe 0.85 (standardised).
# matcher: 'bf_hamming' | 'bf_l2' | 'flann_lsh' | 'hnsw'
# filter:  'lowe'       | 'gms'
# HNSW note: hnswlib uses L2 on unpacked bits (≈ Hamming); falls back to
#            FLANN-LSH if hnswlib is not installed.

PIPELINE_CONFIGS_PRAGA_V2: list[dict] = [
    {
        'name': 'ORB-BF-PR',
        'extractor': 'orb',
        'orb_params': {'nfeatures': 2000, 'scaleFactor': 1.2,
                       'nlevels': 8, 'edgeThreshold': 31},
        'matcher': 'bf_hamming',
        'matcher_params': {},
        'filter': 'lowe',
        'lowe_ratio': 0.85,
        'estimator': 'prosac',
        'reproj_threshold': 3.0,
    },
    {
        'name': 'ORB-BF-GMS-PR',
        'extractor': 'orb',
        'orb_params': {'nfeatures': 2000, 'scaleFactor': 1.2,
                       'nlevels': 8, 'edgeThreshold': 31},
        'matcher': 'bf_hamming',
        'matcher_params': {},
        'filter': 'gms',
        'gms_params': {'withRotation': True, 'withScale': False,
                       'thresholdFactor': 6.0},
        'estimator': 'prosac',
        'reproj_threshold': 3.0,
    },
    {
        'name': 'ORB-FL-PR',
        'extractor': 'orb',
        'orb_params': {'nfeatures': 2000, 'scaleFactor': 1.2,
                       'nlevels': 8, 'edgeThreshold': 31},
        'matcher': 'flann_lsh',
        'matcher_params': {'table_number': 12, 'key_size': 20,
                           'multi_probe_level': 2, 'checks': 50},
        'filter': 'lowe',
        'lowe_ratio': 0.85,
        'estimator': 'prosac',
        'reproj_threshold': 3.0,
    },
    {
        'name': 'ORB-FL-GMS-PR',
        'extractor': 'orb',
        'orb_params': {'nfeatures': 2000, 'scaleFactor': 1.2,
                       'nlevels': 8, 'edgeThreshold': 31},
        'matcher': 'flann_lsh',
        'matcher_params': {'table_number': 12, 'key_size': 20,
                           'multi_probe_level': 2, 'checks': 50},
        'filter': 'gms',
        'gms_params': {'withRotation': True, 'withScale': False,
                       'thresholdFactor': 6.0},
        'estimator': 'prosac',
        'reproj_threshold': 3.0,
    },
    {
        'name': 'ORB-HN-PR',
        'extractor': 'orb',
        'orb_params': {'nfeatures': 2000, 'scaleFactor': 1.2,
                       'nlevels': 8, 'edgeThreshold': 31},
        'matcher': 'hnsw',
        'matcher_params': {'M': 16, 'ef_construction': 200, 'ef_search': 50},
        'filter': 'lowe',
        'lowe_ratio': 0.85,
        'estimator': 'prosac',
        'reproj_threshold': 3.0,
    },
    {
        'name': 'ORB-HN-GMS-PR',
        'extractor': 'orb',
        'orb_params': {'nfeatures': 2000, 'scaleFactor': 1.2,
                       'nlevels': 8, 'edgeThreshold': 31},
        'matcher': 'hnsw',
        'matcher_params': {'M': 16, 'ef_construction': 200, 'ef_search': 50},
        'filter': 'gms',
        'gms_params': {'withRotation': True, 'withScale': False,
                       'thresholdFactor': 6.0},
        'estimator': 'prosac',
        'reproj_threshold': 3.0,
    },
    {
        'name': 'XF-BF-PR',
        'extractor': 'xfeat',
        'xfeat_params': {'top_k': 2000},
        'matcher': 'bf_l2',
        'matcher_params': {},
        'filter': 'lowe',
        'lowe_ratio': 0.85,
        'estimator': 'prosac',
        'reproj_threshold': 3.0,
    },
    {
        'name': 'XF-BF-GMS-PR',
        'extractor': 'xfeat',
        'xfeat_params': {'top_k': 2000},
        'matcher': 'bf_l2',
        'matcher_params': {},
        'filter': 'gms',
        'gms_params': {'withRotation': True, 'withScale': False,
                       'thresholdFactor': 6.0},
        'estimator': 'prosac',
        'reproj_threshold': 3.0,
    },
]
