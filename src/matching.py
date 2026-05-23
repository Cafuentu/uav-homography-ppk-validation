"""Feature matching: FLANN-based matcher with Lowe ratio filtering."""

from __future__ import annotations
import numpy as np
import cv2


class FlannMatcher:
    """FLANN-based matcher supporting binary (ORB) and float (XFeat) descriptors.

    Args:
        mode: 'binary' for Hamming-space LSH (ORB),
              'float'  for L2-space KDTree (XFeat).
    """

    def __init__(self, mode: str = 'binary') -> None:
        if mode not in ('binary', 'float'):
            raise ValueError(f"mode must be 'binary' or 'float', got '{mode}'")
        self.mode = mode
        if mode == 'binary':
            # LSH index for Hamming descriptors
            index_params  = dict(algorithm=6,       # FLANN_INDEX_LSH
                                 table_number=12,
                                 key_size=20,
                                 multi_probe_level=2)
        else:
            # KDTree index for float descriptors
            index_params  = dict(algorithm=1,       # FLANN_INDEX_KDTREE
                                 trees=5)
        search_params = dict(checks=50)
        self._matcher = cv2.FlannBasedMatcher(index_params, search_params)

    def match(
        self, desc_ref: np.ndarray, desc_query: np.ndarray
    ) -> list[list[cv2.DMatch]]:
        """Run kNN match (k=2) between reference and query descriptors.

        Args:
            desc_ref:   Reference descriptors, shape (N, D).
            desc_query: Query descriptors, shape (M, D).

        Returns:
            List of DMatch pairs (each inner list has 2 matches).
            Empty list if too few descriptors.
        """
        if len(desc_ref) < 2 or len(desc_query) < 2:
            return []
        return self._matcher.knnMatch(desc_ref, desc_query, k=2)


def lowe_ratio_filter(
    matches: list[list[cv2.DMatch]], threshold: float
) -> list[cv2.DMatch]:
    """Apply Lowe's ratio test to kNN match pairs.

    Args:
        matches:   Output of knnMatch with k=2.
        threshold: Ratio threshold. Typical: 0.75 (binary), 0.85 (float).

    Returns:
        List of accepted DMatch (best match from each pair).
    """
    good = []
    for pair in matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < threshold * n.distance:
                good.append(m)
    return good


def match_and_filter(
    desc_ref: np.ndarray,
    desc_query: np.ndarray,
    mode: str,
    threshold: float,
) -> list[cv2.DMatch]:
    """Convenience wrapper: FLANN match + Lowe ratio filter.

    Args:
        desc_ref:   Reference descriptors.
        desc_query: Query descriptors.
        mode:       'binary' or 'float'.
        threshold:  Lowe ratio threshold.

    Returns:
        Filtered list of DMatch objects.
    """
    matcher = FlannMatcher(mode=mode)
    raw     = matcher.match(desc_ref, desc_query)
    return lowe_ratio_filter(raw, threshold)


# ── Praga V2: extended matchers and filters ────────────────────────────────

def _bf_hamming_knn(
    desc_ref: np.ndarray, desc_query: np.ndarray, k: int = 2
) -> list[list[cv2.DMatch]]:
    """Brute-force Hamming kNN match (for Lowe filter)."""
    if len(desc_ref) < k or len(desc_query) < k:
        return []
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    return bf.knnMatch(desc_ref, desc_query, k=k)


def _bf_hamming_match(
    desc_ref: np.ndarray, desc_query: np.ndarray
) -> list[cv2.DMatch]:
    """Brute-force Hamming single-NN match (for GMS filter)."""
    if len(desc_ref) < 1 or len(desc_query) < 1:
        return []
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.match(desc_ref, desc_query)
    return sorted(matches, key=lambda m: m.distance)


def _bf_l2_knn(
    desc_ref: np.ndarray, desc_query: np.ndarray, k: int = 2
) -> list[list[cv2.DMatch]]:
    """Brute-force L2 kNN match (for Lowe filter, float descriptors)."""
    if len(desc_ref) < k or len(desc_query) < k:
        return []
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    return bf.knnMatch(
        desc_ref.astype(np.float32), desc_query.astype(np.float32), k=k
    )


def _bf_l2_match(
    desc_ref: np.ndarray, desc_query: np.ndarray
) -> list[cv2.DMatch]:
    """Brute-force L2 single-NN match (for GMS filter)."""
    if len(desc_ref) < 1 or len(desc_query) < 1:
        return []
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    matches = bf.match(
        desc_ref.astype(np.float32), desc_query.astype(np.float32)
    )
    return sorted(matches, key=lambda m: m.distance)


def _flann_lsh_knn(
    desc_ref: np.ndarray, desc_query: np.ndarray,
    params: dict, k: int = 2,
) -> list[list[cv2.DMatch]]:
    """FLANN-LSH kNN match for binary descriptors."""
    if len(desc_ref) < k or len(desc_query) < k:
        return []
    index_params = dict(
        algorithm=6,
        table_number=params.get('table_number', 12),
        key_size=params.get('key_size', 20),
        multi_probe_level=params.get('multi_probe_level', 2),
    )
    flann = cv2.FlannBasedMatcher(index_params, dict(checks=params.get('checks', 50)))
    return flann.knnMatch(desc_ref, desc_query, k=k)


def _flann_lsh_match(
    desc_ref: np.ndarray, desc_query: np.ndarray, params: dict
) -> list[cv2.DMatch]:
    """FLANN-LSH single-NN match for GMS filter."""
    if len(desc_ref) < 1 or len(desc_query) < 1:
        return []
    index_params = dict(
        algorithm=6,
        table_number=params.get('table_number', 12),
        key_size=params.get('key_size', 20),
        multi_probe_level=params.get('multi_probe_level', 2),
    )
    flann = cv2.FlannBasedMatcher(index_params, dict(checks=params.get('checks', 50)))
    matches = flann.match(desc_ref, desc_query)
    return sorted(matches, key=lambda m: m.distance)


def _hnsw_knn(
    desc_ref: np.ndarray, desc_query: np.ndarray,
    params: dict, k: int = 2,
) -> list[list[cv2.DMatch]]:
    """HNSW approximate kNN match.

    For binary ORB descriptors, unpacks bits to float32 so L2 ≈ Hamming.
    Falls back to FLANN-LSH if hnswlib is not installed.
    """
    try:
        import hnswlib
        # Unpack binary descriptors to float32 bits for L2 ≈ Hamming
        if desc_ref.dtype == np.uint8 and desc_ref.ndim == 2:
            dr = np.unpackbits(desc_ref,  axis=1).astype(np.float32)
            dq = np.unpackbits(desc_query, axis=1).astype(np.float32)
        else:
            dr = desc_ref.astype(np.float32)
            dq = desc_query.astype(np.float32)

        dim = dr.shape[1]
        index = hnswlib.Index(space='l2', dim=dim)
        index.init_index(
            max_elements=len(dq),
            ef_construction=params.get('ef_construction', 200),
            M=params.get('M', 16),
        )
        index.add_items(dq)
        index.set_ef(params.get('ef_search', 50))

        labels, distances = index.knn_query(dr, k=k)
        return [
            [cv2.DMatch(i, int(labels[i][j]), float(distances[i][j]))
             for j in range(k)]
            for i in range(len(dr))
        ]
    except ImportError:
        import warnings
        warnings.warn(
            'hnswlib not installed — falling back to FLANN-LSH. '
            'Install with: pip install hnswlib',
            RuntimeWarning, stacklevel=2,
        )
        return _flann_lsh_knn(desc_ref, desc_query, params, k=k)


def _hnsw_match(
    desc_ref: np.ndarray, desc_query: np.ndarray, params: dict
) -> list[cv2.DMatch]:
    """HNSW single-NN match for GMS filter. Falls back to FLANN-LSH."""
    try:
        import hnswlib
        if desc_ref.dtype == np.uint8 and desc_ref.ndim == 2:
            dr = np.unpackbits(desc_ref,  axis=1).astype(np.float32)
            dq = np.unpackbits(desc_query, axis=1).astype(np.float32)
        else:
            dr = desc_ref.astype(np.float32)
            dq = desc_query.astype(np.float32)

        dim = dr.shape[1]
        index = hnswlib.Index(space='l2', dim=dim)
        index.init_index(
            max_elements=len(dq),
            ef_construction=params.get('ef_construction', 200),
            M=params.get('M', 16),
        )
        index.add_items(dq)
        index.set_ef(params.get('ef_search', 50))

        labels, distances = index.knn_query(dr, k=1)
        matches = [
            cv2.DMatch(i, int(labels[i][0]), float(distances[i][0]))
            for i in range(len(dr))
        ]
        return sorted(matches, key=lambda m: m.distance)
    except ImportError:
        import warnings
        warnings.warn(
            'hnswlib not installed — falling back to FLANN-LSH.',
            RuntimeWarning, stacklevel=2,
        )
        return _flann_lsh_match(desc_ref, desc_query, params)


def _to_cv_keypoints(pts: np.ndarray) -> list[cv2.KeyPoint]:
    """Convert (N, 2) float array to list of cv2.KeyPoint (size=1)."""
    return [cv2.KeyPoint(float(p[0]), float(p[1]), 1.0) for p in pts]


def _gms_manual(
    kp_ref: list[cv2.KeyPoint],
    kp_query: list[cv2.KeyPoint],
    matches: list[cv2.DMatch],
    img_ref_shape: tuple,
    img_query_shape: tuple,
    params: dict,
) -> list[cv2.DMatch]:
    """Simplified GMS fallback: 20×20 grid voting."""
    from collections import Counter
    H_r, W_r = img_ref_shape[:2]
    H_q, W_q = img_query_shape[:2]
    grid = 20
    cell_w_r, cell_h_r = W_r / grid, H_r / grid
    cell_w_q, cell_h_q = W_q / grid, H_q / grid
    threshold = params.get('thresholdFactor', 6.0)

    votes: Counter = Counter()
    cell_pairs = []
    for m in matches:
        pr = kp_ref[m.queryIdx].pt
        pq = kp_query[m.trainIdx].pt
        cr = (min(int(pr[0] / cell_w_r), grid - 1),
              min(int(pr[1] / cell_h_r), grid - 1))
        cq = (min(int(pq[0] / cell_w_q), grid - 1),
              min(int(pq[1] / cell_h_q), grid - 1))
        cell_pairs.append((cr, cq))
        votes[(cr, cq)] += 1

    good_pairs = {k for k, v in votes.items() if v >= threshold}
    return [m for m, cp in zip(matches, cell_pairs) if cp in good_pairs]


def gms_filter(
    kp_ref: list[cv2.KeyPoint],
    kp_query: list[cv2.KeyPoint],
    matches: list[cv2.DMatch],
    img_ref_shape: tuple,
    img_query_shape: tuple,
    params: dict,
) -> list[cv2.DMatch]:
    """Apply GMS filter. Uses cv2.xfeatures2d if available; else manual fallback.

    Args:
        kp_ref, kp_query: cv2.KeyPoint lists.
        matches:          Single-NN DMatch list (from bf.match / flann.match).
        img_ref_shape:    (H, W[, C]) of reference image.
        img_query_shape:  (H, W[, C]) of query image.
        params:           dict with withRotation, withScale, thresholdFactor.

    Returns:
        Filtered list of cv2.DMatch.
    """
    H_r, W_r = img_ref_shape[:2]
    H_q, W_q = img_query_shape[:2]
    try:
        # cv2.xfeatures2d.matchGMS expects (width, height) tuples
        filtered = cv2.xfeatures2d.matchGMS(
            (W_r, H_r), (W_q, H_q),
            kp_ref, kp_query, matches,
            withRotation=params.get('withRotation', True),
            withScale=params.get('withScale', False),
            thresholdFactor=params.get('thresholdFactor', 6.0),
        )
        return list(filtered)
    except (AttributeError, cv2.error, Exception):
        return _gms_manual(kp_ref, kp_query, matches,
                           img_ref_shape, img_query_shape, params)


def match_and_filter_v2(
    kp_ref: np.ndarray,
    kp_query: np.ndarray,
    desc_ref: np.ndarray,
    desc_query: np.ndarray,
    config: dict,
    img_ref_shape: tuple = None,
    img_query_shape: tuple = None,
) -> tuple[list[cv2.DMatch], int, int]:
    """Unified matching dispatcher for Praga V2 configs.

    Dispatches to the appropriate matcher and filter based on config dict.
    For 'lowe' filter: uses kNN (k=2) + Lowe ratio test.
    For 'gms'  filter: uses single-NN + GMS spatial voting.

    Args:
        kp_ref, kp_query:    (N, 2) keypoint coordinate arrays.
        desc_ref, desc_query: Descriptor arrays.
        config:              Entry from PIPELINE_CONFIGS_PRAGA_V2.
        img_ref_shape:       Required for GMS filter — (H, W) of ref image.
        img_query_shape:     Required for GMS filter — (H, W) of query image.

    Returns:
        (good_matches, n_raw, n_filtered)
    """
    matcher_type = config['matcher']
    filter_type  = config.get('filter', 'lowe')
    m_params     = config.get('matcher_params', {})

    if filter_type == 'lowe':
        if matcher_type == 'bf_hamming':
            raw = _bf_hamming_knn(desc_ref, desc_query)
        elif matcher_type == 'bf_l2':
            raw = _bf_l2_knn(desc_ref, desc_query)
        elif matcher_type == 'flann_lsh':
            raw = _flann_lsh_knn(desc_ref, desc_query, m_params)
        elif matcher_type == 'hnsw':
            raw = _hnsw_knn(desc_ref, desc_query, m_params)
        else:
            raise ValueError(f"Unknown matcher: '{matcher_type}'")
        n_raw  = len(raw)
        good   = lowe_ratio_filter(raw, config.get('lowe_ratio', 0.85))

    elif filter_type == 'gms':
        if img_ref_shape is None or img_query_shape is None:
            raise ValueError('img_ref_shape and img_query_shape required for GMS filter')
        if matcher_type == 'bf_hamming':
            raw = _bf_hamming_match(desc_ref, desc_query)
        elif matcher_type == 'bf_l2':
            raw = _bf_l2_match(desc_ref, desc_query)
        elif matcher_type == 'flann_lsh':
            raw = _flann_lsh_match(desc_ref, desc_query, m_params)
        elif matcher_type == 'hnsw':
            raw = _hnsw_match(desc_ref, desc_query, m_params)
        else:
            raise ValueError(f"Unknown matcher: '{matcher_type}'")
        n_raw       = len(raw)
        kp_ref_cv   = _to_cv_keypoints(kp_ref)
        kp_query_cv = _to_cv_keypoints(kp_query)
        good = gms_filter(kp_ref_cv, kp_query_cv, raw,
                          img_ref_shape, img_query_shape,
                          config.get('gms_params', {}))
    else:
        raise ValueError(f"Unknown filter type: '{filter_type}'")

    return good, n_raw, len(good)
