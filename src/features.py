"""Feature extraction: ORB (classic) and XFeat (deep)."""

from __future__ import annotations
from abc import ABC, abstractmethod
import time
import warnings

import numpy as np
import cv2


class FeatureExtractor(ABC):
    """Abstract base class for feature extractors."""

    @abstractmethod
    def extract(
        self, img_gray: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract keypoints and descriptors from a grayscale image.

        Args:
            img_gray: Grayscale image, shape (H, W), dtype uint8.

        Returns:
            Tuple of:
                keypoints:   Shape (N, 2), pixel coordinates (x, y), float32.
                descriptors: Shape (N, D), descriptor vectors.
                scores:      Shape (N,), response/confidence per keypoint.
        """


class ORBExtractor(FeatureExtractor):
    """ORB extractor wrapping cv2.ORB_create.

    Args:
        nfeatures: Maximum number of features to retain.
    """

    def __init__(self, nfeatures: int = 2000) -> None:
        self._orb = cv2.ORB_create(nfeatures=nfeatures)
        self.nfeatures = nfeatures

    def extract(
        self, img_gray: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract ORB keypoints and binary descriptors.

        Args:
            img_gray: Grayscale image, shape (H, W), uint8.

        Returns:
            keypoints:   (N, 2) float32 — pixel (x, y).
            descriptors: (N, 32) uint8  — 256-bit ORB descriptors.
            scores:      (N,) float32   — ORB response values.
        """
        kps, descs = self._orb.detectAndCompute(img_gray, None)
        if descs is None or len(kps) == 0:
            return (np.zeros((0, 2), np.float32),
                    np.zeros((0, 32), np.uint8),
                    np.zeros((0,), np.float32))
        pts    = np.array([k.pt for k in kps], dtype=np.float32)
        scores = np.array([k.response for k in kps], dtype=np.float32)
        return pts, descs, scores


class XFeatExtractor(FeatureExtractor):
    """XFeat (deep features). Descriptores L2-normalized de 64 floats.

    Modelo oficial: https://github.com/verlab/accelerated_features
    Entry point en torch hub: 'XFeat' (case-sensitive).

    Args:
        top_k: máximo número de keypoints a extraer (default 2000)
    """

    def __init__(self, top_k: int = 2000) -> None:
        try:
            import torch
            # IMPORTANTE: el entry point es 'XFeat', no 'xfeat'
            self.model = torch.hub.load(
                'verlab/accelerated_features',
                'XFeat',
                pretrained=True,
                top_k=top_k,
            )
            self.model.eval()
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
            self.model = self.model.to(self.device)
            self.top_k = top_k
        except Exception as e:
            raise RuntimeError(f"No se pudo cargar XFeat: {e}")

    def extract(
        self, img: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extrae keypoints, descriptors y scores con XFeat.

        Args:
            img: numpy array. Si es grayscale, se replica a 3 canales.
                 XFeat espera RGB.

        Returns:
            keypoints:   (N, 2) float32, coords (x, y) en pixels
            descriptors: (N, 64) float32 L2-normalized
            scores:      (N,) float32
        """
        import torch

        # XFeat espera 3 canales. Si la imagen es grayscale, replicamos.
        if len(img.shape) == 2:
            img_3ch = np.stack([img, img, img], axis=-1)
        elif img.shape[2] == 1:
            img_3ch = np.concatenate([img, img, img], axis=-1)
        else:
            # BGR de OpenCV → RGB
            img_3ch = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Tensor (1, 3, H, W) en rango [0, 255] — XFeat normaliza internamente
        img_t = torch.from_numpy(img_3ch).permute(2, 0, 1).unsqueeze(0).float()
        img_t = img_t.to(self.device)

        with torch.no_grad():
            output_list = self.model.detectAndCompute(img_t, top_k=self.top_k)
            output = output_list[0]

        kps    = output['keypoints'].cpu().numpy().astype(np.float32)
        descs  = output['descriptors'].cpu().numpy().astype(np.float32)
        scores = output['scores'].cpu().numpy().astype(np.float32)

        return kps, descs, scores
