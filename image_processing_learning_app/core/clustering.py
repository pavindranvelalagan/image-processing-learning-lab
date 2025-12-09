"""K-Means clustering demonstrations (Module 6)."""
from __future__ import annotations

import cv2
import numpy as np

from utils.helpers import ensure_gray


def kmeans_image(img: np.ndarray, k: int = 3) -> np.ndarray:
    """Cluster pixels in color space and map each cluster to its centroid."""
    data = img.reshape((-1, img.shape[-1])).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(data, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    centers = centers.astype(np.uint8)
    segmented = centers[labels.flatten()]
    return segmented.reshape(img.shape)


def kmeans_feature_space(img: np.ndarray, k: int = 3) -> np.ndarray:
    """Cluster pixels using position + intensity features."""
    gray = ensure_gray(img)
    h, w = gray.shape
    X, Y = np.meshgrid(np.arange(w), np.arange(h))
    features = np.stack((gray.flatten(), X.flatten(), Y.flatten()), axis=1).astype(np.float32)
    features[:, 1:] /= max(h, w)  # normalize positions

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1.0)
    _, labels, centers = cv2.kmeans(features, k, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
    labels = labels.flatten()
    centers = centers[:, 0]  # use intensity centroid for visualization
    output = centers[labels]
    output_img = output.reshape(h, w)
    return cv2.normalize(output_img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

