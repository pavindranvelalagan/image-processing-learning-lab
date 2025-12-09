"""General helper utilities used across modules."""
from __future__ import annotations

import numpy as np


def ensure_gray(img: np.ndarray) -> np.ndarray:
    """Convert BGR image to grayscale if needed."""
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:  # drop alpha
        img = img[:, :, :3]
    return np.round(0.114 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.299 * img[:, :, 2]).astype(np.uint8)


def normalize_uint8(img: np.ndarray) -> np.ndarray:
    """Normalize arbitrary array to uint8 for display."""
    img_float = img.astype(np.float32)
    img_float -= img_float.min()
    if img_float.max() > 0:
        img_float /= img_float.max()
    img_float *= 255.0
    return img_float.astype(np.uint8)


def clamp_uint8(img: np.ndarray) -> np.ndarray:
    """Clamp values to [0, 255] and cast to uint8."""
    return np.clip(img, 0, 255).astype(np.uint8)


def to_rgb(img: np.ndarray) -> np.ndarray:
    """Convert BGR (OpenCV) or grayscale to RGB."""
    if img.ndim == 2:
        return np.stack([img] * 3, axis=-1)
    return img[:, :, ::-1]

