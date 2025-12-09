"""Spatial domain filtering (Module 4)."""
from __future__ import annotations

import cv2
import numpy as np

from utils.helpers import clamp_uint8, ensure_gray


def mean_filter(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Averaging filter."""
    return cv2.blur(img, (ksize, ksize))


def gaussian_filter(img: np.ndarray, ksize: int = 5, sigma: float = 0) -> np.ndarray:
    """Gaussian smoothing."""
    if ksize % 2 == 0:
        ksize += 1
    return cv2.GaussianBlur(img, (ksize, ksize), sigma)


def median_filter(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Median filter for impulse noise."""
    if ksize % 2 == 0:
        ksize += 1
    return cv2.medianBlur(img, ksize)


def min_max_filter(img: np.ndarray, mode: str = "min", ksize: int = 3) -> np.ndarray:
    """Min (erode) or max (dilate) filter."""
    kernel = np.ones((ksize, ksize), np.uint8)
    if mode == "min":
        return cv2.erode(img, kernel)
    return cv2.dilate(img, kernel)


def laplacian_sharpen(img: np.ndarray) -> np.ndarray:
    """Unsharp masking using Laplacian."""
    gray = ensure_gray(img)
    lap = cv2.Laplacian(gray, cv2.CV_16S, ksize=3)
    sharp = gray.astype(np.int16) - lap
    sharp = clamp_uint8(sharp)
    if img.ndim == 3:
        return cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)
    return sharp


def gradient_filters(img: np.ndarray, method: str = "sobel") -> np.ndarray:
    """Compute gradient magnitude using Sobel or Prewitt."""
    gray = ensure_gray(img).astype(np.float32)
    if method == "prewitt":
        kx = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=np.float32)
        ky = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]], dtype=np.float32)
        gx = cv2.filter2D(gray, -1, kx)
        gy = cv2.filter2D(gray, -1, ky)
    else:
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mag = (mag / mag.max()) * 255 if mag.max() != 0 else mag
    result = mag.astype(np.uint8)
    return result


def custom_kernel(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Apply an arbitrary 3x3 kernel."""
    filtered = cv2.filter2D(img, -1, kernel)
    return filtered

