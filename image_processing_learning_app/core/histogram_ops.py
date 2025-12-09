"""Histogram processing (Module 3)."""
from __future__ import annotations

import cv2
import matplotlib.pyplot as plt
import numpy as np

from utils.helpers import ensure_gray


def show_histogram(img: np.ndarray, title: str = "Histogram") -> None:
    """Display histogram and CDF using matplotlib."""
    gray = ensure_gray(img)
    hist, bins = np.histogram(gray.flatten(), 256, [0, 256])
    cdf = hist.cumsum()
    cdf_normalized = cdf * float(hist.max()) / cdf.max()

    plt.figure()
    plt.title(title)
    plt.plot(cdf_normalized, color="b", label="CDF")
    plt.hist(gray.flatten(), 256, [0, 256], color="r", alpha=0.5, label="PDF")
    plt.legend()
    plt.xlim([0, 256])
    plt.xlabel("Intensity")
    plt.ylabel("Count")
    plt.show()


def equalize(img: np.ndarray) -> np.ndarray:
    """Histogram equalization (per channel for color via Y channel)."""
    if img.ndim == 2:
        return cv2.equalizeHist(img)
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def match_histogram(source: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Simple histogram matching for grayscale images."""
    src = ensure_gray(source)
    ref = ensure_gray(reference)
    src_hist, bins = np.histogram(src.flatten(), 256, [0, 256])
    ref_hist, _ = np.histogram(ref.flatten(), 256, [0, 256])

    src_cdf = np.cumsum(src_hist).astype(np.float64)
    src_cdf /= src_cdf[-1]
    ref_cdf = np.cumsum(ref_hist).astype(np.float64)
    ref_cdf /= ref_cdf[-1]

    mapping = np.zeros(256, dtype=np.uint8)
    for i in range(256):
        diff = np.abs(ref_cdf - src_cdf[i])
        mapping[i] = np.argmin(diff)
    matched = mapping[src]
    return matched


def local_histogram(img: np.ndarray, clip_limit: float = 2.0, tile_grid_size: tuple[int, int] = (8, 8)) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalization (CLAHE)."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    if img.ndim == 2:
        return clahe.apply(img)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

