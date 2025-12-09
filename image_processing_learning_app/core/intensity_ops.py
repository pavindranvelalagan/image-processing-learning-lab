"""Intensity transformations (Module 2)."""
from __future__ import annotations

import cv2
import numpy as np

from utils.helpers import clamp_uint8, ensure_gray


def negative(img: np.ndarray) -> np.ndarray:
    """Compute image negative."""
    return 255 - img


def adjust_brightness(img: np.ndarray, offset: int) -> np.ndarray:
    """Add constant offset to all pixels."""
    return clamp_uint8(img.astype(np.int16) + offset)


def contrast_stretch(img: np.ndarray, low_percentile: float, high_percentile: float) -> np.ndarray:
    """Linear stretch between chosen percentiles."""
    gray = ensure_gray(img)
    low = np.percentile(gray, low_percentile)
    high = np.percentile(gray, high_percentile)
    stretched = (gray - low) * (255.0 / max(high - low, 1))
    stretched = np.clip(stretched, 0, 255)
    return stretched.astype(np.uint8)


def log_transform(img: np.ndarray) -> np.ndarray:
    """Logarithmic mapping to enhance dark regions."""
    gray = ensure_gray(img).astype(np.float32)
    c = 255.0 / np.log(1 + np.max(gray))
    result = c * np.log(1 + gray)
    return result.astype(np.uint8)


def gamma_correction(img: np.ndarray, gamma: float) -> np.ndarray:
    """Power-law correction."""
    normalized = img.astype(np.float32) / 255.0
    corrected = np.power(normalized, gamma)
    return (corrected * 255).astype(np.uint8)


def bit_plane_slice(img: np.ndarray, bit: int) -> np.ndarray:
    """Extract a specific bit-plane (0 = LSB)."""
    gray = ensure_gray(img)
    mask = 1 << bit
    plane = (gray & mask) >> bit
    return (plane * 255).astype(np.uint8)

