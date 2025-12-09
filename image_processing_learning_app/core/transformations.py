"""Basic geometric operations (Module 1)."""
from __future__ import annotations

import cv2
import numpy as np


def to_grayscale(img: np.ndarray) -> np.ndarray:
    """Convert BGR/RGB/gray image to grayscale."""
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def crop(img: np.ndarray, x: int, y: int, w: int, h: int) -> np.ndarray:
    """Return cropped region."""
    return img[y : y + h, x : x + w].copy()


def resize(img: np.ndarray, size: tuple[int, int], method: str = "nearest") -> np.ndarray:
    """Resize using specified interpolation."""
    inter_map = {
        "nearest": cv2.INTER_NEAREST,
        "bilinear": cv2.INTER_LINEAR,
        "bicubic": cv2.INTER_CUBIC,
    }
    interpolation = inter_map.get(method, cv2.INTER_LINEAR)
    return cv2.resize(img, size, interpolation=interpolation)


def rotate(img: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate around the center while keeping the original canvas size."""
    h, w = img.shape[:2]
    center = (w / 2, h / 2)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(img, matrix, (w, h))


def flip(img: np.ndarray, mode: str) -> np.ndarray:
    """Flip horizontally, vertically, or both."""
    flip_map = {"horizontal": 1, "vertical": 0, "both": -1}
    return cv2.flip(img, flip_map.get(mode, 1))


def translate(img: np.ndarray, tx: int, ty: int) -> np.ndarray:
    """Translate the image by (tx, ty) pixels."""
    h, w = img.shape[:2]
    m = np.float32([[1, 0, tx], [0, 1, ty]])
    return cv2.warpAffine(img, m, (w, h))

