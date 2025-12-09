"""Segmentation utilities (Module 5)."""
from __future__ import annotations

import cv2
import numpy as np

from utils.helpers import ensure_gray


def manual_threshold(img: np.ndarray, thresh: int) -> np.ndarray:
    """Apply a fixed threshold."""
    gray = ensure_gray(img)
    _, binary = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
    return binary


def otsu_threshold(img: np.ndarray) -> np.ndarray:
    """Otsu's automatic threshold."""
    gray = ensure_gray(img)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def edge_detection(img: np.ndarray, method: str = "sobel") -> np.ndarray:
    """Edge detection using several classical operators."""
    gray = ensure_gray(img).astype(np.float32)
    if method == "prewitt":
        kx = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=np.float32)
        ky = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]], dtype=np.float32)
    elif method == "roberts":
        kx = np.array([[1, 0], [0, -1]], dtype=np.float32)
        ky = np.array([[0, 1], [-1, 0]], dtype=np.float32)
    elif method == "laplacian":
        lap = cv2.Laplacian(gray, cv2.CV_32F)
        return np.clip(np.abs(lap), 0, 255).astype(np.uint8)
    else:  # sobel default
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        return np.clip((mag / mag.max()) * 255 if mag.max() != 0 else mag, 0, 255).astype(np.uint8)

    gx = cv2.filter2D(gray, -1, kx)
    gy = cv2.filter2D(gray, -1, ky)
    mag = cv2.magnitude(gx, gy)
    return np.clip((mag / mag.max()) * 255 if mag.max() != 0 else mag, 0, 255).astype(np.uint8)


def region_growing(img: np.ndarray, seed: tuple[int, int], tolerance: int = 10) -> np.ndarray:
    """Simple region growing using intensity similarity."""
    gray = ensure_gray(img)
    h, w = gray.shape
    mask = np.zeros_like(gray, dtype=np.uint8)
    visited = np.zeros_like(gray, dtype=bool)
    sx, sy = seed
    target_val = int(gray[sy, sx])
    stack = [(sx, sy)]
    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)]
    while stack:
        x, y = stack.pop()
        if x < 0 or x >= w or y < 0 or y >= h or visited[y, x]:
            continue
        visited[y, x] = True
        if abs(int(gray[y, x]) - target_val) <= tolerance:
            mask[y, x] = 255
            for dx, dy in offsets:
                stack.append((x + dx, y + dy))
    return mask


def split_and_merge(img: np.ndarray, variance_threshold: float = 500.0) -> np.ndarray:
    """Very simple quad-tree split and merge on grayscale variance."""
    gray = ensure_gray(img)
    h, w = gray.shape

    def split(block: np.ndarray) -> np.ndarray:
        if block.size == 0:
            return block
        if block.var() < variance_threshold or min(block.shape) <= 2:
            return np.full_like(block, int(block.mean()))
        h2, w2 = block.shape[0] // 2, block.shape[1] // 2
        tl = split(block[:h2, :w2])
        tr = split(block[:h2, w2:])
        bl = split(block[h2:, :w2])
        br = split(block[h2:, w2:])
        top = np.hstack((tl, tr))
        bottom = np.hstack((bl, br))
        return np.vstack((top, bottom))

    processed = split(gray)
    return processed.astype(np.uint8)
