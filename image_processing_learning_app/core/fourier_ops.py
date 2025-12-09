"""Fourier transform utilities (Module 8)."""
from __future__ import annotations

import numpy as np

from utils.helpers import normalize_uint8

_last_fft = None  # type: np.ndarray


def _compute_fft(gray: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(np.fft.fft2(gray))


def fft_spectrum(img: np.ndarray) -> np.ndarray:
    """Compute and return log magnitude spectrum."""
    global _last_fft
    if img.ndim == 3:
        gray = np.round(0.114 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.299 * img[:, :, 2])
    else:
        gray = img.copy()
    fshift = _compute_fft(gray)
    _last_fft = fshift
    magnitude = np.log(1 + np.abs(fshift))
    return normalize_uint8(magnitude)


def _make_filter(shape, filter_type: str, mode: str, cutoff: float, order: int = 2) -> np.ndarray:
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    U, V = np.meshgrid(np.arange(cols), np.arange(rows))
    D = np.sqrt((U - ccol) ** 2 + (V - crow) ** 2)
    H = np.ones_like(D, dtype=np.float32)
    if filter_type == "ideal":
        if mode == "lpf":
            H = (D <= cutoff).astype(np.float32)
        else:
            H = (D > cutoff).astype(np.float32)
    elif filter_type == "gaussian":
        H = np.exp(-(D**2) / (2 * (cutoff**2)))
        if mode == "hpf":
            H = 1 - H
    elif filter_type == "butterworth":
        H = 1 / (1 + (D / cutoff) ** (2 * order))
        if mode == "hpf":
            H = 1 - H
    return H


def apply_frequency_filter(
    img: np.ndarray, filter_type: str = "ideal", mode: str = "lpf", cutoff: float = 20.0, order: int = 2
) -> np.ndarray:
    """Apply a frequency filter and return reconstructed spatial image."""
    global _last_fft
    if img.ndim == 3:
        gray = np.round(0.114 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.299 * img[:, :, 2])
    else:
        gray = img.copy()
    fshift = _compute_fft(gray)
    H = _make_filter(gray.shape, filter_type, mode, cutoff, order)
    filtered_shift = fshift * H
    _last_fft = filtered_shift
    f_ishift = np.fft.ifftshift(filtered_shift)
    img_back = np.fft.ifft2(f_ishift)
    img_back = np.abs(img_back)
    return normalize_uint8(img_back)


def inverse_fft(filtered_shift: np.ndarray | None = None) -> np.ndarray:
    """Invert the stored or provided FFT to spatial domain."""
    global _last_fft
    spectrum = filtered_shift if filtered_shift is not None else _last_fft
    if spectrum is None:
        raise ValueError("No FFT available for inversion.")
    f_ishift = np.fft.ifftshift(spectrum)
    img_back = np.fft.ifft2(f_ishift)
    img_back = np.abs(img_back)
    return normalize_uint8(img_back)

