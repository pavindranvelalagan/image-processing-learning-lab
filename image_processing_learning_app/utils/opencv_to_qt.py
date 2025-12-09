"""Helpers for converting OpenCV images to Qt pixmaps."""
from __future__ import annotations

import numpy as np
from PyQt5 import QtGui

from utils.helpers import to_rgb


def cvimg_to_qt(img: np.ndarray) -> QtGui.QPixmap:
    """Convert a BGR or grayscale numpy image to QPixmap."""
    rgb = np.ascontiguousarray(to_rgb(img))
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    # QImage expects bytes/sip.voidptr; use tobytes() to avoid memoryview issues.
    buffer = rgb.tobytes()
    qimg = QtGui.QImage(buffer, w, h, bytes_per_line, QtGui.QImage.Format_RGB888)
    return QtGui.QPixmap.fromImage(qimg)
