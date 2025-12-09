"""Reusable widget to display original and processed images side by side."""
from typing import Optional, Tuple

import numpy as np
from PyQt5 import QtWidgets, QtCore, QtGui

from utils.opencv_to_qt import cvimg_to_qt


class ImageViewer(QtWidgets.QWidget):
    """Shows original and processed images with equal fixed areas and zoom bars."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        # Image labels inside scroll areas (fixed area, scrollable on zoom)
        self._original_label = QtWidgets.QLabel("Load an image to begin")
        self._processed_label = QtWidgets.QLabel("Processed output")
        for lbl in (self._original_label, self._processed_label):
            lbl.setAlignment(QtCore.Qt.AlignCenter)
            lbl.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
            lbl.setScaledContents(False)

        self._orig_scroll = QtWidgets.QScrollArea()
        self._orig_scroll.setWidget(self._original_label)
        self._orig_scroll.setWidgetResizable(True)

        self._proc_scroll = QtWidgets.QScrollArea()
        self._proc_scroll.setWidget(self._processed_label)
        self._proc_scroll.setWidgetResizable(True)

        # Zoom sliders (lower right)
        self._orig_zoom_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self._orig_zoom_slider.setRange(10, 400)
        self._orig_zoom_slider.setValue(100)
        self._orig_zoom_slider.setSingleStep(5)
        self._orig_zoom_slider.valueChanged.connect(lambda _=None: self._refresh_labels())

        self._proc_zoom_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self._proc_zoom_slider.setRange(10, 400)
        self._proc_zoom_slider.setValue(100)
        self._proc_zoom_slider.setSingleStep(5)
        self._proc_zoom_slider.valueChanged.connect(lambda _=None: self._refresh_labels())

        # Stored pixmaps and arrays
        self._original = None  # type: Optional[np.ndarray]
        self._processed = None  # type: Optional[np.ndarray]
        self._original_pixmap = None  # type: Optional[QtGui.QPixmap]
        self._processed_pixmap = None  # type: Optional[QtGui.QPixmap]

        # Layout: equal halves for scroll areas, bottom bar right-aligned
        h_layout = QtWidgets.QHBoxLayout()
        h_layout.addWidget(self._orig_scroll, 1)
        h_layout.addWidget(self._proc_scroll, 1)

        zoom_layout = QtWidgets.QHBoxLayout()
        zoom_layout.addStretch()
        zoom_layout.addWidget(QtWidgets.QLabel("Zoom Original (%)"))
        zoom_layout.addWidget(self._orig_zoom_slider)
        zoom_layout.addSpacing(12)
        zoom_layout.addWidget(QtWidgets.QLabel("Zoom Processed (%)"))
        zoom_layout.addWidget(self._proc_zoom_slider)

        main_layout = QtWidgets.QVBoxLayout()
        main_layout.addLayout(h_layout)
        main_layout.addLayout(zoom_layout)
        self.setLayout(main_layout)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        """Rescale pixmaps on container resize while keeping aspect ratio."""
        self._refresh_labels()
        super().resizeEvent(event)

    def set_images(
        self, original: Optional[np.ndarray], processed: Optional[np.ndarray]
    ) -> None:
        """Update the displayed images."""
        self._original = original
        self._processed = processed
        self._original_pixmap = cvimg_to_qt(original) if original is not None else None
        self._processed_pixmap = cvimg_to_qt(processed) if processed is not None else None
        self._refresh_labels()

    def get_images(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Return the currently displayed images."""
        return self._original, self._processed

    # ---------------------- internal helpers ----------------------
    def _refresh_labels(self) -> None:
        self._set_label_pixmap(
            self._original_label,
            self._original_pixmap,
            self._orig_zoom_slider.value() / 100.0,
            self._orig_scroll,
            "Load an image to begin",
        )
        self._set_label_pixmap(
            self._processed_label,
            self._processed_pixmap,
            self._proc_zoom_slider.value() / 100.0,
            self._proc_scroll,
            "Processed output",
        )

    def _set_label_pixmap(
        self,
        label: QtWidgets.QLabel,
        pix: Optional[QtGui.QPixmap],
        zoom_factor: float,
        scroll: QtWidgets.QScrollArea,
        placeholder: str,
    ) -> None:
        if pix is None:
            label.setText(placeholder)
            label.setPixmap(QtGui.QPixmap())
            label.adjustSize()
            return
        viewport_size = scroll.viewport().size()
        if viewport_size.width() == 0 or viewport_size.height() == 0:
            target = pix.size()
        else:
            fit_factor = min(
                viewport_size.width() / pix.width(),
                viewport_size.height() / pix.height(),
                1.0,
            )
            scale = max(0.01, fit_factor * zoom_factor)
            target = QtCore.QSize(
                max(1, int(pix.width() * scale)),
                max(1, int(pix.height() * scale)),
            )
        scaled = pix.scaled(target, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
        label.setPixmap(scaled)
        label.setText("")
        label.resize(scaled.size())
        label.setMinimumSize(scaled.size())
