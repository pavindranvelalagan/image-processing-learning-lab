"""Main window for the CO543 Image Processing Learning application."""
from __future__ import annotations

import os
from typing import Callable, Dict, Optional

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from core import (
    clustering,
    cnn_module,
    fourier_ops,
    histogram_ops,
    image_loader,
    intensity_ops,
    segmentation,
    spatial_filters,
    transformations,
)
from ui.control_panel import ControlPanel
from ui.image_viewer import ImageViewer
from ui.learn_panel import LearnPanel
from utils.helpers import ensure_gray, normalize_uint8


class MainWindow(QtWidgets.QMainWindow):
    """Main application window orchestrating UI, processing, and learning text."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("CO543 Image Processing Learning Lab")
        self.resize(1400, 900)
        self._original: Optional[np.ndarray] = None
        self._processed: Optional[np.ndarray] = None

        self.viewer = ImageViewer()
        self.learn_panel = LearnPanel()
        self.operation_tree = self._build_operation_tree()
        self.control_panel = ControlPanel()

        self._setup_layout()
        self._create_menus()
        self._connect_signals()
        self._load_styles()

    # ---------------------- UI wiring ----------------------
    def _setup_layout(self) -> None:
        splitter = QtWidgets.QSplitter()
        splitter.setOrientation(QtCore.Qt.Horizontal)
        splitter.setSizes([200, 800, 400])
        splitter.addWidget(self.operation_tree)

        center_container = QtWidgets.QWidget()
        center_layout = QtWidgets.QVBoxLayout()
        center_layout.addWidget(self.control_panel)
        center_layout.addWidget(self.viewer)
        center_container.setLayout(center_layout)
        splitter.addWidget(center_container)

        splitter.addWidget(self.learn_panel)
        self.setCentralWidget(splitter)

    def _load_styles(self) -> None:
        """Load the QSS theme if available."""
        qss_path = os.path.join(os.path.dirname(__file__), "styles.qss")
        if os.path.exists(qss_path):
            with open(qss_path, "r", encoding="utf-8") as f:
                self.setStyleSheet(f.read())

    def _create_menus(self) -> None:
        menubar = self.menuBar()
        file_menu = menubar.addMenu("&File")
        load_action = QtWidgets.QAction("Load Image", self)
        save_action = QtWidgets.QAction("Save Processed", self)
        exit_action = QtWidgets.QAction("Exit", self)
        load_action.triggered.connect(self._load_image)
        save_action.triggered.connect(self._save_processed)
        exit_action.triggered.connect(self.close)
        file_menu.addActions([load_action, save_action, exit_action])

        edit_menu = menubar.addMenu("&Edit")
        reset_action = QtWidgets.QAction("Reset Processed", self)
        reset_action.triggered.connect(self._reset_processed)
        edit_menu.addAction(reset_action)

        help_menu = menubar.addMenu("&Help")
        about_action = QtWidgets.QAction("About", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    def _connect_signals(self) -> None:
        self.operation_tree.itemClicked.connect(self._on_operation_selected)

    # ---------------------- Operation tree ----------------------
    def _build_operation_tree(self) -> QtWidgets.QTreeWidget:
        tree = QtWidgets.QTreeWidget()
        tree.setHeaderLabel("CO543 Modules")
        modules = {
            "Module 1: Basic Ops": [
                ("Convert to Grayscale", "grayscale"),
                ("Crop", "crop"),
                ("Resize", "resize"),
                ("Rotate", "rotate"),
                ("Flip", "flip"),
                ("Translate", "translate"),
                ("Interpolation Demo", "interpolate"),
            ],
            "Module 2: Intensity": [
                ("Negative", "negative"),
                ("Brightness", "brightness"),
                ("Contrast Stretch", "contrast"),
                ("Log Transform", "log"),
                ("Gamma Correction", "gamma"),
                ("Bit-plane Slicing", "bitplane"),
            ],
            "Module 3: Histogram": [
                ("Show Histogram", "histogram"),
                ("Equalization", "hist_eq"),
                ("Histogram Matching", "hist_match"),
                ("Local Histogram (CLAHE)", "hist_local"),
            ],
            "Module 4: Spatial Filtering": [
                ("Mean Filter", "mean"),
                ("Gaussian Filter", "gaussian"),
                ("Median Filter", "median"),
                ("Min/Max Filter", "minmax"),
                ("Laplacian Sharpen", "laplacian"),
                ("Gradients (Sobel/Prewitt)", "gradients"),
                ("Custom 3x3 Kernel", "custom_kernel"),
            ],
            "Module 5: Segmentation": [
                ("Manual Threshold", "manual_thresh"),
                ("Otsu Threshold", "otsu"),
                ("Edges (Sobel/Prewitt/Roberts/Laplacian)", "edges"),
                ("Region Growing", "region_grow"),
                ("Region Split/Merge", "split_merge"),
            ],
            "Module 6: K-Means": [
                ("K-Means Pixels", "kmeans_pixels"),
                ("K-Means Feature Space", "kmeans_feature"),
            ],
            "Module 7: ANN/CNN": [
                ("Train Simple ANN (MNIST)", "ann_train"),
                ("Train Simple CNN (MNIST)", "cnn_train"),
                ("Visualize Kernels", "cnn_kernels"),
                ("Visualize Feature Maps", "cnn_features"),
            ],
            "Module 8: Fourier": [
                ("FFT Spectrum", "fft"),
                ("Ideal LPF/HPF", "ideal_filter"),
                ("Gaussian LPF/HPF", "gauss_filter"),
                ("Butterworth LPF/HPF", "butter_filter"),
                ("Inverse FFT", "ifft"),
            ],
        }
        for module, ops in modules.items():
            parent = QtWidgets.QTreeWidgetItem([module])
            for label, key in ops:
                child = QtWidgets.QTreeWidgetItem([label])
                child.setData(0, QtCore.Qt.UserRole, key)
                parent.addChild(child)
            tree.addTopLevelItem(parent)
        tree.expandAll()
        tree.setMaximumWidth(260)
        return tree

    # ---------------------- File actions ----------------------
    def _load_image(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select image", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif)"
        )
        if path:
            img = image_loader.load_image(path)
            if img is not None:
                self._original = img
                self._processed = None
                self.viewer.set_images(self._original, self._processed)

    def _save_processed(self) -> None:
        if self._processed is None:
            QtWidgets.QMessageBox.information(self, "Nothing to save", "Run an operation first.")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save image", "", "PNG (*.png);;JPEG (*.jpg)"
        )
        if path:
            cv2.imwrite(path, self._processed)

    def _reset_processed(self) -> None:
        self._processed = None
        self.viewer.set_images(self._original, None)

    def _show_about(self) -> None:
        QtWidgets.QMessageBox.information(
            self,
            "About",
            "CO543 Image Processing Learning Lab\nBuilt with PyQt5, OpenCV, NumPy, Matplotlib.",
        )

    # ---------------------- Operation handling ----------------------
    def _on_operation_selected(self, item: QtWidgets.QTreeWidgetItem) -> None:
        op_key = item.data(0, QtCore.Qt.UserRole)
        if op_key is None:
            return
        self._run_operation(op_key)
        self.learn_panel.show_topic(op_key)

    def _require_image(self) -> bool:
        if self._original is None:
            QtWidgets.QMessageBox.warning(self, "Load image", "Please load an image first.")
            return False
        return True

    def _run_operation(self, op_key: str) -> None:
        # first try parameterized operations that use the control bar
        if self._configure_parameterized(op_key):
            return
        # fall back to click-and-run operations
        handlers: Dict[str, Callable[[], None]] = {
            "grayscale": self._op_grayscale,
            "negative": self._op_negative,
            "log": self._op_log,
            "histogram": self._op_histogram,
            "hist_eq": self._op_hist_eq,
            "hist_match": self._op_hist_match,
            "custom_kernel": self._op_custom_kernel,
            "otsu": self._op_otsu,
            "region_grow": self._op_region_grow,
            "split_merge": self._op_split_merge,
            "ann_train": self._op_ann_train,
            "cnn_train": self._op_cnn_train,
            "cnn_kernels": self._op_cnn_kernels,
            "cnn_features": self._op_cnn_features,
            "fft": self._op_fft,
            "ifft": self._op_ifft,
        }
        handler = handlers.get(op_key)
        if handler:
            self.control_panel.clear()
            handler()

    # ---------------------- Module 1 ----------------------
    def _op_grayscale(self) -> None:
        if not self._require_image():
            return
        self._processed = transformations.to_grayscale(self._original)
        self.viewer.set_images(self._original, self._processed)

    def _op_crop(self) -> None:
        if not self._require_image():
            return
        h, w = self._original.shape[:2]
        x, ok1 = QtWidgets.QInputDialog.getInt(self, "Crop", "Start X:", value=0, min=0, max=w - 1)
        if not ok1:
            return
        y, ok2 = QtWidgets.QInputDialog.getInt(self, "Crop", "Start Y:", value=0, min=0, max=h - 1)
        if not ok2:
            return
        width, ok3 = QtWidgets.QInputDialog.getInt(self, "Crop", "Width:", value=w // 2, min=1, max=w - x)
        if not ok3:
            return
        height, ok4 = QtWidgets.QInputDialog.getInt(self, "Crop", "Height:", value=h // 2, min=1, max=h - y)
        if not ok4:
            return
        self._processed = transformations.crop(self._original, x, y, width, height)
        self.viewer.set_images(self._original, self._processed)

    def _op_resize(self) -> None:
        if not self._require_image():
            return
        h, w = self._original.shape[:2]
        new_w, ok1 = QtWidgets.QInputDialog.getInt(self, "Resize", "New width:", value=w // 2, min=1)
        if not ok1:
            return
        new_h, ok2 = QtWidgets.QInputDialog.getInt(self, "Resize", "New height:", value=h // 2, min=1)
        if not ok2:
            return
        method, ok3 = QtWidgets.QInputDialog.getItem(
            self, "Interpolation", "Method:", ["nearest", "bilinear", "bicubic"], 0, False
        )
        if not ok3:
            return
        self._processed = transformations.resize(self._original, (new_w, new_h), method)
        self.viewer.set_images(self._original, self._processed)

    def _op_rotate(self) -> None:
        if not self._require_image():
            return
        angle, ok = QtWidgets.QInputDialog.getDouble(self, "Rotate", "Angle (degrees):", value=30.0)
        if not ok:
            return
        self._processed = transformations.rotate(self._original, angle)
        self.viewer.set_images(self._original, self._processed)

    def _op_flip(self) -> None:
        if not self._require_image():
            return
        axis, ok = QtWidgets.QInputDialog.getItem(self, "Flip", "Axis:", ["horizontal", "vertical", "both"], 0, False)
        if not ok:
            return
        self._processed = transformations.flip(self._original, axis)
        self.viewer.set_images(self._original, self._processed)

    def _op_translate(self) -> None:
        if not self._require_image():
            return
        tx, ok1 = QtWidgets.QInputDialog.getInt(self, "Translate", "Shift X (px):", value=20)
        if not ok1:
            return
        ty, ok2 = QtWidgets.QInputDialog.getInt(self, "Translate", "Shift Y (px):", value=20)
        if not ok2:
            return
        self._processed = transformations.translate(self._original, tx, ty)
        self.viewer.set_images(self._original, self._processed)

    def _op_interpolate(self) -> None:
        if not self._require_image():
            return
        scale, ok1 = QtWidgets.QInputDialog.getDouble(self, "Interpolation", "Scale factor:", value=1.5, min=0.1)
        if not ok1:
            return
        method, ok2 = QtWidgets.QInputDialog.getItem(
            self, "Interpolation", "Method:", ["nearest", "bilinear", "bicubic"], 1, False
        )
        if not ok2:
            return
        h, w = self._original.shape[:2]
        new_size = (int(w * scale), int(h * scale))
        self._processed = transformations.resize(self._original, new_size, method)
        self.viewer.set_images(self._original, self._processed)

    # ---------------------- Module 2 ----------------------
    def _op_negative(self) -> None:
        if not self._require_image():
            return
        self._processed = intensity_ops.negative(self._original)
        self.viewer.set_images(self._original, self._processed)

    def _op_brightness(self) -> None:
        if not self._require_image():
            return
        delta, ok = QtWidgets.QInputDialog.getInt(self, "Brightness", "Offset (-255..255):", value=30, min=-255, max=255)
        if not ok:
            return
        self._processed = intensity_ops.adjust_brightness(self._original, delta)
        self.viewer.set_images(self._original, self._processed)

    def _op_contrast(self) -> None:
        if not self._require_image():
            return
        min_val, ok1 = QtWidgets.QInputDialog.getInt(self, "Contrast Stretch", "Low percentile (0-100):", value=2, min=0, max=100)
        if not ok1:
            return
        max_val, ok2 = QtWidgets.QInputDialog.getInt(self, "Contrast Stretch", "High percentile (0-100):", value=98, min=0, max=100)
        if not ok2:
            return
        self._processed = intensity_ops.contrast_stretch(self._original, min_val, max_val)
        self.viewer.set_images(self._original, self._processed)

    def _op_log(self) -> None:
        if not self._require_image():
            return
        self._processed = intensity_ops.log_transform(self._original)
        self.viewer.set_images(self._original, self._processed)

    def _op_gamma(self) -> None:
        if not self._require_image():
            return
        gamma, ok = QtWidgets.QInputDialog.getDouble(self, "Gamma", "Gamma (>0):", value=1.5, min=0.01)
        if not ok:
            return
        self._processed = intensity_ops.gamma_correction(self._original, gamma)
        self.viewer.set_images(self._original, self._processed)

    def _op_bitplane(self) -> None:
        if not self._require_image():
            return
        bit, ok = QtWidgets.QInputDialog.getInt(self, "Bit-plane", "Bit (0-7):", value=7, min=0, max=7)
        if not ok:
            return
        self._processed = intensity_ops.bit_plane_slice(self._original, bit)
        self.viewer.set_images(self._original, self._processed)

    # ---------------------- Module 3 ----------------------
    def _op_histogram(self) -> None:
        if not self._require_image():
            return
        histogram_ops.show_histogram(self._original, title="Histogram")

    def _op_hist_eq(self) -> None:
        if not self._require_image():
            return
        self._processed = histogram_ops.equalize(self._original)
        self.viewer.set_images(self._original, self._processed)

    def _op_hist_match(self) -> None:
        if not self._require_image():
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select reference image", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif)"
        )
        if not path:
            return
        reference = image_loader.load_image(path)
        self._processed = histogram_ops.match_histogram(self._original, reference)
        self.viewer.set_images(self._original, self._processed)

    def _op_hist_local(self) -> None:
        if not self._require_image():
            return
        clip, ok = QtWidgets.QInputDialog.getDouble(self, "CLAHE", "Clip Limit:", value=2.0, min=0.1)
        if not ok:
            return
        self._processed = histogram_ops.local_histogram(self._original, clip_limit=clip)
        self.viewer.set_images(self._original, self._processed)

    # ---------------------- Module 4 ----------------------
    def _op_mean(self) -> None:
        if not self._require_image():
            return
        k, ok = QtWidgets.QInputDialog.getInt(self, "Mean Filter", "Kernel size (odd):", value=3, min=1)
        if not ok:
            return
        self._processed = spatial_filters.mean_filter(self._original, k)
        self.viewer.set_images(self._original, self._processed)

    def _op_gaussian(self) -> None:
        if not self._require_image():
            return
        k, ok = QtWidgets.QInputDialog.getInt(self, "Gaussian Filter", "Kernel size (odd):", value=5, min=1)
        if not ok:
            return
        self._processed = spatial_filters.gaussian_filter(self._original, k)
        self.viewer.set_images(self._original, self._processed)

    def _op_median(self) -> None:
        if not self._require_image():
            return
        k, ok = QtWidgets.QInputDialog.getInt(self, "Median Filter", "Kernel size (odd):", value=3, min=1)
        if not ok:
            return
        self._processed = spatial_filters.median_filter(self._original, k)
        self.viewer.set_images(self._original, self._processed)

    def _op_minmax(self) -> None:
        if not self._require_image():
            return
        choice, ok = QtWidgets.QInputDialog.getItem(self, "Min/Max", "Type:", ["min", "max"], 0, False)
        if not ok:
            return
        self._processed = spatial_filters.min_max_filter(self._original, choice)
        self.viewer.set_images(self._original, self._processed)

    def _op_laplacian(self) -> None:
        if not self._require_image():
            return
        self._processed = spatial_filters.laplacian_sharpen(self._original)
        self.viewer.set_images(self._original, self._processed)

    def _op_gradients(self) -> None:
        if not self._require_image():
            return
        method, ok = QtWidgets.QInputDialog.getItem(self, "Gradients", "Operator:", ["sobel", "prewitt"], 0, False)
        if not ok:
            return
        self._processed = spatial_filters.gradient_filters(self._original, method)
        self.viewer.set_images(self._original, self._processed)

    def _op_custom_kernel(self) -> None:
        if not self._require_image():
            return
        text, ok = QtWidgets.QInputDialog.getMultiLineText(
            self,
            "Custom Kernel",
            "Enter 3x3 kernel values separated by spaces (rows on new lines):",
            "0 -1 0\n-1 5 -1\n0 -1 0",
        )
        if not ok:
            return
        try:
            rows = [list(map(float, line.split())) for line in text.strip().splitlines()]
            kernel = np.array(rows, dtype=np.float32)
            if kernel.shape != (3, 3):
                raise ValueError
        except Exception:
            QtWidgets.QMessageBox.warning(self, "Kernel error", "Please enter a valid 3x3 kernel.")
            return
        self._processed = spatial_filters.custom_kernel(self._original, kernel)
        self.viewer.set_images(self._original, self._processed)

    # ---------------------- Module 5 ----------------------
    def _op_manual_thresh(self) -> None:
        if not self._require_image():
            return
        thresh, ok = QtWidgets.QInputDialog.getInt(self, "Threshold", "Value (0-255):", value=128, min=0, max=255)
        if not ok:
            return
        self._processed = segmentation.manual_threshold(self._original, thresh)
        self.viewer.set_images(self._original, self._processed)

    def _op_otsu(self) -> None:
        if not self._require_image():
            return
        self._processed = segmentation.otsu_threshold(self._original)
        self.viewer.set_images(self._original, self._processed)

    def _op_edges(self) -> None:
        if not self._require_image():
            return
        method, ok = QtWidgets.QInputDialog.getItem(
            self, "Edge Detection", "Operator:", ["sobel", "prewitt", "roberts", "laplacian"], 0, False
        )
        if not ok:
            return
        self._processed = segmentation.edge_detection(self._original, method)
        self.viewer.set_images(self._original, self._processed)

    def _op_region_grow(self) -> None:
        if not self._require_image():
            return
        h, w = self._original.shape[:2]
        x, ok1 = QtWidgets.QInputDialog.getInt(self, "Region Growing", "Seed X:", value=w // 2, min=0, max=w - 1)
        if not ok1:
            return
        y, ok2 = QtWidgets.QInputDialog.getInt(self, "Region Growing", "Seed Y:", value=h // 2, min=0, max=h - 1)
        if not ok2:
            return
        tol, ok3 = QtWidgets.QInputDialog.getInt(self, "Region Growing", "Tolerance (0-255):", value=15, min=0, max=255)
        if not ok3:
            return
        self._processed = segmentation.region_growing(self._original, (x, y), tol)
        self.viewer.set_images(self._original, self._processed)

    def _op_split_merge(self) -> None:
        if not self._require_image():
            return
        tol, ok = QtWidgets.QInputDialog.getInt(self, "Split/Merge", "Variance threshold:", value=500, min=1)
        if not ok:
            return
        self._processed = segmentation.split_and_merge(self._original, variance_threshold=tol)
        self.viewer.set_images(self._original, self._processed)

    # ---------------------- Module 6 ----------------------
    def _op_kmeans_pixels(self) -> None:
        if not self._require_image():
            return
        k, ok = QtWidgets.QInputDialog.getInt(self, "K-Means", "Number of clusters:", value=3, min=2, max=10)
        if not ok:
            return
        self._processed = clustering.kmeans_image(self._original, k)
        self.viewer.set_images(self._original, self._processed)

    def _op_kmeans_feature(self) -> None:
        if not self._require_image():
            return
        k, ok = QtWidgets.QInputDialog.getInt(self, "Feature Space", "Clusters:", value=3, min=2, max=10)
        if not ok:
            return
        self._processed = clustering.kmeans_feature_space(self._original, k)
        self.viewer.set_images(self._original, self._processed)

    # ---------------------- Module 7 ----------------------
    def _op_ann_train(self) -> None:
        try:
            QtWidgets.QMessageBox.information(
                self,
                "ANN Training",
                "Training a simple ANN on MNIST (subset). This may take a minute.",
            )
            metrics = cnn_module.train_simple_ann()
            QtWidgets.QMessageBox.information(
                self,
                "Training done",
                f"Validation accuracy: {metrics['val_accuracy']:.3f}",
            )
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.warning(self, "TensorFlow error", str(exc))

    def _op_cnn_train(self) -> None:
        try:
            QtWidgets.QMessageBox.information(
                self,
                "CNN Training",
                "Training a simple CNN on MNIST (subset). This may take a minute.",
            )
            metrics = cnn_module.train_simple_cnn()
            QtWidgets.QMessageBox.information(
                self,
                "Training done",
                f"Validation accuracy: {metrics['val_accuracy']:.3f}",
            )
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.warning(self, "TensorFlow error", str(exc))

    def _op_cnn_kernels(self) -> None:
        kernels = cnn_module.example_kernels()
        msg = "<br>".join([f"{name}: {kernel.tolist()}" for name, kernel in kernels.items()])
        self.learn_panel.setHtml(f"<h3>Example Kernels</h3><p>{msg}</p>")

    def _op_cnn_features(self) -> None:
        if not self._require_image():
            return
        features = cnn_module.visualize_feature_maps(self._original)
        self._processed = normalize_uint8(features)
        self.viewer.set_images(self._original, self._processed)

    # ---------------------- Module 8 ----------------------
    def _op_fft(self) -> None:
        if not self._require_image():
            return
        spectrum = fourier_ops.fft_spectrum(self._original)
        self._processed = spectrum
        self.viewer.set_images(self._original, self._processed)

    def _op_ideal_filter(self) -> None:
        if not self._require_image():
            return
        kind, ok1 = QtWidgets.QInputDialog.getItem(self, "Ideal Filter", "Type:", ["lpf", "hpf"], 0, False)
        if not ok1:
            return
        cutoff, ok2 = QtWidgets.QInputDialog.getInt(self, "Ideal Filter", "Cutoff (pixels):", value=30, min=1)
        if not ok2:
            return
        self._processed = fourier_ops.apply_frequency_filter(self._original, filter_type="ideal", mode=kind, cutoff=cutoff)
        self.viewer.set_images(self._original, self._processed)

    def _op_gauss_filter(self) -> None:
        if not self._require_image():
            return
        kind, ok1 = QtWidgets.QInputDialog.getItem(self, "Gaussian Filter", "Type:", ["lpf", "hpf"], 0, False)
        if not ok1:
            return
        cutoff, ok2 = QtWidgets.QInputDialog.getInt(self, "Gaussian Filter", "Sigma:", value=20, min=1)
        if not ok2:
            return
        self._processed = fourier_ops.apply_frequency_filter(self._original, filter_type="gaussian", mode=kind, cutoff=cutoff)
        self.viewer.set_images(self._original, self._processed)

    def _op_butter_filter(self) -> None:
        if not self._require_image():
            return
        kind, ok1 = QtWidgets.QInputDialog.getItem(self, "Butterworth", "Type:", ["lpf", "hpf"], 0, False)
        if not ok1:
            return
        cutoff, ok2 = QtWidgets.QInputDialog.getInt(self, "Butterworth", "Cutoff:", value=30, min=1)
        if not ok2:
            return
        order, ok3 = QtWidgets.QInputDialog.getInt(self, "Butterworth", "Order:", value=2, min=1)
        if not ok3:
            return
        self._processed = fourier_ops.apply_frequency_filter(
            self._original, filter_type="butterworth", mode=kind, cutoff=cutoff, order=order
        )
        self.viewer.set_images(self._original, self._processed)

    def _op_ifft(self) -> None:
        try:
            reconstructed = fourier_ops.inverse_fft()
        except Exception:
            QtWidgets.QMessageBox.information(self, "No spectrum", "Run an FFT filter first.")
            return
        self.viewer.set_images(self._original, reconstructed)
        self._processed = reconstructed

    # ---------------------- parameterized control bar ----------------------
    def _update_processed(self, result: np.ndarray) -> None:
        """Update processed image and refresh viewer."""
        self._processed = result
        self.viewer.set_images(self._original, self._processed)

    def _configure_parameterized(self, op_key: str) -> bool:
        """Attach sliders/spinboxes for common parameterized ops. Returns True if handled."""
        param_ops = {
            "crop",
            "resize",
            "rotate",
            "translate",
            "interpolate",
            "brightness",
            "contrast",
            "gamma",
            "bitplane",
            "mean",
            "gaussian",
            "median",
            "minmax",
            "gradients",
            "manual_thresh",
            "hist_local",
            "kmeans_pixels",
            "kmeans_feature",
            "ideal_filter",
            "gauss_filter",
            "butter_filter",
        }
        if op_key not in param_ops:
            self.control_panel.clear()
            return False

        if not self._require_image():
            self.control_panel.clear()
            return True

        h, w = self._original.shape[:2]

        if op_key == "crop":
            controls = [
                {"type": "slider", "label": "X", "key": "x", "min": 0, "max": w - 1, "value": 0},
                {"type": "slider", "label": "Y", "key": "y", "min": 0, "max": h - 1, "value": 0},
                {"type": "slider", "label": "Width", "key": "width", "min": 1, "max": w, "value": w // 2},
                {"type": "slider", "label": "Height", "key": "height", "min": 1, "max": h, "value": h // 2},
            ]

            def apply(params):
                x = min(int(params["x"]), w - 1)
                y = min(int(params["y"]), h - 1)
                width = max(1, min(int(params["width"]), w - x))
                height = max(1, min(int(params["height"]), h - y))
                self._update_processed(transformations.crop(self._original, x, y, width, height))

            self.control_panel.set_controls(controls, apply)
            return True

        if op_key == "resize":
            controls = [
                {"type": "slider", "label": "Width", "key": "new_w", "min": 1, "max": max(w * 2, 1), "value": w},
                {"type": "slider", "label": "Height", "key": "new_h", "min": 1, "max": max(h * 2, 1), "value": h},
                {"type": "combo", "label": "Interpolation", "key": "method", "options": ["nearest", "bilinear", "bicubic"], "value": "bilinear"},
            ]

            def apply(params):
                new_w = max(1, int(params["new_w"]))
                new_h = max(1, int(params["new_h"]))
                method = params["method"]
                self._update_processed(transformations.resize(self._original, (new_w, new_h), method))

            self.control_panel.set_controls(controls, apply)
            return True

        if op_key == "rotate":
            controls = [{"type": "slider", "label": "Angle (deg)", "key": "angle", "min": -180, "max": 180, "value": 0}]

            def apply(params):
                angle = float(params["angle"])
                self._update_processed(transformations.rotate(self._original, angle))

            self.control_panel.set_controls(controls, apply)
            return True

        if op_key == "translate":
            controls = [
                {"type": "slider", "label": "Shift X", "key": "tx", "min": -w, "max": w, "value": 20},
                {"type": "slider", "label": "Shift Y", "key": "ty", "min": -h, "max": h, "value": 20},
            ]

            def apply(params):
                tx = int(params["tx"])
                ty = int(params["ty"])
                self._update_processed(transformations.translate(self._original, tx, ty))

            self.control_panel.set_controls(controls, apply)
            return True

        if op_key == "interpolate":
            controls = [
                {"type": "slider", "label": "Scale (%)", "key": "scale", "min": 10, "max": 300, "value": 150},
                {"type": "combo", "label": "Method", "key": "method", "options": ["nearest", "bilinear", "bicubic"], "value": "bilinear"},
            ]

            def apply(params):
                scale = float(params["scale"]) / 100.0
                new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
                self._update_processed(transformations.resize(self._original, new_size, params["method"]))

            self.control_panel.set_controls(controls, apply)
            return True

        if op_key == "brightness":
            controls = [{"type": "slider", "label": "Offset", "key": "offset", "min": -255, "max": 255, "value": 30}]

            def apply(params):
                delta = int(params["offset"])
                self._update_processed(intensity_ops.adjust_brightness(self._original, delta))

            self.control_panel.set_controls(controls, apply)
            return True

        if op_key == "contrast":
            controls = [
                {"type": "slider", "label": "Low %", "key": "low", "min": 0, "max": 99, "value": 2},
                {"type": "slider", "label": "High %", "key": "high", "min": 1, "max": 100, "value": 98},
            ]

            def apply(params):
                low = int(params["low"])
                high = int(params["high"])
                if low >= high:
                    return
                self._update_processed(intensity_ops.contrast_stretch(self._original, low, high))

            self.control_panel.set_controls(controls, apply)
            return True

        if op_key == "gamma":
            controls = [{"type": "doublespin", "label": "Gamma", "key": "gamma", "min": 0.1, "max": 5.0, "step": 0.1, "value": 1.5}]

            def apply(params):
                gamma = float(params["gamma"])
                self._update_processed(intensity_ops.gamma_correction(self._original, gamma))

            self.control_panel.set_controls(controls, apply)
            return True

        if op_key == "bitplane":
            controls = [{"type": "slider", "label": "Bit (0-7)", "key": "bit", "min": 0, "max": 7, "value": 7}]

            def apply(params):
                bit = int(params["bit"])
                self._update_processed(intensity_ops.bit_plane_slice(self._original, bit))

            self.control_panel.set_controls(controls, apply)
            return True

        if op_key == "mean":
            controls = [{"type": "slider", "label": "Kernel", "key": "ksize", "min": 1, "max": 15, "step": 2, "value": 3}]

            def apply(params):
                k = int(params["ksize"])
                if k % 2 == 0:
                    k += 1
                self._update_processed(spatial_filters.mean_filter(self._original, k))

            self.control_panel.set_controls(controls, apply)
            return True

        if op_key == "gaussian":
            controls = [{"type": "slider", "label": "Kernel", "key": "ksize", "min": 1, "max": 15, "step": 2, "value": 5}]

            def apply(params):
                k = int(params["ksize"])
                if k % 2 == 0:
                    k += 1
                self._update_processed(spatial_filters.gaussian_filter(self._original, k))

            self.control_panel.set_controls(controls, apply)
            return True

        if op_key == "median":
            controls = [{"type": "slider", "label": "Kernel", "key": "ksize", "min": 1, "max": 15, "step": 2, "value": 3}]

            def apply(params):
                k = int(params["ksize"])
                if k % 2 == 0:
                    k += 1
                self._update_processed(spatial_filters.median_filter(self._original, k))

            self.control_panel.set_controls(controls, apply)
            return True

        if op_key == "minmax":
            controls = [
                {"type": "slider", "label": "Kernel", "key": "ksize", "min": 1, "max": 15, "step": 2, "value": 3},
                {"type": "combo", "label": "Mode", "key": "mode", "options": ["min", "max"], "value": "min"},
            ]

            def apply(params):
                k = int(params["ksize"])
                if k % 2 == 0:
                    k += 1
                self._update_processed(spatial_filters.min_max_filter(self._original, params["mode"], k))

            self.control_panel.set_controls(controls, apply)
            return True

        if op_key == "gradients":
            controls = [{"type": "combo", "label": "Operator", "key": "method", "options": ["sobel", "prewitt"], "value": "sobel"}]

            def apply(params):
                self._update_processed(spatial_filters.gradient_filters(self._original, params["method"]))

            self.control_panel.set_controls(controls, apply)
            return True

        if op_key == "manual_thresh":
            controls = [{"type": "slider", "label": "Threshold", "key": "thresh", "min": 0, "max": 255, "value": 128}]

            def apply(params):
                self._update_processed(segmentation.manual_threshold(self._original, int(params["thresh"])))

            self.control_panel.set_controls(controls, apply)
            return True

        if op_key == "hist_local":
            controls = [{"type": "doublespin", "label": "Clip Limit", "key": "clip", "min": 0.1, "max": 10.0, "step": 0.1, "value": 2.0}]

            def apply(params):
                self._update_processed(histogram_ops.local_histogram(self._original, clip_limit=float(params["clip"])))

            self.control_panel.set_controls(controls, apply)
            return True

        if op_key == "kmeans_pixels":
            controls = [{"type": "slider", "label": "Clusters", "key": "k", "min": 2, "max": 10, "value": 3}]

            def apply(params):
                self._update_processed(clustering.kmeans_image(self._original, int(params["k"])))

            self.control_panel.set_controls(controls, apply)
            return True

        if op_key == "kmeans_feature":
            controls = [{"type": "slider", "label": "Clusters", "key": "k", "min": 2, "max": 10, "value": 3}]

            def apply(params):
                self._update_processed(clustering.kmeans_feature_space(self._original, int(params["k"])))

            self.control_panel.set_controls(controls, apply)
            return True

        if op_key == "ideal_filter":
            max_cutoff = max(1, min(h, w) // 2)
            controls = [
                {"type": "slider", "label": "Cutoff", "key": "cutoff", "min": 1, "max": max_cutoff, "value": min(30, max_cutoff)},
                {"type": "combo", "label": "Type", "key": "mode", "options": ["lpf", "hpf"], "value": "lpf"},
            ]

            def apply(params):
                self._update_processed(
                    fourier_ops.apply_frequency_filter(
                        self._original, filter_type="ideal", mode=params["mode"], cutoff=float(params["cutoff"])
                    )
                )

            self.control_panel.set_controls(controls, apply)
            return True

        if op_key == "gauss_filter":
            max_cutoff = max(1, min(h, w) // 2)
            controls = [
                {"type": "slider", "label": "Sigma", "key": "cutoff", "min": 1, "max": max_cutoff, "value": min(20, max_cutoff)},
                {"type": "combo", "label": "Type", "key": "mode", "options": ["lpf", "hpf"], "value": "lpf"},
            ]

            def apply(params):
                self._update_processed(
                    fourier_ops.apply_frequency_filter(
                        self._original, filter_type="gaussian", mode=params["mode"], cutoff=float(params["cutoff"])
                    )
                )

            self.control_panel.set_controls(controls, apply)
            return True

        if op_key == "butter_filter":
            max_cutoff = max(1, min(h, w) // 2)
            controls = [
                {"type": "slider", "label": "Cutoff", "key": "cutoff", "min": 1, "max": max_cutoff, "value": min(30, max_cutoff)},
                {"type": "slider", "label": "Order", "key": "order", "min": 1, "max": 5, "value": 2},
                {"type": "combo", "label": "Type", "key": "mode", "options": ["lpf", "hpf"], "value": "lpf"},
            ]

            def apply(params):
                self._update_processed(
                    fourier_ops.apply_frequency_filter(
                        self._original,
                        filter_type="butterworth",
                        mode=params["mode"],
                        cutoff=float(params["cutoff"]),
                        order=int(params["order"]),
                    )
                )

            self.control_panel.set_controls(controls, apply)
            return True

        self.control_panel.clear()
        return False
