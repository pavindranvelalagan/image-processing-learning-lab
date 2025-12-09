"""Simple ANN/CNN demonstrations on MNIST (Module 7)."""
from __future__ import annotations

import numpy as np

from utils.helpers import ensure_gray, normalize_uint8


def _lazy_import_tf():
    try:
        import tensorflow as tf  # type: ignore
    except ImportError as exc:  # noqa: BLE001
        raise ImportError("TensorFlow is required for ANN/CNN demos. Install tensorflow or tensorflow-cpu.") from exc
    return tf


def train_simple_ann(sample_count: int = 4000, epochs: int = 3) -> dict:
    """Train a small fully-connected ANN on an MNIST subset."""
    tf = _lazy_import_tf()
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train[:sample_count].astype("float32") / 255.0
    y_train = y_train[:sample_count]

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Flatten(input_shape=(28, 28)),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(10, activation="softmax"),
        ]
    )
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    history = model.fit(x_train, y_train, epochs=epochs, batch_size=128, validation_split=0.1, verbose=0)
    val_acc = float(history.history["val_accuracy"][-1])
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    return {"val_accuracy": val_acc, "test_accuracy": float(test_acc), "history": history.history}


def train_simple_cnn(sample_count: int = 4000, epochs: int = 3) -> dict:
    """Train a small CNN on an MNIST subset."""
    tf = _lazy_import_tf()
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train[:sample_count].astype("float32") / 255.0
    y_train = y_train[:sample_count]
    x_train = x_train[..., None]
    x_test = x_test.astype("float32") / 255.0
    x_test = x_test[..., None]

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Conv2D(8, (3, 3), activation="relu", input_shape=(28, 28, 1), padding="same"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(16, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(10, activation="softmax"),
        ]
    )
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    history = model.fit(x_train, y_train, epochs=epochs, batch_size=128, validation_split=0.1, verbose=0)
    val_acc = float(history.history["val_accuracy"][-1])
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    return {"val_accuracy": val_acc, "test_accuracy": float(test_acc), "history": history.history}


def example_kernels() -> dict:
    """Provide common 3x3 kernels for visualization."""
    return {
        "Sobel X": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]),
        "Sobel Y": np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]),
        "Laplacian": np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]]),
        "Sharpen": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]),
        "Box Blur": np.ones((3, 3)) / 9.0,
    }


def visualize_feature_maps(img: np.ndarray) -> np.ndarray:
    """Apply a small bank of kernels to visualize early conv responses."""
    import cv2

    gray = ensure_gray(img)
    resized = cv2.resize(gray, (64, 64))
    kernels = example_kernels()
    responses = []
    for name, k in kernels.items():
        resp = cv2.filter2D(resized, -1, k)
        responses.append(normalize_uint8(resp))
    grid = np.concatenate(responses, axis=1)
    return grid
