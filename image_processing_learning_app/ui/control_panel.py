"""Top control bar that exposes sliders/spin boxes for parameter tweaking."""
from __future__ import annotations

from typing import Callable, Dict, List, Optional

from PyQt5 import QtCore, QtWidgets


Control = Dict[str, object]
ChangeHandler = Callable[[Dict[str, object]], None]


class ControlPanel(QtWidgets.QFrame):
    """Dynamic control strip that surfaces sliders and inputs for operations."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.setObjectName("controlPanel")
        self.setMinimumHeight(80)
        self._layout = QtWidgets.QHBoxLayout()
        self._layout.setContentsMargins(8, 8, 8, 8)
        self._layout.setSpacing(12)
        self.setLayout(self._layout)

        self._controls: List[Control] = []
        self._handler: Optional[ChangeHandler] = None
        self.hide()  # hidden until needed

    def clear(self) -> None:
        """Remove current widgets and hide the bar."""
        while self._layout.count():
            item = self._layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()
        self._controls = []
        self._handler = None
        self.hide()

    def set_controls(self, controls: List[Control], handler: ChangeHandler) -> None:
        """Populate the bar with controls and register a change handler."""
        self.clear()
        self._controls = controls
        self._handler = handler
        for ctrl in controls:
            widget = self._build_control(ctrl)
            self._layout.addWidget(widget)
        self._layout.addStretch()
        self.show()
        # trigger once with defaults
        self._emit_change()

    # ------------------ internal ------------------
    def _emit_change(self) -> None:
        if not self._handler:
            return
        params: Dict[str, object] = {}
        for ctrl in self._controls:
            key = ctrl["key"]
            widget = ctrl.get("_widget")
            ctype = ctrl["type"]
            if ctype == "slider":
                spin = ctrl.get("_spin")
                params[key] = spin.value() if spin else widget.value()
            elif ctype == "doublespin":
                params[key] = widget.value()
            elif ctype == "combo":
                params[key] = widget.currentText()
        self._handler(params)

    def _build_control(self, ctrl: Control) -> QtWidgets.QWidget:
        ctype = ctrl["type"]
        label_text = ctrl.get("label", "")
        container = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        label = QtWidgets.QLabel(label_text)
        layout.addWidget(label)

        if ctype == "slider":
            slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            slider.setMinimum(int(ctrl.get("min", 0)))
            slider.setMaximum(int(ctrl.get("max", 100)))
            slider.setSingleStep(int(ctrl.get("step", 1)))
            slider.setValue(int(ctrl.get("value", slider.minimum())))
            spin = QtWidgets.QSpinBox()
            spin.setMinimum(slider.minimum())
            spin.setMaximum(slider.maximum())
            spin.setSingleStep(slider.singleStep())
            spin.setValue(slider.value())
            slider.valueChanged.connect(spin.setValue)
            spin.valueChanged.connect(slider.setValue)
            slider.valueChanged.connect(lambda _=None: self._emit_change())
            spin.valueChanged.connect(lambda _=None: self._emit_change())
            row = QtWidgets.QHBoxLayout()
            row.addWidget(slider)
            row.addWidget(spin)
            layout.addLayout(row)
            ctrl["_widget"] = slider
            ctrl["_spin"] = spin

        elif ctype == "doublespin":
            spin = QtWidgets.QDoubleSpinBox()
            spin.setMinimum(float(ctrl.get("min", 0.0)))
            spin.setMaximum(float(ctrl.get("max", 10.0)))
            spin.setSingleStep(float(ctrl.get("step", 0.1)))
            spin.setValue(float(ctrl.get("value", spin.minimum())))
            spin.valueChanged.connect(lambda _=None: self._emit_change())
            layout.addWidget(spin)
            ctrl["_widget"] = spin

        elif ctype == "combo":
            combo = QtWidgets.QComboBox()
            for item in ctrl.get("options", []):
                combo.addItem(str(item))
            default = ctrl.get("value")
            if default is not None:
                idx = combo.findText(str(default))
                if idx >= 0:
                    combo.setCurrentIndex(idx)
            combo.currentIndexChanged.connect(lambda _=None: self._emit_change())
            layout.addWidget(combo)
            ctrl["_widget"] = combo

        container.setLayout(layout)
        return container
