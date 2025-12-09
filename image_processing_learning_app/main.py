"""Entry point for the Image Processing Learning App (CO543-aligned).

Launches the PyQt5 GUI and wires up the main window. This file intentionally
keeps logic minimal so that processing remains in the core/ package and UI
widgets stay inside ui/.
"""
import sys

from PyQt5 import QtWidgets

from ui.main_window import MainWindow


def main() -> None:
    """Start the application."""
    app = QtWidgets.QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
