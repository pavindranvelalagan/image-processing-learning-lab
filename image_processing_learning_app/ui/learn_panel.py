"""Educational panel that renders operation explanations."""
from PyQt5 import QtWidgets

from utils.math_explanations import EXPLANATIONS


class LearnPanel(QtWidgets.QTextBrowser):
    """Simple HTML-enabled text browser used for the Learn This panel."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setOpenExternalLinks(False)
        self.setReadOnly(True)
        self.setObjectName("learnPanel")
        self.setPlaceholderText("Select an operation to see its explanation.")

    def show_topic(self, topic_key: str) -> None:
        """Render HTML for the given topic; falls back to default message."""
        html = EXPLANATIONS.get(topic_key, "<h3>Learn This</h3><p>No content yet.</p>")
        self.setHtml(html)

