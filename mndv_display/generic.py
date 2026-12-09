"""GenericRenderer — fallback for unknown sample kinds."""

import logging


from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QLabel,
    QVBoxLayout,
)


from mndv_display.base import BaseRenderer

# Child of the 'mndv_display' logger; display_client.setup_logger() attaches the file handler there.
log = logging.getLogger(__name__)


# =============================================================================
# Generic renderer — fallback / unknown kind
# =============================================================================

class GenericRenderer(BaseRenderer):
    KIND = 'generic'

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        self.title = QLabel("Generic sample")
        self.title.setStyleSheet("font-weight: bold;")
        self.body = QLabel("(no kind-specific renderer; showing labels only)")
        self.body.setWordWrap(True)
        self.body.setAlignment(Qt.AlignmentFlag.AlignTop)
        layout.addWidget(self.title)
        layout.addWidget(self.body, 1)

    def _on_loaded(self):
        ds = self.data.get('sample_display_dataset')
        kind = self.data.get('sample_display_kind')
        self.title.setText(f"Generic sample — dataset={ds}, kind={kind}")
        self.body.setText("Awaiting point query…")

    def _on_cleared(self):
        self.title.setText("Generic sample")
        self.body.setText("(no samples loaded)")

    def _on_point(self, point_id, head):
        parts = [f"point_id={point_id}", f"head={head}"]
        for name in (self.labels or {}):
            parts.append(f"{name}={self._label_at(name, point_id)}")
        self.body.setText(" · ".join(parts))


# =============================================================================
