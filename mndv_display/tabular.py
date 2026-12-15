"""TabularClassificationRenderer — tabular classification samples."""

import logging

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QTextBrowser,
    QVBoxLayout,
)

from mndv_display.base import BaseRenderer

# Child of the 'mndv_display' logger; display_client.setup_logger() attaches the file handler there.
log = logging.getLogger(__name__)


# =============================================================================
# Tabular classification renderer — concrete (diabetes)
# =============================================================================

class TabularClassificationRenderer(BaseRenderer):
    """Per-feature histogram grid with the clicked sample's value highlighted.

    Diabetes layout: each cloud point corresponds to a (sample, feature) pair
    via `seq_pos = feature_idx`. On click we draw a red vline at the sample's
    value on every subplot and outline the clicked feature's subplot in yellow.

    Per-sample fields (`samples.npz`):
        sample_display_input_table       (B, F) float
        sample_display_target_label      (B,)  str
        sample_display_prediction_label  (B,)  str
        sample_display_target_pred       (B, ...) — used for confidence
    Shared fields:
        sample_display_feature_names     (F,)  str
        sample_display_label_names       (C,)  str
    Per-clicked-point labels (`nd.pkl`):
        sample_idx, seq_pos (= feature index)
    """

    KIND = 'tabular_classification'
    HIST_BINS = 20
    HIGHLIGHT_COLOR = '#ffd54a'
    VLINE_COLOR = '#e53935'

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)

        info_box = QGroupBox("Sample")
        info_layout = QHBoxLayout(info_box)
        self.sample_label = QLabel("sample_idx: --")
        self.feature_label = QLabel("feature: --")
        self.label_label = QLabel("true: --   pred: --")
        info_layout.addWidget(self.sample_label)
        info_layout.addWidget(self.feature_label)
        info_layout.addWidget(self.label_label, 1)
        layout.addWidget(info_box)

        self.figure = Figure(figsize=(6, 6), tight_layout=True)
        self.canvas = FigureCanvas(self.figure)
        layout.addWidget(self.canvas, 2)

        # Per-feature value strip (lightweight summary of the clicked row).
        self.value_view = QTextBrowser()
        self.value_view.setMaximumHeight(140)
        self.value_view.setStyleSheet("background:#1e1e1e; color:#ddd; padding:4px;")
        layout.addWidget(self.value_view, 1)

        self.status = QLabel("(no samples loaded)")
        self.status.setStyleSheet("color:#888;")
        layout.addWidget(self.status)

        # Cached after _on_loaded so click handler is O(F) not O(B*F).
        self._feature_names = None   # list[str], length F
        self._table = None           # ndarray (B, F)
        self._hist_bins = None       # list of bin-edge arrays per feature
        self._last_row = None        # int
        self._last_feature = None    # int

    # ----- lifecycle -----

    def _on_loaded(self):
        d = self.data
        if 'sample_display_input_table' not in d:
            self.status.setText("missing sample_display_input_table — cannot render")
            self._draw_empty()
            return
        self._table = np.asarray(d['sample_display_input_table'], dtype=float)
        if self._table.ndim != 2:
            self.status.setText(f"input_table must be 2D, got shape {self._table.shape}")
            self._draw_empty()
            return
        F = self._table.shape[1]
        names = d.get('sample_display_feature_names')
        if names is not None:
            self._feature_names = [str(n) for n in np.asarray(names).tolist()][:F]
            if len(self._feature_names) < F:
                self._feature_names += [f'f[{i}]' for i in range(len(self._feature_names), F)]
        else:
            self._feature_names = [f'f[{i}]' for i in range(F)]

        # Pre-bin once so clicks just redraw the vlines/highlight cheaply.
        self._hist_bins = []
        for f in range(F):
            col = self._table[:, f]
            finite = col[np.isfinite(col)]
            if finite.size == 0:
                self._hist_bins.append(np.linspace(0, 1, self.HIST_BINS + 1))
            else:
                lo, hi = float(finite.min()), float(finite.max())
                if lo == hi:
                    lo, hi = lo - 0.5, hi + 0.5
                self._hist_bins.append(np.linspace(lo, hi, self.HIST_BINS + 1))

        self.status.setText(
            f"loaded: B={self._table.shape[0]}, F={F} — click a point to inspect"
        )
        self._last_row = None
        self._last_feature = None
        self._draw_grid(highlight_row=None, highlight_feature=None)
        self.value_view.setHtml(
            "<p style='color:#888'>Click a point to view feature values…</p>"
        )

    def _on_cleared(self):
        self.sample_label.setText("sample_idx: --")
        self.feature_label.setText("feature: --")
        self.label_label.setText("true: --   pred: --")
        self.status.setText("(no samples loaded)")
        self.value_view.setHtml("")
        self._feature_names = None
        self._table = None
        self._hist_bins = None
        self._last_row = None
        self._last_feature = None
        self._draw_empty()

    def _on_point(self, point_id, head):
        if self._table is None:
            return
        sample_idx = self._label_at('sample_idx', point_id)
        seq_pos = self._label_at('seq_pos', point_id, default=0)
        if sample_idx is None:
            self.status.setText(f"point {point_id}: missing sample_idx label")
            return

        sd_idx = self.data.get('sample_display_sample_idx')
        if sd_idx is None:
            self.status.setText("samples.npz missing sample_display_sample_idx")
            return
        rows = np.where(np.asarray(sd_idx) == int(sample_idx))[0]
        if rows.size == 0:
            self.status.setText(
                f"sample_idx={sample_idx} not in samples.npz (B={len(sd_idx)})"
            )
            return
        row = int(rows[0])
        F = self._table.shape[1]
        f_clicked = int(seq_pos) if 0 <= int(seq_pos) < F else None

        self._last_row = row
        self._last_feature = f_clicked

        self.sample_label.setText(f"sample_idx: {sample_idx} (row {row})")
        if f_clicked is not None:
            fname = self._feature_names[f_clicked]
            fval = self._table[row, f_clicked]
            self.feature_label.setText(f"feature: #{f_clicked} {fname} = {fval:.4g}")
        else:
            self.feature_label.setText(f"feature: seq_pos={seq_pos} out of range")

        true_label = self._row_str('sample_display_target_label', row)
        pred_label = self._row_str('sample_display_prediction_label', row)
        conf = self._pred_confidence(row)
        match = (true_label == pred_label and true_label is not None)
        color = "#3a3" if match else "#a33"
        self.label_label.setText(
            f"<span style='color:{color}'>true: {true_label}   "
            f"pred: {pred_label}{conf}</span>"
        )

        self._draw_grid(highlight_row=row, highlight_feature=f_clicked)
        self._render_value_table(row, f_clicked)
        self.status.setText(
            f"row={row}  feature={f_clicked}  ({F} features, B={self._table.shape[0]})"
        )

    # ----- drawing -----

    def _draw_empty(self, message=None):
        self.figure.clear()
        if message:
            ax = self.figure.add_subplot(111)
            ax.text(0.5, 0.5, message, ha='center', va='center',
                    transform=ax.transAxes, color='#888')
            ax.axis('off')
        self.canvas.draw_idle()

    def _draw_grid(self, highlight_row, highlight_feature):
        if self._table is None or self._hist_bins is None:
            return
        F = self._table.shape[1]
        ncols = min(4, F)
        nrows = (F + ncols - 1) // ncols
        self.figure.clear()
        axes = self.figure.subplots(nrows, ncols, squeeze=False).ravel()

        for f in range(F):
            ax = axes[f]
            col = self._table[:, f]
            finite = col[np.isfinite(col)]
            ax.hist(finite, bins=self._hist_bins[f], color='#5a8fbf', edgecolor='#1e1e1e',
                    linewidth=0.4)
            ax.set_title(self._feature_names[f], fontsize=8)
            ax.tick_params(axis='both', labelsize=6)

            if highlight_row is not None:
                v = self._table[highlight_row, f]
                if np.isfinite(v):
                    ax.axvline(v, color=self.VLINE_COLOR, linewidth=1.6, alpha=0.9)

            if f == highlight_feature:
                for spine in ax.spines.values():
                    spine.set_edgecolor(self.HIGHLIGHT_COLOR)
                    spine.set_linewidth(2.0)
                ax.set_title(self._feature_names[f], fontsize=9,
                             color=self.HIGHLIGHT_COLOR, fontweight='bold')

        # Hide leftover axes when F doesn't divide evenly.
        for f in range(F, len(axes)):
            axes[f].axis('off')

        self.canvas.draw_idle()

    def _render_value_table(self, row, f_clicked):
        if self._table is None:
            return
        rows_html = []
        for f, name in enumerate(self._feature_names):
            v = self._table[row, f]
            v_str = f"{v:.4g}" if np.isfinite(v) else "—"
            if f == f_clicked:
                rows_html.append(
                    f"<tr style='background:#3a3a1a'>"
                    f"<td style='padding:1px 6px;color:{self.HIGHLIGHT_COLOR};font-weight:bold'>"
                    f"{f}</td>"
                    f"<td style='padding:1px 6px;color:{self.HIGHLIGHT_COLOR};font-weight:bold'>"
                    f"{self._html_escape(name)}</td>"
                    f"<td style='padding:1px 6px;color:{self.HIGHLIGHT_COLOR};font-weight:bold'>"
                    f"{v_str}</td></tr>"
                )
            else:
                rows_html.append(
                    f"<tr><td style='padding:1px 6px;color:#888'>{f}</td>"
                    f"<td style='padding:1px 6px'>{self._html_escape(name)}</td>"
                    f"<td style='padding:1px 6px'>{v_str}</td></tr>"
                )
        self.value_view.setHtml(
            "<table style='font-family:monospace; font-size:10pt'>"
            + "".join(rows_html)
            + "</table>"
        )

    # ----- helpers -----

    def _row_str(self, key, row):
        arr = self.data.get(key)
        if arr is None:
            return None
        try:
            return str(np.asarray(arr)[row])
        except Exception:
            return None

    def _pred_confidence(self, row):
        arr = self.data.get('sample_display_target_pred')
        if arr is None:
            return ""
        try:
            v = np.asarray(arr)[row]
            v = float(v) if np.ndim(v) == 0 else float(np.max(v))
            if 0.0 <= v <= 1.0:
                return f" ({v:.2f})"
            return f" ({v:.3g})"
        except Exception:
            return ""

    @staticmethod
    def _html_escape(s):
        return (str(s).replace('&', '&amp;')
                       .replace('<', '&lt;')
                       .replace('>', '&gt;'))


# =============================================================================
