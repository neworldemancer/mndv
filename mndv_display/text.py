"""TextClassificationRenderer — text classification samples, token charge coloring."""

import logging

import matplotlib
import numpy as np
from matplotlib import cm as mpl_cm
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QSlider,
    QTextBrowser,
    QVBoxLayout,
)

from mndv_data import gen_color_16_colors
from mndv_display.base import BaseRenderer

# Child of the 'mndv_display' logger; display_client.setup_logger() attaches the file handler there.
log = logging.getLogger(__name__)


# =============================================================================
# Text classification renderer — concrete (IMDB / amazon_polarity)
# =============================================================================

class TextClassificationRenderer(BaseRenderer):
    """Sentence inspector with optional per-token charge heatmap.

    Per-sample fields read from `samples.npz`:
        sample_display_input_text   (B,) str  — decoded sentence
        sample_display_input_tokens (B, T) int — token ids (used for T)
        sample_display_target_label (B,) str  — true class
        sample_display_prediction_label (B,) str — predicted class
        sample_display_target_pred  (B, ...)  — raw output (shown as conf)
        sample_display_label_names  (C,) str  — vocab (shared)

    Per-clicked-point lookups (from `nd.pkl` labels):
        sample_idx, layer_idx, seq_pos

    Charge heatmap (optional): for the clicked head + layer + sample, look up
    the charge at every seq_pos and color tokens by it. Divergent colormap
    on signed q (RdBu_r), sequential on |q| (Reds).
    """

    KIND = 'text_classification'

    COLOR_NONE = "None (highlight only)"
    COLOR_HEATMAP = "Charge heatmap"
    COLOR_HEATMAP_SUM = "Charge: sum layers"
    COLOR_HEATMAP_RMS = "Charge: RMS layers"
    COLOR_HEAD_TOP_POS = "Head: top +q"
    COLOR_HEAD_TOP_NEG = "Head: top -q"
    COLOR_HEAD_TOP_ABS = "Head: top |q|"

    # color_combo text → rank-mode key (None = not a head-coloring mode)
    _HEAD_MODES = {
        COLOR_HEAD_TOP_POS: 'top_pos',
        COLOR_HEAD_TOP_NEG: 'top_neg',
        COLOR_HEAD_TOP_ABS: 'top_abs',
    }
    _AGGREGATE_MODES = {
        COLOR_HEATMAP_SUM: 'sum',
        COLOR_HEATMAP_RMS: 'rms',
    }

    def __init__(self, parent=None):
        super().__init__(parent)

        layout = QVBoxLayout(self)

        # Header strip
        info_box = QGroupBox("Sample")
        info_layout = QHBoxLayout(info_box)
        self.sample_label = QLabel("sample: --")
        self.layer_label = QLabel("layer: --   head: --   token: --")
        self.label_label = QLabel("true: --   pred: --")
        info_layout.addWidget(self.sample_label)
        info_layout.addWidget(self.layer_label)
        info_layout.addWidget(self.label_label, 1)
        layout.addWidget(info_box)

        # Mode controls
        ctrl = QHBoxLayout()
        ctrl.addWidget(QLabel("Color:"))
        self.color_combo = QComboBox()
        self.color_combo.addItems([
            self.COLOR_NONE, self.COLOR_HEATMAP,
            self.COLOR_HEATMAP_SUM, self.COLOR_HEATMAP_RMS,
            self.COLOR_HEAD_TOP_POS, self.COLOR_HEAD_TOP_NEG, self.COLOR_HEAD_TOP_ABS,
        ])
        self.color_combo.currentTextChanged.connect(self._on_mode_changed)
        ctrl.addWidget(self.color_combo)
        self.abs_check = QCheckBox("|q|")
        self.abs_check.toggled.connect(lambda _: self._repaint())
        ctrl.addWidget(self.abs_check)
        ctrl.addStretch(1)
        layout.addLayout(ctrl)

        # Layer / head navigation sliders. Active after a point is clicked;
        # let the user scrub through (layer, head) without re-clicking.
        self.layer_slider = QSlider(Qt.Orientation.Horizontal)
        self.layer_slider.setMinimum(0)
        self.layer_slider.setMaximum(0)
        self.layer_slider.setEnabled(False)
        self.layer_value = QLabel("--")
        self.layer_value.setMinimumWidth(28)
        self.layer_slider.valueChanged.connect(self._on_layer_slider)
        nav_layer = QHBoxLayout()
        nav_layer.addWidget(QLabel("Layer:"))
        nav_layer.addWidget(self.layer_slider, 1)
        nav_layer.addWidget(self.layer_value)
        layout.addLayout(nav_layer)

        self.head_slider = QSlider(Qt.Orientation.Horizontal)
        self.head_slider.setMinimum(0)
        self.head_slider.setMaximum(0)
        self.head_slider.setEnabled(False)
        self.head_value = QLabel("--")
        self.head_value.setMinimumWidth(28)
        self.head_slider.valueChanged.connect(self._on_head_slider)
        nav_head = QHBoxLayout()
        nav_head.addWidget(QLabel("Head:"))
        nav_head.addWidget(self.head_slider, 1)
        nav_head.addWidget(self.head_value)
        layout.addLayout(nav_head)

        # Sentence panel — QTextBrowser handles wrapping + HTML styling
        self.sentence = QTextBrowser()
        self.sentence.setOpenExternalLinks(False)
        self.sentence.setStyleSheet("background: #1e1e1e; color: #ddd; padding: 6px;")
        layout.addWidget(self.sentence, 1)

        # Footer
        self.status = QLabel("(no samples loaded)")
        self.status.setStyleSheet("color: #888;")
        layout.addWidget(self.status)

        # Per-click state (so colormap toggle can repaint without re-querying)
        self._last_point = None  # (sample_idx, layer_idx, seq_pos, head, row)

    # ----- lifecycle -----

    def _on_loaded(self):
        if 'sample_display_input_text' not in self.data:
            self.status.setText("missing sample_display_input_text — cannot render")
            self.sentence.setHtml("")
            return
        # `_L`, `_H`, and rank caches are set in BaseRenderer.attach.
        self._configure_slider(self.layer_slider, self.layer_value, self._L)
        self._configure_slider(self.head_slider, self.head_value, self._H)

        if self.nd_data is None:
            self.status.setText("loaded (heatmap / head modes disabled — nd.pkl not available)")
        else:
            self.status.setText(
                f"loaded — L={self._L}, H={self._H} — click a point to inspect"
            )
        self.sentence.setHtml('<p style="color:#888">Click a point to view its sentence…</p>')
        self._last_point = None
        self._update_abs_check_enabled()

    def _on_cleared(self):
        self.sample_label.setText("sample: --")
        self.layer_label.setText("layer: --   head: --   token: --")
        self.label_label.setText("true: --   pred: --")
        self.sentence.setHtml("")
        self.status.setText("(no samples loaded)")
        self._last_point = None
        self._configure_slider(self.layer_slider, self.layer_value, 0)
        self._configure_slider(self.head_slider, self.head_value, 0)

    def _on_point(self, point_id, head):
        sample_idx = self._label_at('sample_idx', point_id)
        layer_idx = self._label_at('layer_idx', point_id, default=0)
        seq_pos = self._label_at('seq_pos', point_id, default=0)
        if sample_idx is None:
            self.status.setText(f"point {point_id}: missing sample_idx label")
            return

        # Resolve sample row in samples.npz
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

        self._last_point = (int(sample_idx), int(layer_idx), int(seq_pos), int(head), row)

        # Sync sliders to the click without re-triggering repaint per signal.
        self._set_slider_silent(self.layer_slider, self.layer_value, int(layer_idx))
        self._set_slider_silent(self.head_slider, self.head_value, int(head))

        self._update_header()
        self._repaint()

    # ----- slider plumbing -----

    def _on_layer_slider(self, val):
        self.layer_value.setText(str(int(val)))
        if self._last_point is None:
            return
        s, _, t, h, row = self._last_point
        self._last_point = (s, int(val), t, h, row)
        self._update_header()
        self._repaint()

    def _on_head_slider(self, val):
        self.head_value.setText(str(int(val)))
        if self._last_point is None:
            return
        s, l, t, _, row = self._last_point
        self._last_point = (s, l, t, int(val), row)
        self._update_header()
        # Head-coloring modes pick heads themselves and ignore the slider.
        if self.color_combo.currentText() in self._HEAD_MODES:
            return
        self._repaint()

    def _on_mode_changed(self, _text):
        self._update_abs_check_enabled()
        is_aggregate = self.color_combo.currentText() in self._AGGREGATE_MODES
        if self._L > 1:
            self.layer_slider.setEnabled(not is_aggregate)
        self._repaint()

    def _update_abs_check_enabled(self):
        mode = self.color_combo.currentText()
        self.abs_check.setEnabled(
            mode in (self.COLOR_HEATMAP, self.COLOR_HEATMAP_SUM, self.COLOR_HEATMAP_RMS)
        )

    def _update_header(self):
        if self._last_point is None:
            return
        sample_idx, layer_idx, seq_pos, head, row = self._last_point
        self.sample_label.setText(f"sample_idx: {sample_idx} (row {row})")
        self.layer_label.setText(
            f"layer: {layer_idx}   head: {head}   token: #{seq_pos}"
        )
        true_label = self._row_str('sample_display_target_label', row)
        pred_label = self._row_str('sample_display_prediction_label', row)
        conf = self._pred_confidence(row)
        match = (true_label == pred_label and true_label is not None)
        color = "#3a3" if match else "#a33"
        self.label_label.setText(
            f"<span style='color:{color}'>true: {true_label}   "
            f"pred: {pred_label}{conf}</span>"
        )

    # ----- painting -----

    def _repaint(self):
        if self._last_point is None or self.data is None:
            return
        sample_idx, layer_idx, seq_pos, head, row = self._last_point

        # Token list: prefer splitting decoded text. Fall back to T from tokens.
        text = self._row_str('sample_display_input_text', row) or ""
        tokens = text.split()
        T_text = len(tokens)
        if T_text == 0:
            self.sentence.setHtml("<p style='color:#888'>(empty sentence)</p>")
            return

        mode = self.color_combo.currentText()
        use_abs = self.abs_check.isChecked()

        # Branch: charge heatmap, layer-aggregate, head-coloring, or none.
        charges = None
        head_pick = None    # (T_text,) head index per token; -1 if missing
        head_rank = None    # (T_text,) rank in picked head (for tooltip)
        rank_mode = self._HEAD_MODES.get(mode)
        agg_mode = self._AGGREGATE_MODES.get(mode)
        if mode == self.COLOR_HEATMAP:
            charges = self._charges_per_seq_pos(sample_idx, layer_idx, head, T_text)
            if charges is None:
                self.status.setText(
                    "heatmap unavailable (nd.pkl missing or no charges/labels)"
                )
        elif agg_mode is not None:
            charges = self._charges_aggregate_layers(sample_idx, head, T_text, use_abs, agg_mode)
            if charges is None:
                self.status.setText(
                    "aggregate unavailable (nd.pkl missing or no charges/labels)"
                )
        elif rank_mode is not None:
            head_pick, head_rank = self._heads_per_seq_pos(
                sample_idx, layer_idx, T_text, rank_mode,
            )
            if head_pick is None:
                self.status.setText(
                    "head coloring unavailable (nd.pkl missing or no charges/labels)"
                )

        cmap, vmin, vmax = self._build_cmap_norm(charges, use_abs)
        head_palette = gen_color_16_colors()[0] if head_pick is not None else None

        html_parts = ['<div style="line-height:1.7; font-family:monospace; font-size:11pt;">']
        for t, tok in enumerate(tokens):
            style = []
            tip = f"seq_pos={t}"
            # Heatmap background (Q-mode)
            if charges is not None and t < len(charges):
                q = charges[t]
                if not np.isnan(q):
                    val = abs(q) if use_abs else q
                    if vmax > vmin:
                        norm = (val - vmin) / (vmax - vmin)
                    else:
                        norm = 0.5
                    rgba = cmap(np.clip(norm, 0.0, 1.0))
                    bg = matplotlib.colors.to_hex(rgba)
                    fg = self._readable_fg(rgba)
                    style.append(f"background:{bg}")
                    style.append(f"color:{fg}")
                    tip += f"  q={q:.3g}"
            # Per-head coloring (H-mode)
            if head_pick is not None and t < len(head_pick) and head_pick[t] >= 0:
                h = int(head_pick[t])
                rgb = head_palette[h % len(head_palette)]
                bg = matplotlib.colors.to_hex(rgb)
                fg = self._readable_fg(rgb)
                style.append(f"background:{bg}")
                style.append(f"color:{fg}")
                tip += f"  head={h}  rank={int(head_rank[t])}"
            # Highlight clicked token
            if t == seq_pos:
                style.append("border:2px solid #ffd54a")
                style.append("font-weight:bold")
            else:
                style.append("border:1px solid transparent")
            style.append("padding:1px 4px")
            style.append("margin:1px")
            style.append("border-radius:3px")
            html_parts.append(
                f'<span style="{";".join(style)}" title="{tip}">'
                f'{self._html_escape(tok)}</span> '
            )
        html_parts.append("</div>")
        self.sentence.setHtml("".join(html_parts))

        if charges is not None and agg_mode is not None:
            qmode = "|q|" if use_abs else "signed q"
            self.status.setText(
                f"row={row}  head={head}  T_text={T_text}  "
                f"{agg_mode}({qmode}) across {self._L} layers  range=[{vmin:.3g}, {vmax:.3g}]"
            )
        elif charges is not None:
            qmode = "|q|" if use_abs else "signed q"
            self.status.setText(
                f"row={row}  layer={layer_idx}  head={head}  T_text={T_text}  "
                f"heatmap={qmode}  range=[{vmin:.3g}, {vmax:.3g}]"
            )
        elif head_pick is not None:
            valid = head_pick[head_pick >= 0]
            if valid.size:
                hist = np.bincount(valid, minlength=self._H)
                hist_str = ", ".join(f"h{h}:{c}" for h, c in enumerate(hist) if c)
            else:
                hist_str = "—"
            self.status.setText(
                f"row={row}  layer={layer_idx}  T_text={T_text}  "
                f"mode={rank_mode}  heads_picked={{{hist_str}}}"
            )
        else:
            self.status.setText(f"row={row}  T_text={T_text}  (no coloring)")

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
        """Format `(0.92)` from raw target_pred if it looks like a probability."""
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

    def _build_cmap_norm(self, charges, use_abs):
        if charges is None:
            return None, 0.0, 1.0
        finite = charges[np.isfinite(charges)]
        if finite.size == 0:
            return None, 0.0, 1.0
        if use_abs:
            cmap = mpl_cm.get_cmap('Reds')
            vmin = 0.0
            vmax = float(np.abs(finite).max()) or 1.0
        else:
            cmap = mpl_cm.get_cmap('RdBu_r')
            vabs = float(np.abs(finite).max()) or 1.0
            vmin, vmax = -vabs, vabs
        return cmap, vmin, vmax

    @staticmethod
    def _readable_fg(rgba):
        """Pick black or white text for legibility on the given background."""
        r, g, b = rgba[:3]
        # Rec.601 luma
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        return "#000" if lum > 0.55 else "#fff"

    @staticmethod
    def _html_escape(s):
        return (s.replace('&', '&amp;')
                 .replace('<', '&lt;')
                 .replace('>', '&gt;'))


# =============================================================================
