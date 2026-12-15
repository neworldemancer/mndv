"""TimeSeriesRegressionRenderer — time-series regression samples, charge curve."""

import logging

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QSlider,
    QVBoxLayout,
)

from mndv_data import gen_color_16_colors
from mndv_display.base import BaseRenderer

# Child of the 'mndv_display' logger; display_client.setup_logger() attaches the file handler there.
log = logging.getLogger(__name__)


# =============================================================================
# Time-series regression renderer — concrete (climate has data)
# =============================================================================

class TimeSeriesRegressionRenderer(BaseRenderer):
    """Climate-style: stacked plots (one per channel) of the input/target
    series for the selected sample, with a vertical band marking the clicked
    `seq_pos`. When `nd.pkl` is available, also adds:
      - a charge curve subplot (q for the slider-selected head + layer)
      - an optional head-activity strip (per-t head with most extreme rank
        at the clicked layer; mode chosen via the Heads combo)

    Schema: `sample_display_input_series` / `target_true` / `target_pred`
    per `external/sample_display.py`. Reused for `sequence_prediction`
    (peaks) since the schema matches.
    """

    KIND = 'time_series_regression'
    BAND_HALF_WIDTH = 1  # ±1 timestep around the clicked seq_pos

    HEADS_NONE = "Heads: none"
    HEADS_TOP_POS = "Heads: top +q"
    HEADS_TOP_NEG = "Heads: top -q"
    HEADS_TOP_ABS = "Heads: top |q|"

    _HEAD_MODES = {
        HEADS_TOP_POS: 'top_pos',
        HEADS_TOP_NEG: 'top_neg',
        HEADS_TOP_ABS: 'top_abs',
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)

        info_box = QGroupBox("Sample")
        info_layout = QHBoxLayout(info_box)
        self.sample_label = QLabel("sample_idx: --")
        self.seq_label = QLabel("seq_pos: --")
        self.target_label = QLabel("target_true / target_pred: --")
        info_layout.addWidget(self.sample_label)
        info_layout.addWidget(self.seq_label)
        info_layout.addWidget(self.target_label, 1)
        layout.addWidget(info_box)

        # Heads-mode combo (None / top +q / top -q / top |q|)
        ctrl = QHBoxLayout()
        ctrl.addWidget(QLabel("Heads:"))
        self.heads_combo = QComboBox()
        self.heads_combo.addItems([
            self.HEADS_NONE, self.HEADS_TOP_POS,
            self.HEADS_TOP_NEG, self.HEADS_TOP_ABS,
        ])
        self.heads_combo.currentTextChanged.connect(lambda _: self._repaint())
        ctrl.addWidget(self.heads_combo)
        ctrl.addStretch(1)
        layout.addLayout(ctrl)

        # Layer / head sliders — same shape as TextClassificationRenderer.
        self.layer_slider = QSlider(Qt.Orientation.Horizontal)
        self.layer_slider.setMinimum(0); self.layer_slider.setMaximum(0)
        self.layer_slider.setEnabled(False)
        self.layer_value = QLabel("--"); self.layer_value.setMinimumWidth(28)
        self.layer_slider.valueChanged.connect(self._on_layer_slider)
        nav_layer = QHBoxLayout()
        nav_layer.addWidget(QLabel("Layer:"))
        nav_layer.addWidget(self.layer_slider, 1)
        nav_layer.addWidget(self.layer_value)
        layout.addLayout(nav_layer)

        self.head_slider = QSlider(Qt.Orientation.Horizontal)
        self.head_slider.setMinimum(0); self.head_slider.setMaximum(0)
        self.head_slider.setEnabled(False)
        self.head_value = QLabel("--"); self.head_value.setMinimumWidth(28)
        self.head_slider.valueChanged.connect(self._on_head_slider)
        nav_head = QHBoxLayout()
        nav_head.addWidget(QLabel("Head:"))
        nav_head.addWidget(self.head_slider, 1)
        nav_head.addWidget(self.head_value)
        layout.addLayout(nav_head)

        self.figure = Figure(figsize=(6, 7), tight_layout=True)
        self.canvas = FigureCanvas(self.figure)
        layout.addWidget(self.canvas, 1)

        self.status = QLabel("(no samples loaded)")
        layout.addWidget(self.status)

        self._last_point = None  # (sample_idx, layer_idx, seq_pos, head, row)

    # ----- lifecycle -----

    def _on_loaded(self):
        d = self.data
        for required in ('sample_display_input_series',
                         'sample_display_target_true',
                         'sample_display_target_pred'):
            if required not in d:
                self.status.setText(f"missing {required} — cannot render")
                self._draw_empty()
                return
        # `_L`, `_H` set by BaseRenderer.attach.
        self._configure_slider(self.layer_slider, self.layer_value, self._L)
        self._configure_slider(self.head_slider, self.head_value, self._H)

        names = d.get('sample_display_input_names')
        names = list(names) if names is not None else None
        self.status.setText(
            f"loaded: input={d['sample_display_input_series'].shape}, "
            f"channels={names}, L={self._L}, H={self._H}"
        )
        self._draw_empty("Click a point to inspect a time step")
        self._last_point = None

    def _on_cleared(self):
        self.sample_label.setText("sample_idx: --")
        self.seq_label.setText("seq_pos: --")
        self.target_label.setText("target_true / target_pred: --")
        self.status.setText("(no samples loaded)")
        self._configure_slider(self.layer_slider, self.layer_value, 0)
        self._configure_slider(self.head_slider, self.head_value, 0)
        self._last_point = None
        self._draw_empty()

    def _on_point(self, point_id, head):
        d = self.data
        sample_idx = self._label_at('sample_idx', point_id)
        layer_idx = self._label_at('layer_idx', point_id, default=0)
        seq_pos = self._label_at('seq_pos', point_id)

        sd_sample_idx = d.get('sample_display_sample_idx')
        if sample_idx is None or sd_sample_idx is None:
            self.status.setText(f"point {point_id}: missing sample_idx label")
            return
        rows = np.where(np.asarray(sd_sample_idx) == int(sample_idx))[0]
        if rows.size == 0:
            self.status.setText(
                f"point {point_id}: sample_idx={sample_idx} not in samples.npz "
                f"(B={len(sd_sample_idx)})"
            )
            return
        row = int(rows[0])

        seq_int = int(seq_pos) if isinstance(seq_pos, (int, np.integer)) else 0
        self._last_point = (int(sample_idx), int(layer_idx), seq_int, int(head), row)

        self._set_slider_silent(self.layer_slider, self.layer_value, int(layer_idx))
        self._set_slider_silent(self.head_slider, self.head_value, int(head))

        self.sample_label.setText(f"sample_idx: {sample_idx} (row {row})")
        self.seq_label.setText(f"seq_pos: {seq_pos}")
        self._repaint()

    # ----- slider handlers -----

    def _on_layer_slider(self, val):
        self.layer_value.setText(str(int(val)))
        if self._last_point is None:
            return
        s, _, t, h, row = self._last_point
        self._last_point = (s, int(val), t, h, row)
        self._repaint()

    def _on_head_slider(self, val):
        self.head_value.setText(str(int(val)))
        if self._last_point is None:
            return
        s, l, t, _, row = self._last_point
        self._last_point = (s, l, t, int(val), row)
        # Charge curve depends on head; head-activity strip does not. Either
        # way a redraw is cheap.
        self._repaint()

    # ----- drawing -----

    def _draw_empty(self, message=None):
        self.figure.clear()
        if message:
            ax = self.figure.add_subplot(111)
            ax.text(0.5, 0.5, message, ha='center', va='center',
                    transform=ax.transAxes, color='#888')
            ax.axis('off')
        self.canvas.draw_idle()

    def _repaint(self):
        if self._last_point is None or self.data is None:
            return
        sample_idx, layer_idx, seq_pos, head, row = self._last_point

        d = self.data
        inp = np.asarray(d['sample_display_input_series'])     # (B, T, C)
        tgt_true = np.asarray(d['sample_display_target_true']) # (B, T, C')
        tgt_pred = np.asarray(d['sample_display_target_pred']) # (B, T, C')

        in_names = d.get('sample_display_input_names')
        in_names = list(in_names) if in_names is not None else None
        tgt_names = d.get('sample_display_target_names')
        tgt_names = list(tgt_names) if tgt_names is not None else None

        C = inp.shape[2]
        T = inp.shape[1]

        # Charge curve + head-activity strip availability
        charges = self._charges_per_seq_pos(sample_idx, layer_idx, head, T)
        heads_mode = self._HEAD_MODES.get(self.heads_combo.currentText())
        head_pick = head_rank = None
        if heads_mode is not None:
            head_pick, head_rank = self._heads_per_seq_pos(
                sample_idx, layer_idx, T, heads_mode,
            )

        # Decide subplot grid: C series + (charge curve if available) +
        # (head strip if mode set & data available).
        n_extra = (1 if charges is not None else 0) + (1 if head_pick is not None else 0)
        n_rows = C + n_extra
        # Strip is short; everything else is taller. Use height_ratios.
        hratios = [3] * C + ([2] if charges is not None else []) + (
            [0.6] if head_pick is not None else [])

        self.figure.clear()
        gs = self.figure.add_gridspec(n_rows, 1, height_ratios=hratios)
        axes_series = [self.figure.add_subplot(gs[c, 0]) for c in range(C)]
        # Share x across all panels.
        for ax in axes_series[1:]:
            ax.sharex(axes_series[0])
        ax_charge = ax_strip = None
        next_row = C
        if charges is not None:
            ax_charge = self.figure.add_subplot(gs[next_row, 0], sharex=axes_series[0])
            next_row += 1
        if head_pick is not None:
            ax_strip = self.figure.add_subplot(gs[next_row, 0], sharex=axes_series[0])

        x = np.arange(T)

        # Series subplots
        for c, ax in enumerate(axes_series):
            label_in = in_names[c] if in_names is not None else f'in[{c}]'
            ax.plot(x, inp[row, :, c], color='C0', label=label_in)
            if tgt_names is not None and label_in.lstrip('ig_') in tgt_names:
                tc = tgt_names.index(label_in.lstrip('ig_'))
                ax.plot(x, tgt_true[row, :, tc], color='C2', linestyle='--',
                        label=f'true[{tgt_names[tc]}]')
                ax.plot(x, tgt_pred[row, :, tc], color='C3', linestyle=':',
                        label=f'pred[{tgt_names[tc]}]')
            elif c < tgt_true.shape[2]:
                ax.plot(x, tgt_true[row, :, c], color='C2', linestyle='--',
                        label='true')
                ax.plot(x, tgt_pred[row, :, c], color='C3', linestyle=':',
                        label='pred')
            self._mark_seq_pos(ax, seq_pos, T)
            ax.set_ylabel(label_in, fontsize=8)
            ax.legend(fontsize=7, loc='upper right')
            ax.grid(True, alpha=0.3)
            ax.tick_params(labelbottom=False)

        # Charge curve subplot
        if ax_charge is not None:
            ax_charge.plot(x, charges, color='#cc6', linewidth=1.2,
                           label=f'q[h={head}, l={layer_idx}]')
            ax_charge.fill_between(x, 0, charges, color='#cc6', alpha=0.18,
                                   where=np.isfinite(charges))
            ax_charge.axhline(0, color='#888', linewidth=0.6, alpha=0.6)
            self._mark_seq_pos(ax_charge, seq_pos, T)
            ax_charge.set_ylabel("q", fontsize=8)
            ax_charge.legend(fontsize=7, loc='upper right')
            ax_charge.grid(True, alpha=0.3)
            ax_charge.tick_params(labelbottom=(ax_strip is None))

        # Head-activity strip (one row of colored squares)
        if ax_strip is not None:
            palette = gen_color_16_colors()[0]   # (16, 3)
            colors_t = np.full((T, 3), 0.27, dtype=float)  # neutral '#444'
            for t in range(T):
                h = int(head_pick[t])
                if h >= 0:
                    colors_t[t] = palette[h % len(palette)]
            ax_strip.imshow(colors_t.reshape(1, T, 3), aspect='auto',
                            extent=(-0.5, T - 0.5, 0, 1), interpolation='nearest')
            ax_strip.set_ylim(0, 1)
            ax_strip.set_yticks([])
            ax_strip.set_ylabel("head", fontsize=8)
            self._mark_seq_pos(ax_strip, seq_pos, T, vline_only=True)

        # Final x-axis label on the bottom-most axis
        bottom = ax_strip if ax_strip is not None else (
            ax_charge if ax_charge is not None else axes_series[-1])
        bottom.set_xlabel("seq_pos")
        bottom.tick_params(labelbottom=True)

        # Header target text
        if isinstance(seq_pos, (int, np.integer)) and tgt_names is not None:
            try:
                tt = tgt_true[row, seq_pos]
                tp = tgt_pred[row, seq_pos]
                vals_t = ", ".join(f"{n}={v:.3f}" for n, v in zip(tgt_names, tt))
                vals_p = ", ".join(f"{n}={v:.3f}" for n, v in zip(tgt_names, tp))
                self.target_label.setText(f"true: {vals_t}   |   pred: {vals_p}")
            except Exception:
                self.target_label.setText("target: (unavailable)")

        # Status: include a head-pick histogram when available
        bits = [f"row={row}", f"layer={layer_idx}", f"head={head}",
                f"seq_pos={seq_pos}"]
        if head_pick is not None:
            valid = head_pick[head_pick >= 0]
            if valid.size:
                hist = np.bincount(valid, minlength=self._H)
                hist_str = ", ".join(f"h{h}:{c}" for h, c in enumerate(hist) if c)
            else:
                hist_str = "—"
            bits.append(f"mode={heads_mode}")
            bits.append(f"heads_picked={{{hist_str}}}")
        self.status.setText("  ".join(bits))
        self.canvas.draw_idle()

    def _mark_seq_pos(self, ax, seq_pos, T, vline_only=False):
        if not isinstance(seq_pos, (int, np.integer)) or not (0 <= seq_pos < T):
            return
        if not vline_only:
            lo = max(0, seq_pos - self.BAND_HALF_WIDTH)
            hi = min(T - 1, seq_pos + self.BAND_HALF_WIDTH)
            ax.axvspan(lo, hi, color='red', alpha=0.18)
        ax.axvline(seq_pos, color='red', alpha=0.6, linewidth=1)
