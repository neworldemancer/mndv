"""Unified Sample Display Client for MNDV.

One process, kind-based dispatch. The host's `LOAD_SAMPLES` only points at
the samples file (`samples.npz`); this client loads it, reads
`sample_display_kind` from the namespaced schema (see
`external/sample_display.py`), looks the kind up in
`mndv_constants.KIND_RENDERERS`, and swaps a `QStackedWidget` to the matching
renderer panel.

Adding a new sample kind:
    1. Add a row to `KIND_RENDERERS` in `mndv_constants.py`.
    2. Implement the renderer class in this file (extend `BaseRenderer`).

The renderer dispatch table at the bottom of this file is built from
`KIND_RENDERERS` by `globals()[cls_name]`, so the names must match.

Usage:
    python display_client.py --port 5555 --name display
"""

import argparse
import json
import logging
import sys
import traceback
from pathlib import Path

import numpy as np
import zmq

from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QGroupBox, QHBoxLayout, QLabel,
    QSlider, QStackedWidget, QTextBrowser, QVBoxLayout, QWidget,
)

import matplotlib
from matplotlib import cm as mpl_cm
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from mndv_constants import KIND_RENDERERS
from mndv_data import gen_color_16_colors


log = None  # set in main()


# =============================================================================
# Logging
# =============================================================================

def setup_logger(name="display"):
    log_dir = Path(__file__).parent / "logs"
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / f"log_display_{name}.log"

    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    fh = logging.FileHandler(log_file, mode='w', encoding='utf-8')
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter('%(asctime)s | %(levelname)s | %(message)s'))
    logger.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter('%(asctime)s | %(message)s', datefmt='%H:%M:%S'))
    logger.addHandler(ch)
    return logger


# =============================================================================
# ZMQ thread (DEALER → host ROUTER) — same shape as image_display_client.py
# =============================================================================

class ZMQDisplayClient(QThread):
    message_received = pyqtSignal(dict)
    connected = pyqtSignal(str)

    def __init__(self, port, client_name, parent=None):
        super().__init__(parent)
        self.port = port
        self.client_name = client_name
        self.client_id = f"display-{self.client_name}"
        self.running = True
        self.context = None
        self.socket = None

    def run(self):
        log.info(f"ZMQ thread starting, connecting to port {self.port}")
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.DEALER)
        self.socket.setsockopt(zmq.IDENTITY, self.client_id.encode())
        self.socket.setsockopt(zmq.SNDHWM, 0)
        self.socket.setsockopt(zmq.RCVHWM, 0)
        self.socket.connect(f"tcp://127.0.0.1:{self.port}")

        log.info(f"Registering as '{self.client_id}'")
        self._send({'type': 'REGISTER_DISP'})
        self.connected.emit(f"localhost:{self.port}")

        while self.running:
            try:
                if self.socket.poll(100):
                    msg = self.socket.recv_json()
                    log.debug(f"Received: {msg}")
                    response = {'ok': True}
                    cmd = msg.get('type', msg.get('cmd', ''))
                    if cmd == 'QUIT':
                        response['quit'] = True
                    elif cmd == 'PING':
                        response['msg'] = 'pong'
                    self._send(response)
                    self.message_received.emit(msg)
            except zmq.ZMQError as e:
                log.warning(f"ZMQ error, stopping: {e}\n{traceback.format_exc()}")
                break
            except json.JSONDecodeError as e:
                log.warning(f"JSON decode error: {e}\n{traceback.format_exc()}")
            except Exception as e:
                log.error(f"Unexpected error: {e}\n{traceback.format_exc()}")

        if self.socket:
            self.socket.close()
        if self.context:
            self.context.term()
        log.info("ZMQ thread stopped")

    def _send(self, msg_dict):
        msg_dict['client_id'] = self.client_id
        if self.socket:
            try:
                self.socket.send_json(msg_dict, zmq.NOBLOCK)
            except zmq.ZMQError:
                pass

    def stop(self):
        self.running = False


# =============================================================================
# Renderer base + helpers
# =============================================================================

def _load_npz_dict(npz_path):
    """Load samples.npz into a plain dict (decouples from NpzFile lifetime)."""
    with np.load(npz_path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _load_nd_pickle(nd_path):
    """Load nd.pkl. Returns the dict or None on missing/corrupt."""
    import pickle
    try:
        with open(nd_path, 'rb') as f:
            return pickle.load(f)
    except Exception as e:
        log.warning(f"Failed to load nd.pkl at {nd_path}: {e}")
        return None


class BaseRenderer(QWidget):
    """Common skeleton for all kind-specific panels.

    The dispatcher loads both `samples.npz` (handed in as `data`) and
    `nd.pkl` (`nd_data`, may be None) at LOAD_SAMPLES time and hands them
    here. `labels` is a back-compat shortcut: if the host broadcast labels
    we use them; otherwise we read `nd_data['labels']`. Renderers needing
    per-point charges read them off `nd_data['heads'][head]['charges']`.
    """

    KIND = None  # overridden by subclasses; informational

    def __init__(self, parent=None):
        super().__init__(parent)
        self.data = None         # dict from samples.npz
        self.nd_data = None      # dict from nd.pkl (or None)
        self.labels = None       # per-point labels dict
        self.data_dir = None
        # Layer/head extents and per-(layer, mode) rank cache. Renderers
        # using `_heads_per_seq_pos` rely on these; benign for ones that
        # don't.
        self._L = 0
        self._H = 0
        self._rank_cache = {}            # (layer, mode) → (H, M) int ranks
        self._layer_indices_cache = {}   # layer → (M,) global indices

    def attach(self, data: dict, labels: dict, data_dir: Path, nd_data: dict | None = None):
        self.data = data
        self.nd_data = nd_data
        self.data_dir = Path(data_dir) if data_dir else None
        # Prefer host-broadcast labels (already JSON-decoded) if present;
        # otherwise fall back to nd.pkl labels.
        if labels:
            self.labels = labels
        elif nd_data is not None:
            self.labels = nd_data.get('labels') or {}
        else:
            self.labels = {}
        # Discover layer / head extents up-front so subclasses can size
        # navigation widgets in `_on_loaded`.
        layer_arr = self._label_array('layer_idx')
        self._L = (int(layer_arr.max()) + 1) if layer_arr is not None and layer_arr.size else 0
        heads = self.nd_data.get('heads') if self.nd_data is not None else None
        self._H = len(heads) if heads else 0
        self._rank_cache.clear()
        self._layer_indices_cache.clear()
        self._on_loaded()

    def clear(self):
        self.data = None
        self.nd_data = None
        self.labels = None
        self.data_dir = None
        self._L = 0
        self._H = 0
        self._rank_cache.clear()
        self._layer_indices_cache.clear()
        self._on_cleared()

    def display_point(self, point_id: int, head: int):
        if self.data is None or point_id < 0:
            return
        try:
            self._on_point(point_id, head)
        except Exception as e:
            log.error(f"{type(self).__name__}.display_point({point_id}) failed: {e}\n"
                      f"{traceback.format_exc()}")

    # ----- subclass hooks -----

    def _on_loaded(self):
        pass

    def _on_cleared(self):
        pass

    def _on_point(self, point_id: int, head: int):
        pass

    # ----- helpers -----

    def _label_at(self, name, point_id, default=None):
        vals = self.labels.get(name) if self.labels else None
        if vals is None:
            return default
        if isinstance(vals, np.ndarray):
            vals = vals.tolist()
        if 0 <= point_id < len(vals):
            return vals[point_id]
        return default

    def _label_array(self, name):
        """Return per-point labels as an `(S,)` ndarray (for vectorized lookup)."""
        vals = self.labels.get(name) if self.labels else None
        if vals is None:
            return None
        return np.asarray(vals)

    def _charges_for_head(self, head_idx, charge_name=None):
        """Return per-point `(S,)` charge array for `head_idx`, or None.

        If `charge_name` is None, picks the first charge stored on that head
        (matches the host's per-head percentile filter convention).
        """
        if self.nd_data is None:
            return None
        heads = self.nd_data.get('heads')
        if not heads or not (0 <= head_idx < len(heads)):
            return None
        charges = heads[head_idx].get('charges') or {}
        if not charges:
            return None
        if charge_name is None:
            charge_name = next(iter(charges))
        arr = charges.get(charge_name)
        return np.asarray(arr) if arr is not None else None

    def _ensure_layer_ranks(self, layer_idx, mode):
        """Return `(ranks (H, M), layer_global (M,))` for `(layer, mode)`.

        `ranks[h, k]` is the descending rank of `charges_h` at layer-slice
        position `k` (0 = most extreme by `mode ∈ {'top_pos','top_neg','top_abs'}`);
        `layer_global[k]` is the global point index. Cached per
        `(layer, mode)` — invalidated on `attach`/`clear`.
        """
        if self._H <= 0:
            return None, None
        layer_arr = self._label_array('layer_idx')
        if layer_arr is None:
            return None, None
        layer_idx = int(layer_idx)
        layer_global = self._layer_indices_cache.get(layer_idx)
        if layer_global is None:
            layer_global = np.where(layer_arr == layer_idx)[0]
            self._layer_indices_cache[layer_idx] = layer_global
        if layer_global.size == 0:
            return None, None
        cached = self._rank_cache.get((layer_idx, mode))
        if cached is not None:
            return cached, layer_global
        M = layer_global.size
        ranks = np.full((self._H, M), -1, dtype=int)
        for h in range(self._H):
            q_h = self._charges_for_head(h)
            if q_h is None:
                continue
            q_layer = q_h[layer_global]
            if mode == 'top_pos':
                order = np.argsort(-q_layer, kind='stable')
            elif mode == 'top_neg':
                order = np.argsort(q_layer, kind='stable')
            elif mode == 'top_abs':
                order = np.argsort(-np.abs(q_layer), kind='stable')
            else:
                continue
            ranks[h, order] = np.arange(M)
        self._rank_cache[(layer_idx, mode)] = ranks
        return ranks, layer_global

    def _charges_per_seq_pos(self, sample_idx, layer_idx, head, T):
        """Return `(T,)` per-seq_pos charges for a (sample, layer, head).

        Positions not present in the data are NaN. Used by both heatmaps
        (text) and charge curves (time-series).
        """
        q = self._charges_for_head(int(head))
        sample_arr = self._label_array('sample_idx')
        layer_arr = self._label_array('layer_idx')
        seq_arr = self._label_array('seq_pos')
        if q is None or sample_arr is None or seq_arr is None:
            return None
        mask = (sample_arr == int(sample_idx))
        if layer_arr is not None:
            mask &= (layer_arr == int(layer_idx))
        idx = np.where(mask)[0]
        if idx.size == 0:
            return None
        seqs = seq_arr[idx].astype(int)
        vals = q[idx]
        out = np.full(T, np.nan)
        in_range = (seqs >= 0) & (seqs < T)
        out[seqs[in_range]] = vals[in_range]
        return out

    def _charges_aggregate_layers(self, sample_idx, head, T, use_abs, agg):
        """Return (T,) charges aggregated across all layers for (sample, head).

        agg: 'sum' | 'rms'. use_abs applies abs per-layer before aggregating.
        """
        layer_arr = self._label_array('layer_idx')
        if layer_arr is None:
            return None
        layers = np.unique(layer_arr).astype(int)
        stacked = []
        for layer in layers:
            q = self._charges_per_seq_pos(sample_idx, layer, head, T)
            if q is not None:
                stacked.append(q)
        if not stacked:
            return None
        arr = np.array(stacked)  # (L, T)
        if use_abs:
            arr = np.abs(arr)
        if agg == 'sum':
            return np.nansum(arr, axis=0)
        return np.sqrt(np.nanmean(arr ** 2, axis=0))  # rms

    # ----- slider helpers (used by renderers with layer/head sliders) -----

    @staticmethod
    def _configure_slider(slider, value_label, n):
        slider.blockSignals(True)
        if n > 0:
            slider.setMinimum(0)
            slider.setMaximum(max(0, n - 1))
            slider.setValue(0)
            slider.setEnabled(True)
            value_label.setText("0")
        else:
            slider.setMinimum(0)
            slider.setMaximum(0)
            slider.setEnabled(False)
            value_label.setText("--")
        slider.blockSignals(False)

    @staticmethod
    def _set_slider_silent(slider, value_label, value):
        slider.blockSignals(True)
        slider.setValue(int(value))
        value_label.setText(str(int(value)))
        slider.blockSignals(False)

    def _heads_per_seq_pos(self, sample_idx, layer_idx, T, mode):
        """Return `(head_pick (T,), head_rank (T,))` int arrays.

        For each `seq_pos t ∈ [0, T)` of `sample_idx` at the clicked layer,
        pick the head where this point's charge has the most extreme rank
        under `mode`. `-1` for tokens not present in the data.
        """
        ranks, layer_global = self._ensure_layer_ranks(layer_idx, mode)
        if ranks is None:
            return None, None
        sample_arr = self._label_array('sample_idx')
        seq_arr = self._label_array('seq_pos')
        if sample_arr is None or seq_arr is None:
            return None, None
        sample_in_layer = sample_arr[layer_global] == int(sample_idx)
        idx_in_layer = np.where(sample_in_layer)[0]
        seqs = seq_arr[layer_global[idx_in_layer]].astype(int)
        head_pick = np.full(T, -1, dtype=int)
        head_rank = np.full(T, -1, dtype=int)
        for k, t in zip(idx_in_layer, seqs):
            if 0 <= t < T:
                col = ranks[:, k]
                valid = col >= 0
                if not valid.any():
                    continue
                col_masked = np.where(valid, col, np.iinfo(int).max)
                h_best = int(np.argmin(col_masked))
                head_pick[t] = h_best
                head_rank[t] = int(col_masked[h_best])
        return head_pick, head_rank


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


# =============================================================================
# Renderer dispatch table — built from KIND_RENDERERS
# =============================================================================

def _build_dispatch():
    out = {}
    for kind, cls_name in KIND_RENDERERS.items():
        cls = globals().get(cls_name)
        if cls is None:
            log.warning(f"KIND_RENDERERS: class {cls_name!r} for kind {kind!r} not found")
            continue
        out[kind] = cls
    return out


# =============================================================================
# Main window
# =============================================================================

class DisplayClient(QWidget):
    def __init__(self, zmq_port=5555, client_name="display"):
        super().__init__()
        self.client_name = client_name
        self.setWindowTitle(f"Sample Display [{client_name}]")
        self.setMinimumSize(420, 480)
        ico = Path(__file__).parent / "ico" / "MNDV.ico"
        if ico.exists():
            self.setWindowIcon(QIcon(str(ico)))

        self.dispatch = _build_dispatch()
        self.renderers: dict[str, BaseRenderer] = {}
        self.active_kind = None

        self._init_ui()

        self.zmq_thread = ZMQDisplayClient(zmq_port, client_name)
        self.zmq_thread.message_received.connect(self._on_message)
        self.zmq_thread.connected.connect(self._on_connected)
        self.zmq_thread.start()

    # ----- UI -----

    def _init_ui(self):
        layout = QVBoxLayout(self)

        self.connection_label = QLabel("Connecting…")
        self.connection_label.setStyleSheet("color: orange;")
        layout.addWidget(self.connection_label)

        self.kind_label = QLabel("kind: —")
        self.kind_label.setStyleSheet("color: #888;")
        layout.addWidget(self.kind_label)

        self.stack = QStackedWidget()
        # Idle placeholder shown until LOAD_SAMPLES arrives.
        self._idle_panel = QLabel("Waiting for sample data…")
        self._idle_panel.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._idle_panel.setStyleSheet("color: #888;")
        self.stack.addWidget(self._idle_panel)
        layout.addWidget(self.stack, 1)

    # ----- ZMQ message handling -----

    def _on_connected(self, addr):
        log.info(f"Connected to {addr}")
        self.connection_label.setText(f"Connected to {addr}")
        self.connection_label.setStyleSheet("color: green;")

    def _on_message(self, msg):
        msg_type = msg.get('type')
        log.debug(f"Message: type={msg_type}")

        if msg_type == 'QUIT':
            log.info("QUIT received")
            QTimer.singleShot(300, self.close)

        elif msg_type == 'LOAD_SAMPLES':
            self._handle_load(msg)

        elif msg_type == 'CLEAR_SAMPLES':
            self._handle_clear()

        elif msg_type == 'POINT_QUERY':
            self._handle_point(msg)

        else:
            log.debug(f"Ignoring message type: {msg_type}")

    def _handle_load(self, msg):
        samples_file = msg.get('samples_file')
        data_dir = msg.get('data_dir')
        labels = msg.get('labels') or {}

        if not samples_file or not data_dir:
            log.warning(f"LOAD_SAMPLES: missing samples_file/data_dir ({msg})")
            self._show_idle("Bad LOAD_SAMPLES (missing fields)")
            return

        samples_path = Path(data_dir) / samples_file
        if not samples_path.exists():
            log.info(f"LOAD_SAMPLES: {samples_path} missing — entering idle state")
            self._show_idle(f"No samples file at {samples_path.name}")
            return

        # Kind dispatch lives in the file. Only namespaced .npz (with
        # sample_display_kind) reaches a renderer; legacy .pkl loads are
        # ignored here (they belong to deprecated display clients).
        if samples_path.suffix.lower() != '.npz':
            log.info(f"Ignoring non-npz samples file: {samples_path.name}")
            self._show_idle(f"Unsupported file type: {samples_path.name}")
            return

        try:
            data = _load_npz_dict(samples_path)
        except Exception as e:
            log.error(f"Failed to load {samples_path}: {e}\n{traceback.format_exc()}")
            self._show_idle("Failed to load samples (see log)")
            return

        # Co-load nd.pkl from the same dir so renderers can reach
        # per-point charges (heatmaps etc) without a separate broadcast.
        nd_path = Path(data_dir) / 'nd.pkl'
        nd_data = _load_nd_pickle(nd_path) if nd_path.exists() else None
        if nd_data is None:
            log.info(f"{nd_path.name}: not loaded — renderers needing charges will be limited")

        kind_arr = data.get('sample_display_kind')
        kind = str(kind_arr) if kind_arr is not None else None
        if kind is None:
            log.info(f"{samples_path.name}: no sample_display_kind — falling back to generic")
            kind = 'generic'

        cls = self.dispatch.get(kind)
        if cls is None:
            log.warning(f"Unknown kind {kind!r} in {samples_path.name} — falling back to generic")
            cls = self.dispatch.get('generic', GenericRenderer)
            kind = 'generic'

        renderer = self._get_or_create_renderer(kind, cls)
        renderer.attach(data, labels, data_dir, nd_data=nd_data)
        self._activate(kind, renderer)

    def _handle_clear(self):
        log.info("CLEAR_SAMPLES")
        for r in self.renderers.values():
            r.clear()
        self._show_idle("Samples cleared")

    def _handle_point(self, msg):
        if self.active_kind is None:
            return
        renderer = self.renderers.get(self.active_kind)
        if renderer is None:
            return
        renderer.display_point(int(msg.get('point_id', -1)),
                               int(msg.get('head', 0)))

    # ----- renderer activation -----

    def _get_or_create_renderer(self, kind, cls):
        if kind not in self.renderers:
            r = cls()
            self.renderers[kind] = r
            self.stack.addWidget(r)
        return self.renderers[kind]

    def _activate(self, kind, renderer):
        self.active_kind = kind
        self.kind_label.setText(f"kind: {kind}")
        self.kind_label.setStyleSheet("color: #4a4;")
        self.stack.setCurrentWidget(renderer)

    def _show_idle(self, message):
        self.active_kind = None
        self.kind_label.setText("kind: —")
        self.kind_label.setStyleSheet("color: #888;")
        self._idle_panel.setText(message)
        self.stack.setCurrentWidget(self._idle_panel)

    # ----- shutdown -----

    def closeEvent(self, event):
        log.info("Closing display client…")
        self.zmq_thread.stop()
        self.zmq_thread.wait()
        log.info("Display client closed")
        super().closeEvent(event)


def main():
    global log
    parser = argparse.ArgumentParser(description='Unified Sample Display Client for MNDV')
    parser.add_argument('--port', type=int, default=5555,
                        help='ZMQ port to connect to (default: 5555)')
    parser.add_argument('--name', type=str, default='display',
                        help='Client name (default: display)')
    args = parser.parse_args()

    log = setup_logger(args.name)
    log.info("=" * 50)
    log.info(f"Display client starting: name={args.name}, port={args.port}")
    log.info(f"Registered kinds: {sorted(KIND_RENDERERS.keys())}")

    app = QApplication(sys.argv)
    window = DisplayClient(zmq_port=args.port, client_name=args.name)
    window.show()
    log.info("Window shown, entering event loop")
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
