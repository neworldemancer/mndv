"""BaseRenderer and dataset loaders shared by all display renderers."""

import logging
import traceback
from pathlib import Path

import numpy as np

from PyQt6.QtWidgets import (
    QWidget,
)



# Child of the 'mndv_display' logger; display_client.setup_logger() attaches the file handler there.
log = logging.getLogger(__name__)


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
