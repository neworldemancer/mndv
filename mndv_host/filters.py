"""Filter tab: label masks, charge percentile range, point masks"""


import numpy as np
from PyQt6.QtWidgets import (QVBoxLayout,
                             QHBoxLayout, QLabel, QPushButton,
                             QGroupBox, QCheckBox)



# Import centralized constants
from mndv_constants import (
    CHARGE_SLIDER_MIN, CHARGE_SLIDER_MAX, CHARGE_SLIDER_DIVISOR,
)

from mndv_host.common import (log)


class FiltersMixin:
    """Filter tab: label masks, charge percentile range, point masks — mixed into mndv.MainWindow (shares its state via self)."""

    def _rebuild_filter_tab(self):
        """Rebuild Filter tab contents from current loaded_data labels."""
        # Clear existing widgets
        while self._filter_layout.count():
            item = self._filter_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._label_checkboxes = {}

        labels = (self.loaded_data or {}).get('labels', {})
        if not labels:
            self._filter_layout.addWidget(QLabel("No labels in this dataset."))
            self._filter_layout.addStretch()
            return

        for lname, label_arr in labels.items():
            arr = label_arr.tolist() if hasattr(label_arr, 'tolist') else label_arr
            unique_vals = sorted(set(arr))
            group = QGroupBox(lname)
            group_layout = QVBoxLayout()
            group.setLayout(group_layout)

            btn_row = QHBoxLayout()
            all_btn = QPushButton("All")
            none_btn = QPushButton("None")
            btn_row.addWidget(all_btn)
            btn_row.addWidget(none_btn)
            group_layout.addLayout(btn_row)

            checkboxes = {}
            for val in unique_vals:
                cb = QCheckBox(str(val))
                cb.setChecked(True)
                cb.stateChanged.connect(self._on_filter_changed)
                group_layout.addWidget(cb)
                checkboxes[val] = cb

            self._label_checkboxes[lname] = checkboxes
            all_btn.clicked.connect(lambda _checked, cbs=checkboxes: self._set_all_checkboxes(cbs, True))
            none_btn.clicked.connect(lambda _checked, cbs=checkboxes: self._set_all_checkboxes(cbs, False))
            self._filter_layout.addWidget(group)

        self._filter_layout.addStretch()

    def _on_show_all_clicked(self):
        """Reset all label filters and the charge percentile range — show every point."""
        for checkboxes in self._label_checkboxes.values():
            for cb in checkboxes.values():
                cb.blockSignals(True)
                cb.setChecked(True)
                cb.blockSignals(False)
        self._label_filter = {}
        # Reset percentile too (also re-sends mask + re-renders)
        self._reset_charge_percentile()

    def _set_all_checkboxes(self, checkboxes, checked):
        """Bulk check/uncheck a group of checkboxes then apply filter."""
        for cb in checkboxes.values():
            cb.blockSignals(True)
            cb.setChecked(checked)
            cb.blockSignals(False)
        self._on_filter_changed()

    def _on_filter_changed(self):
        """Handle any label checkbox change — recompute mask and broadcast."""
        new_filter = {}
        for lname, checkboxes in self._label_checkboxes.items():
            checked_vals = {val for val, cb in checkboxes.items() if cb.isChecked()}
            all_vals = set(checkboxes.keys())
            # Empty or full selection = no constraint (empty = reset, avoids blank screen)
            if checked_vals and checked_vals != all_vals:
                new_filter[lname] = checked_vals
        self._label_filter = new_filter
        self._send_point_mask()
        self._render_all()

    def _compute_label_visible_mask(self):
        """Compute global boolean visibility mask from label filter, or None if no constraint."""
        labels = (self.loaded_data or {}).get('labels') or {}
        if not labels or not self._label_filter:
            return None
        n = len(next(iter(labels.values())))
        visible = np.ones(n, dtype=bool)
        for lname, label_arr in labels.items():
            if lname in self._label_filter:
                visible &= np.isin(label_arr, list(self._label_filter[lname]))
        return visible

    def _compute_charge_visible_mask(self, head_idx):
        """Compute per-head boolean visibility mask from charge percentile, or None if no constraint."""
        # Full range = no filter
        if self._charge_q_lo <= 0.0 and self._charge_q_hi >= 1.0:
            return None
        if self.loaded_data is None:
            return None
        heads = self.loaded_data.get('heads', [])
        if not (0 <= head_idx < len(heads)):
            return None
        charges = heads[head_idx].get('charges', {})
        if not charges:
            return None
        # Use the first (and typically only) named charge per head
        charge_arr = np.asarray(next(iter(charges.values())))
        if charge_arr.size == 0:
            return None
        # In abs mode, percentiles are taken over |q| so the range selects magnitude tails
        ref = np.abs(charge_arr) if self._charge_use_abs else charge_arr
        lo = np.quantile(ref, self._charge_q_lo)
        hi = np.quantile(ref, self._charge_q_hi)
        return (ref >= lo) & (ref <= hi)

    def _data_head(self, client_idx):
        """Data-head index a display client renders.

        Normally client i renders data head i; in stereo mode both views render
        data head 0 (see ``head_source``).
        """
        if 0 <= client_idx < len(self.head_source):
            return self.head_source[client_idx]
        return client_idx

    def _compute_point_mask(self, head_idx):
        """Compute int32 index array of visible points for head_idx, or None if all visible."""
        label_visible = self._compute_label_visible_mask()
        charge_visible = self._compute_charge_visible_mask(head_idx)

        if label_visible is None and charge_visible is None:
            return None
        if label_visible is None:
            visible = charge_visible
        elif charge_visible is None:
            visible = label_visible
        else:
            if len(label_visible) != len(charge_visible):
                log.warning(f"Mask size mismatch for head {head_idx}: label={len(label_visible)}, charge={len(charge_visible)}")
                return None
            visible = label_visible & charge_visible

        return None if visible.all() else np.where(visible)[0].astype(np.int32)

    def _build_point_mask_cmd(self, head_idx):
        """Build SET_POINT_MASK command dict for a specific head."""
        mask = self._compute_point_mask(head_idx)
        payload = mask.tobytes().hex() if mask is not None else None
        return {'cmd': 'SET_POINT_MASK', 'indices': payload}

    def _send_point_mask(self):
        """Send per-head point masks to all render clients."""
        if self.loaded_data is None:
            self._broadcast_to_renderers({'cmd': 'SET_POINT_MASK', 'indices': None})
            return
        for client_idx in range(self.num_clients):
            self.zmq_thread.send_command(
                client_idx, self._build_point_mask_cmd(self._data_head(client_idx)))

    # --- charge percentile helpers ---

    def _charge_slider_to_quantile(self, s: int) -> float:
        """Map slider position s to quantile q on a smooth log-tail axis.

        s = CHARGE_SLIDER_MIN → q = 10**(-MAX/DIVISOR)   (extreme low tail, e.g. 1e-8)
        s = 0                 → q = 0.5                  (median)
        s = CHARGE_SLIDER_MAX → q = 1 - 10**(-MAX/DIVISOR) (extreme high tail)

        Linear in log10(q) on the low half and linear in log10(1-q) on the high
        half, so a small step near the tails resolves a tiny quantile change while
        steps near the median move smoothly through 0.5.
        """
        if s == 0:
            return 0.5
        half = float(CHARGE_SLIDER_MAX)  # symmetric range, |MIN| == MAX
        log_half = np.log10(0.5)
        log_tail = -CHARGE_SLIDER_MAX / CHARGE_SLIDER_DIVISOR
        frac = abs(s) / half
        log_val = log_half + frac * (log_tail - log_half)
        if s < 0:
            return float(10.0 ** log_val)
        return float(1.0 - 10.0 ** log_val)

    def _format_charge_pct(self, q: float) -> str:
        """Render quantile q as a percentile string with extra precision in tails."""
        if q <= 0:
            return "0%"
        if q >= 1:
            return "100%"
        if q < 1e-3:
            return f"{q * 100:.2e}%"
        if q > 1 - 1e-3:
            return f"100 - {(1 - q) * 100:.2e}%"
        return f"{q * 100:.4f}%"

    def _apply_charge_bounds(self, lo_s: int, hi_s: int):
        """Set both charge sliders to lo_s/hi_s and refresh quantile state + labels."""
        self._charge_lo_slider.blockSignals(True)
        self._charge_hi_slider.blockSignals(True)
        self._charge_lo_slider.setValue(lo_s)
        self._charge_hi_slider.setValue(hi_s)
        self._charge_lo_slider.blockSignals(False)
        self._charge_hi_slider.blockSignals(False)
        self._charge_q_lo = self._charge_slider_to_quantile(lo_s)
        self._charge_q_hi = self._charge_slider_to_quantile(hi_s)
        self._charge_lo_label.setText(self._format_charge_pct(self._charge_q_lo))
        self._charge_hi_label.setText(self._format_charge_pct(self._charge_q_hi))

    def _on_charge_lo_changed(self, val):
        # If lo passes hi, swap so the dragged value becomes the new upper bound.
        hi_val = self._charge_hi_slider.value()
        if val > hi_val:
            self._apply_charge_bounds(hi_val, val)
        else:
            self._apply_charge_bounds(val, hi_val)

    def _on_charge_hi_changed(self, val):
        # If hi drops below lo, swap so the dragged value becomes the new lower bound.
        lo_val = self._charge_lo_slider.value()
        if val < lo_val:
            self._apply_charge_bounds(val, lo_val)
        else:
            self._apply_charge_bounds(lo_val, val)

    def _on_charge_released(self):
        """Apply the percentile mask when the user finishes dragging."""
        self._send_point_mask()
        self._render_all()

    def _on_charge_abs_toggled(self, checked: bool):
        self._charge_use_abs = bool(checked)
        # Quantile bounds are interpreted against a different reference — re-apply mask
        self._send_point_mask()
        self._render_all()

    def _reset_charge_percentile(self):
        self._charge_lo_slider.blockSignals(True)
        self._charge_hi_slider.blockSignals(True)
        self._charge_lo_slider.setValue(CHARGE_SLIDER_MIN)
        self._charge_hi_slider.setValue(CHARGE_SLIDER_MAX)
        self._charge_lo_slider.blockSignals(False)
        self._charge_hi_slider.blockSignals(False)
        self._charge_q_lo = 0.0
        self._charge_q_hi = 1.0
        self._charge_lo_label.setText(self._format_charge_pct(0.0))
        self._charge_hi_label.setText(self._format_charge_pct(1.0))
        self._send_point_mask()
        self._render_all()
