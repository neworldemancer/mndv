# UX Polish

**Status**: Done — all 5 items shipped in v3.7.7
**Priority**: Medium — quality-of-life for v3.7.x release

Small interaction improvements gathered before release.

---

## 1. Field Scale slider — double-click to reset  *(done v3.7.7)*

- Generalized to **all sliders**: every `SliderWidget` resets to `slider_default`
  on double-click via the new `DoubleClickResetSlider` subclass.

## 2. Field Scale slider — expand range, log mapping  *(done v3.7.7)*

- `SliderConfig` gained a `log_scale: bool` flag → `display = 10**(slider_value / divisor)`.
- `FIELD_SCALE_SLIDER`: `slider_min=-350, slider_max=180, slider_default=0,
  display_divisor=100, log_scale=True` → range `~3.16e-4x … ~63x`, default `1.00x`,
  symmetric around the neutral 1.0x.

## 3. Status bar in main window  *(done v3.7.7)*

- `statusBar()` added; initialized to a default `Ready – ...` message.

## 4. Head identification on hover  *(done v3.7.7)*

- `ViewportWidget.hover_entered` / `hover_left` signals (PyQt) emit `client_id`;
  main window writes `Head N / total  (head_renderer-NNNN)` while hovered, restores
  default on leave.

## 5. Head display — double-click to maximize  *(done v3.7.7)*

- `ViewportWidget.double_clicked(int)` signal fires on left double-click.
- `MainWindow._on_viewport_double_clicked` toggles maximize/restore. Maximize:
  capture original `(row, col, rspan, cspan)` via `QGridLayout.getItemPosition`,
  hide siblings, re-add widget spanning the full grid `(0, 0, rows, cols)`,
  `raise_()`. Restore: undo. Camera state untouched. State auto-cleared on grid
  rebuild.

- Double-click on a head's display widget:
  - Expand it to fill the entire heads block (covering siblings)
  - Raise it to the top of the z-order
- Second double-click on the same widget:
  - Restore original geometry + z-order

Implementation notes:
- Track per-head `_original_geometry` and `_original_z_index` before maximizing
- Use `widget.raise_()` / `widget.lower()` for z-order if widgets share a parent;
  for grid/box layouts, may need to reparent or temporarily hide siblings
- Keep aspect ratio + camera state untouched — only the widget rect changes
- Mouse double-click handler on the viewport widget itself (not the rendered
  image inside, to avoid swallowing pan/zoom drags)

---

## Files likely touched

| File | Change |
|------|--------|
| `mndv_widgets.py` | `SliderWidget` double-click reset; possibly log-slider variant |
| `mndv_constants.py` | Updated `FIELD_SCALE_SLIDER` range / log mapping |
| `mndv.py` | `QStatusBar`, viewport hover wiring, viewport maximize/restore |
| `CHANGELOG.md` | UX polish entry under v3.7.x |
