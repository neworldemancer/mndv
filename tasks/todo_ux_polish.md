# UX Polish

**Status**: Open
**Priority**: Medium — quality-of-life for v3.7.x release

Small interaction improvements gathered before release.

---

## 1. Field Scale slider — double-click to reset

- Double-click on the Field Scale slider (or its label) → set value to `1.00x`
- Implementation: subclass/intercept `mouseDoubleClickEvent` on the `SliderWidget`
  used by `FIELD_SCALE_SLIDER` (or all sliders, with reset = `slider_default`)

## 2. Field Scale slider — expand range by 1.5 orders of magnitude

- Current: `slider_min=1, slider_max=200, divisor=100` → 0.01x … 2.00x
- New: extend upper end by ~1.5 decades (factor ~31.6) → roughly 0.01x … 60x
- Confirm with user: symmetric extension on both ends, or upper-only?
- Likely better to switch the slider to a log mapping so resolution stays usable
  across the wider range — confirm

## 3. Status bar in main window

- Add a `QStatusBar` to the main `mndv.py` window (`self.statusBar()`)
- Default text: idle / project version

## 4. Head identification on hover

- When the mouse enters a head's viewport widget, the status bar shows which head
  it is (e.g., `Head 2 / 4 — head_renderer-0001`)
- Implementation: `enterEvent` / `leaveEvent` on each viewport widget → update
  status bar via signal back to the main window

## 5. Head display — double-click to maximize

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
