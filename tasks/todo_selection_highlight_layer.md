# Selection Highlight Layer — Second Point Cloud in Renderer

**Status**: Open
**Priority**: medium — cross-head selection feedback; foundation for display↔renderer linking
**Touches**: `mndv_cli.py` (scene: 2nd cloud), `mndv_render/commands.py` (new command + `docs/zmq_protocol.md`), `mndv_host/clients.py` / `controls.py`, `display_client.py` + `mndv_display/base.py` (linking)

## Goal

Add a second geometry layer to each render client that draws the currently
selected point(s) at 200 % size and a distinct highlight color. Selection
is set by clicking a point (existing QUERY_POINT flow) or by clicking a
token/sample in a display client. Clicking again or clicking background
clears the selection.

### User-visible behaviour

- Click a point in any head viewport → that point is highlighted (bigger,
  special color) in **all** heads simultaneously.
- Click a token/sample in the text (or other) display → the corresponding
  point is highlighted in all heads.
- Click the same point again, or click empty background → selection clears
  in all heads.
- Only one selected point at a time (for now).

---

## Architecture

### Render client side (`mndv_cli.py · Open3DRenderClient`)

**New state** (alongside `self.cloud`):

```python
self.selection_cloud: o3d.geometry.PointCloud | None = None
self._selected_indices: np.ndarray | None = None   # int32, 0-1 items
```

**New material** — create in `__init__` next to `self.material`:

```python
self.selection_material = rendering.MaterialRecord()
self.selection_material.shader = "defaultUnlit"
self.selection_material.point_size = self.material.point_size * 2.0
```

**New dirty flag** — register `'selection'` (no frame dependency; it is
independent of frame changes):

```python
self._dirty.register('selection')
```

**Update method** `_update_selection_cloud()` — called from `render()` when
`'selection'` is dirty:

1. Remove `"selection"` geometry if present.
2. If `_selected_indices` is None or empty → done.
3. Read the current `xyz` from `self.cloud.points` (already masked/projected).
   Map `_selected_indices` (original dataset indices) through `_point_mask`
   to get positions in the current cloud — same index translation used in
   `_query_point_at()`.
4. Extract those positions; create a new PointCloud; paint all points a
   fixed highlight color (e.g. `[1.0, 0.9, 0.1]` bright yellow).
5. `scene.add_geometry("selection", self.selection_cloud, self.selection_material)`.

**`render()` update** — add after the field-dirty block:

```python
if self._dirty.is_dirty('selection'):
    self._update_selection_cloud()
```

**New command** `SET_SELECTED_INDICES` (parallel to `SET_POINT_MASK`):

```python
def _cmd_set_selected_indices(self, request):
    raw = request.get('indices')
    if raw is None:
        self._selected_indices = None
    else:
        self._selected_indices = np.frombuffer(bytes.fromhex(raw), dtype=np.int32)
    self._dirty.set_dirty('selection')
    return {'ok': True}
```

Register it in the command dispatch table.

Also mark `'selection'` dirty inside `_cmd_set_point_mask` (mask change
shifts cloud positions, so selection overlay must be rebuilt even though the
selected index itself hasn't changed).

### Host side (`mndv.py · MainWindow`)

**State**: `self._selected_point: int | None = None`

**On QUERY_POINT response** (`_on_response_received`, near line 939):

- Current behaviour: broadcast `POINT_QUERY` to display clients.
- New: also call `_set_selection(point_idx)`.

`_set_selection(idx)`:

```python
def _set_selection(self, idx: int | None):
    if idx == self._selected_point:
        idx = None          # toggle off if same point clicked again
    self._selected_point = idx
    raw = None if idx is None else np.array([idx], dtype=np.int32).tobytes().hex()
    for client in self._render_clients:
        self._send_cmd(client, {'cmd': 'SET_SELECTED_INDICES', 'indices': raw})
```

**Background click** — QUERY_POINT already returns `point_index = -1` when
no point is hit (confirm this in `_cmd_query_point`). Handle that case in
`_on_response_received` to call `_set_selection(None)`.

### Display → renderer highlighting (`display_client.py`)

When the user clicks a token/sample in a display client, it should highlight
the corresponding point in the renderers. The display client already receives
`POINT_QUERY` from the host (telling it which point was clicked). No new ZMQ
message needed for this direction.

For the reverse direction (display triggers selection), add an optional ZMQ
message `SELECT_POINT` that the display client can send to the host:

- Host side: new handler for `SELECT_POINT` in the ZMQ server that calls
  `_set_selection(idx)`.
- Display client side: expose `self._select_point(idx)` helper that sends
  `{'type': 'SELECT_POINT', 'point_id': idx}` to the host socket.
- Wire it up: in `TextClassificationRenderer._on_point`, after updating the
  display, call `self._select_point(point_id)` if the renderer wishes the
  point to be highlighted back in the renderers. (For now, text renderer
  always echoes back — this is the desired cross-link behaviour.)

*(Defer display→host ZMQ if it adds too much complexity; the host→renderer
  path alone already gives the primary value.)*

---

## Plan

1. **`mndv_cli.py`** — add `selection_material`, `_selected_indices`,
   `'selection'` dirty flag, `_update_selection_cloud()`, and
   `_cmd_set_selected_indices`. Mark selection dirty in `_cmd_set_point_mask`.
2. **`mndv.py`** — add `_selected_point` state, `_set_selection()` helper,
   wire into `_on_response_received` for both hit and miss cases.
3. **`display_client.py`** — add `_select_point()` helper on `BaseRenderer`;
   call it from `TextClassificationRenderer._on_point` to echo selection back
   to host.
4. Verify: syntax check all three files; manual test with a loaded dataset.

---

## Verification checklist

- [ ] `py_compile mndv_cli.py && py_compile mndv.py && py_compile display_client.py`
- [ ] Click a point in one head → highlighted (yellow, 2× size) in all heads.
- [ ] Click same point again → highlight clears in all heads.
- [ ] Click empty background → highlight clears.
- [ ] Click a token in the text display → corresponding point highlighted in
      all heads.
- [ ] Change frame or point mask while a point is selected → highlight stays
      on the correct point (mask-index translation works).
- [ ] No crash when selected index is outside current mask (point filtered out).

## Files

| File | Change |
|------|--------|
| `mndv_cli.py` | new geometry + dirty flag + command handler |
| `mndv.py` | `_selected_point` state + `_set_selection()` + response wiring |
| `display_client.py` | `_select_point()` helper + echo from text renderer |
