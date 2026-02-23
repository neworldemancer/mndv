# Label Mask Filter — 4th Tab

**Status**: Open
**Priority**: Medium

Goal: add a "Filter" tab (tab 4) with per-label-value checkboxes that restrict which
points (and their vectors) are rendered — geometry is actually culled, not just recoloured.

---

## Approach: Host computes mask, sends index array inline

Labels live in `nd.pkl` on the host (not in frame files). On each checkbox change:
1. Host recomputes `visible_mask: (N,) bool` from checked label values
2. Host sends `SET_POINT_MASK {'indices': base64_int32_bytes}` to all renderers
3. Client applies `xyz = xyz[indices]`, `colors = {k: v[indices] ...}`, `field = field[indices]`
   inside `set_points()` before uploading to Open3D

Payload size: ~267KB base64 for 100k points — acceptable over ZMQ.

---

## Steps

### ZMQ Protocol

- [ ] Document `SET_POINT_MASK` in `docs/zmq_protocol.md`
  - Parameters: `indices` (base64-encoded int32 array, or `null` = show all)
  - **Important**: `QUERY_POINT` must continue returning the **original** point index
    (index into the full unmasked dataset), NOT an index within the masked subset.
    The ID map is rendered using original indices encoded into RGB — this is correct
    by design since the point cloud geometry is already subset before rendering,
    but the RGB values written into the ID map must use original indices.
    Verify: `index = R + G*256 + B*65536` → returned `point_index` field
    must equal original dataset index, so display clients and label lookups
    work correctly with no offset translation needed.

### Client side (`mndv_cli.py`)

- [ ] Add `self._point_mask: Optional[np.ndarray] = None` in `__init__`
- [ ] Add `_cmd_set_point_mask()` handler:
  ```python
  def _cmd_set_point_mask(self, request):
      raw = request.get('indices')
      if raw is None:
          self._point_mask = None
      else:
          self._point_mask = np.frombuffer(base64.b64decode(raw), dtype=np.int32)
      self._dirty.set_dirty('frame')
      return {'ok': True}
  ```
- [ ] Apply mask at top of `set_points()` before any Open3D upload:
  ```python
  m = self._point_mask
  if m is not None:
      xyz = xyz[m]
      colors = {k: v[m] for k, v in colors.items()} if isinstance(colors, dict) else colors[m]
      if field is not None:
          field = field[m]
  ```
- [ ] Verify `z_depth` color mode still correct (computed from masked `xyz[:,2]` — already correct)
- [ ] Verify vector field still correct (`cloud.normals` already masked — no extra change needed)

### Client dispatcher (`mndv_cli_utils.py`)

- [ ] Register `SET_POINT_MASK` in `CommandDispatcher` dispatch table

### Host side (`mndv.py`)

- [ ] Add `self._label_filter: dict[str, set[int]] = {}` state
- [ ] Add `self._label_checkboxes: dict[str, dict[int, QCheckBox]] = {}` state
- [ ] Add `_compute_point_mask()` method:
  ```python
  def _compute_point_mask(self):
      labels = (self._nd_data or {}).get('labels') or {}
      if not labels or not self._label_filter:
          return None
      n = next(iter(labels.values())).shape[0]
      visible = np.ones(n, dtype=bool)
      for lname, label_arr in labels.items():
          if lname in self._label_filter:
              visible &= np.isin(label_arr, list(self._label_filter[lname]))
      return None if visible.all() else np.where(visible)[0].astype(np.int32)
  ```
- [ ] Add `_send_point_mask()` method using base64 encoding
- [ ] Include `_send_point_mask()` in settings-sync block (new client connection)
- [ ] Include `_send_point_mask()` after nd data load (reset to no mask)

### Filter tab UI (`mndv.py`)

- [ ] Add "Filter" tab as tab 4 after existing "Data" tab
- [ ] Tab structure:
  ```
  QTabWidget
  └── "Filter" tab
      └── QScrollArea
          └── QVBoxLayout
              └── [for each label_name]
                  QGroupBox(label_name)
                  └── QVBoxLayout
                      ├── QHBoxLayout  [All] [None] buttons
                      └── [for each unique value]
                          QCheckBox(str(value))  checked=True by default
  ```
- [ ] Tab empty/placeholder when no nd data loaded
- [ ] Tab rebuilt on each new dataset load (clear old checkboxes)
- [ ] Checkbox `stateChanged` → update `_label_filter` → `_send_point_mask()` → `_render_all()`

---

## Edge Cases

| Case | Handling |
|------|----------|
| No labels in dataset | Tab shows placeholder; no mask sent |
| All checkboxes unchecked | Treated as no constraint (same as all checked); mask resets — avoids blank screen |
| nd data cleared | Reset `_label_filter`, send `SET_POINT_MASK {indices: null}`, clear tab |
| New client connects while mask active | Include mask in settings-sync sequence |
| Frame animation while mask active | Mask reapplied automatically on each frame (dirty flag triggers `set_points`) |
| `QUERY_POINT` with mask active | Returns original index (not masked subset index) — correct by design |
| Multiple label groups | AND-combined in `_compute_point_mask()` |

---

## Files to Change

| File | Change |
|------|--------|
| `mndv.py` | Filter tab UI; `_label_filter` state; mask compute/send; settings sync |
| `mndv_cli.py` | `_point_mask`; `_cmd_set_point_mask()`; masking in `set_points()` |
| `mndv_cli_utils.py` | Register `SET_POINT_MASK` in dispatcher |
| `docs/zmq_protocol.md` | Add `SET_POINT_MASK` to command table |

No changes to frame format, `mndv_data.py`, or `generate_datasets.py`.

---

## Known Bug: Bounding-box clipping artifact when mask is active

**Symptom:** When a label filter is applied, a rectangular bounding-box-shaped
clipping boundary becomes visible at certain camera angles — some points that
should be inside the view get cut off.

**Root cause hypothesis:**
`set_points()` currently does `scene.remove_geometry("cloud")` + `scene.add_geometry("cloud", masked_cloud, ...)`.
When the masked cloud is added, Filament/Open3D recomputes the scene AABB to
the masked subset's bounds (which is smaller than the full dataset).
Filament uses the scene AABB for internal depth precision and near/far
adjustment. After masking, this tighter AABB can cause clipping of points
that lie outside the AABB of the visible subset, producing the bounding-box
artifact.

**Proposed fix — update geometry in-place:**
Instead of remove + re-add, use Open3D's in-place geometry update:
```python
scene.scene.update_geometry(
    "cloud", cloud,
    o3d.visualization.rendering.Scene.UPDATE_POINTS_FLAG |
    o3d.visualization.rendering.Scene.UPDATE_COLORS_FLAG |
    o3d.visualization.rendering.Scene.UPDATE_NORMALS_FLAG
)
```
This updates the point data without recomputing the scene AABB, so the full
dataset's bounds are preserved across mask changes.

**Investigation steps:**
- [ ] Confirm: does the artifact disappear with `SET_POINT_MASK {null}` (Show All)?
- [ ] Confirm: is it perspective-only or also orthographic?
- [ ] Try: update geometry in-place for mask changes; keep remove+re-add only for
      true frame/file changes (when geometry count changes)
- [ ] Check: `o3d.visualization.rendering.Scene.UPDATE_*_FLAG` constants available
      in installed Open3D version
