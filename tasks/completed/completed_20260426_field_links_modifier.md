# Field Links Modifier (link_layers / link_sequence)

**Status**: Done — verified by user 2026-04-26
**Priority**: High — v3.7.5 release target

## Background

Currently the vector field shown is the stored `U[l]` per layer (model output vectors).
A complementary view is the **inter-layer displacement**: for each point at layer `l`,
draw a vector pointing to its counterpart at layer `l+1` — i.e. `R[l+1] − R[l]`.

This "links" field makes the layer-to-layer movement of representations directly visible,
analogous to how `sub_layer0` makes drift from the origin visible.

Design mirrors the existing `SET_POINT_OFFSET` / "Offset:" dropdown pattern:
- Computed at render time from loaded positions — no new data format needed for this release
- Rendering client structured internally to expect a **dict of vector fields** (named fields),
  so the next iteration can route named fields through dataset generation without refactoring

---

## Step 1 — ZMQ command  *(done)*

New command: `SET_FIELD_MODIFIER {mode: str}` — field key, e.g. `'force'` | `'link_layers'` | `'link_sequence'`

- `force`: stored `U[l]` (default — auto-wrapped from ndarray input as `{'force': arr}`)
- `link_layers`: `R[l+1] − R[l]` per point (last layer → zero vector)
- `link_sequence`: `R[s+1] − R[s]` per point within same (layer, sample) (last seq → zero)

Added to `docs/zmq_protocol.md`.

---

## Step 2 — Client (`mndv_cli.py`)

- On `LOAD_FRAMES_FILE`: build `_next_layer_map` — index array mapping each point to its
  layer-`l+1` counterpart (same structure as `_layer0_map`; last layer maps to itself)
- Internal field dict: `{'stored': normals_from_data, 'link_layers': computed_links}`
  — compute `link_layers` lazily in `set_points()` from masked xyz
- `set_points()`: select active field from dict based on `field_modifier_mode`
- `_cmd_set_field_modifier()` handler: set `self.field_modifier_mode`, mark frame dirty
- Accept dict-of-fields in frame data (key `'default'` for current stored field) so future
  ds-generation routing requires no client refactor

---

## Step 3 — Host (`mndv.py`)

- Add "Field:" QComboBox in the Vector Field group (between existing controls)
  Options: `none` | `link_layers`
- `_on_field_modifier_changed()` → broadcast `SET_FIELD_MODIFIER`
- Sync in `_sync_all_settings_to_client()`

---

## Step 4 — Documentation & verification  *(done)*

- [x] `docs/zmq_protocol.md` — `SET_FIELD_MODIFIER` entry
- [x] `CHANGELOG.md` — v3.7.5 entry
- [x] User verification — confirmed working in real session

---

## Deferred (next iteration)

- Route named fields through `generate_datasets.py` → `create_nd_data(fields_hsc=dict(...))`
- `QUERY_FIELD_NAMES` command + host dropdown populated dynamically from dataset

---

## Files to change

| File | Change |
|------|--------|
| `mndv_cli.py` | `field_modifier_mode`, `_next_layer_map`, field dict in `set_points()`, `_cmd_set_field_modifier()` |
| `mndv.py` | "Field:" dropdown, `_on_field_modifier_changed()`, sync |
| `docs/zmq_protocol.md` | `SET_FIELD_MODIFIER` entry |
| `CHANGELOG.md` | v3.7.5 entry |
