# Field Display Modifiers

**Status**: Partially done — offset + docs done; test dataset needs visual verification
**Priority**: High
**Touches**: `mndv_cli.py` (field lines), `mndv_render/commands.py`, `mndv_host/panel.py` + `controls.py`, `generate_datasets.py` (test dataset)

## Background

Each mNDV head carries one point array and one vector field per frame (all layers
flattened into a single point cloud, tagged by `layer_idx` label).  The goal is to
visualise transformer internals by allowing the user to subtract the layer-0 position
from each point at render time — showing drift rather than absolute position.

Future modes considered but deferred (see Steps 1-4 below):

| Mode | Points | Vectors |
|------|--------|---------|
| `raw` (current default) | `R[l]` per layer | `U[l]` per layer |
| `sub_layer0` (**done**) | `R[l] − R[0]` | `U[l]` |
| `sub_full_init` (future) | `R[l] − emb0` | `U[l]` |
| `sub_pos` (future) | `R[l] − pos_emb` | `U[l]` |
| `sub_tok` (future) | `R[l] − tok_emb` | `U[l]` |
| `per_space_h` (future) | `pos_emb + Σ_{l'<l} U[l',h]` | `U[l,h]` |

---

## Step 0 — Test dataset with known vectors  *(active)*

Add a synthetic generator to `generate_datasets.py` that produces a point cloud
where each vector connects `point[i]` to a known target so `field_scale = 1.0`
can be visually verified.

- [ ] Choose geometry: e.g. uniform sphere, vectors = `point[(i+1)%N] − point[i]`
- [ ] Add multiple "layers" (e.g. L=3) with a known per-layer transform so
      `sub_layer0` offset can also be verified
- [ ] Generate with labels `layer_idx`, `seq_pos`, `sample_idx` matching the MuRS convention
- [ ] Call `create_nd_data(points_hsc=[pts], fields_hsc=[vecs], labels=labels)`
- [ ] Save to `datasets/test_vectors/`
- [ ] Load in the UI: confirm arrows tip at targets with `field_scale = 1.0`
- [ ] Switch Modifier → `sub_layer0`: confirm layer-0 points collapse to origin
- [ ] Add config entry under `"test_vectors"` in `datasets_config.yml`

---

## Step 5 — Documentation & verification  *(active)*

### What was implemented (Apr 2026)

**`SET_POINT_MODIFIER` — client-side layer-0 subtraction** (renamed from `SET_POINT_OFFSET` in v3.7.5)

- ZMQ command `SET_POINT_MODIFIER {mode: str}` — `'none'` | `'sub_layer0'`
- Host (`mndv.py`): "Modifier:" QComboBox in the Point Cloud group (between Color
  and Norm rows); broadcasts on change; synced to newly connecting clients via
  `_sync_all_settings_to_client()`
- Client (`mndv_cli.py`):
  - On `LOAD_FRAMES_FILE`: loads `nd.pkl` from the dataset directory
    (`file_path.parent.parent`), reads `layer_idx`, builds `_layer0_map` —
    a per-point index array mapping each point to its layer-0 counterpart.
    Map built by iterating unique layer values and filling via boolean mask
    (`layer_idx == l`), relying only on within-layer ordering being consistent —
    no key arithmetic, no axis-order assumption.
  - In `set_points()`: offset computed on full xyz before mask is applied
    (`offset_xyz = xyz[self._layer0_map]`), then masked alongside xyz, then
    subtracted.
  - `_cmd_set_point_modifier()` handler sets `self.point_modifier_mode`, marks
    frame dirty.

### Docs to update

- [x] `docs/zmq_protocol.md` — `SET_POINT_MODIFIER` command entry
- [x] `CHANGELOG.md` — v3.7.4 entry

### Verify

- [ ] Run test dataset (Step 0) and confirm `sub_layer0` collapses layer-0 points to origin
- [ ] Confirm offset syncs correctly to a client that connects after mode is set

---

## Steps 1-4 — Multi-field / multi-position pipeline  *(deferred, optional)*

These steps add dict-based named fields and point sets, enabling `sub_full_init`,
`sub_pos`, `sub_tok`, and `per_space_h` modes.  Not needed until those modes are
required.

### Step 1 — Nd data format: dict-based fields & points

- [ ] `create_nd_data()`: accept dict or ndarray; always store as dict; version `'3.8'`
- [ ] `load_nd_data()`: migrate v3.7 plain arrays → `{'default': arr}`
- [ ] Frame format: `(xyz_dict, colors_dict, normals_dict)` with dicts keyed by name
- [ ] `project_to_frames()`: iterate all keys, project each

### Step 2 — ZMQ protocol extensions

```
SET_ACTIVE_FIELD   → {name: str}
SET_ACTIVE_POINTS  → {name: str}
QUERY_FIELD_NAMES  → {}  →  {names: list[str]}
QUERY_POINTS_NAMES → {}  →  {names: list[str]}
```

### Step 3 — Client

- [ ] `set_points()`: accept `xyz_dict` / `normals_dict`; render by active key
- [ ] Handlers for `SET_ACTIVE_FIELD`, `SET_ACTIVE_POINTS`, query commands

### Step 4 — Host

- [ ] **Field** and **Points** dropdowns populated from dict keys on dataset load
- [ ] Broadcast active key on change; sync to new clients

---

## Files changed

| File | Change |
|------|--------|
| `mndv.py` | "Modifier:" dropdown, `_on_point_modifier_changed()`, sync in `_sync_all_settings_to_client()` |
| `mndv_cli.py` | `point_modifier_mode`, `_layer0_map`, offset in `set_points()`, `_cmd_set_point_modifier()` |
| `generate_datasets.py` | *(Step 0 — pending)* test-vector synthetic generator |
| `docs/zmq_protocol.md` | `SET_POINT_MODIFIER` entry |
| `CHANGELOG.md` | *(Step 5 — pending)* v3.7.x entry |
