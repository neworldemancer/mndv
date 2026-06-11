# Generate Example Datasets (button + generator)

**Status**: Open — spec'd, not started
**Priority**: TBD (slot into table when starting)

## Goal

Add a **Generate Examples** button to the Data tab (next to the existing
*Test (Save + Load)* button). Given the UI's **Dims (N)** and **Heads (H)**
settings, it generates a family of canonical example datasets — one directory
each — at:

```
datasets/<example_name>_<N>D_<H>H/
```

Each example is built from the shapes in
`datatour/dtutils/examples.py`, **extended** to carry the three things the
mNDV format expects: per-layer points, a rotation **field**, and a distance
**charge**.

> We do **not** edit the installed `datatour` package (site-packages). Import
> the base shape fns from `datatour.dtutils.examples` and add the
> charge/field/layer extension in our repo.

---

## Resolved design decisions (author, 2026-06-11)

### Shapes & dimensionality
- **Fixed-dim shapes are always created** (at their native dim), regardless of N:
  - `cube` / `cube_5d` → 5D, `table_4d` → 4D.
- **Parametric shapes are created only at the requested N**:
  - `ball_shell`, `sphere_equators`, `filled_cube`, `filled_sphere` (all accept `n_dim`).
- The `_<N>D_` tag reflects the **actual** dim of that dataset (4 for table, 5 for cube, N for parametric).
- **Skip if the target dir already exists** (mirror `generate_test_vectors_dataset`'s `force` guard).

### Layers
- Add a "layers" axis: layer `l` = the whole shape's points scaled by
  `scales = [0.6, 0.8, 0.9, 1.0]` (L = 4).
- Flatten in **(layer, sample)** order, like `generate_test_vectors_dataset`:
  - `points = vstack([s_l * pts_base for s_l in scales])`  → `(L*T, D)`
  - labels (MuRS convention): `layer_idx = repeat(arange(L), T)`,
    `sample_idx = tile(arange(T), L)`.

### Charges
- `charges['r'] = ||p||` — Euclidean distance from origin, **per (scaled) point**.

### Field — rotation by ~10°
- The field **vector** `v` = the displacement that **rotates each point by ~10°**
  about the origin in the (0,1) plane (finite rotation, so an arrow tip lands on
  the rotated point):
  ```
  v(p) = R_(0,1)(theta) · p − p,   theta ≈ 10°
  ```
  (Compute on the scaled per-layer points.) Helper: `rotate_in_plane(pts, theta, i=0, j=1)`.

### Heads — sign/divisor sequence
"vector" below = the field vector `v` defined above. Heads come in **pairs**;
each pair uses a smaller scalar divisor `p`, starting at `p = 4` and decreasing
by 1 per pair. Within a pair: **negative first, then positive**.

Author's intended sequence (head 0,1,2,3,4,5, …):
```
-v/4, +v/4,  -v/3, +v/3,  -v/2, +v/2,  …
```
Per-head formula:
```
pair  = h // 2
p     = 4 - pair          # 4, 3, 2, …  (floor at 1; flag if H needs >6 heads)
sign  = -1 if h even else +1
field_h = sign * v / p
```
- **H = 1** → single head `-v/4` (head 0 of the sequence).
- **H = 2** → `-v/4, +v/4`.
- Odd H ⇒ last pair has only its negative member.
- `p` decreasing-from-4 is **to be tested/tuned**; floor `p ≥ 1` so >6 heads
  don't divide by zero.

### Projection frames — IDENTICAL across heads ⚠️
**Hard requirement:** every head in a given example dataset must be projected
through the **exact same** rotation sequence, so the heads are directly
comparable frame-by-frame (head 0 `+v/p` vs head 1 `−v/p` at the same viewing
angle).

- Root cause: `gen_disp_ds` → `gen_cache_rand_rot` selects rotation matrices via
  `np.random.choice(...)` off numpy's **global** RNG state
  (`datatour/dtutils/rotations.py:163`). `build_frames` projects heads
  sequentially, so today each head draws **different** axes.
- Fix: **re-seed numpy to a fixed constant immediately before each head's
  projection** (same `n`/`n_rot` ⇒ identical `np.random.choice` mask ⇒ identical
  rotation matrices ⇒ identical viewing rotations).
- Implementation: add an optional `rot_seed` param to `build_frames`
  (default `None` = current behavior); when set, `np.random.seed(rot_seed)`
  before each head's `project_to_frames` call. The examples generator passes a
  fixed `rot_seed` so all heads share the projection.
- ⇒ The examples generator **pre-builds frames** (it can't rely on render
  clients building per-head frames independently and still match).

---

## Open / to-confirm

- [ ] Confirm head sequence `-v/4, +v/4, -v/3, +v/3, …` (divisor decreasing per pair, floor `p≥1`).
- [ ] Number of sample points `T` for parametric shapes (use the Data tab's **Points** field? a fixed default?).
- [ ] `n_rot` / `n_steps` for the generated frames (reuse the Data tab's Rots/Steps fields?).

---

## Implementation sketch

**New module** `example_datasets.py` (keeps `mndv_data.py` lean):

```python
from datatour.dtutils.examples import (
    cube_5d, table_4d, ball_shell, sphere_equators,
    filled_cube, filled_sphere,
)
from mndv_data import create_nd_data, save_dataset_nd, build_frames

FIXED = {'cube': (cube_5d, 5), 'table': (table_4d, 4)}
PARAMETRIC = {'ball_shell': ball_shell, 'sphere_equators': sphere_equators,
              'filled_cube': filled_cube, 'filled_sphere': filled_sphere}
SCALES = (0.6, 0.8, 0.9, 1.0)
ROT_SEED = 12345  # shared across heads -> identical projection frames

def rotate_in_plane(pts, theta, i=0, j=1): ...        # R_(i,j)(theta) @ pts.T

def build_example(pts_base, n_heads, scales=SCALES, theta_deg=10.0):
    # layers: points = vstack(s_l * pts_base); charge r = ||point||
    # field v = rotate_in_plane(point, 10deg) - point
    # head h: pair=h//2; p=max(4-pair,1); sign=-1 if h even else +1; field = sign*v/p
    # -> create_nd_data(points_hsc, fields_hsc, charges_hs, labels)

def generate_example_datasets(datasets_dir, n_dims, n_heads, n_rot, n_steps, force=False):
    # FIXED always (native dim) + PARAMETRIC at n_dims; skip existing dirs;
    # save_dataset_nd; build_frames(..., rot_seed=ROT_SEED)
```

**`build_frames`** (`mndv_data.py:476`): add `rot_seed=None` param; when set,
`np.random.seed(rot_seed)` before each head's `project_to_frames` (line ~531).

**UI** (`mndv.py`, Data tab actions, ~line 1617):
- Add `QPushButton("Generate Examples")` → `self._generate_examples()`.
- `_generate_examples()` reads `dims_input`, `heads_input`, `n_rot_input`,
  `n_steps_input` (and maybe `points_input`), calls
  `example_datasets.generate_example_datasets(...)`, logs results.

**Optional CLI** (`generate_datasets.py`): `--examples --dims N --heads H` wrapper.

---

## Steps

- [ ] Confirm head sequence/divisor + `T` / `n_rot` / `n_steps` sources (Open section)
- [ ] `build_frames`: add `rot_seed` param + per-head re-seed
- [ ] `example_datasets.py`: registry, `rotate_in_plane`, `build_example`, `generate_example_datasets`
- [ ] Wire **Generate Examples** button in `mndv.py`
- [ ] Generate once; load a couple in the UI — verify:
  - [ ] 4 scaled shells (layers) present
  - [ ] rotation arrows tip ~10° around origin
  - [ ] charge percentile filter operates on `r`
  - [ ] **Multi-head: all heads show the identical projection** each frame (only field sign/scale differs)
- [ ] Docs: `docs/data_format.md` (example layout), `docs/datasets.md` (generator usage), `CHANGELOG.md`

## Files to change

| File | Change |
|------|--------|
| `example_datasets.py` *(new)* | Shape registry + extension (layers/field/charge) + `generate_example_datasets` |
| `mndv_data.py` | `build_frames`: optional `rot_seed` for identical per-head projections |
| `mndv.py` | "Generate Examples" button + `_generate_examples()` |
| `generate_datasets.py` | *(optional)* `--examples` CLI flag |
| `docs/data_format.md`, `docs/datasets.md`, `CHANGELOG.md` | document the example family |
