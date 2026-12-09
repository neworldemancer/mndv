# Generate Example Datasets (button + generator)

**Status**: Done (v3.7.13) — CLI-verified; UI verified by author 2026-12-09
**Priority**: TBD

## Resolved open items
- **T / n_rot / n_steps**: taken from the Data tab's **Points / Rots / Steps** fields.
- **Per-head variation**: field shared across heads; **positions** offset by
  `±v/p` per sequence `-v/4, +v/4, -v/3, +v/3, …` (divisor `max(4-pair,1)`).
- **Frames**: pre-built per dataset with shared `rot_seed` (identical projection across heads).
- **sphere_equators**: deduped to `C(N,2)` distinct equators (8D ≈ 1.6k pts, not 1.2M — ~99% were duplicate axis-permutation copies); capped at 8D to bound the internal `n!` permutation enumeration.

### CLI verification (passed)
- 6 datasets created: cube_5D, table_4D, ball_shell/sphere_equators/filled_cube/filled_sphere at N.
- 4 layers present; charge `r == ||points_h||` per head.
- **field identical across heads**; positions offset (`p1 - p0 == v/2` for H=2);
  frame `xyz` differs per head by the offset while projection rotation is shared.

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
  `scales = [0.7, 0.8, 0.9, 1.0]` (L = 4).
- Flatten in **(layer, sample)** order, like `generate_test_vectors_dataset`:
  - `points = vstack([s_l * pts_base for s_l in scales])`  → `(L*T, D)`
  - labels (MuRS convention): `layer_idx = repeat(arange(L), T)`,
    `sample_idx = tile(arange(T), L)`.

### Field — rotation by ~10° (shared by all heads)
- The field **vector** `v` = the displacement that **rotates each point by ~10°**
  about the origin in the (0,1) plane (finite rotation, so an arrow tip lands on
  the rotated point):
  ```
  v(p) = R_(0,1)(theta) · p − p,   theta ≈ 10°
  ```
  (Compute on the scaled per-layer points.) Helper: `rotate_in_plane(pts, theta, i=0, j=1)`.
- **Every head carries this same `v`.**

### Heads — position offset sequence
The field is identical across heads; each head's **positions** are offset by
`±v/p`. Heads come in **pairs**; each pair uses a smaller divisor `p` (4, 3, 2, …),
negative first then positive. So across heads you see the same arrows over
slightly displaced point clouds.

Offset sequence (head 0,1,2,3,4,5, …):
```
-v/4, +v/4,  -v/3, +v/3,  -v/2, +v/2,  …
```
Per-head formula (`head_offset`):
```
pair = h // 2
p    = max(4 - pair, 1)    # 4, 3, 2, … floored at 1
sign = -1 if h even else +1
points_h = points + sign * v / p
```
- **H = 1** → `points - v/4` (head 0 of the sequence).
- **H = 2** → `points - v/4`, `points + v/4`.
- Odd H ⇒ last pair has only its negative member.

### Charges
- `charges['r'] = ||points_h||` — distance from origin, **per head's offset points**.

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

- [x] Confirm head sequence `-v/4, +v/4, -v/3, +v/3, …` (divisor decreasing per pair, floor `p≥1`).
- [x] Number of sample points `T` for parametric shapes (use the Data tab's **Points** field? a fixed default?).
- [x] `n_rot` / `n_steps` for the generated frames (reuse the Data tab's Rots/Steps fields?).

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
SCALES = (0.7, 0.8, 0.9, 1.0)
ROT_SEED = 12345  # shared across heads -> identical projection frames

def rotate_in_plane(pts, theta, i=0, j=1): ...        # R_(i,j)(theta) @ pts.T

def build_example(pts_base, n_heads, scales=SCALES, theta_deg=10.0):
    # layers: points = vstack(s_l * pts_base)
    # field v = rotate_in_plane(points, 10deg) - points   (shared by all heads)
    # head h: pair=h//2; p=max(4-pair,1); sign=-1 if h even else +1
    #         points_h = points + sign*v/p ; field_h = v ; charge r = ||points_h||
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

- [x] Confirm head sequence/divisor + `T` / `n_rot` / `n_steps` sources
- [x] `build_frames`: add `rot_seed` param + per-head re-seed (+ cache pre-warm)
- [x] `example_datasets.py`: registry, `rotate_in_plane`, `head_offset`, `build_example_data`, `generate_example_datasets`
- [x] Wire **Generate Examples** button in `mndv.py`
- [x] CLI verification (points/field/charge/layers + identical projection)
- [x] **Load a couple in the UI** — visual verify:
  - [x] 4 scaled shells (layers) present
  - [x] rotation arrows tip ~10° around origin
  - [x] charge percentile filter operates on `r`
  - [x] Multi-head: identical projection + identical field arrows each frame; only point positions are offset by ±v/p
- [x] Docs: `docs/datasets.md` (generator usage), `CHANGELOG.md` (v3.7.13)

## Bug fixed during testing
- **Hang on `sphere_equators` save** (file created, then frozen). Root cause:
  the `sample_idx` label is near-unique per point (hundreds of classes), and
  `generate_all_colors` emitted one `_ovr_` array **per class**, each copied into
  every projected frame → tens-of-GB frames pickle. Fixed with
  `MAX_OVR_CLASSES = 32` cap in `mndv_data.py` (ovr only for low-cardinality
  labels; `_ord` still emitted). `sphere_equators_4D_1H`: 11 GB → 494 MB.

## Notes / caveats
- `emit()` **skips existing dataset dirs** — stale/bloated dirs from a prior run
  are NOT rebuilt. Delete them first to regenerate (or add `--force`, below).
- Frame files scale with `points × frames × color_modes`; with default
  Rots=10 × Steps=180 the larger shapes (filled_cube ~1.4 GB) are heavy. Lower
  Rots/Steps/Points for lighter datasets.

## Possible follow-ups
- `--force` / overwrite option on the button (currently always skips existing).
- Frame generation runs synchronously on the UI thread — for large Rots×Steps it
  briefly freezes the UI; consider a worker thread if it becomes annoying.

## Files to change

| File | Change |
|------|--------|
| `example_datasets.py` *(new)* | Shape registry + extension (layers/field/charge) + `generate_example_datasets` |
| `mndv_data.py` | `build_frames`: optional `rot_seed` for identical per-head projections |
| `mndv.py` | "Generate Examples" button + `_generate_examples()` |
| `generate_datasets.py` | *(optional)* `--examples` CLI flag |
| `docs/data_format.md`, `docs/datasets.md`, `CHANGELOG.md` | document the example family |


### Review
- Verified by author in the live UI (2026-12-09): examples generate and load correctly (e.g. sphere_equators_4D_1H). Open questions were already settled in "Resolved open items".
