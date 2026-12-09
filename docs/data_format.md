# Data Format Reference

## Frame Pickle Format (v3.6+)

Each frame file is a list of tuples, one per animation frame:

```python
[
    (xyz, colors_dict, normals),   # with vector field
    (xyz, colors_dict),            # without vector field
    ...
]
```

- `xyz`: `(N, 3) float64` — 3D projected positions
- `colors_dict`: `dict[str, (N, 3) float32]` — pre-computed colors per mode
- `normals`: `(N, 3) float64` — projected vector field (optional)

Frame files are stored as: `datasets/{dsname}/frames_{id}/h{head}_{norm}.pkl`

## Nd Data Pickle Format (v3.7)

```python
{
    'version': '3.7',
    'n_heads': int,
    'n_samples': int,
    'n_dims': int,
    'heads': [
        {
            'points': np.ndarray((S, D), float64),   # Nd positions
            'fields': np.ndarray((S, D), float64),   # Nd vectors (or None)
            'charges': {
                'charge_name': np.ndarray(S, float64),  # optional scalar charges
            },
        },
        ...  # one entry per head
    ],
    'labels': {
        'label_name': np.ndarray(S, int),  # per-point class indices
    },
    'colors': {
        'mode_name': np.ndarray((S, 3), float32),  # pre-computed per color mode
    },
    'token': int,   # unique ID for filenames
}
```

**What are "heads"?** Independent data groups displayed in separate viewports.
Originally for multi-head attention; one head works fine for any Nd dataset.

**Labels — auto-promoted classification targets.** When importing MuRS data
with `generate_datasets.py --import-murs`, if the co-located `samples.npz`
has `sample_display_kind ∈ {text_classification, tabular_classification}`,
three extra label keys are added:

| Label key             | Source | Effect |
|-----------------------|--------|--------|
| `y_target`            | `sample_display_target_label` → index over `sample_display_label_names` | unlocks `target_ord`, `target_ovr_<i>` color modes |
| `y_prediction`        | `sample_display_prediction_label` → same encoding | unlocks `prediction_ord`, `prediction_ovr_<i>` color modes |
| `y_correct` | `sample_display_prediction_label` → same encoding | unlocks `prediction_ord`, `prediction_ovr_<i>` color modes |

Strings absent from the vocab map to `-1` (just another class for the color
generator). Helper: `mndv_data.read_classification_targets`.

**Charges.** `heads[i]['charges']` is a `dict[str, ndarray(S)]` of optional per-point
scalar fields (e.g., norm, energy). The Filter tab's "Charge percentile (per head)"
range uses the **first** entry per head (`next(iter(charges.values()))`); each head's
distribution is treated independently, and the slider operates on signed `q` by
default or on `|q|` when "Range over |q|" is checked.

## Color Modes

| Mode | Description |
|------|-------------|
| `point_id` | Deterministic color per point index |
| `random` | Random colors (fixed seed per dataset) |
| `z_depth` | Blue→red colormap based on projected z (computed per-frame) |
| `{label}_random` | Random color per class value |
| `{label}_ord` | Blue→orange gradient over class values (any cardinality) |
| `{label}_ovr_{class}` | One-vs-rest: green for target class, red for others |

`{label}_ovr_*` modes are only generated when a label has ≤ `MAX_OVR_CLASSES`
(32) distinct values — a near-unique per-point label would otherwise emit one
frame-sized array per class and explode the frames pickle. `{label}_ord` is
always emitted.

`z_depth` uses the norm of all Nd dimensions complementary to those projected into 2D.

## Normalization Modes

Applied to Nd data before datatour projection. Points get offset + scale; vectors get scale only.

| Mode | Description |
|------|-------------|
| `center` | Center around mean (no scaling) |
| `cube` | Scale each dimension independently to [-1, 1] |

## Dataset Directory Structure

### Flat dataset (single MNDV dataset)

```
datasets/{dsname}/
  ├── nd.pkl              # Nd data (points, fields, colors, labels)
  ├── samples.npz         # Namespaced sample_display_* schema (preferred)
  ├── samples.pkl         # Legacy sample images (still accepted)
  ├── frames_info.pkl     # Index: frames_id -> {n_rot, n_steps, n_heads}
  └── frames_00001/       # Pre-generated projection frames
      ├── h000_center.pkl # Head 0, center normalization
      └── h000_cube.pkl   # Head 0, cube normalization
```

### Batch container (`generate_datasets.py --import-murs --batch-size N`)

For large multi-batch sources (e.g. MuRS), a single source is sliced along its
`B` (batch) dimension into independent MNDV sub-datasets:

```
datasets/{dsname}/        # container — NO nd.pkl at this level
  ├── b000/               # complete MNDV dataset for batch chunk 0
  │   ├── nd.pkl
  │   ├── frames_info.pkl
  │   └── frames_00001/...
  └── b001/               # batch chunk 1, ...
```

**Detection** (`mndv_data.is_batch_container`):
- `<dir>/nd.pkl` exists → flat dataset
- else `<dir>/bNNN/nd.pkl` exists for any `b\d{3,}` child → batch container

Both layouts are loadable from the **Load** dialog: picking a batch container
opens a chooser for which `bNNN` to open. Display clients receive the **child**
`bNNN/` directory in `data_dir`, so all path resolution is transparent.

## Samples NPZ Format (`samples.npz`, schema v1)

Flat NPZ keyed with the `sample_display_` namespace. Schema authority:
`external/sample_display.py` (read-only reference; MNDV does not import it).
The unified `display_client.py` reads `sample_display_kind` to dispatch to the
matching renderer registered in `mndv_constants.KIND_RENDERERS`.

**Fields present for every kind:**

| Key | Shape / dtype | Notes |
|-----|----------------|-------|
| `sample_display_schema_version` | scalar int | `1` today |
| `sample_display_dataset` | scalar str | dataset name |
| `sample_display_kind` | scalar str | dispatch key (see below) |
| `sample_display_split` | scalar str | `'train'` / `'val'` / `'test'` |
| `sample_display_sample_idx` | `(B,)` int | global dataset index per row |
| `sample_display_target_true` | `(B, ...)` | shape varies per kind |
| `sample_display_target_pred` | `(B, ...)` | shape varies per kind |

**Per-sample vs shared discrimination:** any array whose leading dim equals
`B = sample_display_sample_idx.shape[0]` is per-sample (sliced when batch-
splitting via `mndv_data.write_samples_chunk`); everything else is shared
metadata (copied as-is).

**Kind → extra fields (selected):**

| Kind | Notable per-sample fields | Notable shared fields |
|------|---------------------------|------------------------|
| `text_classification` | `sample_display_input_tokens`, `sample_display_input_text` | label vocab |
| `tabular_classification` | `sample_display_input_features` | feature names, class names |
| `time_series_regression` | `sample_display_input_series (B,T,C)` | `sample_display_input_names`, `sample_display_target_names` |
| `sequence_prediction` | tokens / target sequence | vocab |
| `generic` | — | — |

**Slicing rule** (used by `mndv_data.write_samples_chunk` for batch splitting):

```python
B = sample_display_sample_idx.shape[0]
for key, arr in src.items():
    out[key] = arr[start:end] if (arr.ndim >= 1 and arr.shape[0] == B) else arr
```

## Samples Pickle Format (legacy)

```python
{
    'dataset': str,                     # Dataset name (e.g. 'mnist')
    'indices': np.ndarray(N, int),      # Indices into original dataset
    'images': np.ndarray((N,H,W)),      # Original images
    'images_zoomed': np.ndarray((N,H,W)),  # Zoomed images (optional)
    'n_samples': int,
    'image_size': int,
}
```

Still loaded by the deprecated `image_display_client.py`. New imports should
write `samples.npz` instead.

## Creating Your Own Data

```python
from mndv_data import create_nd_data, save_nd_data
import numpy as np

points = np.random.randn(1000, 10)          # 1000 points in 10D
fields = np.random.randn(1000, 10)          # optional vector field
fields /= np.linalg.norm(fields, axis=1, keepdims=True)
labels = {'cluster': np.random.randint(0, 5, 1000)}

data = create_nd_data([points], [fields], labels)
save_nd_data('my_data.pkl', data)
```

Then load via the "Load" button in NDV Display. Frames are generated on-demand and stored in `temp/`.
