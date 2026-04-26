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
| `{label}_ovr_{class}` | One-vs-rest: green for target class, red for others |

`z_depth` uses the norm of all Nd dimensions complementary to those projected into 2D.

## Normalization Modes

Applied to Nd data before datatour projection. Points get offset + scale; vectors get scale only.

| Mode | Description |
|------|-------------|
| `center` | Center around mean (no scaling) |
| `cube` | Scale each dimension independently to [-1, 1] |

## Dataset Directory Structure

```
datasets/{dsname}/
  ├── nd.pkl              # Nd data (points, fields, colors, labels)
  ├── samples.pkl         # Sample images for display client
  ├── frames_info.pkl     # Index: frames_id -> {n_rot, n_steps, n_heads}
  └── frames_00001/       # Pre-generated projection frames
      ├── h000_center.pkl # Head 0, center normalization
      └── h000_cube.pkl   # Head 0, cube normalization
```

## Samples Pickle Format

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
