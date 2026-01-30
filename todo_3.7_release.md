# NDV Display v3.7 - N-Dimensional Visualization

## Overview

**Key Feature**: N-dimensional point cloud visualization via datatour projections

Instead of displaying 3D point clouds directly, v3.7 accepts N-dimensional point clouds and projects them into sequences of 3D frames using the `datatour` library's rotation-based projection methods.

## Files

- `mndv_3.7.py` - Qt host with ZMQ server and datatour integration
- `mndv_3_7_data.py` - Data generation and I/O module (pure functions)
- `mndv_3.7_cli.py` - WSL render client (unchanged from v3.6.1)
- `mndv_3.7_cli_starter.sh` - Helper script to launch WSL clients

---

## UI Parameters

| Parameter | Default | Range | Description |
|-----------|---------|-------|-------------|
| **Heads** | 1 | 0-999 | Number of render clients |
| **Points** | 1000 | 1-9999999 | Number of points per head |
| **Dims** | 10 | 3-1000 | Number of dimensions for Nd point cloud |
| **Rots** | 5 | 1-100 | Number of random rotation axes (`n_rot`) |
| **Steps** | 60 | 1-360 | Frames per rotation (`n_smpl_rot`) |

**Total frames** = Rots x Steps (default: 5 x 60 = 300 frames)

### UI Tabs

- **Display**: Array navigation, point cloud (color/norm selectors, point size), normals, animation, action buttons
- **View**: Camera controls, rendering options, background color
- **Data**: Generation parameters (heads, points, dims, rots, steps), Test/Save/Load buttons

---

## datatour Integration

```python
from datatour.dtutils.rotations import gen_disp_ds

ds = gen_disp_ds(
    x,              # (n_samples, n_dims) - Nd point positions
    n_smpl_rot=60,  # steps per rotation
    n_rot=5,        # number of rotations
    x_v=normals     # (n_samples, n_dims) - Nd normal vectors
)
```

### Output Dictionary

| Key | Shape | Description |
|-----|-------|-------------|
| `t` | (n_total,) | Frame index (0 to n_rot x n_smpl_rot - 1) |
| `x`, `y`, `z` | (n_total,) | Projected 3D coordinates |
| `u`, `v` | (n_total,) | Projected normal X, Y |
| `uvz` | (n_total,) | Projected normal Z (may not exist, default 0) |

**Note**: `n_total = n_samples x n_rot x n_smpl_rot`

---

## Nd Data File Format (pickle)

```python
{
    'version': '3.7',
    'n_heads': H,
    'n_samples': S,
    'n_dims': d,
    'heads': [
        {'points': np.array(S, d), 'normals': np.array(S, d)},
        ...
    ],
    'labels': {
        'cluster': np.array(S,),      # Optional label arrays
        'category': np.array(S,),
    },
    'colors': {
        'point_id': np.array(S, 3),   # Pre-computed color modes
        'random': np.array(S, 3),
        '{label}_random': np.array(S, 3),
        '{label}_ovr_{class}': np.array(S, 3),
    }
}
```

---

## Color Modes

| Mode | Description |
|------|-------------|
| `point_id` | Deterministic color per point (from index) |
| `random` | Random colors |
| `z_depth` | Blue-to-red colormap from projected z (per frame) |
| `{label}_random` | Random color per class |
| `{label}_ovr_{class}` | One-vs-rest: green for class, red for rest |

---

## Normalization Modes

Applied to Nd data BEFORE datatour projection. Points get offset+scale, normals get scale only (no offset).

| Mode | Description |
|------|-------------|
| `none` | No normalization (raw positions x scale) |
| `center` | Center around mean (no scaling) |
| `std` | Center and scale by standard deviation |
| `sphere` | Center and scale to fit in unit sphere |
| `cube` | Scale each dimension to fit in [-1, 1]^d |

---

## Architecture

### Data Flow

```
1. Load/generate Nd data (points, normals, colors)
2. For each norm mode:
   a. Normalize Nd data (points + normals with same scale)
   b. Project via datatour: gen_disp_ds()
   c. Reconstruct frames from output dict
   d. Save to temp/frames_h{head}_{norm}.pkl
3. Send LOAD_FRAMES_FILE for selected norm mode
4. Norm change = load different file (instant switch)
5. Color change = regenerate all projections
```

### Frame Files

- Pattern: `temp/frames_h{head_idx}_{norm_mode}.pkl`
- Example: `frames_h0_sphere.pkl`, `frames_h1_center.pkl`
- Pre-generated for all normalization modes upon data load


## Review suggestions:
● Thanks! Here's what I'd focus on for v3.7 testing:                                                                                                                                                     
                                                                                                                                                                                                         
  Critical Path:                                                                                                                                                                                           1. Save → Load flow - Test button should save (dialog) then load correctly
  2. Client registration - We just fixed the missing client_id in REGISTER message                                                                                                                       
  3. Norm mode switching - Should be instant (loads different file, no regeneration)                                                                                                                     
  4. Color mode switching - Should just use different pregenerated color arrays
     4.1. probably no need to store redundant color arrays in each of the norm files

  Edge Cases:
  - Switching norm/color rapidly
  - Load a previously saved .pkl file (not just test-generated)

  Known Quirks / ToDo 3.7/3.7.1:
  - gen is long. do first smartly chosen defaut proj and load right away, then gen rest - in a separate thread, join in the exit of app, ignore if client cant load file - print pending try later
  - also, frames should be named same as datasetfile, so that we dont regenerate if file with that name exists, after verifying that some token in nd file matches the first frame file (random integer token stored in both)
  - when color is changed - resaves all norm frame files. colors should be embedded instead. They probably even are - but currently regeneration is triggered

  Quick Smoke Test:
  1. Start host, set 2 heads, click Test
  2. Switch norm modes (should be quick)
  3. Switch color modes (should be "instant" but may take a second)
  4. Play animation, adjust camera
  5. Save data, restart, Load data → should restore

  Good luck with the release!
