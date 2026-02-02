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

### file format & dictionary content for nd data and frames:
Describe in the readme!

### Example: How to create nd file for your own data:

### Color Modes

| Mode | Description |
|------|-------------|
| `point_id` | Deterministic color per point (from index) |
| `random` | Random colors |
| `z_depth` | Blue-to-red colormap from projected z (per frame) |
| `{label}_random` | Random color per class |
| `{label}_ovr_{class}` | One-vs-rest: green for class, red for rest |

### Normalization Modes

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

### Frame Files
- **Pattern:** `{data_name}_{token:05d}_frames_h{head_idx}_{norm_mode}.pkl`
- **Example:** `mydata_00042_frames_h0_sphere.pkl`
- Pre-generated for all normalization modes upon data load


## ToDo for v3.7 Release
* +Final testing of all features
* +[WIP2]Review and finalize documentation - make it reflect new command set, data structure, etc (CLAUDE)
* +[WIP3] find unused code and remove it (CLAUDE)
* +[WIP4] list what can be simplified, refactor one by one (CLAUDE) after discussing if it's worth/needed with lead dev (Mykhailo)
* [WIP5] rename files to mndv_*.py (without version in name)
* +[WIP1] make clear description of nd data format in readme/interface for saving external data for saving real nd datasets by a third party

## ToDo for v3.7.1 Release < -- after 3.7 is out - keep in this file for now
* Patch for any bugs found in 3.7
* test on mac and my workstation
* package for distribution (pip) via CI in github actions (mac only?)
* alternatively - make clear instructions for manual installation and running on readme (windows+wsl, mac)
* test on real nd datasets - iris, mnist_UMAP10D, hopefully MuRS
