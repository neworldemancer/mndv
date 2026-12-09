# Dataset Generator

See also: `datasets_config.yml` for configuration, `docs/data_format.md` for data structures.

## Usage
### Synthetic examples

```bash
# Generate all datasets with default config
uv run python generate_datasets.py

# Use custom config
... generate_datasets.py --config my_config.yml

# Force regenerate all files (ignore existing)
... generate_datasets.py --force
```

### Canonical example shapes — "Generate Examples" button (`example_datasets.py`)

The Data tab's **Generate Examples** button builds the canonical shapes from
`datatour.dtutils.examples` into one dataset each, named
`datasets/<shape>_<N>D_<H>H/`, using the tab's **Dims (N)**, **Heads (H)**,
**Points**, **Rots**, and **Steps** fields. Each example is extended into the
mNDV format with:

- **Layers** — the whole shape scaled by `[0.7, 0.8, 0.9, 1.0]`, flattened in
  `(layer, sample)` order with `layer_idx` / `sample_idx` labels.
- **Field `v`** — the displacement that rotates each point ~10° about the origin
  in the (0, 1) plane.
- **Charge `r`** — Euclidean distance from origin, per point — the first charge,
  so the Filter tab's per-head charge percentile operates on it.

All heads carry identical data (no per-head transformation is baked in) and share
**identical projection frames**. Two stereo views from a single head are produced
at display time by the 1->2-head parallax feature.

Shape selection vs. dimension:

| Shape | Dim | Notes |
|-------|-----|-------|
| `cube` | 3D, 4D, 5D (fixed) | always built (one dataset per dim) |
| `table` | 4D (fixed) | always built |
| `ball_shell`, `filled_cube`, `filled_sphere` | N | built at requested N |
| `sphere_equators` | N (≤ 8) | deduped to `C(N,2)` distinct equators (8D ≈ 1.6k pts); cap bounds the internal `n!` permutation enumeration |
| `mnist` | 8D (fixed) | real labeled dataset: MNIST → 8×8 → UMAP 8D, ~5k pts (single layer), per-point `digit` label; uses `fetch_openml` + `umap-learn` (no torch), skipped on download/UMAP error |
| `mnist_px` | 16D (fixed) | MNIST → 4×4 raw pixel vectors (no projection), ~5k pts (single layer), per-point `digit` label; uses `fetch_openml` (no torch), skipped on download error |

Existing dataset dirs are skipped (no `--force` equivalent in the button yet).
Programmatic entry point: `example_datasets.generate_example_datasets(...)`.

The shared-projection guarantee is implemented via
`mndv_data.build_frames(rot_seed=...)`: numpy is re-seeded before each head's
projection (and the rotation-matrix cache pre-warmed) so `gen_disp_ds` selects
the same rotation matrices for every head.

### MuRS Datasets conversion

```bash
  python generate_datasets.py --import-murs path/to/state.npz  --generate-frames --n-rot 5 --n-steps 90 --batch-start 0 --n-batch-samples 32 [--force]
```

#### Per-batch sub-datasets (`--batch-size`)

Slice the source NPZ along its `B` dimension into independent MNDV
sub-datasets — one per chunk — written into a **batch container**:

```bash
  python generate_datasets.py --import-murs path/to/state.npz --batch-size 8 [--generate-frames] [--force]
```

Output layout (one MNDV dataset per `bNNN/`):

```
datasets/<source_name>/        # batch container — NO nd.pkl at this level
  b000/                        # complete MNDV dataset (samples 0..7)
    nd.pkl
    frames_info.pkl
    frames_00001/...
  b001/                        # samples 8..15
    ...
```

When loading from the **Load** dialog, picking the container opens a small
chooser for which `bNNN` to open. Flat datasets (with `nd.pkl` at the top
level) keep working unchanged.

`--batch-size` is mutually exclusive with `--batch-start` / `--n-batch-samples`.
`--force` wipes the entire container before re-importing.


## Two-Environment Architecture

- **`generate_datasets.py`** — runs in the project env (`uv run`, no PyTorch)
  - Handles PCA and UMAP projections directly
  - For FCN/CNN: runs `uv run --project envs/torch python generate_datasets_torch.py in.pkl out.pkl`

- **`generate_datasets_torch.py`** — runs in the isolated torch env `envs/torch/` (own `pyproject.toml`,
  `uv.lock`, Python 3.14, `.venv`); uv creates/syncs it on first use (~3 GB download)
  - Windows/Linux: torch from the PyTorch **CUDA 12.8** index (RTX 50xx needs ≥ cu128; driver ≥ 570);
    macOS: PyPI build, uses MPS on Apple Silicon. Device: cuda → mps → cpu
  - Kept separate so torch's CUDA/OpenMP libraries never clash with Open3D/Qt in the main env
  - Accepts input pickle, outputs embeddings pickle

## Skip Logic

1. **Output files**: If `datasets/{name}/nd.pkl` exists, that combination is skipped
   (use `--force` to override)
2. **Neural weights**: If `models/fcn_base_mnist.pt` exists, training is skipped
   (delete the file to retrain)
3. **Frame files**: If `frames_info.pkl` already has matching n_rot/n_steps, frame
   generation is skipped

## Output Structure

```
datasets/{dataset}z_{model}/      # e.g., mnistz_pca10/
  ├── nd.pkl                      # Nd data (points, fields, colors, labels)
  ├── samples.pkl                 # Sample images for display client
  ├── frames_info.pkl             # frames_id -> {n_rot, n_steps, n_heads}
  └── frames_00001/
      ├── h000_center.pkl
      └── h000_cube.pkl

models/
  fcn_{name}_{dataset}.pt         # e.g., fcn_base_mnist.pt
  cnn_{name}_{dataset}.pt
```

## Example Datasets

| Name | Description |
|------|-------------|
| `mnistz_pca10` | MNIST with PCA to 10D |
| `mnistz_umap10` | MNIST with UMAP to 10D |
| `mnistz_fcn10` | MNIST with FCN embedding to 10D |
| `mnistz_cnn10` | MNIST with CNN embedding to 10D |
| `fmnistz_pca10` | Fashion-MNIST with PCA to 10D |

## Configuration Examples

**Add a new dataset** (`datasets_config.yml`):
```yaml
datasets:
  cifar10:
    enabled: true
    openml_name: "CIFAR_10"
    label_name: "class"
    image_size: 32
```

**Add a model variant:**
```yaml
models:
  fcn20:
    enabled: true
    type: "fcn"
    name: "deep"
    n_components: 20
    hidden: [2000, 200, 20]
    activation: "gelu"
    epochs: 15
    batch_size: 128
```

**Configure frame generation:**
```yaml
generate_frames: true
frames:
  n_rot: 10       # Number of rotation axes
  n_steps: 180    # Steps per rotation (total frames = n_rot * n_steps)
```

## Samples File Format

```python
{
    'dataset': 'mnist',
    'indices': array([...]),        # Indices into original dataset (N,)
    'images': array([...]),         # Original images (N, 28, 28)
    'images_zoomed': array([...]),  # Zoomed images (N, 28, 28)
    'n_samples': 10000,
    'image_size': 28,
}
```
