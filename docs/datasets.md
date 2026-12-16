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
`datatour.dtutils.examples` into one dataset per shape and dimension, named
`datasets/<shape>_<N>D_1H/`. Examples are **always 1 head**, and their dimensions
come from the dialog, **not** from the Data tab's **Dims** / **Heads**: every shape is
built at **3D, 4D, 5D plus the dialog's _Extra dimension_** (default 10; an extra
dimension of 3, 4 or 5 adds nothing new). **Points**, **Rots** and **Steps** do come
from the Data tab. Each example is extended into the
mNDV format with:

- **Layers** — the whole shape scaled by `[0.7, 0.8, 0.9, 1.0]`, flattened in
  `(layer, sample)` order with `layer_idx` / `sample_idx` labels.
- **Field `v`** — the displacement that rotates each point ~10° about the origin
  in the (0, 1) plane.
- **Charge `r`** — Euclidean distance from origin, per point — the first charge,
  so the Filter tab's per-head charge percentile operates on it.

Two stereo views of a single-head example are produced at display time by the
1->2-head parallax feature (*Load as stereo*). (`build_example_data` still accepts
`n_heads` — copies with identical frames — for programmatic use.)

Shape selection vs. dimension:

| Shape | Dims (X = extra dimension) | Notes |
|-------|-----|-------|
| `cube` | 3, 4, 5, X (X ≤ 10) | 2^N vertices; above 5D built locally (datatour's `cube` stops at 5D) |
| `table` | 4D only | |
| `ball_shell`, `filled_cube`, `filled_sphere` | 3, 4, 5, X | random shells can come out empty in high X (skipped with a log line) |
| `sphere_equators` | 3, 4, 5, X (X ≤ 8) | deduped to `C(N,2)` distinct equators (8D ≈ 1.6k pts); cap bounds the internal `n!` permutation enumeration |
| `mnist` | X | real labeled dataset: MNIST → 8×8 → UMAP to X, ~5k pts (single layer), per-point `digit` label; uses `fetch_openml`; UMAP runs in the separate `envs/umap` env (`umap_env.run_umap`, created on first use), skipped on download/UMAP error |
| `mnist_px` | 16D (fixed) | MNIST → 4×4 raw pixel vectors (no projection), ~5k pts (single layer), per-point `digit` label; uses `fetch_openml` (no torch), skipped on download error |

The **Generate Examples** button opens a chooser (`ExamplesDialog` in `mndv.py`, fed by
`example_datasets.example_plan()`): an **Extra dimension** field (3–64, default 10) and one checkbox per family,
listing the dims and datasets it will create, already-generated ones struck through, and a rough time estimate
(fitted on a fast desktop: ~0.3 s + 1.6 ms per point per 1800 frames; tends to overestimate).

- **Synthetic shapes** — on by default; under a minute (measured 37 s for 19 datasets at 500 points, 59 s at 1000;
  `ball_shell_10D` comes out empty and is skipped).
- **MNIST digits (UMAP / 4×4 pixels)** — opt-in; ~15 MB download the first time, ~45 s / ~10 s.
- **Neural-network embeddings** — opt-in; runs `generate_datasets.py --dims X` (`datasets_config.yml`: MNIST +
  Fashion-MNIST × PCA / UMAP / FCN / CNN, 1 head → `mnistz_pcaX` … `fmnistz_cnnX`) in the background. `--dims`
  overrides every model's embedding dimension (FCN last hidden layer / CNN last channel count) and renames the
  model keys and weight files accordingly (`fcn10` → `fcn6`, `fcn_base6_mnist.pt`).
  First use creates the torch env (~4 GB download) and the UMAP env; takes a while: measured 14 min for all 8
  on an RTX 5090 (each FCN/CNN trains ~2 min, frames ~20 s per dataset), much longer on CPU.

Programmatic: `generate_example_datasets(datasets_dir, extra_dim=10, ..., examples=[...])` (default: the synthetic shapes).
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
  - For FCN/CNN/CVAE: runs `uv run --project envs/torch python generate_datasets_torch.py in.pkl out.pkl`

- **`generate_datasets_torch.py`** — runs in the isolated torch env `envs/torch/` (own `pyproject.toml`,
  `uv.lock`, Python 3.14, `.venv`); uv creates/syncs it on first use (~3 GB download)
  - Windows/Linux: torch from the PyTorch **CUDA 12.8** index (RTX 50xx needs ≥ cu128; driver ≥ 570);
    macOS: PyPI build, uses MPS on Apple Silicon. Device: cuda → mps → cpu
  - Kept separate so torch's CUDA/OpenMP libraries never clash with Open3D/Qt in the main env
  - Accepts input pickle, outputs embeddings pickle

## CVAE experiment (`cvae10`, off by default)

A conditional VAE that sees an image **and** a label whose trustworthiness is given:

- **Input:** image + class token `[one-hot label, p_true]`. A small CNN turns the image into 7×7 = 49 tokens;
  a transformer encoder (2 layers of self-attention) mixes them with the class token, whose output gives the
  latent mean μ and log-variance (latent size = `n_components`).
- **Output (decoded from z):** the **clean** image with a **std per pixel** (Gaussian likelihood), and the
  **correct** class with a **std per class score** (scores sampled in the loss, Kendall & Gal 2017).
- **Training-time corruption** (fresh every batch): rotation ±12°, shift ±2 px, Gaussian noise, an erased
  rectangle (half the images); `p_true` is 0 (25%), 1 (25%) or `~U(0,1)` (50%), and the label is replaced by a
  uniformly random class with probability `1 − p_true`. So `p_true = 0` carries no label information and
  `p_true = 1` is the true label.
  Loss = image NLL + `cls_weight`·class NLL + `beta`·KL. The image NLL is summed over 784 pixels, so without
  `cls_weight` (default 100) the class term is ~1000× smaller: the model then ignores the label and reaches only
  ~92% on clean MNIST.
- **Export:** each of the `n_samples` samples is embedded (μ) with its true label at `p_true = 0, 0.5, 1`,
  giving 3 × `n_samples` points in **one head**:
  - `layer_idx` 0 / 1 / 2 = `p_true` 0 / 0.5 / 1 (`nd.pkl['p_true_per_layer']`): filter conditions in the
    Filter tab; the `link_layers` field shows how each sample moves as its label is trusted more;
  - labels: the true class (`digit` / `class`), `y_prediction`, `y_correct` (with their one-vs-rest colour
    modes), `sample_idx` (row in `samples.pkl`);
  - charges: `z_std` (latent std, rms over dims; drives the charge filter), `pix_std` (mean per-pixel std),
    `cls_std` (std of the predicted class's score), `p_pred` / `p_label` (mean output probability of the
    predicted / true class: softmax averaged over 32 samples of the class scores);
  - stored field: the zoom vector, as for FCN/CNN.

```bash
.venv/Scripts/python.exe generate_datasets.py --models cvae10            # -> datasets/mnistz_cvae10, fmnistz_cvae10
.venv/Scripts/python.exe generate_datasets.py --dims 6 --models cvae6    # other latent size
```
First run (RTX 5090, 20 epochs, ~50 s training + ~1.5 min frames per dataset), accuracy at `p_true` 0 / 0.5 / 1:
MNIST 95.4 / 96.3 / 98.5%, Fashion-MNIST 87.4 / 93.3 / 97.5%. On MNIST, `cls_std` is 2.2× higher on misclassified
points and `pix_std` 1.1×; `z_std` barely varies (0.09 everywhere, not informative yet).

`--models` runs only the listed model keys, whether enabled or not. Weights: `models/cvae_{name}_{dataset}.pt`.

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
  cvae_{name}_{dataset}.pt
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
