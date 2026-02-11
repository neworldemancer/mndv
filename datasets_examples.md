# Dataset Generator Examples and TODOs

This document provides examples for using the unified dataset generator and tracks planned improvements.

## Usage

```bash
# Generate all datasets with default config
python generate_datasets.py

# Use custom config
python generate_datasets.py --config my_config.yml

# Force regenerate all files (ignore existing)
python generate_datasets.py --force
```

## Output Files

Generated datasets are organized in subdirectories under `datasets/`:

```
datasets/
  {dataset}z_{model}/          # e.g., mnistz_pca10/
    ├── nd.pkl                 # Nd data (points, fields, colors, labels)
    ├── samples.pkl            # Sample images for display client
    ├── frames_info.pkl        # Index: frames_id -> {n_rot, n_steps, n_heads}
    └── frames_00001/          # Pre-generated projection frames
        ├── h000_center.pkl    # Head 0, center normalization
        └── h000_cube.pkl      # Head 0, cube normalization
```

Example datasets:
- `datasets/mnistz_pca10/` - MNIST with PCA projection to 10D
- `datasets/mnistz_umap10/` - MNIST with UMAP projection to 10D
- `datasets/mnistz_fcn10/` - MNIST with FCN embedding to 10D
- `datasets/mnistz_cnn10/` - MNIST with CNN embedding to 10D
- `datasets/fmnistz_pca10/` - Fashion-MNIST with PCA projection to 10D
- etc.

Neural network weights are stored separately in `models/`.

### Sample Subsets for Manual Inspection

Each dataset directory contains a `samples.pkl` file for manual inspection:

Each samples file contains:
```python
{
    'dataset': 'mnist',           # Dataset name
    'indices': array([...]),      # Indices into original dataset (n_samples,)
    'images': array([...]),       # Original images (n_samples, 28, 28)
    'images_zoomed': array([...]),# Zoomed images (n_samples, 28, 28)
    'labels': array([...]),       # Labels (n_samples,)
    'image_size': 28,             # Image dimension
    'n_samples': 10000,           # Number of samples
}
```

The samples filename is also stored in each generated `.pkl` file under the `samples_file` key,
so MNDV can locate and load the corresponding raw samples for inspection.


## Neural Network Architectures
architectures are parametrized in the yaml file


## Architecture

The generator uses a two-environment architecture:

- **`generate_datasets.py`** - Main script, runs in `mursvis_3.12` (no PyTorch)
  - Handles PCA, UMAP projections directly
  - For FCN/CNN: calls `run_torch.bat` to run in separate environment

- **`generate_datasets_torch.py`** - PyTorch training/inference, runs in `mursvis_3.14`
  - Called via `run_torch.bat` batch script
  - Accepts input pickle, outputs embeddings pickle

- **`run_torch.bat`** - Activates `mursvis_3.14` and runs torch script

## Skip Logic

The generator implements smart skip logic:
1. **Output files**: If `datasets/mnistz_pca10/nd.pkl` exists, that combination is skipped, unless `--force` is used
2. **Neural weights**: If `models/fcn_base_mnist.pt` exists, training is skipped (weights loaded instead)
3. **Frame files**: If `frames_info.pkl` already has matching n_rot/n_steps, frame generation is skipped

Neural network weights are saved with the model's `name` field:
- `models/fcn_{name}_{dataset}.pt` - e.g., `fcn_base_mnist.pt`
- `models/cnn_{name}_{dataset}.pt` - e.g., `cnn_base_mnist.pt`

This allows multiple model variants (different architectures, hyperparameters) to coexist.

Use `--force` to override and regenerate data files.
To regenerate models, delete the corresponding weights file in `models/` and run with `--force` to retrain and regenerate data files that depend on it.

## Custom Configuration Example

To add a new dataset, edit `datasets_config.yml`:

```yaml
datasets:
  cifar10:
    enabled: true
    openml_name: "CIFAR_10"
    label_name: "class"
    image_size: 32
```

To add a new model variant:

```yaml
models:
  fcn20:
    enabled: true
    type: "fcn"
    name: "deep"              # Weights: fcn_deep_{dataset}.pt
    n_components: 20
    hidden: [2000, 200, 20]
    activation: "gelu"
    epochs: 15
    batch_size: 128

  cnn_wide:
    enabled: true
    type: "cnn"
    name: "wide"              # Weights: cnn_wide_{dataset}.pt
    n_components: 10
    channels: [64, 128, 256, 10]  # Wider channels
    epochs: 15
    batch_size: 128
```

To configure frame generation:

```yaml
# Frame generation settings
generate_frames: true         # Enable/disable frame generation
frames:
  n_rot: 10                   # Number of rotation axes
  n_steps: 180                # Steps per rotation (total frames = n_rot * n_steps)
```

Frame files are generated for all normalization modes (`center`, `cube`) and stored in `frames_{id}/` subdirectories.
