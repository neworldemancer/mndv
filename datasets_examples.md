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

Generated files follow the pattern `{dataset}z_{model}.pkl`:
- `mnistz_pca10.pkl` - MNIST with PCA projection to 10D
- `mnistz_umap10.pkl` - MNIST with UMAP projection to 10D
- `mnistz_fcn10.pkl` - MNIST with FCN embedding to 10D
- `mnistz_cnn10.pkl` - MNIST with CNN embedding to 10D
- `fmnistz_pca10.pkl` - Fashion-MNIST with PCA projection to 10D
- etc.

### Sample Subsets for Manual Inspection

For each dataset, a samples file is also saved: `{dataset}_samples.pkl`
- `mnist_samples.pkl` - Selected MNIST samples
- `fmnist_samples.pkl` - Selected Fashion-MNIST samples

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

Example usage for inspection:
```python
import pickle
import matplotlib.pyplot as plt

with open('mnist_samples.pkl', 'rb') as f:
    samples = pickle.load(f)

# View first 10 samples
fig, axes = plt.subplots(2, 10, figsize=(15, 3))
for i in range(10):
    axes[0, i].imshow(samples['images'][i], cmap='gray')
    axes[0, i].set_title(f"Label: {samples['labels'][i]}")
    axes[0, i].axis('off')
    axes[1, i].imshow(samples['images_zoomed'][i], cmap='gray')
    axes[1, i].set_title("Zoomed")
    axes[1, i].axis('off')
plt.tight_layout()
plt.show()
```

## Neural Network Architectures

### FCN (Fully Connected Network)
```
Input: 784 (flattened 28x28)
  -> Linear(784, 1500) -> GELU
  -> Linear(1500, 128) -> GELU
  -> Linear(128, 10) -> GELU  <- EMBEDDING OUTPUT (10D)
  -> Linear(10, 10)          <- logits for classification
```

### CNN (Convolutional Neural Network)
```
Input: 1x28x28
  -> Conv2d(1, 32, 3, pad=1) -> GELU -> MaxPool(2)   # 32x14x14
  -> Conv2d(32, 64, 3, pad=1) -> GELU -> MaxPool(2)  # 64x7x7
  -> Conv2d(64, 128, 3, pad=1) -> GELU -> MaxPool(2) # 128x3x3
  -> Conv2d(128, 10, 1)                              # 10x3x3
  -> GlobalAvgPool                                   <- EMBEDDING OUTPUT (10D)
  -> Linear(10, 10)                                  <- logits for classification
```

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
1. **Output files**: If `mnistz_pca10.pkl` exists, that combination is skipped
2. **Neural weights**: If `models/fcn_base_mnist.pt` exists, training is skipped (weights loaded instead)

Neural network weights are saved with the model's `name` field:
- `models/fcn_{name}_{dataset}.pt` - e.g., `fcn_base_mnist.pt`
- `models/cnn_{name}_{dataset}.pt` - e.g., `cnn_base_mnist.pt`

This allows multiple model variants (different architectures, hyperparameters) to coexist.

Use `--force` to override and regenerate everything.

## TODOs

### Additional Datasets
- [ ] CIFAR-10 (10 classes, 32x32 color images)
- [ ] SVHN (Street View House Numbers)
- [ ] EMNIST (Extended MNIST with letters)
- [ ] Kuzushiji-MNIST (Japanese characters)

### Additional Projection Methods
- [ ] Transformer-based projector (attention embeddings)
- [ ] VAE latent space projector
- [ ] Autoencoder embeddings
- [ ] t-SNE (for comparison, though slow)
- [ ] Isomap / LLE (manifold learning)

### Improvements
- [ ] Hyperparameter tuning for neural models (learning rate, architecture)
- [ ] Multi-head support (different random samples per head)
- [ ] Progress bars with tqdm
- [ ] Parallel processing for dataset generation
- [ ] Support for non-square images
- [ ] Configurable zoom factors per dataset
- [ ] Cross-validation training for more robust embeddings
- [ ] Model checkpointing during training
- [ ] TensorBoard logging for training metrics

### Validation
- [ ] Automated testing of generated files
- [ ] Embedding quality metrics (silhouette score, cluster separation)
- [ ] Visualization of zoom vector fields
- [ ] Comparison between projection methods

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
