"""Unified Dataset Generator for MNDV Display.

Generates N-dimensional embeddings with zoom vectors from image datasets
using various projection methods (PCA, UMAP, FCN, CNN).

Usage:
    python generate_datasets.py                    # Use default config
    python generate_datasets.py --config my.yml    # Use custom config
    python generate_datasets.py --force            # Regenerate all files
"""

import argparse
import logging
import os
import pickle
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml
from scipy.ndimage import zoom
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA

from mndv_data import create_nd_data, save_nd_data

# =============================================================================
# Logging Setup
# =============================================================================

logger = None


def setup_logging(log_dir="logs"):
    """Setup logging to both console and file."""
    global logger

    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"generate_datasets_{timestamp}.log")

    logger = logging.getLogger("generate_datasets")
    logger.setLevel(logging.INFO)

    # File handler
    fh = logging.FileHandler(log_file, encoding='utf-8')
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter('%(asctime)s | %(message)s', datefmt='%H:%M:%S'))

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter('%(message)s'))

    logger.addHandler(fh)
    logger.addHandler(ch)

    logger.info(f"Log file: {log_file}")
    return log_file


def log(msg):
    """Log message to both console and file."""
    if logger:
        logger.info(msg)
    else:
        print(msg)


def format_time(seconds):
    """Format seconds to human-readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{seconds/60:.1f}m"
    else:
        return f"{seconds/3600:.1f}h"


# Optional imports - check availability
try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False
    print("Warning: umap-learn not installed, UMAP models will be skipped")

import subprocess


# =============================================================================
# Dataset Loading
# =============================================================================

def load_dataset(dataset_cfg):
    """Load dataset from OpenML.

    Args:
        dataset_cfg: Dataset configuration dict with openml_name, label_name

    Returns:
        X: (n_samples, n_features) float64 array
        y: (n_samples,) int32 labels
    """
    log(f"Loading {dataset_cfg['openml_name']}...")
    t0 = time.time()
    data = fetch_openml(dataset_cfg['openml_name'], version=1, as_frame=False)
    X = data.data.astype(np.float64)
    y = data.target.astype(np.int32)
    log(f"  Loaded: {len(X)} samples, {X.shape[1]} features ({format_time(time.time()-t0)})")
    return X, y


# =============================================================================
# Zoom Vector Creation
# =============================================================================

def create_zoomed_images(X, image_size=28, zoom_factor=1.1):
    """Create zoomed-in versions of images.

    Enlarges each image by zoom_factor, then crops center to original size.
    This creates a "zoomed in" effect for computing zoom vectors.

    Args:
        X: (n_samples, n_features) flattened images
        image_size: Original image dimension (assumes square)
        zoom_factor: Scale factor for zoom (1.1 = 10% zoom)

    Returns:
        X_zoomed: (n_samples, n_features) zoomed images
    """
    n_samples = len(X)
    X_zoomed = np.zeros_like(X)

    log(f"Creating zoomed images ({zoom_factor:.0%} zoom)...")
    t0 = time.time()
    for i in range(n_samples):
        img = X[i].reshape(image_size, image_size)
        # Zoom by factor -> larger image
        img_big = zoom(img, zoom_factor, order=1)
        # Crop center to original size
        start = (img_big.shape[0] - image_size) // 2
        img_crop = img_big[start:start+image_size, start:start+image_size]
        X_zoomed[i] = img_crop.flatten()

        if (i + 1) % 10000 == 0:
            log(f"  {i+1}/{n_samples}")

    log(f"  Zoom complete ({format_time(time.time()-t0)})")
    return X_zoomed


# =============================================================================
# Projector Classes
# =============================================================================

class PCAProjector:
    """PCA dimensionality reduction."""

    def __init__(self, n_components):
        self.n_components = n_components
        self.pca = None

    def fit_transform(self, X):
        """Fit PCA and transform data."""
        log(f"Running PCA ({X.shape[1]}D -> {self.n_components}D)...")
        t0 = time.time()
        self.pca = PCA(n_components=self.n_components)
        result = self.pca.fit_transform(X).astype(np.float64)
        log(f"  PCA complete ({format_time(time.time()-t0)})")
        return result

    def transform(self, X):
        """Transform using fitted PCA."""
        return self.pca.transform(X).astype(np.float64)


class UMAPProjector:
    """UMAP dimensionality reduction."""

    def __init__(self, n_components, n_neighbors=50, min_dist=0.1):
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.min_dist = min_dist
        self.reducer = None

    def fit_transform(self, X):
        """Fit UMAP and transform data."""
        log(f"Running UMAP ({X.shape[1]}D -> {self.n_components}D)...")
        t0 = time.time()
        self.reducer = umap.UMAP(
            n_components=self.n_components,
            n_neighbors=self.n_neighbors,
            min_dist=self.min_dist
        )
        result = self.reducer.fit_transform(X).astype(np.float64)
        log(f"  UMAP complete ({format_time(time.time()-t0)})")
        return result


# =============================================================================
# PyTorch Model Runner (via external script)
# =============================================================================

# Get script directory for locating run_torch.bat
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def run_torch_model(X, y, X_all, model_cfg, dataset_name, models_dir, image_size=28):
    """Run PyTorch model training/inference via external script.

    Calls run_torch.bat which runs generate_datasets_torch.py in mursvis_3.14 env.

    Args:
        X: Training data (n_samples, n_features)
        y: Training labels (n_samples,)
        X_all: Data to project (n_all, n_features)
        model_cfg: Model configuration dict
        dataset_name: Name of dataset
        models_dir: Directory for model weights
        image_size: Image dimension (for CNN)

    Returns:
        embeddings: (n_all, n_components) projected embeddings
    """
    # Create temp directory for intermediate files
    temp_dir = os.path.join(SCRIPT_DIR, 'temp')
    os.makedirs(temp_dir, exist_ok=True)

    # Generate unique filenames
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    model_type = model_cfg['type']
    input_path = os.path.join(temp_dir, f'torch_input_{model_type}_{dataset_name}_{timestamp}.pkl')
    output_path = os.path.join(temp_dir, f'torch_output_{model_type}_{dataset_name}_{timestamp}.pkl')

    # Save input data
    input_data = {
        'X': X,
        'y': y,
        'X_all': X_all,
        'model_cfg': model_cfg,
        'dataset_name': dataset_name,
        'models_dir': models_dir,
        'image_size': image_size,
    }

    log(f"Saving torch input to {input_path}")
    with open(input_path, 'wb') as f:
        pickle.dump(input_data, f)

    # Run torch script via batch file
    batch_path = os.path.join(SCRIPT_DIR, 'run_torch.bat')
    log(f"Running torch model via {batch_path}")
    log(f"  Model: {model_type} '{model_cfg.get('name', 'default')}'")

    t0 = time.time()
    result = subprocess.run(
        [batch_path, input_path, output_path],
        capture_output=True,
        text=True,
        cwd=SCRIPT_DIR
    )

    # Print subprocess output
    if result.stdout:
        for line in result.stdout.strip().split('\n'):
            log(f"  [torch] {line}")
    if result.stderr:
        for line in result.stderr.strip().split('\n'):
            log(f"  [torch:err] {line}")

    if result.returncode != 0:
        log(f"Torch script failed with code {result.returncode}")
        # Cleanup input file
        if os.path.exists(input_path):
            os.remove(input_path)
        raise RuntimeError(f"Torch model failed: {result.stderr}")

    # Load output
    log(f"Loading torch output from {output_path}")
    with open(output_path, 'rb') as f:
        output_data = pickle.load(f)

    embeddings = output_data['embeddings']
    train_time = output_data.get('train_time', 0)

    total_time = time.time() - t0
    if train_time > 0:
        log(f"  Training time: {format_time(train_time)}")
    log(f"  Total torch time: {format_time(total_time)}")

    # Cleanup temp files
    if os.path.exists(input_path):
        os.remove(input_path)
    if os.path.exists(output_path):
        os.remove(output_path)

    return embeddings


# =============================================================================
# Main Generator
# =============================================================================

def get_output_filename(dataset_name, model_name):
    """Generate output filename: {dataset}z_{model}.pkl"""
    return f"{dataset_name}z_{model_name}.pkl"


def get_samples_filename(dataset_name):
    """Generate samples subset filename: {dataset}_samples.pkl"""
    return f"{dataset_name}_samples.pkl"


def save_samples_subset(output_dir, dataset_name, idx, X, X_zoomed, y, image_size):
    """Save selected samples subset for manual inspection.

    Args:
        output_dir: Output directory
        dataset_name: Name of dataset
        idx: Selected sample indices
        X: Full original images array
        X_zoomed: Full zoomed images array
        y: Full labels array
        image_size: Image dimension (for reshaping)

    Saves a pickle with:
        - indices: Selected indices into original dataset
        - images: (n_samples, H, W) original images
        - images_zoomed: (n_samples, H, W) zoomed images
        - labels: (n_samples,) labels
        - image_size: Image dimension
    """
    samples_file = os.path.join(output_dir, get_samples_filename(dataset_name))

    # Reshape to images for easier inspection
    images = X[idx].reshape(-1, image_size, image_size)
    images_zoomed = X_zoomed[idx].reshape(-1, image_size, image_size)

    samples_data = {
        'dataset': dataset_name,
        'indices': idx,
        'images': images.astype(np.float32),
        'images_zoomed': images_zoomed.astype(np.float32),
        'labels': y[idx],
        'image_size': image_size,
        'n_samples': len(idx),
    }

    with open(samples_file, 'wb') as f:
        pickle.dump(samples_data, f)

    log(f"Saved samples subset: {samples_file}")
    log(f"  {len(idx)} samples, {image_size}x{image_size} images")


def process_dataset_model(dataset_name, dataset_cfg, model_name, model_cfg,
                          config, force=False, save_samples=False):
    """Process a single dataset-model combination.

    Args:
        dataset_name: Name of dataset (e.g., 'mnist')
        dataset_cfg: Dataset configuration
        model_name: Name of model (e.g., 'pca10')
        model_cfg: Model configuration
        config: Full config dict
        force: If True, regenerate even if file exists
        save_samples: If True, save sample subset for manual inspection

    Returns:
        True if processed, False if skipped
    """
    output_dir = config.get('output_dir', '.')
    output_file = os.path.join(output_dir, get_output_filename(dataset_name, model_name))

    # Skip if file exists (unless force)
    if os.path.exists(output_file) and not force:
        log(f"Skipping {output_file} (already exists)")
        return False

    process_t0 = time.time()

    # Load dataset
    X, y = load_dataset(dataset_cfg)
    X = X / 255.0  # Normalize pixel values to [0, 1]
    n_total = len(X)

    # Create zoomed versions
    image_size = dataset_cfg.get('image_size', 28)
    zoom_factor = config.get('zoom_factor', 1.1)
    X_zoomed = create_zoomed_images(X, image_size, zoom_factor)

    # Stack for joint projection
    log("Stacking original + zoomed data...")
    X_all = np.vstack([X, X_zoomed])  # (2*n_total, n_features)

    # Select random subset
    n_samples = config.get('n_samples', 10000)
    seed = config.get('seed', 42)
    np.random.seed(seed)
    idx = np.random.choice(n_total, n_samples, replace=False)
    y_sub = y[idx]

    # Save samples subset for manual inspection (once per dataset)
    if save_samples:
        save_samples_subset(output_dir, dataset_name, idx, X, X_zoomed, y, image_size)

    # Create labels dict
    label_name = dataset_cfg.get('label_name', 'label')
    labels = {label_name: y_sub}

    # Apply projection based on model type
    model_type = model_cfg['type']

    if model_type == 'pca':
        projector = PCAProjector(model_cfg['n_components'])
        emb_all = projector.fit_transform(X_all)

    elif model_type == 'umap':
        if not HAS_UMAP:
            log(f"Skipping {model_name}: umap-learn not installed")
            return False
        projector = UMAPProjector(
            model_cfg['n_components'],
            model_cfg.get('n_neighbors', 50),
            model_cfg.get('min_dist', 0.1)
        )
        emb_all = projector.fit_transform(X_all)

    elif model_type in ('fcn', 'cnn'):
        # Run PyTorch models via external script in mursvis_3.14 env
        models_dir = config.get('models_dir', 'models')
        emb_all = run_torch_model(X, y, X_all, model_cfg, dataset_name, models_dir, image_size)

    else:
        log(f"Unknown model type: {model_type}")
        return False

    # Split embeddings and compute zoom vectors
    emb_orig = emb_all[:n_total]
    emb_zoom = emb_all[n_total:]
    vectors = emb_zoom[idx] - emb_orig[idx]

    # Create and save MNDV data
    # Include samples filename if save_samples is enabled
    samples_filename = get_samples_filename(dataset_name) if config.get('save_samples', True) else None

    data = create_nd_data(
        points_hsc=[emb_orig[idx]],
        fields_hsc=[vectors.astype(np.float64)],
        labels=labels,
        samples_file=samples_filename
    )

    os.makedirs(output_dir, exist_ok=True)
    save_nd_data(output_file, data)

    process_time = time.time() - process_t0
    log(f"Saved: {output_file}")
    log(f"  {data['n_samples']} samples, {data['n_dims']} dims")
    log(f"  Total time for {dataset_name}+{model_name}: {format_time(process_time)}")

    return True


def main():
    parser = argparse.ArgumentParser(description='Generate MNDV datasets')
    parser.add_argument('--config', default='datasets_config.yml',
                        help='Path to config file')
    parser.add_argument('--force', action='store_true',
                        help='Regenerate even if files exist')
    parser.add_argument('--log-dir', default='logs',
                        help='Directory for log files')
    args = parser.parse_args()

    # Setup logging
    setup_logging(args.log_dir)

    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    log("=" * 60)
    log("Unified Dataset Generator for MNDV")
    log("=" * 60)

    total_t0 = time.time()

    # Process each enabled dataset-model combination
    datasets = config.get('datasets', {})
    models = config.get('models', {})
    output_dir = config.get('output_dir', '.')
    save_samples_enabled = config.get('save_samples', True)

    processed = 0
    skipped = 0

    # Track which datasets have had samples saved
    samples_saved = set()

    for dataset_name, dataset_cfg in datasets.items():
        if not dataset_cfg.get('enabled', True):
            continue

        # Check if samples file already exists (only if save_samples enabled)
        if save_samples_enabled:
            samples_file = os.path.join(output_dir, get_samples_filename(dataset_name))
            if os.path.exists(samples_file) and not args.force:
                samples_saved.add(dataset_name)

        for model_name, model_cfg in models.items():
            if not model_cfg.get('enabled', True):
                continue

            log("")
            log("-" * 60)
            log(f"Processing: {dataset_name} + {model_name}")
            log("-" * 60)

            # Save samples on first model processed for this dataset (if enabled)
            need_save_samples = (save_samples_enabled and
                                 dataset_name not in samples_saved)

            if process_dataset_model(dataset_name, dataset_cfg, model_name,
                                      model_cfg, config, args.force,
                                      save_samples=need_save_samples):
                processed += 1
                samples_saved.add(dataset_name)
            else:
                skipped += 1

    total_time = time.time() - total_t0
    log("")
    log("=" * 60)
    log(f"Done! Processed: {processed}, Skipped: {skipped}")
    log(f"Total time: {format_time(total_time)}")
    log("=" * 60)


if __name__ == '__main__':
    main()
