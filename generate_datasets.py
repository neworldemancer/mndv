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

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("Warning: PyTorch not installed, neural network models will be skipped")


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


if HAS_TORCH:
    class FCNModel(nn.Module):
        """Fully Connected Network for classification with embedding extraction."""

        def __init__(self, input_dim, hidden_layers, n_classes, activation='gelu'):
            super().__init__()

            # Build layers
            layers = []
            prev_dim = input_dim

            # Hidden layers (last one is the embedding layer)
            for hidden_dim in hidden_layers:
                layers.append(nn.Linear(prev_dim, hidden_dim))
                if activation == 'gelu':
                    layers.append(nn.GELU())
                elif activation == 'relu':
                    layers.append(nn.ReLU())
                prev_dim = hidden_dim

            self.features = nn.Sequential(*layers)

            # Classification head (embedding_dim -> n_classes)
            self.classifier = nn.Linear(hidden_layers[-1], n_classes)

        def forward(self, x):
            """Forward pass returning logits."""
            emb = self.features(x)
            return self.classifier(emb)

        def embed(self, x):
            """Extract embeddings from the last hidden layer."""
            return self.features(x)


    class CNNModel(nn.Module):
        """Convolutional Neural Network for classification with embedding extraction."""

        def __init__(self, image_size, channels, n_classes, activation='gelu'):
            super().__init__()

            # Select activation function
            if activation == 'gelu':
                act_fn = nn.GELU
            elif activation == 'relu':
                act_fn = nn.ReLU
            else:
                act_fn = nn.GELU

            # channels = [32, 64, 128, 10] for default config
            # Build conv layers with maxpool
            conv_layers = []
            in_ch = 1

            for i, out_ch in enumerate(channels[:-1]):
                conv_layers.extend([
                    nn.Conv2d(in_ch, out_ch, 3, padding=1),
                    act_fn(),
                    nn.MaxPool2d(2)
                ])
                in_ch = out_ch

            # Final 1x1 conv to embedding channels
            conv_layers.extend([
                nn.Conv2d(in_ch, channels[-1], 1),
            ])

            self.features = nn.Sequential(*conv_layers)

            # Global average pooling gives us (batch, channels[-1])
            self.gap = nn.AdaptiveAvgPool2d(1)

            # Classification head
            self.classifier = nn.Linear(channels[-1], n_classes)

        def forward(self, x):
            """Forward pass returning logits."""
            # x: (batch, 784) -> reshape to (batch, 1, 28, 28)
            x = x.view(-1, 1, 28, 28)
            feat = self.features(x)
            emb = self.gap(feat).view(x.size(0), -1)
            return self.classifier(emb)

        def embed(self, x):
            """Extract embeddings after global average pooling."""
            x = x.view(-1, 1, 28, 28)
            feat = self.features(x)
            return self.gap(feat).view(x.size(0), -1)


class FCNProjector:
    """FCN-based projector that trains a classifier and extracts embeddings."""

    def __init__(self, model_cfg, models_dir):
        self.name = model_cfg.get('name', 'default')
        self.hidden = model_cfg['hidden']
        self.n_components = model_cfg['n_components']
        self.activation = model_cfg.get('activation', 'gelu')
        self.epochs = model_cfg.get('epochs', 10)
        self.batch_size = model_cfg.get('batch_size', 128)
        self.lr = model_cfg.get('lr', 0.001)
        self.models_dir = models_dir
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def _get_weights_path(self, dataset_name):
        return os.path.join(self.models_dir, f'fcn_{self.name}_{dataset_name}.pt')

    def fit(self, X, y, dataset_name):
        """Train or load FCN model."""
        weights_path = self._get_weights_path(dataset_name)

        input_dim = X.shape[1]
        n_classes = len(np.unique(y))

        self.model = FCNModel(input_dim, self.hidden, n_classes, self.activation)
        self.model.to(self.device)

        # Check for saved weights
        if os.path.exists(weights_path):
            log(f"Loading FCN weights from {weights_path}")
            self.model.load_state_dict(torch.load(weights_path, weights_only=True))
            return

        log(f"Training FCN '{self.name}' ({input_dim}D -> {self.n_components}D) on {self.device}...")
        t0 = time.time()

        # Prepare data
        X_tensor = torch.tensor(X, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.long)
        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        # Train
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)

        self.model.train()
        for epoch in range(self.epochs):
            epoch_t0 = time.time()
            total_loss = 0
            correct = 0
            total = 0

            for batch_x, batch_y in loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)

                optimizer.zero_grad()
                logits = self.model(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                _, predicted = logits.max(1)
                total += batch_y.size(0)
                correct += predicted.eq(batch_y).sum().item()

            acc = 100. * correct / total
            epoch_time = time.time() - epoch_t0
            log(f"  Epoch {epoch+1}/{self.epochs}: loss={total_loss/len(loader):.4f}, acc={acc:.1f}% ({format_time(epoch_time)})")

        train_time = time.time() - t0
        log(f"  FCN training complete ({format_time(train_time)})")

        # Save weights
        os.makedirs(self.models_dir, exist_ok=True)
        torch.save(self.model.state_dict(), weights_path)
        log(f"  Saved weights to {weights_path}")

    def transform(self, X):
        """Extract embeddings from trained model."""
        self.model.eval()
        X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            embeddings = self.model.embed(X_tensor)

        return embeddings.cpu().numpy().astype(np.float64)


class CNNProjector:
    """CNN-based projector that trains a classifier and extracts embeddings."""

    def __init__(self, model_cfg, models_dir):
        self.name = model_cfg.get('name', 'default')
        self.n_components = model_cfg['n_components']
        self.channels = model_cfg.get('channels', [32, 64, 128, 10])
        self.activation = model_cfg.get('activation', 'gelu')
        self.epochs = model_cfg.get('epochs', 10)
        self.batch_size = model_cfg.get('batch_size', 128)
        self.lr = model_cfg.get('lr', 0.001)
        self.models_dir = models_dir
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def _get_weights_path(self, dataset_name):
        return os.path.join(self.models_dir, f'cnn_{self.name}_{dataset_name}.pt')

    def fit(self, X, y, dataset_name, image_size=28):
        """Train or load CNN model."""
        weights_path = self._get_weights_path(dataset_name)

        n_classes = len(np.unique(y))

        self.model = CNNModel(image_size, self.channels, n_classes, self.activation)
        self.model.to(self.device)

        # Check for saved weights
        if os.path.exists(weights_path):
            log(f"Loading CNN weights from {weights_path}")
            self.model.load_state_dict(torch.load(weights_path, weights_only=True))
            return

        log(f"Training CNN '{self.name}' (image -> {self.n_components}D) on {self.device}...")
        t0 = time.time()

        # Prepare data
        X_tensor = torch.tensor(X, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.long)
        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        # Train
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)

        self.model.train()
        for epoch in range(self.epochs):
            epoch_t0 = time.time()
            total_loss = 0
            correct = 0
            total = 0

            for batch_x, batch_y in loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)

                optimizer.zero_grad()
                logits = self.model(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                _, predicted = logits.max(1)
                total += batch_y.size(0)
                correct += predicted.eq(batch_y).sum().item()

            acc = 100. * correct / total
            epoch_time = time.time() - epoch_t0
            log(f"  Epoch {epoch+1}/{self.epochs}: loss={total_loss/len(loader):.4f}, acc={acc:.1f}% ({format_time(epoch_time)})")

        train_time = time.time() - t0
        log(f"  CNN training complete ({format_time(train_time)})")

        # Save weights
        os.makedirs(self.models_dir, exist_ok=True)
        torch.save(self.model.state_dict(), weights_path)
        log(f"  Saved weights to {weights_path}")

    def transform(self, X):
        """Extract embeddings from trained model."""
        self.model.eval()
        X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            embeddings = self.model.embed(X_tensor)

        return embeddings.cpu().numpy().astype(np.float64)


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

    elif model_type == 'fcn':
        if not HAS_TORCH:
            log(f"Skipping {model_name}: PyTorch not installed")
            return False
        models_dir = config.get('models_dir', 'models')
        projector = FCNProjector(model_cfg, models_dir)
        # Train on original data with labels
        projector.fit(X, y, dataset_name)
        # Project both original and zoomed
        log("Projecting embeddings...")
        emb_all = projector.transform(X_all)

    elif model_type == 'cnn':
        if not HAS_TORCH:
            log(f"Skipping {model_name}: PyTorch not installed")
            return False
        models_dir = config.get('models_dir', 'models')
        projector = CNNProjector(model_cfg, models_dir)
        # Train on original data with labels
        projector.fit(X, y, dataset_name, image_size)
        # Project both original and zoomed
        log("Projecting embeddings...")
        emb_all = projector.transform(X_all)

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
