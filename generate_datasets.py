"""Unified Dataset Generator for MNDV Display.

Generates N-dimensional embeddings with zoom vectors from image datasets
using various projection methods (PCA, UMAP, FCN, CNN).

Usage:
    python generate_datasets.py                    # Use default config
    python generate_datasets.py --config my.yml    # Use custom config
    python generate_datasets.py --force            # Regenerate all files

    # Import from MuRS NPZ format:
    python generate_datasets.py --import-murs path/to/state.npz
    python generate_datasets.py --import-murs path/to/state.npz --batch-start 0 --n-batch-samples 32
    python generate_datasets.py --import-murs path/to/state.npz --selected-samples path/to/list.txt --generate-frames --n-rot 5 --n-steps 90
    python generate_datasets.py --import-murs path/to/state.npz --force --generate-frames
    python generate_datasets.py --import-murs path/to/state.npz --generate-frames --n-rot 10 --n-steps 180

    # Bulk import: root_results/condition_i/target_j/*.npz -> datasets/condition_i/target_j/
    python generate_datasets.py --import-murs-condition-target-all path/to/root_results
    python generate_datasets.py --import-murs-condition-target-all path/to/root_results --batch-size 32
    python generate_datasets.py --import-murs-condition-target-all path/to/root_results --force --generate-frames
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

from mndv_data import (
    build_frames,
    create_nd_data,
    ensure_dataset_dir,
    find_matching_frames_id,
    get_next_frames_id,
    load_dataset_nd,
    load_frames_info,
    read_classification_targets,
    save_dataset_nd,
    save_dataset_samples,
    write_samples_chunk,
)


def parse_index_file(path: str | Path) -> np.ndarray:
    """Parse a text file of sample indices (comma/space/newline separated) into a sorted int array."""
    import re
    text = Path(path).read_text()
    tokens = re.split(r'[\s,]+', text.strip())
    indices = [int(t) for t in tokens if t]
    if not indices:
        raise ValueError(f"No indices found in {path}")
    return np.array(sorted(set(indices)), dtype=int)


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


import shutil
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
        from sklearn.decomposition import PCA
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
    """UMAP dimensionality reduction (runs in the separate envs/umap env, see umap_env.py)."""

    def __init__(self, n_components, n_neighbors=50, min_dist=0.1):
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.min_dist = min_dist

    def fit_transform(self, X):
        """Fit UMAP and transform data."""
        from umap_env import run_umap
        log(f"Running UMAP ({X.shape[1]}D -> {self.n_components}D)...")
        return run_umap(X, self.n_components, log_fn=log,
                        n_neighbors=self.n_neighbors, min_dist=self.min_dist)


# =============================================================================
# PyTorch Model Runner (via external script)
# =============================================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TORCH_ENV_DIR = os.path.join(SCRIPT_DIR, 'envs', 'torch')  # isolated uv env for generate_datasets_torch.py


def run_torch_model(X, y, X_all, model_cfg, dataset_name, models_dir, image_size=28):
    """Run PyTorch model training/inference via external script.

    Runs generate_datasets_torch.py in the isolated torch env (envs/torch, created by
    uv on first use) via `uv run --project envs/torch`.

    Args:
        X: Training data (n_samples, n_features)
        y: Training labels (n_samples,)
        X_all: Data to project (n_all, n_features)
        model_cfg: Model configuration dict
        dataset_name: Name of dataset
        models_dir: Directory for model weights
        image_size: Image dimension (for CNN)

    Returns:
        (embeddings, extras): embeddings (n_all, n_components), for cvae (n_p_true, n_all, n_components);
        extras is the cvae's per-point outputs dict (None for fcn/cnn)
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

    # Run torch script in its own env (envs/torch/.venv), synced by uv on demand
    uv = shutil.which('uv')
    if uv is None:
        raise RuntimeError("uv not found on PATH (needed for the torch env) - run the installer first")
    cmd = [uv, 'run', '--project', TORCH_ENV_DIR, 'python',
           os.path.join(SCRIPT_DIR, 'generate_datasets_torch.py'), input_path, output_path]
    env = {k: v for k, v in os.environ.items()
           if k not in ('UV_PROJECT_ENVIRONMENT', 'VIRTUAL_ENV')}  # don't leak the main env
    log(f"Running torch model in {TORCH_ENV_DIR}")
    log(f"  Model: {model_type} '{model_cfg.get('name', 'default')}'")

    t0 = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=SCRIPT_DIR, env=env)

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

    return embeddings, output_data.get('extras')


# =============================================================================
# Main Generator
# =============================================================================

def build_cvae_nd_data(emb_all, extras, idx, n_total, y_sub, label_name, samples_file):
    """One-head nd data for the cvae: every selected sample once per p_true condition.

    Points are ordered condition-major (all samples at p_true[0], then p_true[1], ...), and the
    condition index is the `layer_idx` label, so the Filter tab shows each condition and the
    `link_layers` field draws how a sample moves as its label is trusted more. The stored field is
    the zoom vector, as for fcn/cnn. Charges (first one drives the charge filter): z_std (latent
    std, rms over dims), pix_std (mean per-pixel std), cls_std (predicted class score std), p_pred /
    p_label (mean output probability of the predicted / true class).
    """
    n_p, n = len(extras['p_true']), len(idx)
    points = np.concatenate([emb_all[k, :n_total][idx] for k in range(n_p)])
    fields = np.concatenate([emb_all[k, n_total:][idx] - emb_all[k, :n_total][idx] for k in range(n_p)])
    take = lambda key: np.concatenate([extras[key][k, :n_total][idx] for k in range(n_p)])
    pred = take('pred').astype(int)
    y_rep = np.tile(np.asarray(y_sub).astype(int), n_p)
    labels = {
        label_name: y_rep.tolist(),
        'y_prediction': pred.tolist(),
        'y_correct': (pred == y_rep).astype(int).tolist(),
        'layer_idx': np.repeat(np.arange(n_p), n).tolist(),   # p_true condition, see extras['p_true']
        'sample_idx': np.tile(np.arange(n), n_p).tolist(),    # row in samples.pkl
    }
    charges = {k: take(k) for k in ('z_std', 'pix_std', 'cls_std', 'p_pred', 'p_label')}
    data = create_nd_data(points_hsc=[points], fields_hsc=[fields.astype(np.float64)],
                          charges_hs=[charges], labels=labels, samples_file=samples_file)
    data['p_true_per_layer'] = [float(p) for p in extras['p_true']]
    for k, p in enumerate(extras['p_true']):
        acc = np.mean(pred[k * n:(k + 1) * n] == y_rep[k * n:(k + 1) * n])
        log(f"  p_true={p:.1f} (layer_idx {k}): accuracy {100 * acc:.1f}%, "
            f"mean z_std {charges['z_std'][k * n:(k + 1) * n].mean():.3f}")
    return data


def get_dataset_name(dataset_name, model_name):
    """Generate dataset directory name: {dataset}z_{model}"""
    return f"{dataset_name}z_{model_name}"


def save_samples_subset(ds_dir, dataset_name, idx, X, X_zoomed, y, image_size):
    """Save selected samples subset for manual inspection.

    Args:
        ds_dir: Dataset directory path
        dataset_name: Name of dataset
        idx: Selected sample indices
        X: Full original images array
        X_zoomed: Full zoomed images array
        y: Full labels array
        image_size: Image dimension (for reshaping)

    Saves samples.pkl in the dataset directory with:
        - indices: Selected indices into original dataset
        - images: (n_samples, H, W) original images
        - images_zoomed: (n_samples, H, W) zoomed images
        - labels: (n_samples,) labels
        - image_size: Image dimension
    """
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

    save_dataset_samples(ds_dir, samples_data)

    log(f"Saved samples.pkl to {ds_dir}")
    log(f"  {len(idx)} samples, {image_size}x{image_size} images")


def generate_dataset_frames(ds_dir, n_rot, n_steps, force=False):
    """Generate projection frames for all normalization modes.

    Args:
        ds_dir: Dataset directory path (containing nd.pkl)
        n_rot: Number of rotation axes
        n_steps: Frames per rotation
        force: If True, regenerate even if frames exist

    Returns:
        frames_id if generated, None if skipped
    """
    ds_dir = Path(ds_dir)
    nd_file = ds_dir / 'nd.pkl'

    if not nd_file.exists():
        log(f"  Skipping frames: nd.pkl not found in {ds_dir}")
        return None

    # Load existing frames_info
    frames_info = load_frames_info(ds_dir)

    # Check if matching frames already exist
    existing_id = find_matching_frames_id(frames_info, n_rot, n_steps)
    if existing_id and not force:
        log(f"  Skipping frames: n_rot={n_rot}, n_steps={n_steps} already exists (frames_{existing_id:05d})")
        return existing_id

    # Load Nd data
    log("  Loading nd.pkl for frame generation...")
    data = load_dataset_nd(ds_dir)

    # Allocate frames_id
    if existing_id and force:
        frames_id = existing_id
        log(f"  Regenerating frames_{frames_id:05d} (n_rot={n_rot}, n_steps={n_steps})")
    else:
        frames_id = get_next_frames_id(frames_info)
        log(f"  Creating frames_{frames_id:05d} (n_rot={n_rot}, n_steps={n_steps})")

    t0 = time.time()
    build_frames(ds_dir, data, n_rot, n_steps, frames_id, force=force, log_fn=log)
    log(f"  Frame generation complete ({format_time(time.time() - t0)})")

    return frames_id


def generate_test_vectors_dataset(n_points=4, n_layers=3, n_dims=3, seed=42,
                                  n_rot=1, n_steps=180, force=False):
    """Generate a synthetic dataset with known vector field for validation.

    Geometry:
      - L layers, T points each, D dimensions, 1 batch sample, 1 head.
      - Layer-0 points: unit sphere in D dims (random directions, normalised).
      - Layer l: layer-0 points shifted by l * 0.5 along dim 0 (known drift).
      - Fields: point[(i+1)%T] - point[i] within each layer (sequential connections).

    Expected results with field_scale=1.0:
      Arrow tips land exactly on the next sequential point in the same layer.
    Expected results with Modifier=sub_layer0:
      Layer-0 points collapse to origin; layer l shifts by l*0.5 along dim 0.

    Labels follow MuRS convention (flatten order l, n, t):
      layer_idx, seq_pos, sample_idx.
    """
    rng = np.random.default_rng(seed)

    L, T, D = n_layers, n_points, n_dims
    N = 1  # single batch sample

    # Layer-0: unit sphere
    pts_l0 = rng.standard_normal((T, D))
    pts_l0 /= np.linalg.norm(pts_l0, axis=1, keepdims=True)

    # Subsequent layers: translate by known shift
    shift = np.zeros(D)
    shift[0] = 0.5
    pts_all = np.vstack([pts_l0 + l * shift for l in range(L)])  # (S, D)

    # Fields: sequential connections, identical pattern per layer
    fld_l0 = np.roll(pts_l0, -1, axis=0) - pts_l0  # point[(i+1)%T] - point[i]

    # inspection 1: print values for debugging for pts_l0 and fld_l0
    for i in range(T):
        log(f"Point {i}: {pts_l0[i]}  → Field: {fld_l0[i]} → Next Point: {pts_l0[(i+1)%T]} == {pts_l0[i] + fld_l0[i]}")

    fld_all = np.tile(fld_l0, (L, 1))              # (S, D)

    # inspection 2: print values for debugging for pts_all and fld_all, checking that fields point to next sequential point in the same layer
    for l in range(L):
        log(f"Layer {l}:")
        for i in range(T):
            idx = l * T + i
            idx_next = l * T + (i + 1) % T
            point = pts_all[idx]
            field = fld_all[idx]
            next_point = pts_all[idx_next]
            expected_next_point = point + field
            log(f"  Point {i}: {point}  → Field: {field} → Next Point: {next_point} == {expected_next_point}")

    # Labels (MuRS convention: flatten order l, n, t)
    layer_idx   = np.repeat(np.arange(L), N * T)
    seq_pos     = np.tile(np.arange(T), L * N)
    sample_idx  = np.tile(np.repeat(np.arange(N), T), L)
    labels = {
        'layer_idx':  layer_idx.astype(int).tolist(),
        'seq_pos':    seq_pos.astype(int).tolist(),
        'sample_idx': sample_idx.astype(int).tolist(),
    }

    nd_data = create_nd_data(points_hsc=[pts_all], fields_hsc=[fld_all], labels=labels)

    tgt_dir = Path(__file__).parent / 'datasets' / 'test_vectors'
    if tgt_dir.exists():
        if force:
            import shutil
            log(f"  --force: removing existing {tgt_dir}")
            shutil.rmtree(tgt_dir)
        else:
            log(f"  Skipping: {tgt_dir} already exists (use --force to overwrite)")
            return None

    tgt_dir.mkdir(parents=True)
    save_dataset_nd(tgt_dir, nd_data)

    field_lengths = np.linalg.norm(fld_l0, axis=1)
    log(f"  Saved test_vectors -> {tgt_dir}")
    log(f"  {L} layers, {T} points, {D} dims")
    log(f"  Field lengths: min={field_lengths.min():.4f}  max={field_lengths.max():.4f}  mean={field_lengths.mean():.4f}")
    log("  field_scale=1.0 → arrow tips land on next sequential point")
    log(f"  Modifier=sub_layer0 → layer-0 collapses to origin; layer l offset by l*{shift[0]:.1f} along dim 0")

    generate_dataset_frames(tgt_dir, n_rot, n_steps, force=force)
    return tgt_dir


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
    datasets_dir = config.get('output_dir', 'datasets')
    ds_name = get_dataset_name(dataset_name, model_name)
    ds_dir = ensure_dataset_dir(datasets_dir, ds_name)
    nd_file = ds_dir / 'nd.pkl'

    # Skip if nd.pkl exists (unless force)
    if nd_file.exists() and not force:
        log(f"Skipping {ds_dir} (nd.pkl already exists)")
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
        save_samples_subset(ds_dir, dataset_name, idx, X, X_zoomed, y, image_size)

    # Create labels dict
    label_name = dataset_cfg.get('label_name', 'label')
    labels = {label_name: y_sub}

    # Apply projection based on model type
    model_type = model_cfg['type']

    if model_type == 'pca':
        projector = PCAProjector(model_cfg['n_components'])
        emb_all = projector.fit_transform(X_all)

    elif model_type == 'umap':
        projector = UMAPProjector(
            model_cfg['n_components'],
            model_cfg.get('n_neighbors', 50),
            model_cfg.get('min_dist', 0.1)
        )
        emb_all = projector.fit_transform(X_all)

    elif model_type in ('fcn', 'cnn'):
        # Run PyTorch models via external script in the isolated envs/torch env
        models_dir = config.get('models_dir', 'models')
        emb_all, _ = run_torch_model(X, y, X_all, model_cfg, dataset_name, models_dir, image_size)

    elif model_type == 'cvae':
        models_dir = config.get('models_dir', 'models')
        emb_all, extras = run_torch_model(X, y, X_all, model_cfg, dataset_name, models_dir, image_size)
        data = build_cvae_nd_data(emb_all, extras, idx, n_total, y_sub, label_name,
                                  'samples.pkl' if config.get('save_samples', True) else None)
        save_dataset_nd(ds_dir, data)
        log(f"Saved nd.pkl: {ds_dir}")
        log(f"  {data['n_samples']} points ({len(idx)} samples x {len(extras['p_true'])} p_true), "
            f"{data['n_dims']} dims")
        emb_all = None  # nd.pkl written; skip the single-embedding path below

    else:
        log(f"Unknown model type: {model_type}")
        return False

    if emb_all is not None:
        # Split embeddings and compute zoom vectors
        emb_orig = emb_all[:n_total]
        emb_zoom = emb_all[n_total:]
        vectors = emb_zoom[idx] - emb_orig[idx]

        # Create and save MNDV data
        # samples_file is 'samples.pkl' (in same directory) if save_samples enabled
        samples_filename = 'samples.pkl' if config.get('save_samples', True) else None

        data = create_nd_data(
            points_hsc=[emb_orig[idx]],
            fields_hsc=[vectors.astype(np.float64)],
            labels=labels,
            samples_file=samples_filename
        )

        save_dataset_nd(ds_dir, data)

        log(f"Saved nd.pkl: {ds_dir}")
        log(f"  {data['n_samples']} samples, {data['n_dims']} dims")

    # Generate frames if enabled
    if config.get('generate_frames', False):
        frames_cfg = config.get('frames', {})
        n_rot = frames_cfg.get('n_rot', 10)
        n_steps = frames_cfg.get('n_steps', 180)
        generate_dataset_frames(ds_dir, n_rot, n_steps, force=force)

    process_time = time.time() - process_t0
    log(f"  Total time for {dataset_name}+{model_name}: {format_time(process_time)}")

    return True


def convert_murs_to_mndv(interm_state_fn: str | Path,
                         tgt_dir: str | Path,
                         n_batch_samples: int | None = None,
                         batch_start: int = 0,
                         selected_indices: np.ndarray | None = None,
):
    """
    Convert MuRS representation_proj to MNDV v3.7 dict.

    representation_proj : np.ndarray
        Shape (L, B, T, H, D), e.g. (4, 512, 77, 16, 8)

    Parameters
    ----------
    tgt_dir : str | Path
        Destination directory for nd.pkl. Created if missing. Caller is
        responsible for any parent-container management (existence checks,
        --force semantics).
    n_batch_samples : int | None
        Number of batch samples to take from B dimension (first N from batch_start).
        If None, take all remaining samples from batch_start.
        Ignored when selected_indices is given.
    batch_start : int
        Start index in B dimension (default 0). Ignored when selected_indices is given.
    selected_indices : np.ndarray | None
        Explicit array of B-dimension indices to select (arbitrary order/set).
        Mutually exclusive with batch_start / n_batch_samples.

    Returns
    -------
    dict
        MNDV data dict from create_nd_data().
    """

    interm_state_fn = Path(interm_state_fn)
    tgt_dir = Path(tgt_dir)
    Z = np.load(str(interm_state_fn), allow_pickle=True)

    R = np.asarray(Z['representation_proj'])
    Q = np.asarray(Z['charge_proj'])
    U = np.asarray(Z['update_repr'])

    assert R.ndim == 5, f"Expected shape (L,B,T,H,D), got {R.shape}"
    assert U.ndim == 5, f"Expected shape (L,B,T,H,D), got {U.shape}"
    assert R.shape == U.shape, f"Expected updates shape same as representation_proj, got U.shape={U.shape}, R.shape={R.shape}"
    L, B, T, H, D = R.shape

    if selected_indices is not None:
        sel = np.asarray(selected_indices)
        out_of_range = sel[(sel < 0) | (sel >= B)]
        if len(out_of_range):
            raise ValueError(f"selected_indices out of range [0, {B-1}]: {out_of_range.tolist()}")
        R_sel = R[:, sel]  # (L, B_sel, T, H, D)
        U_sel = U[:, sel]
        Q_sel = Q[:, sel]
        global_ids = sel
    else:
        if not (0 <= batch_start < B):
            raise ValueError(f"batch_start must be in [0, {B - 1}], got {batch_start}")
        if n_batch_samples is None:
            b_end = B
        else:
            n_batch_samples = int(n_batch_samples)
            if n_batch_samples <= 0:
                raise ValueError("n_batch_samples must be > 0 or None")
            b_end = min(batch_start + n_batch_samples, B)
        R_sel = R[:, batch_start:b_end]  # (L, B_sel, T, H, D)
        U_sel = U[:, batch_start:b_end]
        Q_sel = Q[:, batch_start:b_end]
        global_ids = np.arange(batch_start, b_end)

    B_sel = R_sel.shape[1]
    S = L * B_sel * T

    # points per head: (S, D)
    points_hsc = []
    fields_hsc = []
    charges_hs = []

    for h in range(H):
        pts = R_sel[:, :, :, h, :].reshape(S, D).astype(np.float64, copy=False)
        points_hsc.append(pts)

        fld = U_sel[:, :, :, h, :].reshape(S, D).astype(np.float64, copy=False)
        fields_hsc.append(fld)

        crg = Q_sel[:, :, :, h].reshape(S).astype(np.float64, copy=False)
        charges_hs.append({'q':crg})

    # labels aligned with flatten order (l, b, t)
    layer_idx = np.repeat(np.arange(L), B_sel * T)
    seq_pos = np.tile(np.arange(T), L * B_sel)
    sample_global = np.tile(np.repeat(global_ids, T), L)

    labels = {
        "layer_idx": layer_idx.astype(int).tolist(),
        "seq_pos": seq_pos.astype(int).tolist(),
        "sample_idx": sample_global.astype(int).tolist(),
    }

    # Promote classification targets from samples.npz into per-point labels so
    # the color picker exposes target_ovr_* / prediction_ovr_* modes.
    samples_name = 'samples_all.npz' if interm_state_fn.stem.endswith('_all') else 'samples.npz'
    src_samples = interm_state_fn.parent / samples_name
    if selected_indices is not None:
        cls = read_classification_targets(src_samples, indices=global_ids)
    else:
        cls = read_classification_targets(src_samples, batch_start, b_end)
    if cls is not None:
        target_idx, pred_idx, _ = cls
        # Same flatten order as sample_global (line above): (l, b, t).
        labels["y_target"] = np.tile(np.repeat(target_idx, T), L).astype(int).tolist()
        labels["y_prediction"] = np.tile(np.repeat(pred_idx, T), L).astype(int).tolist()
        labels["y_correct"] = np.tile(np.repeat(pred_idx==target_idx, T), L).astype(int).tolist()

    nd_data = create_nd_data(points_hsc=points_hsc, fields_hsc=fields_hsc, labels=labels, charges_hs=charges_hs)

    tgt_dir.mkdir(exist_ok=True, parents=True)
    save_dataset_nd(tgt_dir, nd_data)

    # Co-locate per-sample inspection data.
    if src_samples.exists():
        dst_samples = tgt_dir / 'samples.npz'
        if selected_indices is not None:
            write_samples_chunk(src_samples, dst_samples, indices=global_ids)
        elif n_batch_samples is None and batch_start == 0:
            write_samples_chunk(src_samples, dst_samples)
        else:
            write_samples_chunk(src_samples, dst_samples, start=batch_start, end=b_end)

    return nd_data

def override_model_dims(models, n_dims):
    """Return a copy of the models config with every embedding dimension set to ``n_dims``.

    Keys get the new number instead of their trailing digits (``fcn10`` -> ``fcn6``), so dataset
    directories ({dataset}z_{model}) say the real dimension; FCN/CNN weight names get it too
    (they are reused if present, so different dims must not share a file).
    """
    import re
    out = {}
    for key, cfg in models.items():
        cfg = dict(cfg)
        if cfg.get('n_components') != n_dims:
            cfg['n_components'] = n_dims
            if cfg.get('type') == 'fcn' and cfg.get('hidden'):
                cfg['hidden'] = list(cfg['hidden'][:-1]) + [n_dims]
            if cfg.get('type') == 'cnn':
                cfg['channels'] = list(cfg.get('channels', [32, 64, 128, 10])[:-1]) + [n_dims]
            if cfg.get('type') in ('fcn', 'cnn', 'cvae'):
                cfg['name'] = f"{cfg.get('name', 'default')}{n_dims}"
            key = re.sub(r'\d+$', '', key) + str(n_dims)
        out[key] = cfg
    return out


def main():
    parser = argparse.ArgumentParser(description='Generate MNDV datasets')
    parser.add_argument('--config', default='datasets_config.yml',
                        help='Path to config file')
    parser.add_argument('--force', action='store_true',
                        help='Regenerate even if files exist')
    parser.add_argument('--log-dir', default='logs',
                        help='Directory for log files')
    parser.add_argument('--models', default=None,
                        help='Comma-separated model keys to run (e.g. cvae10), regardless of their '
                             '"enabled" flag; default: all enabled models. Applied after --dims, so use '
                             'the renamed key (--dims 6 --models cvae6)')
    parser.add_argument('--dims', type=int, default=None,
                        help='Override the embedding dimension of every model (n_components; FCN last hidden '
                             'layer / CNN last channel count). Dataset and weight names get the new number, '
                             'e.g. fcn10 -> fcn6 (used by the UI\'s Generate Examples dialog)')

    # Synthetic test dataset
    parser.add_argument('--generate-test-vectors', action='store_true',
                        help='Generate synthetic test_vectors dataset with known field lengths')

    # MuRS import args
    murs_group = parser.add_argument_group('MuRS import', 'Import data from MuRS NPZ format')
    murs_group.add_argument('--import-murs', metavar='NPZ_FILE',
                            help='Path to MuRS intermediate state .npz file to import')
    murs_group.add_argument('--batch-start', type=int, default=0,
                            help='Start index in B (batch) dimension (default: 0)')
    murs_group.add_argument('--n-batch-samples', type=int, default=None,
                            help='Number of batch samples to take from B dimension (default: all)')
    murs_group.add_argument('--selected-samples', metavar='INDEX_FILE',
                            help='Path to a text file of sample indices (comma/space/newline separated). '
                                 'Selects arbitrary samples by index. '
                                 'Mutually exclusive with --batch-start/--n-batch-samples/--batch-size.')
    murs_group.add_argument('--batch-size', type=int, default=None,
                            help='Slice the import into per-batch sub-datasets of this size, '
                                 'written to datasets/<name>/b{NNN}/. '
                                 'Mutually exclusive with --batch-start/--n-batch-samples.')
    murs_group.add_argument('--max-batches', type=int, default=None,
                            help='In batch-split mode, cap the total number of bNNN chunks '
                                 'generated (skips later chunks). Useful when conversion is '
                                 'slow or storage is limited. Requires --batch-size.')
    murs_group.add_argument('--import-murs-condition-target-all', metavar='ROOT_RESULTS_DIR',
                            help='Root directory with condition_i/target_j/ sub-dirs each containing '
                                 'a MuRS .npz file. Imports all as datasets named condition_i__target_j. '
                                 'Accepts the same batch/frames options as --import-murs.')
    murs_group.add_argument('--generate-frames', action='store_true',
                            help='Generate projection frames after import')
    murs_group.add_argument('--n-rot', type=int, default=10,
                            help='Number of rotation axes for frame generation (default: 10)')
    murs_group.add_argument('--n-steps', type=int, default=180,
                            help='Frames per rotation for frame generation (default: 180)')

    args = parser.parse_args()

    # Setup logging
    setup_logging(args.log_dir)

    # ------------------------------------------------------------------
    # Synthetic test vectors mode
    # ------------------------------------------------------------------
    if args.generate_test_vectors:
        log("=" * 60)
        log("Generating synthetic test_vectors dataset")
        log("=" * 60)
        generate_test_vectors_dataset(n_rot=args.n_rot, n_steps=args.n_steps, force=args.force)
        log("Done!")
        return

    # ------------------------------------------------------------------
    # MuRS import mode
    # ------------------------------------------------------------------
    if args.import_murs:
        npz_path = Path(args.import_murs)
        if not npz_path.exists():
            log(f"ERROR: NPZ file not found: {npz_path}")
            return

        if args.selected_samples is not None and (
            args.batch_start != 0 or args.n_batch_samples is not None or args.batch_size is not None
        ):
            log("ERROR: --selected-samples cannot be combined with --batch-start / --n-batch-samples / --batch-size")
            return

        if args.batch_size is not None and (args.batch_start != 0 or args.n_batch_samples is not None):
            log("ERROR: --batch-size cannot be combined with --batch-start / --n-batch-samples")
            return

        if args.max_batches is not None:
            if args.batch_size is None:
                log("ERROR: --max-batches requires --batch-size")
                return
            if args.max_batches <= 0:
                log("ERROR: --max-batches must be > 0")
                return

        selected_indices = None
        if args.selected_samples is not None:
            idx_path = Path(args.selected_samples)
            if not idx_path.exists():
                log(f"ERROR: Index file not found: {idx_path}")
                return
            selected_indices = parse_index_file(idx_path)

        log("=" * 60)
        log("MuRS -> MNDV Import")
        log("=" * 60)
        log(f"  Source : {npz_path}")
        if selected_indices is not None:
            log(f"  selected_samples: {len(selected_indices)} indices from {args.selected_samples}")
        elif args.batch_size is not None:
            log(f"  batch_size      : {args.batch_size}  (per-batch sub-datasets)")
            if args.max_batches is not None:
                log(f"  max_batches     : {args.max_batches}  (cap on chunk count)")
        else:
            log(f"  batch_start     : {args.batch_start}")
            log(f"  n_batch_samples : {args.n_batch_samples}")

        container = Path(__file__).parent / 'datasets' / npz_path.parent.stem

        if selected_indices is not None:
            # Named subfolder: datasets/<stem>/samples_i_j_k/
            # Container may already exist alongside other batch folders.
            sel_name = 'samples_' + '_'.join(str(i) for i in selected_indices)
            tgt_dir = container / sel_name
            if tgt_dir.exists():
                if args.force:
                    import shutil
                    log(f"  --force: removing existing {tgt_dir}")
                    shutil.rmtree(tgt_dir)
                else:
                    log(f"ERROR: Target directory already exists: {tgt_dir}")
                    log("  Use --force to overwrite.")
                    return
            container.mkdir(parents=True, exist_ok=True)
        else:
            tgt_dir = container
            if container.exists():
                if args.force:
                    import shutil
                    log(f"  --force: removing existing {container}")
                    shutil.rmtree(container)
                else:
                    log(f"ERROR: Target directory already exists: {container}")
                    log("  Use --force to overwrite.")
                    return

        t0 = time.time()

        if selected_indices is not None or args.batch_size is None:
            # Single-output mode: nd.pkl under tgt_dir
            nd_data = convert_murs_to_mndv(
                interm_state_fn=npz_path,
                tgt_dir=tgt_dir,
                n_batch_samples=args.n_batch_samples,
                batch_start=args.batch_start,
                selected_indices=selected_indices,
            )
            log(f"Saved nd.pkl -> {tgt_dir}")
            log(f"  {nd_data['n_heads']} heads, {nd_data['n_samples']} samples, {nd_data['n_dims']} dims")
            log(f"  Import time: {format_time(time.time() - t0)}")

            if args.generate_frames:
                log("")
                generate_dataset_frames(tgt_dir, args.n_rot, args.n_steps, force=args.force)
        else:
            # Batch-split mode: <container>/b000/, b001/, ... each a full MNDV dataset
            # Peek B dimension to compute chunk count.
            Z = np.load(str(npz_path), allow_pickle=True)
            B = int(np.asarray(Z['representation_proj']).shape[1])
            del Z

            n_chunks_total = (B + args.batch_size - 1) // args.batch_size
            n_chunks = n_chunks_total
            if args.max_batches is not None:
                n_chunks = min(n_chunks_total, args.max_batches)
            if n_chunks < n_chunks_total:
                log(f"  Source B dim: {B}  ->  {n_chunks_total} chunks of <= {args.batch_size}; "
                    f"capped to {n_chunks} by --max-batches")
            else:
                log(f"  Source B dim: {B}  ->  {n_chunks} chunks of <= {args.batch_size}")
            container.mkdir(parents=True, exist_ok=True)

            for k in range(n_chunks):
                child = container / f"b{k:03d}"
                chunk_t0 = time.time()
                nd_data = convert_murs_to_mndv(
                    interm_state_fn=npz_path,
                    tgt_dir=child,
                    n_batch_samples=args.batch_size,
                    batch_start=k * args.batch_size,
                )
                log(f"  b{k:03d}: {nd_data['n_samples']} samples -> {child.name}/  "
                    f"({format_time(time.time() - chunk_t0)})")

                if args.generate_frames:
                    generate_dataset_frames(child, args.n_rot, args.n_steps, force=args.force)

            log(f"Saved batch container -> {container}  ({n_chunks} sub-datasets)")
            log(f"  Total import time: {format_time(time.time() - t0)}")

        log("")
        log("=" * 60)
        log("Done!")
        log("=" * 60)
        return

    # ------------------------------------------------------------------
    # MuRS bulk condition/target import mode
    # ------------------------------------------------------------------
    if args.import_murs_condition_target_all:
        root_results = Path(args.import_murs_condition_target_all)
        if not root_results.is_dir():
            log(f"ERROR: Root results directory not found: {root_results}")
            return

        if args.batch_size is not None and (args.batch_start != 0 or args.n_batch_samples is not None):
            log("ERROR: --batch-size cannot be combined with --batch-start / --n-batch-samples")
            return

        if args.max_batches is not None:
            if args.batch_size is None:
                log("ERROR: --max-batches requires --batch-size")
                return
            if args.max_batches <= 0:
                log("ERROR: --max-batches must be > 0")
                return

        log("=" * 60)
        log("MuRS -> MNDV Bulk Condition/Target Import")
        log("=" * 60)
        log(f"  Root: {root_results}")

        entries = []
        for condition_dir in sorted(root_results.iterdir()):
            if not condition_dir.is_dir():
                continue
            for target_dir in sorted(condition_dir.iterdir()):
                if not target_dir.is_dir():
                    continue
                npz_files = sorted(target_dir.glob('*.npz'))
                if not npz_files:
                    log(f"  Skipping {condition_dir.name}/{target_dir.name}: no .npz file found")
                    continue
                if len(npz_files) > 1:
                    log(f"  Warning: multiple .npz in {condition_dir.name}/{target_dir.name}, using {npz_files[0].name}")
                entries.append((condition_dir.name, target_dir.name, npz_files[0]))

        log(f"  Found {len(entries)} condition/target pairs")
        if not entries:
            log("Nothing to import.")
            return

        datasets_dir = Path(__file__).parent / 'datasets'
        total_t0 = time.time()
        n_ok = 0
        n_skipped = 0
        n_failed = 0

        for condition_name, target_name, npz_path in entries:
            container = datasets_dir / condition_name / target_name

            log("")
            log(f"  [{condition_name}/{target_name}] -> datasets/{condition_name}/{target_name}")

            if container.exists():
                if args.force:
                    import shutil
                    log(f"    --force: removing existing {container}")
                    shutil.rmtree(container)
                else:
                    log(f"    Skipping: {container} already exists (use --force to overwrite)")
                    n_skipped += 1
                    continue

            t0 = time.time()
            try:
                if args.batch_size is None:
                    nd_data = convert_murs_to_mndv(
                        interm_state_fn=npz_path,
                        tgt_dir=container,
                        n_batch_samples=args.n_batch_samples,
                        batch_start=args.batch_start,
                    )
                    log(f"    Saved nd.pkl -> {container}")
                    log(f"    {nd_data['n_heads']} heads, {nd_data['n_samples']} samples, {nd_data['n_dims']} dims")
                    log(f"    Import time: {format_time(time.time() - t0)}")

                    if args.generate_frames:
                        generate_dataset_frames(container, args.n_rot, args.n_steps, force=args.force)
                else:
                    Z = np.load(str(npz_path), allow_pickle=True)
                    B = int(np.asarray(Z['representation_proj']).shape[1])
                    del Z

                    n_chunks_total = (B + args.batch_size - 1) // args.batch_size
                    n_chunks = n_chunks_total
                    if args.max_batches is not None:
                        n_chunks = min(n_chunks_total, args.max_batches)
                    if n_chunks < n_chunks_total:
                        log(f"    B={B} -> {n_chunks_total} chunks of <= {args.batch_size}; capped to {n_chunks}")
                    else:
                        log(f"    B={B} -> {n_chunks} chunks of <= {args.batch_size}")
                    container.mkdir(parents=True, exist_ok=True)

                    for k in range(n_chunks):
                        child = container / f"b{k:03d}"
                        chunk_t0 = time.time()
                        nd_data = convert_murs_to_mndv(
                            interm_state_fn=npz_path,
                            tgt_dir=child,
                            n_batch_samples=args.batch_size,
                            batch_start=k * args.batch_size,
                        )
                        log(f"    b{k:03d}: {nd_data['n_samples']} samples -> {child.name}/  "
                            f"({format_time(time.time() - chunk_t0)})")

                        if args.generate_frames:
                            generate_dataset_frames(child, args.n_rot, args.n_steps, force=args.force)

                    log(f"    Saved batch container -> {container}  ({n_chunks} sub-datasets)")
                    log(f"    Import time: {format_time(time.time() - t0)}")

                n_ok += 1

            except Exception as e:
                log(f"    ERROR: {e}")
                n_failed += 1

        log("")
        log("=" * 60)
        log(f"Done! Imported: {n_ok}, Skipped: {n_skipped}, Failed: {n_failed}")
        log(f"Total time: {format_time(time.time() - total_t0)}")
        log("=" * 60)
        return

    # ------------------------------------------------------------------
    # Normal dataset generation mode
    # ------------------------------------------------------------------

    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    if args.dims is not None:
        config['models'] = override_model_dims(config.get('models', {}), args.dims)
    if args.models:
        wanted = [m.strip() for m in args.models.split(',') if m.strip()]
        missing = [m for m in wanted if m not in config.get('models', {})]
        if missing:
            log(f"ERROR: unknown model(s) {missing}; available: {list(config.get('models', {}))}")
            return
        config['models'] = {m: {**config['models'][m], 'enabled': True} for m in wanted}

    log("=" * 60)
    log("Unified Dataset Generator for MNDV")
    log("=" * 60)

    total_t0 = time.time()

    # Process each enabled dataset-model combination
    datasets = config.get('datasets', {})
    models = config.get('models', {})
    datasets_dir = config.get('output_dir', 'datasets')
    save_samples_enabled = config.get('save_samples', True)

    processed = 0
    skipped = 0

    for dataset_name, dataset_cfg in datasets.items():
        if not dataset_cfg.get('enabled', True):
            continue

        for model_name, model_cfg in models.items():
            if not model_cfg.get('enabled', True):
                continue

            log("")
            log("-" * 60)
            log(f"Processing: {dataset_name} + {model_name}")
            log("-" * 60)

            # Each dataset-model combination gets its own directory with samples.pkl
            # Check if samples already exist in this specific directory
            ds_name = get_dataset_name(dataset_name, model_name)
            ds_dir = Path(datasets_dir) / ds_name
            samples_exist = (ds_dir / 'samples.pkl').exists()
            need_save_samples = save_samples_enabled and (not samples_exist or args.force)

            if process_dataset_model(dataset_name, dataset_cfg, model_name,
                                      model_cfg, config, args.force,
                                      save_samples=need_save_samples):
                processed += 1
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
