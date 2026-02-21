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
    python generate_datasets.py --import-murs path/to/state.npz --force --generate-frames
    python generate_datasets.py --import-murs path/to/state.npz --generate-frames --n-rot 10 --n-steps 180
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

from mndv_data import (create_nd_data, save_dataset_nd, save_dataset_samples,
                       ensure_dataset_dir, ensure_frames_subdir, get_frame_filepath,
                       save_frames_info, load_frames_info, get_next_frames_id,
                       find_matching_frames_id, load_dataset_nd,
                       get_available_norms, normalize_nd_data,
                       project_to_frames, save_frames, charge_color_scale)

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
    log(f"  Loading nd.pkl for frame generation...")
    data = load_dataset_nd(ds_dir)

    n_heads = data['n_heads']
    colors = data['colors']

    #

    # Allocate new frames_id
    if existing_id and force:
        frames_id = existing_id
        log(f"  Regenerating frames_{frames_id:05d} (n_rot={n_rot}, n_steps={n_steps})")
    else:
        frames_id = get_next_frames_id(frames_info)
        log(f"  Creating frames_{frames_id:05d} (n_rot={n_rot}, n_steps={n_steps})")

    # Create frames subdirectory
    frames_subdir = ensure_frames_subdir(ds_dir, frames_id)

    # Get available normalizations
    norm_modes = get_available_norms()
    total_frames = n_rot * n_steps

    log(f"  Generating {total_frames} frames per norm mode...")
    t0 = time.time()

    for head_idx in range(n_heads):
        head_data = data['heads'][head_idx]
        x_nd = head_data['points']
        f_nd = head_data.get('fields')
        q_nd = head_data.get('charges', {})

        colors_dict_h = colors.copy()
        for q_name, q_arr in q_nd.items():
            cols = charge_color_scale(q_arr)
            colors_dict_h[q_name] = cols


        for norm_mode in norm_modes:
            # Normalize data
            x_norm, f_norm = normalize_nd_data(x_nd, f_nd, norm_mode)

            # Project to frames
            frames = project_to_frames(x_norm, f_norm, n_rot, n_steps, colors_dict_h)

            # Save frames
            frame_path = get_frame_filepath(ds_dir, frames_id, head_idx, norm_mode)
            save_frames(frame_path, frames)

            log(f"    h{head_idx}/{norm_mode}: {len(frames)} frames -> {frame_path.name}")

    # Update frames_info
    frames_info[frames_id] = {
        'n_rot': n_rot,
        'n_steps': n_steps,
        'n_heads': n_heads,
    }
    save_frames_info(ds_dir, frames_info)

    gen_time = time.time() - t0
    log(f"  Frame generation complete ({format_time(gen_time)})")

    return frames_id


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
                         n_batch_samples: int | None = None,
                         batch_start: int = 0,

):
    """
    Convert MuRS representation_proj to MNDV v3.7 dict.

    representation_proj : np.ndarray
        Shape (L, B, T, H, D), e.g. (4, 512, 77, 16, 8)


    Parameters
    ----------
    n_batch_samples : int | None
        Number of batch samples to take from B dimension (first N from batch_start).
        If None, take all remaining samples from batch_start.
    batch_start : int
        Start index in B dimension (default 0).

    Returns
    -------
    dict
        MNDV data dict from create_nd_data().
    """

    interm_state_fn = Path(interm_state_fn)
    Z = np.load(str(interm_state_fn), allow_pickle=True)

    R = np.asarray(Z['representation_proj'])
    Q = np.asarray(Z['charge_proj'])
    U = np.asarray(Z['update_repr'])



    assert R.ndim == 5, f"Expected shape (L,B,T,H,D), got {R.shape}"
    assert U.ndim == 5, f"Expected shape (L,B,T,H,D), got {U.shape}"
    assert R.shape == U.shape, f"Expected updates shape same as representation_proj, got U.shape={U.shape}, R.shape={R.shape}"
    L, B, T, H, D = R.shape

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
    sample_local = np.tile(np.repeat(np.arange(B_sel), T), L)
    sample_global = sample_local + batch_start

    labels = {
        "layer_idx": layer_idx.astype(int).tolist(),
        "seq_pos": seq_pos.astype(int).tolist(),
        "sample_idx": sample_global.astype(int).tolist(),
    }

    nd_data = create_nd_data(points_hsc=points_hsc, fields_hsc=fields_hsc, labels=labels, charges_hs=charges_hs)

    tgt_dir = Path(__file__).parent/'datasets'/(interm_state_fn.parent.stem)

    if tgt_dir.exists():
        raise FileExistsError(tgt_dir)
    else:
        tgt_dir.mkdir(exist_ok=True, parents=True)

    save_dataset_nd(tgt_dir, nd_data)

    return nd_data

def main():
    parser = argparse.ArgumentParser(description='Generate MNDV datasets')
    parser.add_argument('--config', default='datasets_config.yml',
                        help='Path to config file')
    parser.add_argument('--force', action='store_true',
                        help='Regenerate even if files exist')
    parser.add_argument('--log-dir', default='logs',
                        help='Directory for log files')

    # MuRS import args
    murs_group = parser.add_argument_group('MuRS import', 'Import data from MuRS NPZ format')
    murs_group.add_argument('--import-murs', metavar='NPZ_FILE',
                            help='Path to MuRS intermediate state .npz file to import')
    murs_group.add_argument('--batch-start', type=int, default=0,
                            help='Start index in B (batch) dimension (default: 0)')
    murs_group.add_argument('--n-batch-samples', type=int, default=None,
                            help='Number of batch samples to take from B dimension (default: all)')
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
    # MuRS import mode
    # ------------------------------------------------------------------
    if args.import_murs:
        npz_path = Path(args.import_murs)
        if not npz_path.exists():
            log(f"ERROR: NPZ file not found: {npz_path}")
            return

        log("=" * 60)
        log("MuRS -> MNDV Import")
        log("=" * 60)
        log(f"  Source : {npz_path}")
        log(f"  batch_start     : {args.batch_start}")
        log(f"  n_batch_samples : {args.n_batch_samples}")

        tgt_dir = Path(__file__).parent / 'datasets' / npz_path.parent.stem
        if tgt_dir.exists():
            if args.force:
                import shutil
                log(f"  --force: removing existing {tgt_dir}")
                shutil.rmtree(tgt_dir)
            else:
                log(f"ERROR: Target directory already exists: {tgt_dir}")
                log("  Use --force to overwrite.")
                return

        t0 = time.time()
        nd_data = convert_murs_to_mndv(
            interm_state_fn=npz_path,
            n_batch_samples=args.n_batch_samples,
            batch_start=args.batch_start,
        )
        log(f"Saved nd.pkl -> {tgt_dir}")
        log(f"  {nd_data['n_heads']} heads, {nd_data['n_samples']} samples, {nd_data['n_dims']} dims")
        log(f"  Import time: {format_time(time.time() - t0)}")

        if args.generate_frames:
            log("")
            generate_dataset_frames(tgt_dir, args.n_rot, args.n_steps, force=args.force)

        log("")
        log("=" * 60)
        log("Done!")
        log("=" * 60)
        return

    # ------------------------------------------------------------------
    # Normal dataset generation mode
    # ------------------------------------------------------------------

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
