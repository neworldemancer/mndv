"""
Data generation and I/O utilities for MNDV Display.

This module handles:
- Nd point cloud generation
- datatour projection (Nd -> 3D frames)
- Color modes generation (all stored in data file, z_depth computed per frame)
- Nd data file I/O (pickle format)
"""

import pickle
import re
from math import ceil, log

import numpy as np
from datatour.dtutils.rotations import gen_cache_rand_rot, gen_disp_ds

# =============================================================================
# Nd Point Cloud Generation
# =============================================================================

def generate_nd_points(n_samples, n_dims, seed=42):
    """Generate random Nd points in [-1, 1]^d.

    Args:
        n_samples: Number of points
        n_dims: Number of dimensions
        seed: Random seed for reproducibility

    Returns:
        (n_samples, n_dims) float64 array
    """
    np.random.seed(seed)
    return (np.random.rand(n_samples, n_dims) * 2 - 1).astype(np.float64)


def generate_nd_vectors(n_samples, n_dims, seed=None):
    """Generate random unit-length Nd normal vectors.

    Args:
        n_samples: Number of points
        n_dims: Number of dimensions
        seed: Optional random seed (uses current state if None)

    Returns:
        (n_samples, n_dims) float64 array of unit vectors
    """
    if seed is not None:
        np.random.seed(seed)
    normals = np.random.randn(n_samples, n_dims)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms[norms < 1e-8] = 1.0
    return (normals / norms).astype(np.float64)


# =============================================================================
# Color Generation
# =============================================================================

def gen_color_range(n_classes):
    idx = np.arange(n_classes)
    # closest upper power of 8 wrt n_samples:
    n_classes_p8 = int(8 ** (ceil(log(n_classes) / log(8))))
    n_p2 = round(n_classes_p8 ** (1 / 3))
    print(f'{n_classes_p8=}, {n_p2=}')
    dynamic_range_frac = 0.85
    static_range_frac = 1. - dynamic_range_frac
    m_p2 = float(n_p2 - 1)

    r = (idx % n_p2).astype(np.float32) / m_p2 * dynamic_range_frac + static_range_frac
    g = ((idx // n_p2) % n_p2).astype(np.float32) / m_p2 * dynamic_range_frac + static_range_frac
    b = ((idx // (n_p2 * n_p2)) % n_p2).astype(np.float32) / m_p2 * dynamic_range_frac + static_range_frac
    return np.column_stack([r, g, b]).astype(np.float32)

def interpolate_colors(c1: np.ndarray, c2: np.ndarray, alpha: float) -> np.ndarray:
    """Interpolate colors between two colors
    Args:
        c1: First color, rgb
        c2: Second color, rgb
        alpha: Interpolation alpha, 0 at c1, 1 at c2
    """

    return (1 - alpha) * c1 + alpha * c2

def gen_color_range_BO(n_classes):
    idx = np.arange(n_classes)

    # 5 ref colors across 0, 25, 50, 75 and 100% (n_classes-1) of range:  Electric Ultramarine (#000EDD), Bright Azure (#00A7FF), Gold Rush (#FFCF21), West Side (#FF9409) and Electric Orange (#FF5C00)
    # 1. fill colors from hex:
    colors = np.array([
        [0x00, 0x0E, 0xDD],
        [0x00, 0xA7, 0xFF],
        [0xFF, 0xCF, 0x21],
        [0xFF, 0x94, 0x09],
        [0xFF, 0x5C, 0x00]
    ], dtype=np.float32) / 255.

    if n_classes > 1:
        idx_c1 = (np.floor(idx / (n_classes - 1) * 4)).astype(int)  # 0 to 4
        idx_c2 = np.clip(idx_c1 + 1, 0, 4)  # 1 to 5 (clipped to 4)
        alpha = ((idx / (n_classes - 1) * 4) - idx_c1).astype(float)  # 0 to 1 within each segment
    else:
        idx_c1 = idx
        idx_c2 = idx
        alpha = (idx * 0).astype(float)  # all zeros if only one class

    # print(idx)
    # print(idx_c1)
    # print(idx_c2)
    # print(alpha)

    col_scale = np.array([
        interpolate_colors(colors[idx_c1[i]], colors[idx_c2[i]], alpha[i]) for i in idx
    ])

    return col_scale.astype(np.float32)

def gen_color_16_colors():
    colors = np.array([
        [[68, 178, 156],
         [216, 77, 58],
         [143, 183, 0],
         [230, 82, 208],
         [0, 183, 65],
         [178, 142, 55],
         [1, 167, 128],
         [217, 0, 105],
         [2, 134, 223],
         [244, 144, 8],
         [219, 142, 231],
         [108, 101, 0],
         [255, 93, 119],
         [155, 81, 111],
         [202, 106, 62],
         [75, 146, 66]]
    ], dtype=np.float32) / 255
    return colors

# One-vs-rest color modes are generated per class value. For high-cardinality
# labels (e.g. a per-point `sample_idx` with hundreds of values) this produces
# one full (n_samples, 3) array per class — which then gets copied into every
# projected frame, exploding the frames pickle into tens of GB. ovr is only
# practically useful for a handful of classes, so skip it past this cap (the
# single `_ord` gradient mode is still emitted).
MAX_OVR_CLASSES = 32


def generate_all_colors(n_samples, labels=None):
    """Generate all color modes for storage in data file.

    Args:
        n_samples: Number of points
        labels: Optional labels dict with label arrays

    Returns:
        Dict mapping color_mode name to (n_samples, 3) RGB arrays
    """
    colors = {}

    # point_id: deterministic color based on point index
    # Deterministic color per point: rgb based on point index
    colors['point_id'] = gen_color_range_BO(n_samples)

    # random: different random colors
    np.random.seed(54321)
    colors['random'] = np.random.rand(n_samples, 3).astype(np.float32)

    # Label-based colors if labels provided
    if labels is not None:
        for label_name, label_vals in labels.items():
            if label_name == 'point_id':
                continue  # Skip, already handled

            unique_vals = np.unique(label_vals)
            n_classes = len(unique_vals)

            # Random colors per class
            # np.random.seed(hash(label_name) % (2**31))
            #class_colors = np.random.rand(n_classes, 3).astype(np.float32)

            # Sequential colors per class Blue to Orange
            class_colors = gen_color_range_BO(n_classes)
            val_to_idx = {v: i for i, v in enumerate(unique_vals)}
            label_colors = np.array([class_colors[val_to_idx[v]] for v in label_vals], dtype=np.float32)
            colors[f'{label_name}_ord'] = label_colors

            # One-vs-rest colors (green/red) for each class — only for
            # low-cardinality labels (see MAX_OVR_CLASSES). A near-unique
            # per-point label would otherwise emit hundreds of frame-sized
            # arrays and blow up the frames pickle.
            if n_classes <= MAX_OVR_CLASSES:
                for class_val in unique_vals:
                    mask = label_vals == class_val
                    ovr_colors = np.zeros((n_samples, 3), dtype=np.float32)
                    ovr_colors[mask] = [0.0, 0.8, 0.0]      # Green for target class
                    ovr_colors[~mask] = [0.8, 0.0, 0.0]     # Red for rest
                    colors[f'{label_name}_ovr_{class_val}'] = ovr_colors

    return colors


def z_depth_colormap(z_values):
    """Generate colors based on z values using a blue-to-red colormap.

    Args:
        z_values: (n_samples,) array of z coordinates

    Returns:
        (n_samples, 3) RGB colors (float32, 0-1 range)
    """
    z_min, z_max = z_values.min(), z_values.max()
    z_range = z_max - z_min
    if z_range < 1e-8:
        z_range = 1.0

    # Normalize to [0, 1]
    z_norm = (z_values - z_min) / z_range

    # Blue (near) to Red (far) colormap
    r = z_norm
    g = np.zeros_like(z_norm)
    b = 1.0 - z_norm

    return np.column_stack([r, g, b]).astype(np.float32)


# =============================================================================
# datatour Projection
# =============================================================================

def project_to_frames(x_nd: np.ndarray, f_nd:np.ndarray|None,
                      n_rot:int, n_steps:int,
                      colors:dict[str, np.ndarray]|np.ndarray):
    """Project Nd point cloud to sequence of 3D frames using datatour.

    Args:
        x_nd: (n_samples, n_dims) Nd positions
        f_nd: (n_samples, n_dims) Nd field vectors
        n_rot: Number of random rotation axes
        n_steps: Frames per rotation
        colors: Dict of color_mode -> (n_samples, 3) colors, or single array

    Returns:
        List of (xyz, colors, field) tuples, length = n_rot * n_steps
    """
    # Project using datatour
    ds = gen_disp_ds(x_nd, n_smpl_rot=n_steps, n_rot=n_rot, x_v=f_nd)

    # Reconstruct frames
    return reconstruct_frames(ds, colors)


def reconstruct_frames(ds, colors):
    """Convert datatour output dict to list of frames.

    Args:
        ds: datatour output dict with keys 't', 'x', 'y', 'z', and optionally 'u', 'v', 'uvz'
        colors: Dict of color_mode -> (n_samples, 3) colors, or single array for backwards compat

    Returns:
        List of (xyz, colors) tuples if no vectors, or (xyz, colors, normals) tuples if vectors present
    """
    # Handle both dict and single array for colors
    if not isinstance(colors, dict):
        colors = {'colors': colors}

    n_samples = len(list(colors.values())[0])
    n_frames = len(ds['t']) // n_samples

    # Convert to arrays and reshape to (n_frames, n_samples)
    x_all = np.asarray(ds['x']).reshape(n_frames, n_samples)
    y_all = np.asarray(ds['y']).reshape(n_frames, n_samples)
    z_all = np.asarray(ds['z']).reshape(n_frames, n_samples)

    # Check if vector field data exists
    has_vectors = 'u' in ds and 'v' in ds
    if has_vectors:
        u_all = np.asarray(ds['u']).reshape(n_frames, n_samples)
        v_all = np.asarray(ds['v']).reshape(n_frames, n_samples)
        if 'uvz' in ds:
            uvz_all = np.asarray(ds['uvz']).reshape(n_frames, n_samples)
        else:
            uvz_all = np.zeros((n_frames, n_samples))

    frames = []
    for i in range(n_frames):
        # Projected positions
        xyz = np.column_stack([x_all[i], y_all[i], z_all[i]])

        # Static colour modes are shared by every frame (shallow copy): pickle then stores each array once.
        # A deepcopy here stored all modes n_frames times (26 GB for 30k points x ~37 modes x 1800 frames).
        frame_colors = dict(colors)
        frame_colors['z_depth'] = z_depth_colormap(z_all[i])

        if has_vectors:
            # Projected vectors
            normals = np.column_stack([u_all[i], v_all[i], uvz_all[i]])
            frames.append((xyz.astype(np.float64), frame_colors, normals.astype(np.float64)))
        else:
            frames.append((xyz.astype(np.float64), frame_colors))

    return frames


# =============================================================================
# Nd Data File I/O
# =============================================================================

def generate_nd_data(num_heads:int, n_samples:int, n_dims:int,
                     base_seed=42):
    """Generate test Nd data dict with random points/normals.

    Args:
        num_heads: Number of heads
        n_samples: Points per head
        n_dims: Number of dimensions
        base_seed: Base random seed (each head uses base_seed + head_idx)
    Returns:
        Data dict in v3.7 format
    """
    # generate dummy labels
    half_map = np.zeros(n_samples, dtype=np.int32)
    half_map[n_samples // 2:] = 1
    labels = {
        'half': half_map,
    }

    xs_nd = []
    fs_nd = []
    for head_idx in range(num_heads):
        seed = base_seed + head_idx
        x_nd = generate_nd_points(n_samples, n_dims, seed)
        fields_nd = generate_nd_vectors(n_samples, n_dims)  # Uses state from generate_nd_points

        xs_nd.append(x_nd)
        fs_nd.append(fields_nd)

    data = create_nd_data(points_hsc=xs_nd, fields_hsc=fs_nd, labels=labels)

    return data

def create_nd_data(points_hsc: np.ndarray | list[np.ndarray],
                   fields_hsc: np.ndarray | list[np.ndarray] | None=None,
                   charges_hs: list[dict[str, np.ndarray]] | None=None,
                   labels: dict[str, list[int]]|None=None,
                   samples_file: str|None=None
                   ):
    """
    Create Nd data dict from given points, normals and labels.

    Given the dataset in the form of points and normals,
    create the Nd data dict for storage and visualization with MNDV Display.

    Args:
        points_hsc: (n_heads, n_samples, n_dims) array of Nd points
        fields_hsc: (n_heads, n_samples, n_dims) array of Nd normals (optional)
        charges_hs: [{'charge_name': (n_samples) array of scalars}]list of n_heads
        labels: Optional dict of label_name -> list of int labels ("class")
            (length n_samples)
        samples_file: Optional filename of raw samples file (in same directory)
            for manual inspection of original data
    """

    n_heads = len(points_hsc)
    n_samples, n_dims = points_hsc[0].shape

    # Generate all color modes
    colors = generate_all_colors(n_samples, labels)

    data = {
        'version': '3.7',
        'n_heads': n_heads,
        'n_samples': n_samples,
        'n_dims': n_dims,
        'heads': [],
        'labels': labels if labels is not None else {},
        'colors': colors,  # All pre-computed color modes
        'token': int(np.random.randint(0, 2**15)),  # Random
        'samples_file': samples_file,  # Raw samples file for inspection
    }

    if fields_hsc is not None:
        fields_abs = np.linalg.norm(fields_hsc, axis=-1)
        # 90% percentile
        fields_abs_max = np.percentile(fields_abs, 90) * 1.1
    else:
        fields_abs = None
        fields_abs_max = None

    for head_idx in range(n_heads):
        x_nd = points_hsc[head_idx]

        if charges_hs is not None:
            q_nd = charges_hs[head_idx]
        else:
            q_nd = {}

        if fields_hsc is not None:
            f_nd = fields_hsc[head_idx]
            if 'f_abs' not in q_nd:
                # euclidian len by last dim:
                f_nd_abs = fields_abs[head_idx] / fields_abs_max * 6 # 6 is the max expected charge value
                q_nd['f_abs'] = f_nd_abs

            if 'f_abs_h' not in q_nd:
                f_nd_abs_h = fields_abs[head_idx]
                fields_abs_max_h = np.percentile(f_nd_abs_h, 90) * 1.1
                f_nd_abs_h = f_nd_abs_h / fields_abs_max_h * 6 # 6 is the max expected charge value
                q_nd['f_abs_h'] = f_nd_abs_h
        else:
            f_nd = None

        data['heads'].append({
            'points': x_nd,
            'fields': f_nd,
            'charges': q_nd
        })

    return data


def save_nd_data(file_path, data):
    """Save Nd data dict to pickle file.

    Args:
        file_path: Output file path
        data: Data dict in v3.7+ format
    """
    with open(file_path, 'wb') as f:
        pickle.dump(data, f)


def load_nd_data(file_path):
    """Load Nd data dict from pickle file.

    Args:
        file_path: Input file path

    Returns:
        Data dict (validates v3.7+ format)

    Raises:
        ValueError: If file has no head data
    """
    with open(file_path, 'rb') as f:
        data = pickle.load(f)

    # Validate format
    if 'version' not in data or not data['version'].startswith('3.7'):
        print("[DATA] Warning: Unknown data version, attempting to load anyway")

    # Ensure required fields exist
    if 'heads' not in data or not data['heads']:
        raise ValueError("No head data found in file")

    # Fill in missing metadata from data
    if 'n_heads' not in data:
        data['n_heads'] = len(data['heads'])
    if 'n_samples' not in data and data['heads']:
        data['n_samples'] = len(data['heads'][0]['points'])
    if 'n_dims' not in data and data['heads']:
        data['n_dims'] = data['heads'][0]['points'].shape[1]

    # Generate colors if not present (backwards compatibility)
    if 'colors' not in data:
        labels = None
        data['colors'] = generate_all_colors(data['n_samples'], labels)

    # Default samples_file to None if not present (backwards compatibility)
    if 'samples_file' not in data:
        data['samples_file'] = None

    return data


def save_frames(file_path, frames):
    """Save frames list to pickle file.

    Args:
        file_path: Output file path
        frames: List of (xyz, colors, normals) tuples.
            colors is a dict of color_mode -> (n_samples, 3) arrays or single array.
    """
    with open(file_path, 'wb') as f:
        pickle.dump(frames, f)


def build_frames(ds_dir, data, n_rot, n_steps, frames_id, force=False, log_fn=None,
                 rot_seed=None):
    """Build frame projection files for a dataset.

    Generates one pickle per (head, norm_mode) combination inside
    frames_{frames_id:05d}/.  Skips individual files that already exist
    unless force=True.  Updates frames_info.pkl on completion.

    Args:
        ds_dir: Dataset directory path (Path or str)
        data: Loaded nd data dict (from load_dataset_nd / create_nd_data)
        n_rot: Number of rotation axes
        n_steps: Frames per rotation
        frames_id: Integer ID for the frames subdirectory
        force: If True, overwrite existing frame files
        log_fn: Callable(str) for progress messages; uses print if None
        rot_seed: If set, re-seed numpy to this value before each head's
            projection so every head (and norm mode) is projected through the
            *identical* rotation sequence — making heads frame-by-frame
            comparable. gen_disp_ds picks rotation matrices via np.random.choice
            off the global RNG and may *generate* new cached matrices on first
            use for a given n_dim (consuming RNG asymmetrically across heads), so
            the cache is pre-warmed before the seeded region. Default None keeps
            the original independent-per-head behavior.

    Returns:
        frames_id (same value passed in)
    """
    if log_fn is None:
        log_fn = print

    ds_dir = Path(ds_dir)
    num_heads = data['n_heads']
    heads = data['heads']
    colors_dict = data.get('colors', {})
    all_norms = get_available_norms()
    num_frames = n_rot * n_steps

    log_fn(f"Building frames #{frames_id}: {n_rot}x{n_steps}={num_frames} frames, "
           f"{num_heads} heads, norms={all_norms}"
           + (f", rot_seed={rot_seed}" if rot_seed is not None else ""))

    # Pre-warm the rotation cache so no matrix *generation* happens inside the
    # seeded region (which would consume the global RNG asymmetrically across
    # heads and break the identical-projection guarantee).
    if rot_seed is not None and num_heads > 0:
        n_dim = heads[0]['points'].shape[1]
        gen_cache_rand_rot(n_dim, n_rot + 1)

    ensure_frames_subdir(ds_dir, frames_id)

    for head_idx, head_data in enumerate(heads):
        log_fn(f"  head {head_idx}...")

        x_nd = head_data['points']
        f_nd = head_data.get('fields')

        # Base colors + per-head charge color modes
        colors_dict_h = colors_dict.copy()
        for q_name, q_arr in head_data.get('charges', {}).items():
            colors_dict_h[q_name] = charge_color_scale(q_arr)
            # colors_dict_h[q_name+"_mm"] = charge_color_scale(q_arr, q_arr.min(), q_arr.max())

        for norm_mode in all_norms:
            frame_path = get_frame_filepath(ds_dir, frames_id, head_idx, norm_mode)

            if frame_path.is_file() and not force:
                log_fn(f"  Skipping existing: h{head_idx:03d}_{norm_mode}.pkl")
                continue

            x_nd_norm, f_nd_norm = normalize_nd_data(x_nd, f_nd, norm_mode)
            log_fn(f"  Projecting h{head_idx} norm={norm_mode}...")
            if rot_seed is not None:
                # Identical rotation sequence for every head / norm mode.
                np.random.seed(rot_seed)
            frames = project_to_frames(x_nd_norm, f_nd_norm, n_rot, n_steps, colors_dict_h)
            save_frames(frame_path, frames)
            log_fn(f"  Saved h{head_idx:03d}_{norm_mode}.pkl")

    # Update frames_info
    frames_info = load_frames_info(ds_dir)
    frames_info[frames_id] = {'n_rot': n_rot, 'n_steps': n_steps, 'n_heads': num_heads}
    save_frames_info(ds_dir, frames_info)

    log_fn(f"Done: {len(all_norms)} norms x {num_heads} heads = "
           f"{len(all_norms) * num_heads} files in frames_{frames_id:05d}/")

    return frames_id


def get_available_color_modes(data):
    """Get list of available color modes from data file.

    Args:
        data: Loaded data dict

    Returns:
        List of color mode names, always includes 'z_depth'
    """
    modes = list(data.get('colors', {}).keys())
    if 'z_depth' not in modes:  # compatibility with both nd-data and frames
        modes.append('z_depth')

    heads = data['heads']
    head_data = heads[0] if len(heads)>0 else {}
    q_nd = head_data.get('charges', {})
    charge_names = list(q_nd.keys())
    modes.extend(charge_names)
    return modes


def get_available_norms():
    """Get list of available normalization options.

    Returns:
        List of normalization mode names
    """
    #return ['none', 'center', 'std', 'sphere', 'cube']
    # enable only meaningful options for now
    return ['cube']  # , 'none', 'center'


def normalize_nd_data(x_nd:np.ndarray, f_nd:np.ndarray|None, norm_mode='none'):
    """Apply normalization to Nd points and normals BEFORE projection.

    Points get offset + scale, normals get scale only (no offset).

    Args:
        x_nd: (n_samples, n_dims) Nd positions
        f_nd: (n_samples, n_dims) Nd field vectors or None
        norm_mode: Normalization mode ('none', 'center', 'std', 'sphere', 'cube')

    Returns:
        Tuple of (normalized_points, scaled_normals)
    """
    if norm_mode == 'none':
        return x_nd, f_nd

    if norm_mode == 'center':
        # Center around mean - no scaling, normals unchanged
        center = x_nd.mean(axis=0)
        return x_nd - center, f_nd

    elif norm_mode == 'std':
        # Center and scale by std
        center = x_nd.mean(axis=0)
        std = x_nd.std()
        if std < 1e-8:
            std = 1.0
        return (x_nd - center) / std, (f_nd / std if f_nd is not None else None)

    elif norm_mode == 'sphere':
        # Center and scale to fit in unit sphere
        center = x_nd.mean(axis=0)
        centered = x_nd - center
        max_dist = np.linalg.norm(centered, axis=1).max()
        if max_dist < 1e-8:
            max_dist = 1.0
        return centered / max_dist, (f_nd / max_dist if f_nd is not None
                                     else None)

    elif norm_mode == 'cube':
        # Scale each dimension independently to fit in [-1, 1]^d hypercube
        mins = x_nd.min(axis=0)
        maxs = x_nd.max(axis=0)
        ranges = maxs - mins
        ranges[ranges < 1e-8] = 1.0  # Avoid division by zero for degenerate dimensions
        center = (mins + maxs) / 2
        scale = ranges / 2  # Per-dimension scale factors
        return (x_nd - center) / scale, (f_nd / scale if f_nd is not None
                                         else None)

    return x_nd, f_nd


def get_frame_filename(data_fn, token, head_idx, norm_mode):
    """Get frame pickle filename for given head and norm mode.

    Args:
        data_fn: Base data filename
        token: Data token
        head_idx: Head index
        norm_mode: Normalization mode

    Returns:
        Filename string (e.g., 'frames_h0_none.pkl')
    """
    return f'{data_fn}_{token:05d}_frames_h{head_idx}_{norm_mode}.pkl'


# =============================================================================
# Dataset Directory Structure
# =============================================================================
#
# datasets/
#   dsname/
#     ├── nd.pkl           # Nd data (points, fields, colors, labels)
#     ├── samples.pkl      # Sample images for display client
#     ├── frames_info.pkl  # Index: frames_id -> {n_rot, n_steps, n_heads}
#     └── frames_00001/    # Frame files for specific n_rot/n_steps combo
#         ├── h000_none.pkl
#         ├── h000_center.pkl
#         ├── h000_cube.pkl
#         ├── h001_none.pkl
#         └── ...

from pathlib import Path


def get_dataset_dir(datasets_root, ds_name):
    """Get path to dataset directory.

    Args:
        datasets_root: Root datasets directory (Path or str)
        ds_name: Dataset name

    Returns:
        Path to dataset directory
    """
    return Path(datasets_root) / ds_name


def ensure_dataset_dir(datasets_root, ds_name):
    """Create dataset directory structure if it doesn't exist.

    Args:
        datasets_root: Root datasets directory
        ds_name: Dataset name

    Returns:
        Path to dataset directory
    """
    ds_dir = get_dataset_dir(datasets_root, ds_name)
    ds_dir.mkdir(parents=True, exist_ok=True)
    return ds_dir


def load_frames_info(ds_dir):
    """Load frames_info.pkl from dataset directory.

    Args:
        ds_dir: Dataset directory path

    Returns:
        Dict mapping frames_id (int) to {n_rot, n_steps, n_heads}
        Returns empty dict if file doesn't exist.
    """
    info_path = Path(ds_dir) / 'frames_info.pkl'
    if info_path.exists():
        with open(info_path, 'rb') as f:
            return pickle.load(f)
    return {}


def save_frames_info(ds_dir, frames_info):
    """Save frames_info.pkl to dataset directory.

    Args:
        ds_dir: Dataset directory path
        frames_info: Dict mapping frames_id to {n_rot, n_steps, n_heads}
    """
    info_path = Path(ds_dir) / 'frames_info.pkl'
    with open(info_path, 'wb') as f:
        pickle.dump(frames_info, f)


def get_next_frames_id(frames_info):
    """Get next available frames_id.

    Args:
        frames_info: Current frames_info dict

    Returns:
        Next available integer ID (1-based)
    """
    if not frames_info:
        return 1
    return max(frames_info.keys()) + 1


def find_matching_frames_id(frames_info, n_rot, n_steps):
    """Find existing frames_id matching given n_rot and n_steps.

    Args:
        frames_info: Current frames_info dict
        n_rot: Number of rotations
        n_steps: Steps per rotation

    Returns:
        frames_id if found, None otherwise
    """
    for fid, info in frames_info.items():
        if info['n_rot'] == n_rot and info['n_steps'] == n_steps:
            return fid
    return None


def get_frames_subdir(ds_dir, frames_id):
    """Get path to frames subdirectory for given frames_id.

    Args:
        ds_dir: Dataset directory path
        frames_id: Frames ID integer

    Returns:
        Path to frames_{frames_id:05d}/ directory
    """
    return Path(ds_dir) / f'frames_{frames_id:05d}'


def ensure_frames_subdir(ds_dir, frames_id):
    """Create frames subdirectory if it doesn't exist.

    Args:
        ds_dir: Dataset directory path
        frames_id: Frames ID integer

    Returns:
        Path to frames subdirectory
    """
    frames_dir = get_frames_subdir(ds_dir, frames_id)
    frames_dir.mkdir(parents=True, exist_ok=True)
    return frames_dir


def get_frame_filepath(ds_dir, frames_id, head_idx, norm_mode):
    """Get full path to frame file.

    Args:
        ds_dir: Dataset directory path
        frames_id: Frames ID integer
        head_idx: Head index
        norm_mode: Normalization mode

    Returns:
        Path to frame pickle file (e.g., frames_00001/h000_cube.pkl)
    """
    frames_dir = get_frames_subdir(ds_dir, frames_id)
    return frames_dir / f'h{head_idx:03d}_{norm_mode}.pkl'


def save_dataset_nd(ds_dir, data):
    """Save Nd data to dataset directory.

    Args:
        ds_dir: Dataset directory path
        data: Nd data dict
    """
    nd_path = Path(ds_dir) / 'nd.pkl'
    save_nd_data(nd_path, data)


def load_dataset_nd(ds_dir):
    """Load Nd data from dataset directory.

    Args:
        ds_dir: Dataset directory path

    Returns:
        Nd data dict

    Raises:
        FileNotFoundError: If nd.pkl doesn't exist
    """
    nd_path = Path(ds_dir) / 'nd.pkl'
    return load_nd_data(nd_path)


def save_dataset_samples(ds_dir, samples_data):
    """Save samples data to dataset directory.

    Args:
        ds_dir: Dataset directory path
        samples_data: Samples dict with images, labels, etc.
    """
    samples_path = Path(ds_dir) / 'samples.pkl'
    with open(samples_path, 'wb') as f:
        pickle.dump(samples_data, f)


def load_dataset_samples(ds_dir):
    """Load samples data from dataset directory.

    Args:
        ds_dir: Dataset directory path

    Returns:
        Samples dict, or None if file doesn't exist
    """
    samples_path = Path(ds_dir) / 'samples.pkl'
    if samples_path.exists():
        with open(samples_path, 'rb') as f:
            return pickle.load(f)
    return None


def list_datasets(datasets_root):
    """List all dataset names in datasets root directory.

    Args:
        datasets_root: Root datasets directory

    Returns:
        List of dataset names (directory names containing nd.pkl)
    """
    root = Path(datasets_root)
    if not root.exists():
        return []

    datasets = []
    for d in root.iterdir():
        if d.is_dir() and (d / 'nd.pkl').exists():
            datasets.append(d.name)

    return sorted(datasets)


_BATCH_DIR_RE = re.compile(r'^b\d{3,}$')


def list_batches(ds_dir):
    """Return sorted list of batch sub-dataset paths under a batch container.

    A batch is a child directory matching `b\\d{3,}/` that itself contains
    `nd.pkl`. Returns empty list if none qualify.
    """
    root = Path(ds_dir)
    if not root.exists() or not root.is_dir():
        return []
    return sorted(
        d for d in root.iterdir()
        if d.is_dir() and _BATCH_DIR_RE.match(d.name) and (d / 'nd.pkl').exists()
    )


def peek_samples_kind(ds_dir):
    """Return `sample_display_kind` from `<ds_dir>/samples.npz`, or None.

    The unified display client routes by this string (see
    `tasks/todo_display_types_spec.md` §6 and `external/sample_display.py` for
    the canonical schema). Returns None when the file is missing, malformed,
    or lacks the kind field — caller treats that as "no sample display".
    """
    npz_path = Path(ds_dir) / 'samples.npz'
    if not npz_path.exists():
        return None
    try:
        with np.load(npz_path, allow_pickle=False) as z:
            if 'sample_display_kind' not in z.files:
                return None
            return str(z['sample_display_kind'])
    except Exception:
        return None


def write_samples_chunk(src_npz_path, dst_npz_path, start=None, end=None, indices=None):
    """Copy or slice/select a `sample_display_*` schema NPZ.

    The B (per-sample) dimension is taken from `sample_display_sample_idx`.
    Pass `indices` (array-like of ints) for arbitrary selection, or `start`/
    `end` for a contiguous slice. Arrays whose leading dim equals B are
    indexed; everything else is copied as-is. See `external/sample_display.py`
    for the schema authority.
    """
    import shutil
    src_npz_path = Path(src_npz_path)
    dst_npz_path = Path(dst_npz_path)

    if indices is None and start is None and end is None:
        shutil.copy2(src_npz_path, dst_npz_path)
        return

    with np.load(src_npz_path, allow_pickle=False) as src:
        if 'sample_display_sample_idx' not in src.files:
            raise ValueError(
                f"{src_npz_path} missing 'sample_display_sample_idx' — "
                f"cannot determine B for slicing"
            )
        B = int(src['sample_display_sample_idx'].shape[0])
        out = {}
        for key in src.files:
            arr = src[key]
            if arr.ndim >= 1 and arr.shape[0] == B:
                out[key] = arr[indices] if indices is not None else arr[start:end]
            else:
                out[key] = arr
    np.savez(dst_npz_path, **out)


CLASSIFICATION_KINDS = {'text_classification', 'tabular_classification'}


def read_classification_targets(samples_path, start=None, end=None, indices=None):
    """Return `(target_idx, pred_idx, label_names)` from a classification npz.

    For `samples.npz` files whose `sample_display_kind` is in
    `CLASSIFICATION_KINDS`, decode the per-sample true and predicted class
    *strings* into integer indices over `sample_display_label_names`. When
    `indices` is given (array-like of ints) the per-sample arrays are fancy-
    indexed; otherwise `start`/`end` slice them (same convention as
    `write_samples_chunk`).

    Strings absent from the vocab map to `-1` (sentinel — `generate_all_colors`
    treats it as just another class). Returns `None` for any of: missing file,
    non-classification kind, missing required fields, or load failure — the
    caller skips label promotion silently.
    """
    samples_path = Path(samples_path)
    if not samples_path.exists():
        return None
    try:
        with np.load(samples_path, allow_pickle=False) as z:
            kind = str(z['sample_display_kind']) if 'sample_display_kind' in z.files else None
            if kind not in CLASSIFICATION_KINDS:
                return None
            required = ('sample_display_target_label', 'sample_display_prediction_label')
            if not all(k in z.files for k in required):
                return None
            target_str = z['sample_display_target_label']
            pred_str = z['sample_display_prediction_label']
            if 'sample_display_label_names' in z.files:
                label_names = [str(s) for s in z['sample_display_label_names']]
            else:
                # Fall back: derive vocab from the union of true labels so OvR
                # color modes still get human-readable suffixes.
                label_names = sorted({str(s) for s in target_str})
    except Exception:
        return None

    if indices is not None:
        indices = np.asarray(indices)
        target_str = target_str[indices]
        pred_str = pred_str[indices]
    elif start is not None or end is not None:
        target_str = target_str[start:end]
        pred_str = pred_str[start:end]

    name_to_idx = {n: i for i, n in enumerate(label_names)}
    target_idx = np.fromiter(
        (name_to_idx.get(str(s), -1) for s in target_str),
        dtype=int, count=len(target_str),
    )
    pred_idx = np.fromiter(
        (name_to_idx.get(str(s), -1) for s in pred_str),
        dtype=int, count=len(pred_str),
    )
    return target_idx, pred_idx, label_names


def is_batch_container(ds_dir):
    """True if ds_dir is a batch container (no nd.pkl, has bNNN/ children with nd.pkl).

    Produced by `generate_datasets.py --import-murs --batch-size N`;
    layout documented in `docs/data_format.md` § Batch container.
    """
    root = Path(ds_dir)
    if (root / 'nd.pkl').exists():
        return False
    return bool(list_batches(root))



_cmap = None


class CMap:
    def __init__(self, v_min: float, v_max: float):
        self.v_min = v_min
        self.v_max = v_max

        self.col_0 = (1., 1., 1.)
        self.col_n = (0., 102. / 255., 204. / 255.)
        self.col_p = (1., 51. / 255., 0.)
        self.col_0 = np.array(self.col_0, dtype=np.float32)
        self.col_n = np.array(self.col_n, dtype=np.float32)
        self.col_p = np.array(self.col_p, dtype=np.float32)

    def __call__(self, v: np.ndarray | float):
        # negative numbers are interpolated between self.col_0 @ 0 and self.col_n @ v_min
        # same for positive:  self.col_0 @ 0 and self.col_p @ v_max

        f0 = np.zeros_like(v, dtype=np.float32)
        v_neg = v <= 0.
        v_neg_lim = v <= self.v_min
        v_pos_lim = v >= self.v_max

        if isinstance(v, np.ndarray):
            f_0_neg = f0.copy()
            f_neg = f0.copy()
            f_0_pos = f0.copy()
            f_pos = f0.copy()
            f_0_neg[v_neg * ~v_neg_lim] = ((v - self.v_min) / (0 - self.v_min))[v_neg * ~v_neg_lim]
            f_neg[v_neg] = (1 - f_0_neg)[v_neg]
            f_0_pos[~v_neg * ~v_pos_lim] = ((self.v_max - v) / (self.v_max - 0))[~v_neg * ~v_pos_lim]
            f_pos[~v_neg] = (1 - f_0_pos)[~v_neg]
            # interpolate col_n..col_0 with f_
            # shape of factors = same as v. we need tp explicitly expand dims to multiple like above:
            f_neg = f_neg[..., np.newaxis]
            f_pos = f_pos[..., np.newaxis]
            f_0_pos = f_0_pos[..., np.newaxis]
            f_0_neg = f_0_neg[..., np.newaxis]

            nd = v.ndim
            # add nd axes at position 0 to self.col_0:
            col_0 = self.col_0.copy()
            col_n = self.col_n.copy()
            col_p = self.col_p.copy()
            for i in range(nd):
                col_0 = col_0[np.newaxis, ...]
                col_n = col_n[np.newaxis, ...]
                col_p = col_p[np.newaxis, ...]

            print(f_neg.shape, f_0_neg.shape, f_0_pos.shape, f_pos.shape)
            print(col_n.shape, col_0.shape, col_p.shape)
            cols = f_neg * col_n + (f_0_neg + f_0_pos) * col_0 + f_pos * col_p

        else:
            f_0_neg = 0 if v_neg_lim else ((v - self.v_min) / (0 - self.v_min) if v_neg else f0)
            f_neg = (1 - f_0_neg) if v_neg else f0
            f_0_pos = 0 if v_pos_lim else ((self.v_max - v) / (self.v_max - 0) if not v_neg else f0)
            f_pos = (1 - f_0_pos) if not v_neg else f0
            cols = f_neg * self.col_n + (f_0_neg + f_0_pos) * self.col_0 + f_pos * self.col_p
        return cols


def charge_color_scale(v: float|np.ndarray, v_min: float=-6., v_max: float=6.):
    # assuming charge values are between -6 and 6, we need color mapping for positive (shades of red) and
    # negative(shades of blue) colors, rgb values.
    global _cmap
    if _cmap is None:
        _cmap = CMap(v_min, v_max)

    colors = _cmap(v)
    return colors