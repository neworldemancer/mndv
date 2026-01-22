"""
Data generation and I/O utilities for NDV Display v3.7.

This module handles:
- Nd point cloud generation
- datatour projection (Nd -> 3D frames)
- Color modes generation (all stored in data file, z_depth computed per frame)
- Nd data file I/O (pickle format)
"""

import pickle
import numpy as np
from datatour.dtutils.rotations import gen_disp_ds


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


def generate_nd_normals(n_samples, n_dims, seed=None):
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
    idx = np.arange(n_samples)
    r = (idx % 128).astype(np.float32) / 127.0 + 0.5
    g = ((idx // 128) % 128).astype(np.float32) / 127.0 + 0.5
    b = ((idx // (128 * 128)) % 128).astype(np.float32) / 127.0 + 0.5
    colors['point_id'] = np.column_stack([r, g, b]).astype(np.float32)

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
            np.random.seed(hash(label_name) % (2**31))
            class_colors = np.random.rand(n_classes, 3).astype(np.float32)
            val_to_idx = {v: i for i, v in enumerate(unique_vals)}
            label_colors = np.array([class_colors[val_to_idx[v]] for v in label_vals], dtype=np.float32)
            colors[f'{label_name}_random'] = label_colors

            # One-vs-rest colors (green/red) for each class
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

def project_to_frames(x_nd, normals_nd, n_rot, n_steps, colors, color_mode='point_id', scale=5.0):
    """Project Nd point cloud to sequence of 3D frames using datatour.

    Args:
        x_nd: (n_samples, n_dims) Nd positions
        normals_nd: (n_samples, n_dims) Nd normal vectors
        n_rot: Number of random rotation axes
        n_steps: Frames per rotation
        colors: Dict of color_mode -> (n_samples, 3) colors, or single array
        color_mode: Key into colors dict, or 'z_depth' for per-frame coloring
        scale: Scale factor for xyz positions (default 5.0)

    Returns:
        List of (xyz, colors, normals) tuples, length = n_rot * n_steps
    """
    # Project using datatour
    ds = gen_disp_ds(x_nd, n_smpl_rot=n_steps, n_rot=n_rot, x_v=normals_nd)

    # Reconstruct frames
    return reconstruct_frames(ds, colors, color_mode, scale)


def reconstruct_frames(ds, colors, color_mode='point_id', scale=5.0):
    """Convert datatour output dict to list of (xyz, colors, normals) frames.

    Args:
        ds: datatour output dict with keys 't', 'x', 'y', 'z', 'u', 'v', (optionally 'uvz')
        colors: Dict of color_mode -> (n_samples, 3) colors, or single array for backwards compat
        color_mode: Key into colors dict, or 'z_depth' for per-frame coloring
        scale: Scale factor for xyz positions

    Returns:
        List of (xyz, colors, normals) tuples
    """
    # Handle both dict and single array for colors
    if isinstance(colors, dict):
        base_colors = colors.get(color_mode, colors.get('point_id', None))
        if base_colors is None:
            base_colors = list(colors.values())[0]  # Fallback to first available
    else:
        base_colors = colors

    n_samples = len(base_colors)
    n_frames = len(ds['t']) // n_samples

    # Convert to arrays and reshape to (n_frames, n_samples)
    x_all = np.asarray(ds['x']).reshape(n_frames, n_samples)
    y_all = np.asarray(ds['y']).reshape(n_frames, n_samples)
    z_all = np.asarray(ds['z']).reshape(n_frames, n_samples)
    u_all = np.asarray(ds['u']).reshape(n_frames, n_samples)
    v_all = np.asarray(ds['v']).reshape(n_frames, n_samples)
    if 'uvz' in ds:
        uvz_all = np.asarray(ds['uvz']).reshape(n_frames, n_samples)
    else:
        uvz_all = np.zeros((n_frames, n_samples))

    frames = []
    for i in range(n_frames):
        # Projected positions (scaled for visibility)
        xyz = np.column_stack([x_all[i], y_all[i], z_all[i]])
        xyz = xyz * scale

        # Projected normals (normalized to unit length)
        normals = np.column_stack([u_all[i], v_all[i], uvz_all[i]])
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        norms[norms < 1e-6] = 1.0
        normals = normals / norms

        # Compute colors for this frame
        if color_mode == 'z_depth':
            frame_colors = z_depth_colormap(z_all[i])
        else:
            frame_colors = base_colors.copy()

        frames.append((xyz.astype(np.float64), frame_colors, normals.astype(np.float64)))

    return frames


# =============================================================================
# Nd Data File I/O
# =============================================================================

def create_nd_data(num_heads, n_samples, n_dims, base_seed=42, labels=None):
    """Create Nd data dict with random points, normals, and all color modes.

    Args:
        num_heads: Number of heads
        n_samples: Points per head
        n_dims: Number of dimensions
        base_seed: Base random seed (each head uses base_seed + head_idx)
        labels: Optional dict of label arrays (shared across heads)

    Returns:
        Data dict in v3.7 format
    """
    # Default labels if none provided
    if labels is None:
        labels = {
            'point_id': np.arange(n_samples),
        }

    # Generate all color modes
    colors = generate_all_colors(n_samples, labels)

    data = {
        'version': '3.7',
        'n_heads': num_heads,
        'n_samples': n_samples,
        'n_dims': n_dims,
        'heads': [],
        'labels': labels,
        'colors': colors,  # All pre-computed color modes
    }

    for head_idx in range(num_heads):
        seed = base_seed + head_idx
        x_nd = generate_nd_points(n_samples, n_dims, seed)
        normals_nd = generate_nd_normals(n_samples, n_dims)  # Uses state from generate_nd_points

        data['heads'].append({
            'points': x_nd,
            'normals': normals_nd,
        })

    return data


def save_nd_data(file_path, data):
    """Save Nd data dict to pickle file.

    Args:
        file_path: Output file path
        data: Data dict in v3.7 format
    """
    with open(file_path, 'wb') as f:
        pickle.dump(data, f)


def load_nd_data(file_path):
    """Load Nd data dict from pickle file.

    Args:
        file_path: Input file path

    Returns:
        Data dict (validates v3.7 format)

    Raises:
        ValueError: If file has no head data
    """
    with open(file_path, 'rb') as f:
        data = pickle.load(f)

    # Validate format
    if 'version' not in data or not data['version'].startswith('3.7'):
        print(f"[DATA] Warning: Unknown data version, attempting to load anyway")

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
        labels = data.get('labels', {'point_id': np.arange(data['n_samples'])})
        data['colors'] = generate_all_colors(data['n_samples'], labels)

    return data


def save_frames(file_path, frames):
    """Save frames list to pickle file.

    Args:
        file_path: Output file path
        frames: List of (xyz, colors, normals) tuples
    """
    with open(file_path, 'wb') as f:
        pickle.dump(frames, f)


def get_available_color_modes(data):
    """Get list of available color modes from data file.

    Args:
        data: Loaded data dict

    Returns:
        List of color mode names, always includes 'z_depth'
    """
    modes = list(data.get('colors', {}).keys())
    if 'z_depth' not in modes:
        modes.append('z_depth')
    return modes


def get_available_norms():
    """Get list of available normalization options.

    Returns:
        List of normalization mode names
    """
    return ['none', 'center', 'std', 'sphere', 'cube']


def normalize_nd_data(x_nd, normals_nd, norm_mode='none'):
    """Apply normalization to Nd points and normals BEFORE projection.

    Points get offset + scale, normals get scale only (no offset).

    Args:
        x_nd: (n_samples, n_dims) Nd positions
        normals_nd: (n_samples, n_dims) Nd normal vectors
        norm_mode: Normalization mode ('none', 'center', 'std', 'sphere', 'cube')

    Returns:
        Tuple of (normalized_points, scaled_normals)
    """
    if norm_mode == 'none':
        return x_nd, normals_nd

    if norm_mode == 'center':
        # Center around mean - no scaling, normals unchanged
        center = x_nd.mean(axis=0)
        return x_nd - center, normals_nd

    elif norm_mode == 'std':
        # Center and scale by std
        center = x_nd.mean(axis=0)
        std = x_nd.std()
        if std < 1e-8:
            std = 1.0
        return (x_nd - center) / std, normals_nd / std

    elif norm_mode == 'sphere':
        # Center and scale to fit in unit sphere
        center = x_nd.mean(axis=0)
        centered = x_nd - center
        max_dist = np.linalg.norm(centered, axis=1).max()
        if max_dist < 1e-8:
            max_dist = 1.0
        return centered / max_dist, normals_nd / max_dist

    elif norm_mode == 'cube':
        # Scale each dimension independently to fit in [-1, 1]^d hypercube
        mins = x_nd.min(axis=0)
        maxs = x_nd.max(axis=0)
        ranges = maxs - mins
        ranges[ranges < 1e-8] = 1.0  # Avoid division by zero for degenerate dimensions
        center = (mins + maxs) / 2
        scale = ranges / 2  # Per-dimension scale factors
        return (x_nd - center) / scale, normals_nd / scale

    return x_nd, normals_nd


def get_frame_filename(head_idx, norm_mode):
    """Get frame pickle filename for given head and norm mode.

    Args:
        head_idx: Head index
        norm_mode: Normalization mode

    Returns:
        Filename string (e.g., 'frames_h0_none.pkl')
    """
    return f'frames_h{head_idx}_{norm_mode}.pkl'
