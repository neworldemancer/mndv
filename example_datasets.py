"""Generate canonical example datasets (datatour shapes) for mNDV Display.

Wraps the base shapes from ``datatour.dtutils.examples`` (never edits the
installed package) and extends each into a full mNDV dataset carrying:

- **layers** — the shape scaled by ``[0.7, 0.8, 0.9, 1.0]``, flattened in
  ``(layer, sample)`` order with ``layer_idx`` / ``sample_idx`` labels.
- **field ``v``** — the displacement that rotates each point ~10° about the
  origin in the (0, 1) plane.
- **charge ``r``** — Euclidean distance from origin, per point.

Examples are always **1 head** (stereo pairs come from the load-time stereo option).

Naming: ``datasets/<example_name>_<N>D_1H/``.

- Geometric shapes are built at **3D, 4D and 5D plus one extra dimension** chosen in
  the Generate Examples dialog (independent of the Data tab's Dims). ``table`` is 4D
  only; ``cube`` (2^N vertices) is capped at 10D and ``sphere_equators`` (n!
  enumeration) at 8D (see ``MAX_DIM``).
- ``mnist`` / ``mnist_px`` are real labeled datasets (~5k points, single layer,
  per-point ``digit`` class label; no torch — ``sklearn.fetch_openml`` download; the
  UMAP step runs in the separate ``envs/umap`` env via ``umap_env.run_umap``):
  ``mnist`` is MNIST downscaled to 8x8 then UMAP'd to the extra dimension;
  ``mnist_px`` is MNIST downscaled to 4x4 used directly as raw 16D pixel vectors (no
  projection). Both are opt-in and skipped on any download/UMAP error.
"""

import shutil
from pathlib import Path

import numpy as np
from datatour.dtutils.examples import (
    ball_shell,
    cube,
    filled_cube,
    filled_sphere,
    sphere_equators,
    table_4d,
)

from mndv_data import build_frames, create_nd_data, save_dataset_nd

# --- tunables ---------------------------------------------------------------
SCALES = (0.7, 0.8, 0.9, 1.0)   # per-layer scale of the whole shape
THETA_DEG = 10.0                # field = rotate each point by this angle
ROT_SEED = 12345                # shared across heads -> identical projections
POINT_SEED = 7                  # determinism for random shape generators

# MNIST example: real labeled dataset, downscaled (+ UMAP'd to the extra dimension).
MNIST_IMG = 8                   # downscaled pixel grid (img x img) for the UMAP variant
MNIST_RAW_IMG = 4               # grid for the raw pixel-space variant (-> img**2 D)
MNIST_N_POINTS = 5000           # subset size for visualization

N_HEADS = 1                     # examples are single-head (stereo = load option)
BASE_DIMS = (3, 4, 5)           # every geometric shape is built at these + the extra dim


def _sphere_equators_dedup(n_dim):
    """sphere_equators stamps one (cos,sin)-in-2-axes circle into every axis
    permutation (n!/2 of them), but permuting the N-2 zero axes yields identical
    points — so ~99% are exact duplicates. Dedupe to the C(n_dim,2) distinct
    coordinate-plane equators (e.g. 8D: ~1.2M -> ~1.6k points, no visual change).
    """
    return np.unique(sphere_equators(n_dim=n_dim), axis=0)


def _cube_vertices(n_dim):
    """Unit-cube vertices {0, 1}^n_dim: datatour's ``cube`` (implemented up to 5D), else all 2^n corners."""
    if n_dim <= 5:
        return cube(n_dim)
    import itertools
    return np.array(list(itertools.product((0.0, 1.0), repeat=n_dim)))


# Geometric shapes: builder(n_dim, n_points). ``cube`` returns vertices in {0, 1};
# shift by -0.5 to center them on the origin so the rotation field and charge
# (distance-from-origin) are symmetric.
SHAPES = {
    'cube':            lambda d, n: _cube_vertices(d) - 0.5,         # ignores n (2^d vertices)
    'table':           lambda d, n: table_4d(),                      # 4D only
    'ball_shell':      lambda d, n: ball_shell(n_dim=d, n_points=n),
    'sphere_equators': lambda d, n: _sphere_equators_dedup(d),       # ignores n
    'filled_cube':     lambda d, n: filled_cube(n_dim=d, n_points=n),
    'filled_sphere':   lambda d, n: filled_sphere(n_dim=d, n_points=n),
}
FIXED_DIMS = {'table': (4,)}
# cube: 2^N vertices; sphere_equators: iterates n!/2 axis permutations internally.
MAX_DIM = {'cube': 10, 'sphere_equators': 8}


def rotate_in_plane(pts, theta_rad, i=0, j=1):
    """Return ``pts`` rotated by ``theta_rad`` in the (i, j) coordinate plane."""
    out = pts.copy()
    c, s = np.cos(theta_rad), np.sin(theta_rad)
    out[:, i] = c * pts[:, i] - s * pts[:, j]
    out[:, j] = s * pts[:, i] + c * pts[:, j]
    return out


def build_example_data(pts_base, n_heads, scales=SCALES, theta_deg=THETA_DEG,
                       extra_labels=None):
    """Build an nd-data dict for one example shape.

    Args:
        pts_base: (T, D) base shape points.
        n_heads: number of heads (>= 1).
        scales: per-layer scale factors applied to the whole shape.
        theta_deg: rotation angle (degrees) defining the field.
        extra_labels: optional dict of ``name -> (T,)`` per-sample int labels
            (e.g. an MNIST digit class). Tiled across layers to match the
            ``sample_idx`` ordering.

    All heads carry the **same** points / field / charge — no per-head
    transformation is baked into the data. (Two stereo views from a single head
    are produced at display time by the 1->2-head parallax feature.)
    """
    pts_base = np.asarray(pts_base, dtype=np.float64)
    T, D = pts_base.shape
    L = len(scales)

    # Layers: scaled copies of the shape, flattened (layer, sample).
    points = np.vstack([s * pts_base for s in scales])          # (L*T, D)

    # Field v: ~theta rotation displacement about origin in the (0, 1) plane.
    theta = np.deg2rad(theta_deg)
    v = rotate_in_plane(points, theta) - points                 # (L*T, D)

    # Charge: distance from origin.
    r = np.linalg.norm(points, axis=1)                          # (L*T,)

    # Labels (MuRS flatten convention: layer outer, sample inner).
    layer_idx = np.repeat(np.arange(L), T)
    sample_idx = np.tile(np.arange(T), L)
    labels = {
        'layer_idx':  layer_idx.astype(int).tolist(),
        'sample_idx': sample_idx.astype(int).tolist(),
    }
    for lname, lvals in (extra_labels or {}).items():
        labels[lname] = np.tile(np.asarray(lvals), L).astype(int).tolist()

    # All heads identical (per-head differentiation, if any, is a display feature).
    points_hsc = [points for _ in range(n_heads)]
    fields_hsc = [v for _ in range(n_heads)]
    charges_hs = [{'r': r} for _ in range(n_heads)]

    return create_nd_data(points_hsc=points_hsc, fields_hsc=fields_hsc,
                          charges_hs=charges_hs, labels=labels)


def load_mnist_pixels(img=MNIST_IMG, n_points=MNIST_N_POINTS, seed=POINT_SEED,
                      log_fn=print):
    """Download MNIST, subset to ``n_points``, and downscale to ``img x img``.

    No torch: uses ``sklearn.datasets.fetch_openml`` (direct OpenML download,
    cached after the first run) and Pillow for downscaling. Heavy/optional deps
    are imported lazily so the geometric generators don't depend on them.

    Returns:
        (pixels (n_points, img*img) float64 in [0, 1], digit labels (n_points,) int).
    """
    from PIL import Image
    from sklearn.datasets import fetch_openml

    log_fn("  MNIST: downloading via fetch_openml (cached after first run)...")
    mnist = fetch_openml('mnist_784', version=1, as_frame=False)
    X = mnist.data.astype(np.float32)               # (70000, 784), 0..255
    y = mnist.target.astype(int)                    # (70000,)

    # Subset first so downscale (+ any later UMAP) stays fast and deterministic.
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=n_points, replace=False)
    X, y = X[idx], y[idx]

    # Downscale 28x28 -> img x img with an anti-aliased box filter.
    small = np.stack([
        np.asarray(Image.fromarray(im.astype(np.uint8))
                   .resize((img, img), Image.Resampling.BOX), dtype=np.float32)
        for im in X.reshape(-1, 28, 28)
    ]).reshape(n_points, -1).astype(np.float64) / 255.0   # (n_points, img*img)
    return small, y


def load_mnist_umap(n_points=MNIST_N_POINTS, n_dims=10, img=MNIST_IMG,
                    seed=POINT_SEED, log_fn=print):
    """Load downscaled MNIST pixels (see ``load_mnist_pixels``) and UMAP to ``n_dims``.

    Returns:
        (points (n_points, n_dims) float64, digit labels (n_points,) int).
    """
    from umap_env import run_umap  # UMAP runs in its own env (envs/umap)

    small, y = load_mnist_pixels(img=img, n_points=n_points, seed=seed, log_fn=log_fn)
    log_fn(f"  MNIST: UMAP {small.shape} -> {n_dims}D (deterministic)...")
    emb = run_umap(small, n_dims, log_fn=log_fn, random_state=seed)
    return emb, y


# --- catalog (drives the UI's Generate Examples dialog) ----------------------
# Time estimates: build_frames dominates and is ~linear in points x frames; constants
# fitted on a Threadripper 9970X + RTX 5090 (Dec 2026): ~0.3 s + 1.6 ms per point per
# 1800 frames.
EXAMPLES = {
    'cube':            {'label': 'Cube (vertices)',           'default': True},
    'table':           {'label': 'Table',                     'default': True},
    'ball_shell':      {'label': 'Ball shell',                'default': True},
    'sphere_equators': {'label': 'Sphere equators',           'default': True},
    'filled_cube':     {'label': 'Filled cube',               'default': True},
    'filled_sphere':   {'label': 'Filled sphere',             'default': True},
    'mnist':           {'label': 'MNIST digits (UMAP)',       'default': False,
                        'note': 'downloads MNIST (~15 MB, first time only); UMAP runs in a separate env '
                                '(envs/umap, ~350 MB, created on first use, ~1 min)'},
    'mnist_px':        {'label': 'MNIST digits (4×4 pixels)', 'default': False,
                        'note': 'downloads MNIST (~15 MB, first time only)'},
}
DEFAULT_EXAMPLES = tuple(k for k, v in EXAMPLES.items() if v['default'])
_EST_BASE_S, _EST_PER_POINT_S = 0.3, 1.6e-3      # per dataset, per 1800 frames
_EST_EXTRA_S = {'mnist': 40.0, 'mnist_px': 3.0}  # pixel loading (+ UMAP for mnist), once; download extra


def example_dims(key, extra_dim):
    """Dimensions an example is built at: 3, 4, 5 + ``extra_dim`` (capped), or its fixed dims."""
    if key == 'mnist':
        return [extra_dim]
    if key == 'mnist_px':
        return [MNIST_RAW_IMG ** 2]
    if key in FIXED_DIMS:
        return list(FIXED_DIMS[key])
    return [d for d in sorted({*BASE_DIMS, extra_dim}) if d <= MAX_DIM.get(key, d)]


def dataset_name(key, dim):
    return f"{key}_{dim}D_{N_HEADS}H"


def _est_points(key, dim, n_points):
    """Rough total point count (all layers) of one dataset, for the time estimate."""
    L = len(SCALES)
    if key == 'cube':
        return L * 2 ** dim
    if key == 'table':
        return L * 32
    if key == 'sphere_equators':
        return L * 60 * dim * (dim - 1) // 2          # ~60 points per coordinate-plane circle
    if key in ('mnist', 'mnist_px'):
        return MNIST_N_POINTS                          # single layer
    return L * n_points


def example_plan(datasets_dir, extra_dim, n_points, n_rot=10, n_steps=180):
    """What each catalog entry would create, for the UI.

    Returns a list of dicts: key, label, default, note, dims, datasets (names), existing
    (names already on disk, skipped), est_s (rough seconds for the missing ones).
    """
    datasets_dir = Path(datasets_dir)
    frames_factor = (n_rot * n_steps) / 1800
    plan = []
    for key, meta in EXAMPLES.items():
        dims = example_dims(key, extra_dim)
        names = [dataset_name(key, d) for d in dims]
        existing = [n for n in names if (datasets_dir / n).exists()]
        missing = [d for n, d in zip(names, dims) if n not in existing]
        est = sum(_EST_BASE_S + _EST_PER_POINT_S * _est_points(key, d, n_points) for d in missing) * frames_factor
        if missing:
            est += _EST_EXTRA_S.get(key, 0.0)
        note = meta.get('note', '')
        if key in MAX_DIM and extra_dim > MAX_DIM[key]:
            note = f"{extra_dim}D skipped (capped at {MAX_DIM[key]}D)"
        plan.append({'key': key, 'label': meta['label'], 'default': meta['default'], 'note': note,
                     'dims': dims, 'datasets': names, 'existing': existing, 'est_s': est})
    return plan


def generate_example_datasets(datasets_dir, extra_dim=10,
                              n_rot=10, n_steps=180, n_points=1000,
                              force=False, log_fn=print, examples=None):
    """Generate example datasets (always 1 head).

    Geometric shapes are built at 3D, 4D, 5D and ``extra_dim`` (table: 4D only; caps in
    ``MAX_DIM``); ``mnist`` is UMAP'd to ``extra_dim``, ``mnist_px`` is 16D.
    ``examples``: catalog keys to build (see ``EXAMPLES``); default = the synthetic
    shapes (``DEFAULT_EXAMPLES``). Existing dataset dirs are skipped unless ``force``.

    Returns:
        list[str] of dataset names created this call.
    """
    examples = set(DEFAULT_EXAMPLES if examples is None else examples)
    datasets_dir = Path(datasets_dir)
    datasets_dir.mkdir(parents=True, exist_ok=True)
    created = []

    def emit(name, pts, dim, extra_labels=None, scales=SCALES):
        ds_name = dataset_name(name, dim)
        if len(pts) == 0:
            # Some random shells (e.g. ball_shell/filled_sphere) yield no points
            # in high dimensions — skip rather than crash on empty percentiles.
            log_fn(f"  Skipping {ds_name}: shape produced 0 points at {dim}D")
            return
        ds_dir = datasets_dir / ds_name
        if ds_dir.exists():
            if force:
                log_fn(f"  --force: removing existing {ds_name}")
                shutil.rmtree(ds_dir)
            else:
                log_fn(f"  Skipping existing: {ds_name}")
                return
        ds_dir.mkdir(parents=True)
        data = build_example_data(pts, N_HEADS, scales=scales,
                                  extra_labels=extra_labels)
        save_dataset_nd(ds_dir, data)
        build_frames(ds_dir, data, n_rot, n_steps, frames_id=1,
                     force=force, log_fn=log_fn, rot_seed=ROT_SEED)
        created.append(ds_name)
        log_fn(f"  Created {ds_name}: {data['n_samples']} pts, {dim}D")

    for name, builder in SHAPES.items():
        if name not in examples:
            continue
        for dim in example_dims(name, extra_dim):
            if (datasets_dir / dataset_name(name, dim)).exists() and not force:
                log_fn(f"  Skipping existing: {dataset_name(name, dim)}")
                continue
            np.random.seed(POINT_SEED)
            emit(name, builder(dim, n_points), dim)

    # MNIST embedding (real labeled dataset) — UMAP to extra_dim, single layer, ~5k pts.
    # Pre-check existence so the expensive download + UMAP is skipped on reruns.
    mnist_name = dataset_name('mnist', extra_dim)
    if 'mnist' not in examples:
        pass
    elif (datasets_dir / mnist_name).exists() and not force:
        log_fn(f"  Skipping existing: {mnist_name}")
    else:
        try:
            pts, digits = load_mnist_umap(n_dims=extra_dim, log_fn=log_fn)
            emit('mnist', pts, extra_dim,
                 extra_labels={'digit': digits}, scales=(1.0,))
        except Exception as e:
            log_fn(f"  Skipping mnist: {e!r}")

    # MNIST raw pixel space (no projection) — 4x4 downscale used directly as 16D.
    mnist_px_dim = MNIST_RAW_IMG ** 2
    mnist_px_name = dataset_name('mnist_px', mnist_px_dim)
    if 'mnist_px' not in examples:
        pass
    elif (datasets_dir / mnist_px_name).exists() and not force:
        log_fn(f"  Skipping existing: {mnist_px_name}")
    else:
        try:
            pts, digits = load_mnist_pixels(img=MNIST_RAW_IMG, log_fn=log_fn)
            emit('mnist_px', pts, mnist_px_dim,
                 extra_labels={'digit': digits}, scales=(1.0,))
        except Exception as e:
            log_fn(f"  Skipping mnist_px: {e!r}")

    log_fn(f"Generated {len(created)} example datasets: {created}")
    return created
