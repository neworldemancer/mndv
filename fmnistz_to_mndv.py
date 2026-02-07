"""Convert Fashion-MNIST dataset to MNDV v3.7 format with zoom vectors.

Creates vectors showing direction from original to zoomed-in embedding.
"""

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from scipy.ndimage import zoom
import umap
from mndv_data import create_nd_data, save_nd_data

print("Loading Fashion-MNIST...")
fmnist = fetch_openml('Fashion-MNIST', version=1, as_frame=False)
X = fmnist.data.astype(np.float64)  # (70000, 784)
y = fmnist.target.astype(np.int32)  # class labels 0-9
n_total = len(X)

print(f"Fashion-MNIST loaded: {n_total} samples")

# Create zoomed-in versions: enlarge by 10%, keep middle 28x28
print("Creating zoomed-in versions (10% zoom)...")
zoom_factor = 1.1
zoomed_size = int(28 * zoom_factor)  # ~31
X_zoomed = np.zeros_like(X)
for i in range(n_total):
    img = X[i].reshape(28, 28)
    # Zoom by 10% -> ~31x31
    img_big = zoom(img, zoom_factor, order=1)
    # Crop center 28x28
    start = (img_big.shape[0] - 28) // 2
    img_crop = img_big[start:start+28, start:start+28]
    X_zoomed[i] = img_crop.flatten()
    if (i + 1) % 10000 == 0:
        print(f"  {i+1}/{n_total}")

# Stack original and zoomed for joint projection
print("Stacking data (140k samples)...")
X_all = np.vstack([X, X_zoomed])  # (140000, 784)

# Select random 10k (same indices for both methods)
n_samples = 10000
np.random.seed(42)
idx = np.random.choice(n_total, n_samples, replace=False)
y_sub = y[idx]
labels = {'class': y_sub}

# === UMAP ===
print("Running UMAP (784D -> 10D) on 140k samples...")
reducer = umap.UMAP(n_components=10, n_neighbors=50, min_dist=0.1)
emb_umap = reducer.fit_transform(X_all).astype(np.float64)

emb_umap_orig = emb_umap[:n_total]
emb_umap_zoom = emb_umap[n_total:]
vectors_umap = emb_umap_zoom[idx] - emb_umap_orig[idx]

data_umap = create_nd_data(
    points_hsc=[emb_umap_orig[idx]],
    fields_hsc=[vectors_umap.astype(np.float64)],
    labels=labels
)
save_nd_data('fmnistz_umap_10d.pkl', data_umap)
print(f"Saved UMAP: {data_umap['n_samples']} samples, {data_umap['n_dims']} dims")

# === PCA ===
print("Running PCA (784D -> 10D) on 140k samples...")
pca = PCA(n_components=10)
emb_pca = pca.fit_transform(X_all).astype(np.float64)

emb_pca_orig = emb_pca[:n_total]
emb_pca_zoom = emb_pca[n_total:]
vectors_pca = emb_pca_zoom[idx] - emb_pca_orig[idx]

data_pca = create_nd_data(
    points_hsc=[emb_pca_orig[idx]],
    fields_hsc=[vectors_pca.astype(np.float64)],
    labels=labels
)
save_nd_data('fmnistz_pca_10d.pkl', data_pca)
print(f"Saved PCA: {data_pca['n_samples']} samples, {data_pca['n_dims']} dims")
