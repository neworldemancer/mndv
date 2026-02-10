"""Convert MNIST dataset to MNDV v3.7 format via 10D UMAP projection."""

import numpy as np
from sklearn.datasets import fetch_openml
import umap
from mndv_data import create_nd_data, save_nd_data

print("Loading MNIST...")
mnist = fetch_openml('mnist_784', version=1, as_frame=False)
X = mnist.data.astype(np.float64)  # (70000, 784)
y = mnist.target.astype(np.int32)  # digit labels 0-9

print(f"MNIST loaded: {X.shape[0]} samples, {X.shape[1]} features")

# UMAP to 10D
print("Running UMAP (784D -> 10D)...")
reducer = umap.UMAP(n_components=10, n_neighbors=15, min_dist=0.1)
X_10d = reducer.fit_transform(X).astype(np.float64)

print(f"UMAP complete: {X_10d.shape}")

# Create labels dict
labels = {'digit': y}

# Create nd data
data = create_nd_data(
    points_hsc=[X_10d],  # single head
    fields_hsc=None,     # no vector fields
    labels=labels
)

save_nd_data('mnist_10d.pkl', data)
print(f"Saved: {data['n_samples']} samples, {data['n_dims']} dims, labels={list(labels.keys())}")
