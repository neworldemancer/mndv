"""Convert Iris dataset to mNDV v3.7 format."""

import numpy as np
from sklearn.datasets import load_iris

from mndv_data import create_nd_data, save_nd_data

iris = load_iris()
points = iris.data.astype(np.float64)  # (150, 4)
labels = {'species': iris.target.astype(np.int32)}  # 0=setosa, 1=versicolor, 2=virginica

data = create_nd_data(
    points_hsc=[points],  # single head
    fields_hsc=None,      # no vector fields
    labels=labels
)

save_nd_data('iris_nd.pkl', data)
print(f"Saved iris data: {data['n_samples']} samples, {data['n_dims']} dims")
