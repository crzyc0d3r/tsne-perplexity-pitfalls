"""Synthetic high-dimensional dataset with known cluster structure.

Three Gaussian clusters in 10-D, chosen so the ground truth has properties
a t-SNE plot routinely distorts:

- cluster A is LARGE and WIDE (n=300, std=3.0)
- cluster B is small and tight (n=100, std=0.5) and sits CLOSE to A
- cluster C is small and medium (n=100, std=1.0) and sits FAR from both

Because we generated the data, we can measure how each projection lies
about spread, size, and inter-cluster distance.
"""

import numpy as np

DIM = 10


def make_clusters(seed: int = 42):
    """Return (X, labels) for the three-cluster dataset described above."""
    rng = np.random.default_rng(seed)

    center_a = np.zeros(DIM)
    center_b = np.full(DIM, 2.0)     # close to A
    center_c = np.full(DIM, 12.0)    # far from A and B

    a = rng.normal(center_a, 3.0, size=(300, DIM))
    b = rng.normal(center_b, 0.5, size=(100, DIM))
    c = rng.normal(center_c, 1.0, size=(100, DIM))

    X = np.vstack([a, b, c])
    labels = np.array([0] * 300 + [1] * 100 + [2] * 100)
    return X, labels


CLUSTER_NAMES = {0: "A (large, wide)", 1: "B (small, tight, near A)", 2: "C (far away)"}
