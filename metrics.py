"""Quantify what a 2-D projection preserves (or distorts) vs the original data."""

import numpy as np
from sklearn.manifold import trustworthiness


def cluster_spreads(X: np.ndarray, labels: np.ndarray) -> dict:
    """Return mean per-dimension standard deviation of each cluster."""
    return {int(c): float(X[labels == c].std(axis=0).mean()) for c in np.unique(labels)}


def spread_ratio(X: np.ndarray, labels: np.ndarray, big: int = 0, small: int = 1) -> float:
    """Compute ratio of the wide cluster's spread to the tight cluster's spread.

    In the original data this is ~6x. If a projection reports ~1x, the plot
    is lying about cluster size.
    """
    s = cluster_spreads(X, labels)
    return s[big] / s[small]


def centroid_distance_ratio(X: np.ndarray, labels: np.ndarray) -> float:
    """Compute ratio of far-pair distance (A-C) to near-pair distance (A-B).

    Large in the original data; a projection that shows all clusters equally
    spaced collapses this toward 1.
    """
    cents = {int(c): X[labels == c].mean(axis=0) for c in np.unique(labels)}
    near = np.linalg.norm(cents[0] - cents[1])
    far = np.linalg.norm(cents[0] - cents[2])
    return float(far / near)


def local_trustworthiness(X_high: np.ndarray, X_low: np.ndarray, k: int = 10) -> float:
    """Measure sklearn trustworthiness: 1.0 = local neighborhoods fully preserved."""
    return float(trustworthiness(X_high, X_low, n_neighbors=k))
