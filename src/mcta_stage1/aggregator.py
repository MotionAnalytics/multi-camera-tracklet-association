"""Aggregate crop-level embeddings to a single tracklet vector."""
from __future__ import annotations

import numpy as np

AGGREGATORS = ("mean", "max", "mean_topk")


def _l2_normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n == 0.0:
        return v.astype(np.float32, copy=False)
    return (v / n).astype(np.float32, copy=False)


def aggregate(crop_vectors: np.ndarray, method: str = "mean") -> np.ndarray:
    """Reduce `[K, D]` crop embeddings to `[D]` tracklet embedding.

    Inputs are assumed L2-normalized per row. Output is L2-normalized.
    """
    if crop_vectors.ndim != 2:
        raise ValueError(f"crop_vectors must be 2D, got shape {crop_vectors.shape}")
    if crop_vectors.shape[0] == 0:
        raise ValueError("Cannot aggregate empty crop_vectors")

    if method == "mean":
        v = crop_vectors.mean(axis=0)
    elif method == "max":
        v = crop_vectors.max(axis=0)
    elif method == "mean_topk":
        k = max(2, crop_vectors.shape[0] // 2)
        norms = np.linalg.norm(crop_vectors, axis=1)
        idx = np.argsort(-norms)[:k]
        v = crop_vectors[idx].mean(axis=0)
    else:
        raise ValueError(f"Unknown aggregator {method!r}; expected one of {AGGREGATORS}")

    return _l2_normalize(v)
