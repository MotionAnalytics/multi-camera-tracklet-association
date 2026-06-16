"""Deterministic hash-based embedding backbone for tests and CI smoke runs.

No model dependency; produces stable 128-d L2-normalized vectors from RGB
crops by resizing to 32x32 grayscale and projecting through a fixed pseudo-
random matrix.
"""
from __future__ import annotations

import numpy as np

from mcta_stage1.embedding.base import EmbeddingBackbone, register_backbone

_INPUT_H = 32
_INPUT_W = 32
_FEATURE_LEN = _INPUT_H * _INPUT_W
_EMBED_DIM = 128


def _build_projection(seed: int = 0xC0FFEE) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((_FEATURE_LEN, _EMBED_DIM)).astype(np.float32)


_PROJECTION = _build_projection()


def _resize_gray(crop_rgb: np.ndarray) -> np.ndarray:
    """Cheap nearest-neighbor resize + grayscale, no opencv dependency at import time."""
    if crop_rgb.ndim != 3 or crop_rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB crop, got shape {crop_rgb.shape}")
    h, w = crop_rgb.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((_INPUT_H, _INPUT_W), dtype=np.float32)
    ys = (np.linspace(0, h - 1, _INPUT_H)).astype(np.int64)
    xs = (np.linspace(0, w - 1, _INPUT_W)).astype(np.int64)
    sub = crop_rgb[ys][:, xs].astype(np.float32)
    gray = 0.299 * sub[..., 0] + 0.587 * sub[..., 1] + 0.114 * sub[..., 2]
    return gray / 255.0


@register_backbone("dummy")
class DummyBackbone(EmbeddingBackbone):
    id = "dummy"
    embedding_dim = _EMBED_DIM
    input_size = (_INPUT_H, _INPUT_W)

    def embed(self, crops_rgb: list[np.ndarray]) -> np.ndarray:
        if not crops_rgb:
            return np.zeros((0, _EMBED_DIM), dtype=np.float32)
        feats = np.stack([_resize_gray(c).reshape(-1) for c in crops_rgb], axis=0)
        vecs = feats @ _PROJECTION
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (vecs / norms).astype(np.float32)
