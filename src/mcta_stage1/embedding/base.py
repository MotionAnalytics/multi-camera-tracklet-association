"""Embedding backbone interface + registry."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

import numpy as np


class EmbeddingBackbone(ABC):
    """Abstract base for crop-level appearance embedding models.

    Implementations must return L2-normalized float32 vectors of shape `[B, D]`.
    """

    id: str
    embedding_dim: int
    input_size: tuple[int, int]  # (H, W)

    @abstractmethod
    def embed(self, crops_rgb: list[np.ndarray]) -> np.ndarray:
        """Embed a batch of RGB uint8 crops; returns `[B, embedding_dim]` float32."""
        raise NotImplementedError


_REGISTRY: dict[str, Callable[..., EmbeddingBackbone]] = {}


def register_backbone(name: str) -> Callable[[Callable[..., EmbeddingBackbone]], Callable[..., EmbeddingBackbone]]:
    def deco(factory: Callable[..., EmbeddingBackbone]) -> Callable[..., EmbeddingBackbone]:
        if name in _REGISTRY:
            raise ValueError(f"Backbone {name!r} already registered")
        _REGISTRY[name] = factory
        return factory

    return deco


def get_backbone(name: str, **kwargs) -> EmbeddingBackbone:
    if name not in _REGISTRY:
        raise KeyError(
            f"Unknown backbone {name!r}. Registered: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[name](**kwargs)


def available_backbones() -> list[str]:
    return sorted(_REGISTRY)
