"""Embedding backbones for Stage 1."""

from mcta_stage1.embedding.base import EmbeddingBackbone, get_backbone, register_backbone
from mcta_stage1.embedding import dummy  # noqa: F401  registers "dummy"

__all__ = ["EmbeddingBackbone", "get_backbone", "register_backbone"]
