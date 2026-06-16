"""Real ReID backbone wrapping torchreid's OSNet.

Lazy-imported so the package can be installed and the dummy backbone used
without pulling in torch / torchreid.
"""
from __future__ import annotations

import logging
import os
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np

from mcta_stage1.embedding.base import EmbeddingBackbone, register_backbone

log = logging.getLogger(__name__)

_OSNET_INPUT_H = 256
_OSNET_INPUT_W = 128
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# HF mirror of the official torchreid model zoo (no Google Drive quota).
_HF_MSMT17_URLS = {
    "osnet_x1_0": (
        "https://huggingface.co/kaiyangzhou/osnet/resolve/main/"
        "osnet_x1_0_msmt17_combineall_256x128_amsgrad_ep150_stp60_"
        "lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth"
    ),
}


def _import_torch():
    try:
        import torch  # type: ignore
        import torchreid  # type: ignore
    except ImportError as e:
        raise ImportError(
            "torchreid_osnet backbone requires the [reid] extra: "
            "pip install -e .[reid]"
        ) from e
    return torch, torchreid


def _torch_cache_dir() -> Path:
    home = os.environ.get("TORCH_HOME") or str(Path.home() / ".cache" / "torch")
    d = Path(home) / "checkpoints"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _download_msmt17(model_name: str) -> Path:
    """Download the MSMT17-pretrained weights for `model_name` from HF if not cached."""
    url = _HF_MSMT17_URLS.get(model_name)
    if url is None:
        raise KeyError(f"No MSMT17 HF URL registered for {model_name!r}")
    dest = _torch_cache_dir() / f"{model_name}_msmt17.pth"
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    log.info("Downloading MSMT17 weights for %s from HuggingFace -> %s", model_name, dest)
    tmp = dest.with_suffix(".pth.part")
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as f:  # noqa: S310
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(dest)
    return dest


def _resolve_weights_path(weights: str, model_name: str) -> Optional[Path]:
    """Resolve `weights` spec to a local file path, or None for ImageNet init."""
    if weights == "imagenet":
        return None
    if weights == "msmt17":
        return _download_msmt17(model_name)
    p = Path(weights).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"reid_weights file not found: {p}")
    return p


def _preprocess(crops_rgb: list[np.ndarray]) -> np.ndarray:
    """Resize -> /255 -> ImageNet norm -> NCHW float32."""
    import cv2

    out = np.empty((len(crops_rgb), _OSNET_INPUT_H, _OSNET_INPUT_W, 3), dtype=np.float32)
    for i, crop in enumerate(crops_rgb):
        resized = cv2.resize(crop, (_OSNET_INPUT_W, _OSNET_INPUT_H), interpolation=cv2.INTER_LINEAR)
        out[i] = resized.astype(np.float32) / 255.0
    out = (out - _IMAGENET_MEAN) / _IMAGENET_STD
    return np.transpose(out, (0, 3, 1, 2))  # NCHW


@register_backbone("osnet_x1_0")
class TorchReidOSNet(EmbeddingBackbone):
    id = "osnet_x1_0"
    embedding_dim = 512
    input_size = (_OSNET_INPUT_H, _OSNET_INPUT_W)

    def __init__(self, device: str = "cpu", batch_size: int = 32, weights: str = "msmt17"):
        torch, torchreid = _import_torch()
        self._torch = torch
        self.device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        self.batch_size = int(batch_size)
        weights_path = _resolve_weights_path(weights, self.id)
        model = torchreid.models.build_model(
            name=self.id, num_classes=1000, pretrained=(weights_path is None)
        )
        if weights_path is not None:
            torchreid.utils.load_pretrained_weights(model, str(weights_path))
            log.info("Loaded ReID weights (%s) from %s", weights, weights_path)
        else:
            log.info("Using ImageNet-pretrained backbone (no ReID fine-tuning)")
        self.weights = weights
        model.eval()
        model.to(self.device)
        self._model = model

    def embed(self, crops_rgb: list[np.ndarray]) -> np.ndarray:
        if not crops_rgb:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        torch = self._torch
        feats: list[np.ndarray] = []
        for start in range(0, len(crops_rgb), self.batch_size):
            chunk = crops_rgb[start : start + self.batch_size]
            batch_np = _preprocess(chunk)
            with torch.no_grad():
                tensor = torch.from_numpy(batch_np).to(self.device)
                out = self._model(tensor)
                if isinstance(out, (tuple, list)):
                    out = out[0]
                vec = out.detach().cpu().numpy().astype(np.float32)
            feats.append(vec)
        vecs = np.concatenate(feats, axis=0)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (vecs / norms).astype(np.float32)


def _register_alias():
    # Allow `--backbone osnet` as a convenience alias.
    from mcta_stage1.embedding.base import _REGISTRY

    if "osnet" not in _REGISTRY and "osnet_x1_0" in _REGISTRY:
        _REGISTRY["osnet"] = _REGISTRY["osnet_x1_0"]


_register_alias()
