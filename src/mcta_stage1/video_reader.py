"""Thin OpenCV wrapper for frame-index access with a small LRU cache."""
from __future__ import annotations

import logging
from collections import OrderedDict
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

log = logging.getLogger(__name__)


class VideoReader:
    """Single-video wrapper around `cv2.VideoCapture`.

    Frames are returned as RGB uint8 numpy arrays. Designed for ascending
    frame access; `read_frame` performs a seek + grab + retrieve and is robust
    to non-sequential access at the cost of some overhead.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self._cap: Optional[cv2.VideoCapture] = None

    def _ensure_open(self) -> cv2.VideoCapture:
        if self._cap is None:
            cap = cv2.VideoCapture(str(self.path))
            if not cap.isOpened():
                raise RuntimeError(f"OpenCV failed to open video: {self.path}")
            self._cap = cap
        return self._cap

    @property
    def total_frames(self) -> int:
        cap = self._ensure_open()
        return int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    @property
    def fps(self) -> float:
        cap = self._ensure_open()
        return float(cap.get(cv2.CAP_PROP_FPS))

    def read_frame(self, frame_idx: int) -> Optional[np.ndarray]:
        cap = self._ensure_open()
        if frame_idx < 0:
            return None
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_idx))
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            log.debug("Failed to read frame %d from %s", frame_idx, self.path.name)
            return None
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __del__(self):  # best-effort cleanup
        try:
            self.close()
        except Exception:
            pass


class VideoReaderCache:
    """LRU cache of `VideoReader` instances keyed by absolute path."""

    def __init__(self, max_open: int = 2):
        if max_open < 1:
            raise ValueError("max_open must be >= 1")
        self.max_open = max_open
        self._items: "OrderedDict[str, VideoReader]" = OrderedDict()

    def get(self, path: Path) -> VideoReader:
        key = str(Path(path).resolve())
        if key in self._items:
            self._items.move_to_end(key)
            return self._items[key]
        reader = VideoReader(Path(key))
        self._items[key] = reader
        while len(self._items) > self.max_open:
            _, victim = self._items.popitem(last=False)
            victim.close()
        return reader

    def close_all(self) -> None:
        for reader in self._items.values():
            reader.close()
        self._items.clear()
