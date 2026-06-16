"""Deterministic crop sampling from tracklets."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mcta_stage1.tracklet_io import TrackletRaw
from mcta_stage1.video_reader import VideoReaderCache

log = logging.getLogger(__name__)


@dataclass
class CropSample:
    tracklet_uid: str
    frame_idx: int
    bbox_xyxy: np.ndarray  # int [4]
    image: np.ndarray  # uint8 RGB HxWx3


def select_frame_positions(num_valid: int, num_crops: int) -> np.ndarray:
    """Return integer positions in `[0, num_valid)` of length `min(num_crops, num_valid)`.

    Pure `np.linspace` -> deterministic given inputs. Duplicates are removed
    while preserving order.
    """
    if num_valid <= 0 or num_crops <= 0:
        return np.empty((0,), dtype=np.int64)
    k = min(num_crops, num_valid)
    positions = np.unique(np.linspace(0, num_valid - 1, k).round().astype(np.int64))
    return positions


def _zscore(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    std = float(x.std())
    if std == 0.0 or not np.isfinite(std):
        return np.zeros_like(x, dtype=np.float64)
    return ((x - x.mean()) / std).astype(np.float64)


def select_frame_positions_by_quality(
    num_valid: int,
    num_crops: int,
    *,
    confidences: np.ndarray,
    areas: np.ndarray,
    aspects: np.ndarray,
) -> np.ndarray:
    """Pick the top-`num_crops` positions by quality score, sorted ascending by index.

    score = z(conf) - z(|area - median_area|) - z(|aspect - median_aspect|)

    Prefers high-confidence frames whose bbox shape is close to the tracklet's
    median (assumed to be the "typical" pose). Absolute area is already gated
    via `area_outlier_lo/hi` at load time, so it doesn't enter the score.

    Ties broken by stable argsort. Returns up to `num_valid` positions when
    `num_crops` exceeds the survivor count.
    """
    if num_valid <= 0 or num_crops <= 0:
        return np.empty((0,), dtype=np.int64)
    k = min(num_crops, num_valid)
    conf = np.asarray(confidences, dtype=np.float64)
    area = np.asarray(areas, dtype=np.float64)
    aspect = np.asarray(aspects, dtype=np.float64)
    median_area = float(np.median(area)) if area.size else 0.0
    median_aspect = float(np.median(aspect)) if aspect.size else 0.0
    score = (
        _zscore(conf)
        - _zscore(np.abs(area - median_area))
        - _zscore(np.abs(aspect - median_aspect))
    )
    top_idx = np.argsort(-score, kind="stable")[:k]
    return np.sort(top_idx).astype(np.int64)


def _clamp_bbox(bbox: np.ndarray, img_w: int, img_h: int) -> tuple[int, int, int, int]:
    x1 = int(max(0, min(img_w - 1, np.floor(bbox[0]))))
    y1 = int(max(0, min(img_h - 1, np.floor(bbox[1]))))
    x2 = int(max(0, min(img_w, np.ceil(bbox[2]))))
    y2 = int(max(0, min(img_h, np.ceil(bbox[3]))))
    return x1, y1, x2, y2


def _positions_for_tracklet(
    tracklet: TrackletRaw, num_crops: int, selection: str
) -> np.ndarray:
    n = tracklet.num_valid_frames
    if selection == "uniform" or n == 0:
        return select_frame_positions(n, num_crops)
    if selection != "quality":
        raise ValueError(f"Unknown crop selection strategy: {selection!r}")
    bbox = tracklet.bboxes_xyxy
    w = np.maximum(bbox[:, 2] - bbox[:, 0], 0.0).astype(np.float64)
    h = np.maximum(bbox[:, 3] - bbox[:, 1], 0.0).astype(np.float64)
    areas = w * h
    aspects = h / np.maximum(w, 1e-6)
    return select_frame_positions_by_quality(
        n, num_crops,
        confidences=tracklet.confidences.astype(np.float64),
        areas=areas,
        aspects=aspects,
    )


def sample_crops(
    *,
    tracklet_uid: str,
    tracklet: TrackletRaw,
    video_path: Path,
    cache: VideoReaderCache,
    num_crops: int,
    min_crop_area: float,
    frame_stride: int = 1,
    selection: str = "uniform",
) -> list[CropSample]:
    """Sample crops for one tracklet; small/failed crops are dropped silently.

    `frame_stride` maps json frame index -> video frame index
    (video_frame_idx = json_frame_idx * frame_stride).
    `selection`: "uniform" (linspace) or "quality" (best-N by conf/area/aspect score).
    """
    if frame_stride < 1:
        raise ValueError(f"frame_stride must be >= 1, got {frame_stride}")
    positions = _positions_for_tracklet(tracklet, num_crops, selection)
    if positions.size == 0:
        return []

    reader = cache.get(video_path)
    total = reader.total_frames

    out: list[CropSample] = []
    # Iterate in ascending frame order to minimize seeks.
    for pos in positions:
        json_frame_idx = int(tracklet.valid_frame_indices[pos])
        video_frame_idx = json_frame_idx * frame_stride
        if total > 0 and video_frame_idx >= total:
            log.debug(
                "Frame %d (json=%d, stride=%d) beyond video length %d for %s; skipping",
                video_frame_idx,
                json_frame_idx,
                frame_stride,
                total,
                video_path.name,
            )
            continue
        bbox = tracklet.bboxes_xyxy[pos]
        x1, y1, x2, y2 = _clamp_bbox(bbox, tracklet.img_w, tracklet.img_h)
        if x2 <= x1 or y2 <= y1:
            continue
        if (x2 - x1) * (y2 - y1) < min_crop_area:
            continue
        frame = reader.read_frame(video_frame_idx)
        if frame is None:
            continue
        crop = frame[y1:y2, x1:x2].copy()
        if crop.size == 0:
            continue
        out.append(
            CropSample(
                tracklet_uid=tracklet_uid,
                frame_idx=video_frame_idx,
                bbox_xyxy=np.array([x1, y1, x2, y2], dtype=np.int64),
                image=crop,
            )
        )
    return out
