"""Tracklet JSON parsing.

Each tracklet JSON is a dense per-frame array of bounding boxes; absent frames
are encoded as `[[NaN, NaN, NaN, NaN, NaN]]`. The schema (relevant fields):

    {"Box": {
        "data": {"__type__": "ndarray", "data": [[[x1,y1,x2,y2,conf]], ...]},
        "channel_names": ["x1","y1","x2","y2","conf"],
        "fps": 59.94,
        "img_shape": {"__type__": "tuple", "data": [W, H]},
        "metadata": {"first detection": int, "last detection": int}
    }}
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)

_TRACK_FILENAME_RE = re.compile(r"^Cam([A-Z])-(.+)-track_(\d+)\.json$")


@dataclass(frozen=True)
class ParsedTrackName:
    rig_label: str
    clip_stem: str
    track_index: int


@dataclass
class TrackletRaw:
    """Raw tracklet payload extracted from a single JSON file."""

    rig_label: str
    clip_stem: str
    track_index: int
    json_path: Path
    fps: float
    img_w: int
    img_h: int
    total_frames: int
    first_frame: int  # inclusive, from data (not metadata)
    last_frame: int  # inclusive, from data
    valid_frame_indices: np.ndarray  # int64 [N]
    bboxes_xyxy: np.ndarray  # float32 [N, 4], aligned with valid_frame_indices
    confidences: np.ndarray  # float32 [N]
    drop_counts: dict[str, int] = field(default_factory=dict)

    @property
    def num_valid_frames(self) -> int:
        return int(self.valid_frame_indices.size)

    @property
    def mean_bbox_area(self) -> float:
        if self.bboxes_xyxy.size == 0:
            return 0.0
        widths = np.maximum(0.0, self.bboxes_xyxy[:, 2] - self.bboxes_xyxy[:, 0])
        heights = np.maximum(0.0, self.bboxes_xyxy[:, 3] - self.bboxes_xyxy[:, 1])
        return float((widths * heights).mean())

    @property
    def mean_conf(self) -> float:
        if self.confidences.size == 0:
            return 0.0
        return float(self.confidences.mean())


def parse_track_filename(name: str) -> Optional[ParsedTrackName]:
    m = _TRACK_FILENAME_RE.match(name)
    if not m:
        return None
    return ParsedTrackName(
        rig_label=m.group(1),
        clip_stem=m.group(2),
        track_index=int(m.group(3)),
    )


def _img_shape(box: dict) -> tuple[int, int]:
    raw = box.get("img_shape")
    if isinstance(raw, dict) and "data" in raw:
        data = raw["data"]
    elif isinstance(raw, (list, tuple)):
        data = raw
    else:
        raise ValueError(f"Unrecognized img_shape: {raw!r}")
    if len(data) != 2:
        raise ValueError(f"img_shape must have 2 entries, got {data!r}")
    return int(data[0]), int(data[1])


def _edge_keep_mask(
    bboxes_xyxy: np.ndarray, img_w: int, img_h: int, margin: int
) -> np.ndarray:
    """Boolean mask: True where bbox is at least `margin` px away from every image edge."""
    if bboxes_xyxy.size == 0 or margin <= 0:
        return np.ones((bboxes_xyxy.shape[0],), dtype=bool)
    x1 = bboxes_xyxy[:, 0]
    y1 = bboxes_xyxy[:, 1]
    x2 = bboxes_xyxy[:, 2]
    y2 = bboxes_xyxy[:, 3]
    return (
        (x1 > margin)
        & (y1 > margin)
        & (x2 < img_w - margin)
        & (y2 < img_h - margin)
    )


def _aspect_keep_mask(
    bboxes_xyxy: np.ndarray, min_aspect: float, max_aspect: float
) -> np.ndarray:
    """Keep frames whose bbox aspect (h/w) is within [min_aspect, max_aspect].

    Disabled bound is signalled by a non-positive value.
    """
    n = bboxes_xyxy.shape[0]
    if n == 0 or (min_aspect <= 0 and max_aspect <= 0):
        return np.ones((n,), dtype=bool)
    w = np.maximum(bboxes_xyxy[:, 2] - bboxes_xyxy[:, 0], 1e-6)
    h = np.maximum(bboxes_xyxy[:, 3] - bboxes_xyxy[:, 1], 0.0)
    aspect = h / w
    keep = np.ones((n,), dtype=bool)
    if min_aspect > 0:
        keep &= aspect >= min_aspect
    if max_aspect > 0:
        keep &= aspect <= max_aspect
    return keep


def _area_outlier_keep_mask(
    bboxes_xyxy: np.ndarray, lo: float, hi: float
) -> np.ndarray:
    """Keep frames whose bbox area is within [lo*median, hi*median] of the tracklet.

    Disabled bound is signalled by a non-positive value.
    """
    n = bboxes_xyxy.shape[0]
    if n == 0 or (lo <= 0 and hi <= 0):
        return np.ones((n,), dtype=bool)
    w = np.maximum(bboxes_xyxy[:, 2] - bboxes_xyxy[:, 0], 0.0)
    h = np.maximum(bboxes_xyxy[:, 3] - bboxes_xyxy[:, 1], 0.0)
    area = w * h
    median = float(np.median(area))
    if median <= 0:
        return np.ones((n,), dtype=bool)
    keep = np.ones((n,), dtype=bool)
    if lo > 0:
        keep &= area >= lo * median
    if hi > 0:
        keep &= area <= hi * median
    return keep


def load_tracklet(
    json_path: Path,
    edge_margin_px: int = 0,
    min_frame_conf: float = 0.0,
    min_aspect: float = 0.0,
    max_aspect: float = 0.0,
    area_outlier_lo: float = 0.0,
    area_outlier_hi: float = 0.0,
) -> TrackletRaw:
    """Parse a tracklet JSON; raises on schema errors.

    Cleaning order (each defaulted off; enable by passing a positive value):
      1. drop NaN frames (always);
      2. drop frames with `conf < min_frame_conf`;
      3. drop frames within `edge_margin_px` of any image edge;
      4. drop frames whose `h/w` is outside `[min_aspect, max_aspect]`;
      5. drop frames whose area is outside `[lo, hi] * median(area)` of survivors so far.

    `first_frame` / `last_frame` / stats are computed from the cleaned set.
    Per-rule drop counts are recorded on `TrackletRaw.drop_counts`.
    """
    parsed = parse_track_filename(json_path.name)
    if parsed is None:
        raise ValueError(f"Unrecognized tracklet filename: {json_path.name}")

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    box = payload["Box"]
    fps = float(box.get("fps", 0.0))
    img_w, img_h = _img_shape(box)
    raw_data = box["data"]["data"] if isinstance(box["data"], dict) else box["data"]

    rows: list[Optional[list[float]]] = []
    for entry in raw_data:
        if not entry:
            rows.append(None)
            continue
        first = entry[0]
        if first is None or any(v is None for v in first):
            rows.append(None)
            continue
        rows.append([float(v) for v in first])

    total_frames = len(rows)
    valid_idx: list[int] = []
    bboxes: list[list[float]] = []
    confs: list[float] = []
    for i, r in enumerate(rows):
        if r is None or any(np.isnan(r)):
            continue
        valid_idx.append(i)
        bboxes.append(r[:4])
        confs.append(r[4] if len(r) >= 5 else float("nan"))

    valid_arr = np.asarray(valid_idx, dtype=np.int64)
    bbox_arr = np.asarray(bboxes, dtype=np.float32).reshape(-1, 4)
    conf_arr = np.asarray(confs, dtype=np.float32)

    drop_counts: dict[str, int] = {"low_conf": 0, "edge": 0, "aspect": 0, "area_outlier": 0}

    def _apply(mask: np.ndarray, key: str) -> None:
        nonlocal valid_arr, bbox_arr, conf_arr
        if mask.size == 0:
            return
        drop_counts[key] += int((~mask).sum())
        valid_arr = valid_arr[mask]
        bbox_arr = bbox_arr[mask]
        conf_arr = conf_arr[mask]

    if min_frame_conf > 0 and valid_arr.size:
        _apply(conf_arr >= min_frame_conf, "low_conf")
    if edge_margin_px > 0 and valid_arr.size:
        _apply(_edge_keep_mask(bbox_arr, img_w, img_h, edge_margin_px), "edge")
    if (min_aspect > 0 or max_aspect > 0) and valid_arr.size:
        _apply(_aspect_keep_mask(bbox_arr, min_aspect, max_aspect), "aspect")
    if (area_outlier_lo > 0 or area_outlier_hi > 0) and valid_arr.size:
        _apply(_area_outlier_keep_mask(bbox_arr, area_outlier_lo, area_outlier_hi), "area_outlier")

    return TrackletRaw(
        rig_label=parsed.rig_label,
        clip_stem=parsed.clip_stem,
        track_index=parsed.track_index,
        json_path=json_path,
        fps=fps,
        img_w=img_w,
        img_h=img_h,
        total_frames=total_frames,
        first_frame=int(valid_arr[0]) if valid_arr.size else -1,
        last_frame=int(valid_arr[-1]) if valid_arr.size else -1,
        valid_frame_indices=valid_arr,
        bboxes_xyxy=bbox_arr,
        confidences=conf_arr,
        drop_counts=drop_counts,
    )
