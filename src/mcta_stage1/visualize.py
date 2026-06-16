"""Per-query ranking visualization montage."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd

from mcta_stage1.crop_sampler import (
    select_frame_positions,
    select_frame_positions_by_quality,
)
from mcta_stage1.ranker import RankingResult
from mcta_stage1.tracklet_io import load_tracklet
from mcta_stage1.video_reader import VideoReaderCache

log = logging.getLogger(__name__)

_FILTER_KEYS = (
    "edge_margin_px",
    "min_frame_conf",
    "min_aspect",
    "max_aspect",
    "area_outlier_lo",
    "area_outlier_hi",
)


def _load_filters_from_meta(run_dir: Path) -> tuple[dict, str]:
    """Return `(load_tracklet kwargs, crop_selection)` from `embeddings_meta.json`.

    Falls back to no cleaning + uniform selection if the meta or the `filters`
    block is missing (i.e. for runs produced before the cleaning overhaul).
    """
    meta_path = run_dir / "embeddings_meta.json"
    if not meta_path.exists():
        log.warning("embeddings_meta.json not found at %s; montage will skip cleaning", meta_path)
        return {}, "uniform"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        log.warning("Failed to parse %s: %s; montage will skip cleaning", meta_path, e)
        return {}, "uniform"
    filters_block = meta.get("filters") or {}
    kwargs = {k: filters_block[k] for k in _FILTER_KEYS if k in filters_block}
    crop_selection = str(filters_block.get("crop_selection", "uniform"))
    return kwargs, crop_selection

_CELL_H = 256
_CELL_W = 128
_HEADER_W = 320
_PAD = 4
_BG = (32, 32, 32)
_TEXT = (240, 240, 240)
_QUERY_BORDER = (0, 200, 255)  # BGR


@dataclass
class _RowSpec:
    label: str  # e.g. "[Q]" / "[1]"
    info_lines: list[str]
    is_query: bool
    tracklet_uid: str
    track_json_path: Optional[str]
    video_path: Optional[str]
    frame_stride: int = 1


def _letterbox(img_rgb: np.ndarray, h: int, w: int) -> np.ndarray:
    if img_rgb is None or img_rgb.size == 0:
        out = np.full((h, w, 3), 96, dtype=np.uint8)
        cv2.putText(out, "missing", (8, h // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (220, 220, 220), 1, cv2.LINE_AA)
        return out
    src_h, src_w = img_rgb.shape[:2]
    scale = min(w / src_w, h / src_h)
    new_w, new_h = max(1, int(src_w * scale)), max(1, int(src_h * scale))
    resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((h, w, 3), 0, dtype=np.uint8)
    y0 = (h - new_h) // 2
    x0 = (w - new_w) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return canvas


def _sample_crops_for_montage(
    track_json_path: Path,
    video_path: Path,
    cache: VideoReaderCache,
    n: int,
    frame_stride: int = 1,
    filters: Optional[dict] = None,
    crop_selection: str = "uniform",
) -> list[np.ndarray]:
    tracklet = load_tracklet(track_json_path, **(filters or {}))
    if crop_selection == "quality" and tracklet.num_valid_frames > 0:
        bbox = tracklet.bboxes_xyxy
        w = (bbox[:, 2] - bbox[:, 0]).astype(np.float64)
        h = (bbox[:, 3] - bbox[:, 1]).astype(np.float64)
        area = w * h
        aspect = np.where(w > 0, h / np.maximum(w, 1e-6), 0.0)
        positions = select_frame_positions_by_quality(
            tracklet.num_valid_frames, n,
            confidences=tracklet.confidences.astype(np.float64),
            areas=area, aspects=aspect,
        )
    else:
        positions = select_frame_positions(tracklet.num_valid_frames, n)
    if positions.size == 0:
        return []
    reader = cache.get(video_path)
    total = reader.total_frames
    crops: list[np.ndarray] = []
    for pos in positions:
        json_frame_idx = int(tracklet.valid_frame_indices[pos])
        video_frame_idx = json_frame_idx * frame_stride
        if total > 0 and video_frame_idx >= total:
            continue
        bbox = tracklet.bboxes_xyxy[pos]
        x1 = max(0, min(tracklet.img_w - 1, int(np.floor(bbox[0]))))
        y1 = max(0, min(tracklet.img_h - 1, int(np.floor(bbox[1]))))
        x2 = max(0, min(tracklet.img_w, int(np.ceil(bbox[2]))))
        y2 = max(0, min(tracklet.img_h, int(np.ceil(bbox[3]))))
        if x2 <= x1 or y2 <= y1:
            continue
        frame = reader.read_frame(video_frame_idx)
        if frame is None:
            continue
        crops.append(frame[y1:y2, x1:x2].copy())
    return crops


def _draw_header(canvas_bgr: np.ndarray, x: int, y: int, h: int, spec: _RowSpec) -> None:
    cv2.rectangle(canvas_bgr, (x, y), (x + _HEADER_W, y + h), _BG, -1)
    text_y = y + 24
    cv2.putText(canvas_bgr, spec.label, (x + 8, text_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, _TEXT, 2, cv2.LINE_AA)
    line_y = text_y + 22
    for line in spec.info_lines:
        cv2.putText(canvas_bgr, line, (x + 8, line_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, _TEXT, 1, cv2.LINE_AA)
        line_y += 18


def _stride_of(row) -> int:
    try:
        if "frame_stride" in row.index and pd.notna(row["frame_stride"]):
            return max(1, int(row["frame_stride"]))
    except Exception:  # noqa: BLE001
        pass
    return 1


def _row_specs(df: pd.DataFrame, result: RankingResult, top_k: int) -> list[_RowSpec]:
    df_indexed = df.set_index("tracklet_uid")
    q = df_indexed.loc[result.query_uid]
    specs: list[_RowSpec] = [
        _RowSpec(
            label="[Q]",
            info_lines=[
                f"{result.query_camera_id} rig={result.query_rig_label}",
                f"uid={result.query_uid}",
                f"frames={int(q['num_valid_frames'])}",
            ],
            is_query=True,
            tracklet_uid=result.query_uid,
            track_json_path=str(q["track_json_path"]) if pd.notna(q["track_json_path"]) else None,
            video_path=str(q["video_path"]) if pd.notna(q["video_path"]) else None,
            frame_stride=_stride_of(q),
        )
    ]
    for cand in result.rows[:top_k]:
        stride = 1
        try:
            row = df_indexed.loc[cand["candidate_uid"]]
            track_json = str(row["track_json_path"]) if pd.notna(row["track_json_path"]) else None
            video = str(row["video_path"]) if pd.notna(row["video_path"]) else None
            stride = _stride_of(row)
        except KeyError:
            track_json = None
            video = None
        specs.append(
            _RowSpec(
                label=f"[{cand['rank']}]",
                info_lines=[
                    f"{cand['camera_id']} rig={cand['rig_label']}",
                    f"uid={cand['candidate_uid']}",
                    f"score={cand['score']:.3f}  frames={cand['num_valid_frames']}",
                ],
                is_query=False,
                tracklet_uid=cand["candidate_uid"],
                track_json_path=track_json,
                video_path=video,
                frame_stride=stride,
            )
        )
    return specs


def render_montage(
    *,
    df: pd.DataFrame,
    result: RankingResult,
    run_dir: Path,
    montage_crops: int,
    montage_top_k: int,
    filters: Optional[dict] = None,
    crop_selection: Optional[str] = None,
) -> Optional[Path]:
    if filters is None or crop_selection is None:
        meta_filters, meta_selection = _load_filters_from_meta(run_dir)
        if filters is None:
            filters = meta_filters
        if crop_selection is None:
            crop_selection = meta_selection
    specs = _row_specs(df, result, montage_top_k)
    n_rows = len(specs)
    n_cols = max(1, montage_crops)
    width = _HEADER_W + n_cols * (_CELL_W + _PAD) + _PAD
    height = _PAD + n_rows * (_CELL_H + _PAD)
    canvas_bgr = np.full((height, width, 3), _BG, dtype=np.uint8)

    cache = VideoReaderCache(max_open=2)
    try:
        for r, spec in enumerate(specs):
            y0 = _PAD + r * (_CELL_H + _PAD)
            _draw_header(canvas_bgr, 0, y0, _CELL_H, spec)
            crops: list[np.ndarray] = []
            if spec.track_json_path and spec.video_path:
                try:
                    crops = _sample_crops_for_montage(
                        Path(spec.track_json_path),
                        Path(spec.video_path),
                        cache,
                        n_cols,
                        frame_stride=spec.frame_stride,
                        filters=filters,
                        crop_selection=crop_selection,
                    )
                except Exception as e:  # noqa: BLE001
                    log.warning("Montage crop sampling failed for %s: %s", spec.tracklet_uid, e)
            for c in range(n_cols):
                x0 = _HEADER_W + c * (_CELL_W + _PAD)
                cell_rgb = crops[c] if c < len(crops) else np.empty((0, 0, 3), dtype=np.uint8)
                cell = _letterbox(cell_rgb, _CELL_H, _CELL_W)
                canvas_bgr[y0:y0 + _CELL_H, x0:x0 + _CELL_W] = cv2.cvtColor(cell, cv2.COLOR_RGB2BGR)
            if spec.is_query:
                cv2.rectangle(
                    canvas_bgr,
                    (0, y0),
                    (width - 1, y0 + _CELL_H),
                    _QUERY_BORDER,
                    2,
                )
    finally:
        cache.close_all()

    out_dir = run_dir / "query"
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = result.query_uid.replace(":", "-")
    out_path = out_dir / f"{safe}__montage.jpg"
    cv2.imwrite(str(out_path), canvas_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return out_path
