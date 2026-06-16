"""End-to-end Stage 1 embedding pipeline."""
from __future__ import annotations

import importlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd

from mcta_stage1.aggregator import aggregate
from mcta_stage1.config import EmbedConfig, make_run_id, resolve_output_dir, write_run_config
from mcta_stage1.crop_sampler import sample_crops
from mcta_stage1.embedding.base import EmbeddingBackbone, get_backbone
from mcta_stage1.metadata import (
    CameraInfo,
    VideoEntry,
    load_recording_videos,
    load_session_cameras,
)
from mcta_stage1.tracklet_io import TrackletRaw, load_tracklet, parse_track_filename
from mcta_stage1.video_reader import VideoReaderCache

log = logging.getLogger(__name__)

_PARQUET_COLUMNS = [
    "tracklet_uid", "session_id", "recording_id", "camera_id", "rig_label",
    "clip_stem", "video_path", "track_json_path", "fps", "img_w", "img_h",
    "first_frame", "last_frame", "num_valid_frames", "mean_bbox_area",
    "mean_conf", "frame_stride", "valid", "invalid_reason", "num_crops_used",
]


@dataclass
class _Row:
    tracklet_uid: str
    session_id: str
    recording_id: str
    camera_id: str
    rig_label: str
    clip_stem: str
    video_path: Optional[str]
    track_json_path: str
    fps: float
    img_w: int
    img_h: int
    first_frame: int
    last_frame: int
    num_valid_frames: int
    mean_bbox_area: float
    mean_conf: float
    frame_stride: int
    valid: bool
    invalid_reason: Optional[str]
    num_crops_used: int = 0


def _setup_logging(run_dir: Path, verbose: bool) -> None:
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    level = logging.DEBUG if verbose else logging.INFO
    root = logging.getLogger("mcta_stage1")
    root.setLevel(level)
    for h in list(root.handlers):
        root.removeHandler(h)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    fh = logging.FileHandler(run_dir / "logs" / "run.log", encoding="utf-8")
    fh.setFormatter(fmt)
    root.addHandler(fh)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    root.addHandler(sh)


def _load_backbone(name: str, device: str, reid_weights: str = "msmt17") -> EmbeddingBackbone:
    # Lazy-load optional backbones so `dummy` works without torch installed.
    if name in ("osnet_x1_0", "osnet"):
        importlib.import_module("mcta_stage1.embedding.torchreid_osnet")
        return get_backbone(name, device=device, weights=reid_weights)
    return get_backbone(name)


def _discover_tracklets(
    cfg: EmbedConfig,
    cameras: dict[str, CameraInfo],
    videos: dict[str, dict[str, VideoEntry]],
) -> list[tuple[TrackletRaw, Optional[VideoEntry], CameraInfo]]:
    tracks_dir = cfg.session_dir / cfg.recording_id / "tracking_json" / "tracks"
    if not tracks_dir.exists():
        raise FileNotFoundError(f"Tracking dir not found: {tracks_dir}")
    out: list[tuple[TrackletRaw, Optional[VideoEntry], CameraInfo]] = []
    for json_path in sorted(tracks_dir.glob("*.json")):
        parsed = parse_track_filename(json_path.name)
        if parsed is None:
            log.warning("Skipping unrecognized tracklet filename: %s", json_path.name)
            continue
        cam = cameras.get(parsed.rig_label)
        if cam is None:
            log.warning("No camera for rig %s; skipping %s", parsed.rig_label, json_path.name)
            continue
        try:
            tracklet = load_tracklet(
                json_path,
                edge_margin_px=cfg.edge_margin_px,
                min_frame_conf=cfg.min_frame_conf,
                min_aspect=cfg.min_aspect,
                max_aspect=cfg.max_aspect,
                area_outlier_lo=cfg.area_outlier_lo,
                area_outlier_hi=cfg.area_outlier_hi,
            )
        except Exception as e:  # noqa: BLE001
            log.error("Failed to load %s: %s", json_path, e)
            continue
        video = videos.get(parsed.rig_label, {}).get(parsed.clip_stem)
        out.append((tracklet, video, cam))
    return out


def _validity(t: TrackletRaw, video: Optional[VideoEntry], cfg: EmbedConfig) -> Optional[str]:
    if video is None:
        return "video_missing"
    if t.num_valid_frames < cfg.min_track_length:
        return "short_track"
    if t.mean_bbox_area < cfg.min_bbox_area:
        return "small_bbox"
    if t.mean_conf < cfg.min_conf:
        return "low_conf"
    return None


def _save_crop_to_disk(run_dir: Path, uid: str, frame_idx: int, image_rgb: np.ndarray) -> None:
    out_dir = run_dir / "crops" / uid
    out_dir.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(out_dir / f"{frame_idx:06d}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])


def _min_crops_threshold(num_crops: int) -> int:
    return max(4, num_crops // 4)


def _make_row(
    tracklet: TrackletRaw,
    cam: CameraInfo,
    video: Optional[VideoEntry],
    cfg: EmbedConfig,
    invalid_reason: Optional[str],
    frame_stride: int,
) -> _Row:
    uid = f"{tracklet.rig_label}:{tracklet.track_index}"
    return _Row(
        tracklet_uid=uid,
        session_id=cfg.session_id,
        recording_id=cfg.recording_id,
        camera_id=cam.camera_id,
        rig_label=tracklet.rig_label,
        clip_stem=tracklet.clip_stem,
        video_path=str(video.path) if video else None,
        track_json_path=str(tracklet.json_path),
        fps=tracklet.fps,
        img_w=tracklet.img_w,
        img_h=tracklet.img_h,
        first_frame=tracklet.first_frame,
        last_frame=tracklet.last_frame,
        num_valid_frames=tracklet.num_valid_frames,
        mean_bbox_area=tracklet.mean_bbox_area,
        mean_conf=tracklet.mean_conf,
        frame_stride=frame_stride,
        valid=invalid_reason is None,
        invalid_reason=invalid_reason,
    )


def resolve_strides_per_video(
    items: list[tuple[TrackletRaw, Optional[VideoEntry], CameraInfo]],
    cache: VideoReaderCache,
    override: int,
    tol: float = 0.05,
) -> dict[Path, int]:
    """Map each video_path -> detection_stride.

    For each unique video, computes ratio = video_total_frames / tracklet.total_frames
    for each of its tracklets, takes the most common rounded integer, and warns
    on inconsistency. `override > 0` forces that value (warning on mismatch).
    """
    from collections import Counter

    by_video: dict[Path, list[TrackletRaw]] = {}
    for tracklet, video, _ in items:
        if video is None:
            continue
        by_video.setdefault(video.path, []).append(tracklet)

    result: dict[Path, int] = {}
    for vp, ts in by_video.items():
        reader = cache.get(vp)
        total = reader.total_frames
        if total <= 0:
            log.warning("Video %s reports 0 frames; using stride=1", vp.name)
            result[vp] = override if override > 0 else 1
            continue
        candidates: list[int] = []
        for t in ts:
            if t.total_frames <= 0:
                continue
            ratio = total / t.total_frames
            cand = max(1, int(round(ratio)))
            err = abs(ratio - cand) / cand
            if err > tol:
                log.warning(
                    "%s %s:%d ratio %.4f far from int %d (err=%.3f)",
                    vp.name, t.rig_label, t.track_index, ratio, cand, err,
                )
            candidates.append(cand)
        auto = Counter(candidates).most_common(1)[0][0] if candidates else 1
        if override > 0:
            if override != auto:
                log.warning(
                    "%s: override stride=%d != auto-detected stride=%d",
                    vp.name, override, auto,
                )
            stride = override
        else:
            stride = auto
        log.info(
            "%s: detection_stride=%d (video_frames=%d, json_arr_len~%d)",
            vp.name, stride, total, ts[0].total_frames,
        )
        result[vp] = stride
    return result


def run_embed(cfg: EmbedConfig) -> Path:
    """Execute the `embed` subcommand. Returns the run directory path."""
    run_id = make_run_id()
    run_dir = resolve_output_dir(cfg.output_dir, cfg.session_id, cfg.recording_id, run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    _setup_logging(run_dir, cfg.verbose)
    write_run_config(cfg, run_dir, run_id)

    log.info("Stage 1 embed run %s -> %s", run_id, run_dir)
    cameras = load_session_cameras(cfg.session_dir, cfg.session_id)
    videos = load_recording_videos(
        cfg.session_dir, cfg.session_id, cfg.recording_id, cfg.videos_dir
    )
    log.info("Loaded %d cameras, %d rigs with videos", len(cameras), len(videos))

    items = _discover_tracklets(cfg, cameras, videos)
    log.info("Discovered %d tracklet files", len(items))

    backbone = _load_backbone(cfg.backbone, cfg.device, cfg.reid_weights)
    log.info(
        "Backbone=%s dim=%d device=%s weights=%s",
        backbone.id, backbone.embedding_dim, cfg.device, cfg.reid_weights,
    )

    cache = VideoReaderCache(max_open=2)
    rows: list[_Row] = []
    vectors: list[np.ndarray] = []
    uids: list[str] = []
    drop_totals: dict[str, int] = {"low_conf": 0, "edge": 0, "aspect": 0, "area_outlier": 0}
    min_crop_area = cfg.min_bbox_area / 4.0
    strides = resolve_strides_per_video(items, cache, cfg.detection_stride)

    try:
        for tracklet, video, cam in items:
            for k, v in tracklet.drop_counts.items():
                drop_totals[k] = drop_totals.get(k, 0) + int(v)
            reason = _validity(tracklet, video, cfg)
            stride = strides.get(video.path, 1) if video is not None else 1
            row = _make_row(tracklet, cam, video, cfg, reason, stride)
            if reason is not None:
                rows.append(row)
                continue
            assert video is not None
            try:
                samples = sample_crops(
                    tracklet_uid=row.tracklet_uid,
                    tracklet=tracklet,
                    video_path=video.path,
                    cache=cache,
                    num_crops=cfg.num_crops,
                    min_crop_area=min_crop_area,
                    frame_stride=stride,
                    selection=cfg.crop_selection,
                )
            except Exception as e:  # noqa: BLE001
                log.error("Crop sampling failed for %s: %s", row.tracklet_uid, e)
                row.valid = False
                row.invalid_reason = "crop_sampling_error"
                rows.append(row)
                continue
            if len(samples) < _min_crops_threshold(cfg.num_crops):
                row.valid = False
                row.invalid_reason = "too_few_crops"
                row.num_crops_used = len(samples)
                rows.append(row)
                continue
            crop_vecs = backbone.embed([s.image for s in samples])
            tracklet_vec = aggregate(crop_vecs, method=cfg.aggregator)
            row.num_crops_used = len(samples)
            rows.append(row)
            vectors.append(tracklet_vec)
            uids.append(row.tracklet_uid)
            if cfg.save_crops:
                for s in samples:
                    _save_crop_to_disk(run_dir, row.tracklet_uid, s.frame_idx, s.image)
    finally:
        cache.close_all()

    df = pd.DataFrame([row.__dict__ for row in rows], columns=_PARQUET_COLUMNS)
    parquet_path = run_dir / "tracklets.parquet"
    df.to_parquet(parquet_path, index=False)

    if vectors:
        stacked = np.stack(vectors, axis=0).astype(np.float32)
    else:
        stacked = np.zeros((0, backbone.embedding_dim), dtype=np.float32)
    np.savez(
        run_dir / "embeddings.npz",
        ids=np.array(uids, dtype=object),
        vectors=stacked,
    )

    meta = {
        "schema_version": 1,
        "backbone": backbone.id,
        "reid_weights": cfg.reid_weights,
        "embedding_dim": int(backbone.embedding_dim),
        "aggregator": cfg.aggregator,
        "normalization": "l2",
        "num_crops_param": cfg.num_crops,
        "num_tracklets_total": int(len(rows)),
        "num_tracklets_valid": int(sum(1 for r in rows if r.valid)),
        "num_tracklets_embedded": int(len(uids)),
        "frame_strides_per_video": {p.name: int(s) for p, s in strides.items()},
        "filters": {
            "edge_margin_px": cfg.edge_margin_px,
            "min_frame_conf": cfg.min_frame_conf,
            "min_aspect": cfg.min_aspect,
            "max_aspect": cfg.max_aspect,
            "area_outlier_lo": cfg.area_outlier_lo,
            "area_outlier_hi": cfg.area_outlier_hi,
            "crop_selection": cfg.crop_selection,
        },
        "drop_counts_total": drop_totals,
    }
    (run_dir / "embeddings_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    log.info(
        "Done: %d total, %d valid, %d embedded -> %s",
        meta["num_tracklets_total"],
        meta["num_tracklets_valid"],
        meta["num_tracklets_embedded"],
        run_dir,
    )
    log.info(
        "Frame drops totals: low_conf=%d edge=%d aspect=%d area_outlier=%d",
        drop_totals.get("low_conf", 0),
        drop_totals.get("edge", 0),
        drop_totals.get("aspect", 0),
        drop_totals.get("area_outlier", 0),
    )
    return run_dir
