"""Debug script: dump bbox-on-frame + extracted crop side-by-side for inspection.

Usage:
    python tools/debug_crops.py --run-dir <run_dir> --uids A:0 D:14 I:28 --num-frames 3
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from mcta_stage1.crop_sampler import _clamp_bbox, select_frame_positions
from mcta_stage1.tracklet_io import load_tracklet
from mcta_stage1.video_reader import VideoReaderCache


def _draw_panel(frame_rgb: np.ndarray, bbox_xyxy_int: tuple[int, int, int, int],
                header: str) -> np.ndarray:
    """Draw bbox + header on a copy of the frame (RGB in, BGR out for cv2.imwrite)."""
    img = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR).copy()
    x1, y1, x2, y2 = bbox_xyxy_int
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 4)
    cv2.putText(img, header, (20, 50), cv2.FONT_HERSHEY_SIMPLEX,
                1.2, (0, 255, 255), 3, cv2.LINE_AA)
    return img


def _read_frame_naive(video_path: Path, frame_idx: int) -> tuple[np.ndarray | None, int]:
    """The same logic as VideoReader.read_frame; returns (frame_rgb, actual_idx_estimate)."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 1.0
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_idx))
        ok, bgr = cap.read()
        if not ok or bgr is None:
            return None, -1
        msec = cap.get(cv2.CAP_PROP_POS_MSEC)
        # POS_MSEC after read = timestamp of next frame; subtract one frame period.
        actual = int(round(msec * fps / 1000.0)) - 1
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), actual
    finally:
        cap.release()


def _read_frame_sequential(video_path: Path, frame_idx: int) -> tuple[np.ndarray | None, int]:
    """Grab from start until we reach frame_idx. Slow but exact."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
        for _ in range(frame_idx):
            if not cap.grab():
                return None, -1
        ok, bgr = cap.read()
        if not ok or bgr is None:
            return None, -1
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), frame_idx
    finally:
        cap.release()


def _save_panels(out_dir: Path, base: str,
                 full_panel_bgr: np.ndarray, crop_rgb: np.ndarray) -> None:
    full_h, full_w = full_panel_bgr.shape[:2]
    scale = 720 / full_h
    thumb = cv2.resize(full_panel_bgr, (int(full_w * scale), 720))
    cv2.imwrite(str(out_dir / f"{base}__full.jpg"), thumb,
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    crop_bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(out_dir / f"{base}__crop.png"), crop_bgr)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--uids", nargs="+", required=True,
                   help="Tracklet UIDs to debug, e.g. A:0 D:14")
    p.add_argument("--num-frames", type=int, default=3)
    p.add_argument("--out-subdir", type=str, default="debug")
    args = p.parse_args()

    df = pd.read_parquet(args.run_dir / "tracklets.parquet")
    df_idx = df.set_index("tracklet_uid")
    out_dir = args.run_dir / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    cache = VideoReaderCache(max_open=2)
    try:
        for uid in args.uids:
            if uid not in df_idx.index:
                print(f"[WARN] uid not found: {uid}")
                continue
            row = df_idx.loc[uid]
            track_json = Path(row["track_json_path"])
            video_path = Path(row["video_path"])
            tracklet = load_tracklet(track_json)
            reader = cache.get(video_path)
            if tracklet.total_frames > 0 and reader.total_frames > 0:
                stride = max(1, int(round(reader.total_frames / tracklet.total_frames)))
            else:
                stride = 1
            vw = int(reader._ensure_open().get(cv2.CAP_PROP_FRAME_WIDTH))
            vh = int(reader._ensure_open().get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(
                f"\n=== {uid} ===\n"
                f"  rig={row['rig_label']} camera={row['camera_id']}\n"
                f"  video={video_path.name}\n"
                f"  json_img_shape=(w={tracklet.img_w}, h={tracklet.img_h})\n"
                f"  actual_video=(w={vw}, h={vh}) total_frames={reader.total_frames}\n"
                f"  frame_stride={stride}\n"
                f"  num_valid={tracklet.num_valid_frames} "
                f"first={tracklet.first_frame} last={tracklet.last_frame}\n"
                f"  first_bbox_xyxy={tracklet.bboxes_xyxy[0].tolist() if tracklet.num_valid_frames else None}\n"
                f"  mean_bbox_area={tracklet.mean_bbox_area:.1f}"
            )

            positions = select_frame_positions(tracklet.num_valid_frames, args.num_frames)
            safe_uid = uid.replace(":", "-")
            for ord_idx, pos in enumerate(positions):
                json_frame_idx = int(tracklet.valid_frame_indices[pos])
                frame_idx = json_frame_idx * stride
                bbox = tracklet.bboxes_xyxy[pos]
                clamped = _clamp_bbox(bbox, tracklet.img_w, tracklet.img_h)
                x1, y1, x2, y2 = clamped
                xv1 = max(0, min(vw - 1, x1))
                yv1 = max(0, min(vh - 1, y1))
                xv2 = max(0, min(vw, x2))
                yv2 = max(0, min(vh, y2))

                naive_frame, naive_actual = _read_frame_naive(video_path, frame_idx)
                seq_frame, _ = _read_frame_sequential(video_path, frame_idx)
                drift = (naive_actual - frame_idx) if naive_actual >= 0 else None

                if naive_frame is not None:
                    header = (f"NAIVE {uid} json={json_frame_idx} x{stride}=video={frame_idx} "
                              f"got~{naive_actual} drift={drift}")
                    panel = _draw_panel(naive_frame, (xv1, yv1, xv2, yv2), header)
                    crop = naive_frame[yv1:yv2, xv1:xv2].copy() \
                        if (xv2 > xv1 and yv2 > yv1) else np.zeros((1, 1, 3), dtype=np.uint8)
                    _save_panels(out_dir, f"{safe_uid}__pos{ord_idx}_j{json_frame_idx}_v{frame_idx}__naive",
                                 panel, crop)
                if seq_frame is not None:
                    header = f"SEQ   {uid} json={json_frame_idx} x{stride}=video={frame_idx} (exact)"
                    panel = _draw_panel(seq_frame, (xv1, yv1, xv2, yv2), header)
                    crop = seq_frame[yv1:yv2, xv1:xv2].copy() \
                        if (xv2 > xv1 and yv2 > yv1) else np.zeros((1, 1, 3), dtype=np.uint8)
                    _save_panels(out_dir, f"{safe_uid}__pos{ord_idx}_j{json_frame_idx}_v{frame_idx}__seq",
                                 panel, crop)
                print(f"  json={json_frame_idx} video={frame_idx}: naive_actual~{naive_actual} drift={drift}")
    finally:
        cache.close_all()

    print(f"\nDebug outputs in: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
