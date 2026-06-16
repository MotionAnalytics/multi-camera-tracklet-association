"""argparse entry point for `mcta-stage1`."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from mcta_stage1.aggregator import AGGREGATORS
from mcta_stage1.config import EmbedConfig, RankConfig

_DEFAULT_OUTPUT_ROOT = Path.home() / "Documents" / "mcta_stage1_outputs"
_DEFAULT_SESSION_DIR = Path(r"C:\Users\nevo\Downloads\SES_20260609_131718_125")
_DEFAULT_RECORDING_ID = "REC_20260609_131725_269"
_DEFAULT_VIDEOS_DIR = Path(r"C:\Users\nevo\Downloads\raw_videos")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mcta-stage1")
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("embed", help="Extract tracklet-level embeddings for one recording")
    e.add_argument("--session-dir", type=Path, default=_DEFAULT_SESSION_DIR)
    e.add_argument("--recording-id", type=str, default=_DEFAULT_RECORDING_ID)
    e.add_argument("--videos-dir", type=Path, default=_DEFAULT_VIDEOS_DIR)
    e.add_argument("--output-dir", type=Path, default=_DEFAULT_OUTPUT_ROOT)
    e.add_argument("--backbone", choices=["osnet_x1_0", "osnet", "dummy"], default="osnet_x1_0")
    e.add_argument("--reid-weights", type=str, default="msmt17",
                   help="ReID weights: 'msmt17' (default, HF mirror), 'imagenet' (backbone init), or a path to a .pth/.pth.tar file.")
    e.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    e.add_argument("--num-crops", type=int, default=16)
    e.add_argument("--min-track-length", type=int, default=30)
    e.add_argument("--min-bbox-area", type=float, default=1500.0)
    e.add_argument("--min-conf", type=float, default=0.4)
    e.add_argument("--aggregator", choices=list(AGGREGATORS), default="mean")
    e.add_argument("--detection-stride", type=int, default=0,
                   help="JSON-frame -> video-frame stride. 0 = auto-detect per video.")
    e.add_argument("--edge-margin-px", type=int, default=12,
                   help="Drop frames whose bbox is within N px of any image edge. 0 = no filter.")
    e.add_argument("--min-frame-conf", type=float, default=0.5,
                   help="Drop frames whose detection confidence is below this threshold. 0 = no filter.")
    e.add_argument("--min-aspect", type=float, default=1.5,
                   help="Drop frames whose bbox aspect (h/w) is below this. 0 = no min.")
    e.add_argument("--max-aspect", type=float, default=4.0,
                   help="Drop frames whose bbox aspect (h/w) is above this. 0 = no max.")
    e.add_argument("--area-outlier-lo", type=float, default=0.5,
                   help="Drop frames whose bbox area < lo * median(area) of the tracklet. 0 = no filter.")
    e.add_argument("--area-outlier-hi", type=float, default=2.0,
                   help="Drop frames whose bbox area > hi * median(area) of the tracklet. 0 = no filter.")
    e.add_argument("--crop-selection", choices=["quality", "uniform"], default="quality",
                   help="How to pick which surviving frames become embedding crops.")
    crops_grp = e.add_mutually_exclusive_group()
    crops_grp.add_argument("--save-crops", dest="save_crops", action="store_true")
    crops_grp.add_argument("--no-save-crops", dest="save_crops", action="store_false")
    e.set_defaults(save_crops=False)
    e.add_argument("--verbose", action="store_true")

    r = sub.add_parser("rank", help="Rank candidate matches for one or more query tracklets")
    r.add_argument("--run-dir", type=Path, required=True)
    r.add_argument("--query", action="append", default=[])
    r.add_argument("--query-all", action="store_true")
    r.add_argument("--top-k", type=int, default=10)
    r.add_argument("--same-camera", choices=["exclude"], default="exclude")
    mont_grp = r.add_mutually_exclusive_group()
    mont_grp.add_argument("--montage", dest="montage", action="store_true")
    mont_grp.add_argument("--no-montage", dest="montage", action="store_false")
    r.set_defaults(montage=True)
    r.add_argument("--montage-crops", type=int, default=4)
    r.add_argument("--montage-top-k", type=int, default=5)
    r.add_argument("--videos-dir", type=Path, default=None,
                   help="Override videos dir (default: read from run_config.json)")
    r.add_argument("--verbose", action="store_true")
    return p


def _cmd_embed(args: argparse.Namespace) -> int:
    cfg = EmbedConfig(
        session_dir=args.session_dir,
        recording_id=args.recording_id,
        videos_dir=args.videos_dir,
        output_dir=args.output_dir,
        backbone=args.backbone,
        reid_weights=args.reid_weights,
        device=args.device,
        num_crops=args.num_crops,
        min_track_length=args.min_track_length,
        min_bbox_area=args.min_bbox_area,
        min_conf=args.min_conf,
        aggregator=args.aggregator,
        save_crops=args.save_crops,
        detection_stride=args.detection_stride,
        edge_margin_px=args.edge_margin_px,
        min_frame_conf=args.min_frame_conf,
        min_aspect=args.min_aspect,
        max_aspect=args.max_aspect,
        area_outlier_lo=args.area_outlier_lo,
        area_outlier_hi=args.area_outlier_hi,
        crop_selection=args.crop_selection,
        verbose=args.verbose,
    )
    from mcta_stage1.pipeline import run_embed

    run_dir = run_embed(cfg)
    print(str(run_dir))
    return 0


def _cmd_rank(args: argparse.Namespace) -> int:
    from mcta_stage1.ranker import run_rank
    from mcta_stage1.visualize import render_montage

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    results = run_rank(
        run_dir=args.run_dir,
        queries=list(args.query),
        query_all=args.query_all,
        top_k=args.top_k,
        same_camera=args.same_camera,
    )
    if args.montage and results:
        df = pd.read_parquet(args.run_dir / "tracklets.parquet")
        for res in results:
            try:
                render_montage(
                    df=df,
                    result=res,
                    run_dir=args.run_dir,
                    montage_crops=args.montage_crops,
                    montage_top_k=args.montage_top_k,
                )
            except Exception as e:  # noqa: BLE001
                logging.getLogger(__name__).warning(
                    "Montage failed for %s: %s", res.query_uid, e
                )
    for res in results:
        print(f"{res.query_uid}: {len(res.rows)} candidates")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.cmd == "embed":
        return _cmd_embed(args)
    if args.cmd == "rank":
        return _cmd_rank(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
