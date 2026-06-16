"""Run configuration dataclasses for Stage 1."""
from __future__ import annotations

import datetime as _dt
import json
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class EmbedConfig:
    """Configuration for the `embed` subcommand."""

    session_dir: Path
    recording_id: str
    videos_dir: Path
    output_dir: Path
    backbone: str = "osnet_x1_0"
    reid_weights: str = "msmt17"
    device: str = "cpu"
    num_crops: int = 16
    min_track_length: int = 30
    min_bbox_area: float = 1500.0
    min_conf: float = 0.4
    aggregator: str = "mean"
    save_crops: bool = False
    detection_stride: int = 0
    edge_margin_px: int = 12
    min_frame_conf: float = 0.5
    min_aspect: float = 1.5
    max_aspect: float = 4.0
    area_outlier_lo: float = 0.5
    area_outlier_hi: float = 2.0
    crop_selection: str = "quality"
    verbose: bool = False

    @property
    def session_id(self) -> str:
        return self.session_dir.name


@dataclass(frozen=True)
class RankConfig:
    """Configuration for the `rank` subcommand."""

    run_dir: Path
    queries: tuple[str, ...] = ()
    query_all: bool = False
    top_k: int = 10
    same_camera: str = "exclude"
    montage: bool = True
    montage_crops: int = 4
    montage_top_k: int = 5
    videos_dir: Optional[Path] = None
    verbose: bool = False


def make_run_id() -> str:
    """`YYYYMMDD_HHMMSS` UTC timestamp used as a per-run directory name."""
    return _dt.datetime.utcnow().strftime("%Y%m%d_%H%M%S")


def resolve_output_dir(base: Path, session_id: str, recording_id: str, run_id: str) -> Path:
    return base / session_id / recording_id / run_id


def _git_commit() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        )
        return out.strip() or None
    except Exception:
        return None


def write_run_config(cfg: EmbedConfig, run_dir: Path, run_id: str) -> Path:
    """Freeze the run config + git commit to `run_config.json`."""
    payload = {
        "schema_version": 1,
        "stage": "stage1_embed",
        "run_id": run_id,
        "git_commit": _git_commit(),
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()},
    }
    path = run_dir / "run_config.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
