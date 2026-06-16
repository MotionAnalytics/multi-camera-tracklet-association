"""Session/recording CSV loaders and rig <-> camera/video resolution.

Field names mirror the golden-dataset-tool schemas
(`session_cameras.csv`, `recording_videos.csv`) so a thin adapter can later
delegate to that package without changes elsewhere.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

log = logging.getLogger(__name__)

_SESSION_CAMERAS_COLUMNS = {"session_id", "camera_id", "rig_label"}
_RECORDING_VIDEOS_COLUMNS = {
    "session_id",
    "recording_id",
    "camera_id",
    "rig_label",
    "file_name",
}


@dataclass(frozen=True)
class CameraInfo:
    rig_label: str
    camera_id: str


@dataclass(frozen=True)
class VideoEntry:
    rig_label: str
    camera_id: str
    clip_stem: str  # e.g. "26-06-09_19.17.22-GX010215"
    file_name: str  # e.g. "CamA-26-06-09_19.17.22-GX010215.MP4"
    path: Path  # absolute path under videos_dir


def _read_csv(path: Path, required: set[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required metadata CSV not found: {path}")
    df = pd.read_csv(path)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"{path.name} missing required columns: {sorted(missing)} "
            f"(found: {sorted(df.columns)})"
        )
    if "deleted" in df.columns:
        df = df[~df["deleted"].astype(str).str.lower().isin({"true", "1"})].copy()
    return df


def load_session_cameras(session_dir: Path, session_id: str) -> dict[str, CameraInfo]:
    """Return `rig_label -> CameraInfo` for the given session."""
    df = _read_csv(session_dir / "session_cameras.csv", _SESSION_CAMERAS_COLUMNS)
    df = df[df["session_id"] == session_id]
    if df.empty:
        raise ValueError(f"session_cameras.csv has no rows for session {session_id!r}")
    out: dict[str, CameraInfo] = {}
    for _, row in df.iterrows():
        rig = str(row["rig_label"]).strip()
        out[rig] = CameraInfo(rig_label=rig, camera_id=str(row["camera_id"]).strip())
    return out


def _clip_stem_from_file_name(file_name: str) -> Optional[str]:
    """`CamA-26-06-09_19.17.22-GX010215.MP4` -> `26-06-09_19.17.22-GX010215`."""
    stem = Path(file_name).stem
    if not stem.startswith("Cam") or len(stem) < 5 or stem[4] != "-":
        return None
    return stem[5:]


def load_recording_videos(
    session_dir: Path,
    session_id: str,
    recording_id: str,
    videos_dir: Path,
) -> dict[str, dict[str, VideoEntry]]:
    """Return `rig_label -> {clip_stem -> VideoEntry}` for the given recording.

    Resolves each `file_name` against `videos_dir`. Missing files are dropped
    with a warning so the pipeline can still process the rigs whose videos
    exist.
    """
    df = _read_csv(session_dir / "recording_videos.csv", _RECORDING_VIDEOS_COLUMNS)
    df = df[(df["session_id"] == session_id) & (df["recording_id"] == recording_id)]
    if df.empty:
        raise ValueError(
            f"recording_videos.csv has no rows for session={session_id!r} "
            f"recording={recording_id!r}"
        )
    out: dict[str, dict[str, VideoEntry]] = {}
    for _, row in df.iterrows():
        rig = str(row["rig_label"]).strip()
        camera_id = str(row["camera_id"]).strip()
        file_name = str(row["file_name"]).strip()
        clip_stem = _clip_stem_from_file_name(file_name)
        if clip_stem is None:
            log.warning("Cannot parse clip_stem from file_name=%r; skipping", file_name)
            continue
        path = videos_dir / file_name
        if not path.exists():
            log.warning("Video file missing on disk: %s (skipping)", path)
            continue
        out.setdefault(rig, {})[clip_stem] = VideoEntry(
            rig_label=rig,
            camera_id=camera_id,
            clip_stem=clip_stem,
            file_name=file_name,
            path=path,
        )
    return out
