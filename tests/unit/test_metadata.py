from pathlib import Path

import pytest

from mcta_stage1.metadata import (
    _clip_stem_from_file_name,
    load_recording_videos,
    load_session_cameras,
)


def _write_session_cameras(session_dir: Path, session_id: str) -> None:
    session_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / "session_cameras.csv").write_text(
        "session_id,camera_id,rig_label,deleted\n"
        f"{session_id},CAM_01,A,false\n"
        f"{session_id},CAM_02,B,false\n"
        f"{session_id},CAM_03,Z,true\n",
        encoding="utf-8",
    )


def _write_recording_videos(session_dir: Path, session_id: str, recording_id: str) -> None:
    (session_dir / "recording_videos.csv").write_text(
        "session_id,recording_id,camera_id,rig_label,file_name,deleted\n"
        f"{session_id},{recording_id},CAM_01,A,CamA-stem1.MP4,false\n"
        f"{session_id},{recording_id},CAM_02,B,CamB-stem2.MP4,false\n"
        f"{session_id},OTHER,CAM_01,A,CamA-other.MP4,false\n",
        encoding="utf-8",
    )


def test_clip_stem_parsing():
    assert _clip_stem_from_file_name("CamA-26-06-09_19.17.22-GX010215.MP4") == "26-06-09_19.17.22-GX010215"
    assert _clip_stem_from_file_name("foo.MP4") is None


def test_load_session_cameras(tmp_path):
    _write_session_cameras(tmp_path, "SES_X")
    cams = load_session_cameras(tmp_path, "SES_X")
    assert set(cams) == {"A", "B"}  # Z dropped via deleted=true
    assert cams["A"].camera_id == "CAM_01"


def test_load_session_cameras_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_session_cameras(tmp_path, "SES_X")


def test_load_recording_videos(tmp_path):
    session_id = "SES_X"
    recording_id = "REC_Y"
    _write_session_cameras(tmp_path, session_id)
    _write_recording_videos(tmp_path, session_id, recording_id)
    videos_dir = tmp_path / "raw"
    videos_dir.mkdir()
    (videos_dir / "CamA-stem1.MP4").write_bytes(b"")
    (videos_dir / "CamB-stem2.MP4").write_bytes(b"")

    out = load_recording_videos(tmp_path, session_id, recording_id, videos_dir)
    assert set(out) == {"A", "B"}
    assert "stem1" in out["A"]
    assert out["A"]["stem1"].path == videos_dir / "CamA-stem1.MP4"


def test_load_recording_videos_skips_missing_file(tmp_path):
    session_id = "SES_X"
    recording_id = "REC_Y"
    _write_session_cameras(tmp_path, session_id)
    _write_recording_videos(tmp_path, session_id, recording_id)
    videos_dir = tmp_path / "raw"
    videos_dir.mkdir()
    (videos_dir / "CamA-stem1.MP4").write_bytes(b"")

    out = load_recording_videos(tmp_path, session_id, recording_id, videos_dir)
    assert set(out) == {"A"}  # B was missing on disk
