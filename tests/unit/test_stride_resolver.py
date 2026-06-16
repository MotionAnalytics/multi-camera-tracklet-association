from pathlib import Path

import numpy as np

from mcta_stage1.metadata import CameraInfo, VideoEntry
from mcta_stage1.pipeline import resolve_strides_per_video
from mcta_stage1.tracklet_io import TrackletRaw


class _StubReader:
    def __init__(self, total: int):
        self.total_frames = total


class _StubCache:
    def __init__(self, totals: dict[Path, int]):
        self._totals = totals

    def get(self, path: Path) -> _StubReader:
        return _StubReader(self._totals[path])


def _trk(rig: str, idx: int, json_path: Path, total: int) -> TrackletRaw:
    return TrackletRaw(
        rig_label=rig,
        clip_stem="stem",
        track_index=idx,
        json_path=json_path,
        fps=60.0,
        img_w=1920,
        img_h=1080,
        total_frames=total,
        first_frame=0,
        last_frame=total - 1,
        valid_frame_indices=np.arange(total, dtype=np.int64),
        bboxes_xyxy=np.zeros((total, 4), dtype=np.float32),
        confidences=np.full((total,), 0.9, dtype=np.float32),
    )


def _video(rig: str, path: Path) -> VideoEntry:
    return VideoEntry(rig_label=rig, camera_id=f"CAM_{rig}",
                      clip_stem="stem", file_name=path.name, path=path)


def _cam(rig: str) -> CameraInfo:
    return CameraInfo(rig_label=rig, camera_id=f"CAM_{rig}")


def test_resolve_stride_auto_three_times():
    vp_a = Path("/fake/A.mp4")
    vp_b = Path("/fake/B.mp4")
    items = [
        (_trk("A", 0, Path("/A0.json"), 4965), _video("A", vp_a), _cam("A")),
        (_trk("A", 1, Path("/A1.json"), 4965), _video("A", vp_a), _cam("A")),
        (_trk("B", 0, Path("/B0.json"), 4950), _video("B", vp_b), _cam("B")),
    ]
    cache = _StubCache({vp_a: 14896, vp_b: 14850})
    out = resolve_strides_per_video(items, cache, override=0)
    assert out == {vp_a: 3, vp_b: 3}


def test_resolve_stride_override_wins():
    vp = Path("/fake/A.mp4")
    items = [
        (_trk("A", 0, Path("/A0.json"), 4965), _video("A", vp), _cam("A")),
    ]
    cache = _StubCache({vp: 14896})
    out = resolve_strides_per_video(items, cache, override=2)
    assert out == {vp: 2}


def test_resolve_stride_skips_videoless_items():
    vp = Path("/fake/A.mp4")
    items = [
        (_trk("A", 0, Path("/A0.json"), 4965), _video("A", vp), _cam("A")),
        (_trk("Z", 0, Path("/Z0.json"), 100), None, _cam("Z")),
    ]
    cache = _StubCache({vp: 14896})
    out = resolve_strides_per_video(items, cache, override=0)
    assert out == {vp: 3}


def test_resolve_stride_stride_one_when_equal():
    vp = Path("/fake/A.mp4")
    items = [
        (_trk("A", 0, Path("/A0.json"), 1000), _video("A", vp), _cam("A")),
    ]
    cache = _StubCache({vp: 1000})
    out = resolve_strides_per_video(items, cache, override=0)
    assert out == {vp: 1}
