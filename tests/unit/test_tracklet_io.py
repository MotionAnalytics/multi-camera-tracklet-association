import json
from pathlib import Path

import pytest

from mcta_stage1.tracklet_io import load_tracklet, parse_track_filename


def _make_box_json(
    total: int,
    valid_indices: list[int],
    bbox_per_frame: dict[int, list[float]] | None = None,
    conf_per_frame: dict[int, float] | None = None,
) -> dict:
    """Synthesize a tracklet JSON. Per-frame overrides for bbox and confidence."""
    bbox_per_frame = bbox_per_frame or {}
    conf_per_frame = conf_per_frame or {}
    rows = []
    for i in range(total):
        if i in valid_indices:
            bbox = bbox_per_frame.get(i, [10.0, 20.0, 110.0, 220.0])
            conf = conf_per_frame.get(i, 0.95)
            rows.append([[*bbox, conf]])
        else:
            rows.append([[float("nan")] * 5])
    return {
        "Box": {
            "data": {"__type__": "ndarray", "data": rows},
            "channel_names": ["x1", "y1", "x2", "y2", "conf"],
            "fps": 59.94,
            "img_shape": {"__type__": "tuple", "data": [1920, 1080]},
            "metadata": {
            "first detection": min(valid_indices) if valid_indices else 0,
            "last detection": max(valid_indices) if valid_indices else 0,
        },
        }
    }


def test_parse_track_filename():
    p = parse_track_filename("CamA-26-06-09_19.17.22-GX010215-track_42.json")
    assert p is not None and p.rig_label == "A" and p.clip_stem == "26-06-09_19.17.22-GX010215" and p.track_index == 42
    assert parse_track_filename("nope.json") is None


def test_load_tracklet_basic(tmp_path):
    payload = _make_box_json(total=10, valid_indices=[2, 3, 5, 7])
    path = tmp_path / "CamA-stem-track_3.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    t = load_tracklet(path)
    assert t.rig_label == "A"
    assert t.clip_stem == "stem"
    assert t.track_index == 3
    assert t.img_w == 1920
    assert t.img_h == 1080
    assert t.num_valid_frames == 4
    assert t.first_frame == 2
    assert t.last_frame == 7
    assert t.bboxes_xyxy.shape == (4, 4)
    assert t.confidences.shape == (4,)
    assert abs(t.mean_conf - 0.95) < 1e-5
    assert abs(t.mean_bbox_area - (100.0 * 200.0)) < 1e-5


def test_load_tracklet_all_nan(tmp_path):
    payload = _make_box_json(total=5, valid_indices=[])
    # synthesize valid_indices=[] manually since min/max would fail
    payload["Box"]["metadata"] = {"first detection": 0, "last detection": 0}
    path = tmp_path / "CamB-stem-track_0.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    t = load_tracklet(path)
    assert t.num_valid_frames == 0
    assert t.first_frame == -1
    assert t.last_frame == -1


def test_load_tracklet_bad_name(tmp_path):
    path = tmp_path / "bogus.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        load_tracklet(path)


def test_edge_margin_drops_boundary_frames(tmp_path):
    # img is 1920x1080; build 6 frames, edges at start and end + 1 grazing-right mid.
    bboxes = {
        0: [0.0, 500.0, 80.0, 800.0],         # x1 == 0 -> dropped
        1: [1.0, 500.0, 80.0, 800.0],         # x1 within margin -> dropped
        2: [500.0, 500.0, 600.0, 800.0],      # interior -> kept
        3: [1800.0, 500.0, 1919.5, 800.0],    # x2 ~ W -> dropped
        4: [500.0, 500.0, 600.0, 800.0],      # interior -> kept
        5: [500.0, 1078.0, 600.0, 1079.5],    # y2 ~ H -> dropped
    }
    payload = _make_box_json(total=6, valid_indices=list(range(6)), bbox_per_frame=bboxes)
    path = tmp_path / "CamA-stem-track_9.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    t_unfiltered = load_tracklet(path, edge_margin_px=0)
    assert t_unfiltered.num_valid_frames == 6
    assert t_unfiltered.first_frame == 0 and t_unfiltered.last_frame == 5

    t = load_tracklet(path, edge_margin_px=2)
    assert t.num_valid_frames == 2
    assert t.valid_frame_indices.tolist() == [2, 4]
    assert t.first_frame == 2 and t.last_frame == 4
    assert t.bboxes_xyxy.shape == (2, 4)


def test_edge_margin_zero_is_passthrough(tmp_path):
    payload = _make_box_json(total=4, valid_indices=[0, 1, 2, 3])
    path = tmp_path / "CamA-stem-track_0.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert load_tracklet(path, edge_margin_px=0).num_valid_frames == 4
    # default bbox [10,20,110,220] is well inside 1920x1080 -> 2-px margin keeps all.
    assert load_tracklet(path, edge_margin_px=2).num_valid_frames == 4


def test_edge_margin_can_empty_tracklet(tmp_path):
    bboxes = {0: [0.0, 0.0, 50.0, 50.0], 1: [1870.0, 1030.0, 1919.0, 1079.0]}
    payload = _make_box_json(total=2, valid_indices=[0, 1], bbox_per_frame=bboxes)
    path = tmp_path / "CamA-stem-track_1.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    t = load_tracklet(path, edge_margin_px=4)
    assert t.num_valid_frames == 0
    assert t.first_frame == -1 and t.last_frame == -1


def test_min_frame_conf_drops_low_conf(tmp_path):
    confs = {0: 0.9, 1: 0.3, 2: 0.55, 3: 0.2}
    payload = _make_box_json(total=4, valid_indices=[0, 1, 2, 3], conf_per_frame=confs)
    path = tmp_path / "CamA-stem-track_4.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    t = load_tracklet(path, min_frame_conf=0.5)
    assert t.valid_frame_indices.tolist() == [0, 2]
    assert t.drop_counts["low_conf"] == 2
    assert t.drop_counts["edge"] == 0


def test_aspect_filter_drops_arm_and_leg_only(tmp_path):
    # Full-body 100x200 (aspect=2.0); arm-only 100x80 (aspect=0.8); leg-only 30x180 (aspect=6.0)
    bboxes = {
        0: [500.0, 500.0, 600.0, 700.0],   # aspect 2.0 -> keep
        1: [500.0, 500.0, 600.0, 580.0],   # aspect 0.8 -> drop (low)
        2: [500.0, 500.0, 530.0, 680.0],   # aspect 6.0 -> drop (high)
        3: [500.0, 500.0, 580.0, 700.0],   # aspect 2.5 -> keep
    }
    payload = _make_box_json(total=4, valid_indices=[0, 1, 2, 3], bbox_per_frame=bboxes)
    path = tmp_path / "CamA-stem-track_5.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    t = load_tracklet(path, min_aspect=1.5, max_aspect=4.0)
    assert t.valid_frame_indices.tolist() == [0, 3]
    assert t.drop_counts["aspect"] == 2


def test_area_outlier_drops_tiny_and_huge(tmp_path):
    # Typical 100x200=20000; one tiny 30x60=1800; one huge 200x400=80000
    bboxes = {
        0: [100.0, 100.0, 200.0, 300.0],   # 20000 (median)
        1: [110.0, 110.0, 210.0, 310.0],   # 20000
        2: [120.0, 120.0, 220.0, 320.0],   # 20000
        3: [300.0, 300.0, 330.0, 360.0],   # 1800 -> drop (area < 0.5*20000=10000)
        4: [100.0, 100.0, 300.0, 500.0],   # 80000 -> drop (area > 2*20000=40000)
    }
    payload = _make_box_json(total=5, valid_indices=[0, 1, 2, 3, 4], bbox_per_frame=bboxes)
    path = tmp_path / "CamA-stem-track_6.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    t = load_tracklet(path, area_outlier_lo=0.5, area_outlier_hi=2.0)
    assert t.valid_frame_indices.tolist() == [0, 1, 2]
    assert t.drop_counts["area_outlier"] == 2


def test_filters_compose_in_order(tmp_path):
    # All 4 filters at once. Confidences and bboxes designed to trip each one separately.
    bboxes = {
        0: [500.0, 500.0, 600.0, 700.0],   # clean (aspect 2, area 20000, conf 0.9)
        1: [500.0, 500.0, 600.0, 700.0],   # low conf -> drop
        2: [0.0,   500.0, 60.0,  700.0],   # edge x1=0 -> drop (after conf passes since conf 0.9)
        3: [500.0, 500.0, 600.0, 580.0],   # aspect 0.8 -> drop
        4: [500.0, 500.0, 600.0, 700.0],   # clean
    }
    confs = {0: 0.9, 1: 0.2, 2: 0.9, 3: 0.9, 4: 0.9}
    payload = _make_box_json(total=5, valid_indices=[0, 1, 2, 3, 4],
                             bbox_per_frame=bboxes, conf_per_frame=confs)
    path = tmp_path / "CamA-stem-track_7.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    t = load_tracklet(
        path,
        edge_margin_px=4, min_frame_conf=0.5,
        min_aspect=1.5, max_aspect=4.0,
        area_outlier_lo=0.5, area_outlier_hi=2.0,
    )
    assert t.valid_frame_indices.tolist() == [0, 4]
    assert t.drop_counts == {"low_conf": 1, "edge": 1, "aspect": 1, "area_outlier": 0}
