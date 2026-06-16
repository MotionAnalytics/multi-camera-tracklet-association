import numpy as np

from mcta_stage1.crop_sampler import (
    _clamp_bbox,
    select_frame_positions,
    select_frame_positions_by_quality,
)


def test_select_positions_basic():
    pos = select_frame_positions(num_valid=100, num_crops=10)
    assert pos.dtype == np.int64
    assert pos.size == 10
    assert pos[0] == 0
    assert pos[-1] == 99
    assert np.all(np.diff(pos) > 0)


def test_select_positions_fewer_valid_than_crops():
    pos = select_frame_positions(num_valid=3, num_crops=10)
    assert pos.tolist() == [0, 1, 2]


def test_select_positions_empty():
    assert select_frame_positions(0, 5).size == 0
    assert select_frame_positions(5, 0).size == 0


def test_select_positions_deterministic():
    a = select_frame_positions(57, 8)
    b = select_frame_positions(57, 8)
    assert np.array_equal(a, b)


def test_clamp_bbox_inside():
    assert _clamp_bbox(np.array([10.2, 20.7, 50.1, 80.9]), 1920, 1080) == (10, 20, 51, 81)


def test_clamp_bbox_overflow():
    assert _clamp_bbox(np.array([-5.0, -5.0, 1925.0, 1090.0]), 1920, 1080) == (0, 0, 1920, 1080)


def test_quality_select_prefers_high_conf_typical_size():
    # 6 candidates: idx 1 + 4 are best (high conf, area near median, aspect 2.0).
    # idx 0: low conf; idx 2: outlier area; idx 3: outlier aspect; idx 5: outlier area+aspect.
    conf = np.array([0.10, 0.95, 0.95, 0.95, 0.95, 0.95])
    area = np.array([20000.0, 20000.0, 80000.0, 20000.0, 20000.0, 80000.0])
    aspect = np.array([2.0, 2.0, 2.0, 0.5, 2.0, 0.5])
    pos = select_frame_positions_by_quality(6, 2, confidences=conf, areas=area, aspects=aspect)
    assert pos.dtype == np.int64
    assert pos.tolist() == [1, 4]  # sorted ascending


def test_quality_select_returns_sorted_indices():
    rng = np.random.default_rng(0)
    n = 30
    conf = rng.uniform(0.3, 0.95, size=n)
    area = rng.uniform(5000, 30000, size=n)
    aspect = rng.uniform(1.5, 3.0, size=n)
    pos = select_frame_positions_by_quality(n, 8, confidences=conf, areas=area, aspects=aspect)
    assert pos.size == 8
    assert np.all(np.diff(pos) > 0)  # strictly ascending
    assert pos.min() >= 0 and pos.max() < n


def test_quality_select_fewer_valid_than_crops():
    conf = np.array([0.9, 0.5, 0.7])
    area = np.array([1.0, 2.0, 3.0])
    aspect = np.array([2.0, 2.0, 2.0])
    pos = select_frame_positions_by_quality(3, 10, confidences=conf, areas=area, aspects=aspect)
    assert pos.tolist() == [0, 1, 2]


def test_quality_select_empty():
    e = np.array([], dtype=np.float64)
    assert select_frame_positions_by_quality(0, 5, confidences=e, areas=e, aspects=e).size == 0
    assert select_frame_positions_by_quality(5, 0, confidences=e, areas=e, aspects=e).size == 0


def test_quality_select_deterministic():
    rng = np.random.default_rng(42)
    n = 50
    conf = rng.uniform(0.3, 0.95, size=n)
    area = rng.uniform(5000, 30000, size=n)
    aspect = rng.uniform(1.5, 3.0, size=n)
    a = select_frame_positions_by_quality(n, 8, confidences=conf, areas=area, aspects=aspect)
    b = select_frame_positions_by_quality(n, 8, confidences=conf, areas=area, aspects=aspect)
    assert np.array_equal(a, b)
