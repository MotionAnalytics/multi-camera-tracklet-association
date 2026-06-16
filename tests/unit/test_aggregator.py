import numpy as np
import pytest

from mcta_stage1.aggregator import aggregate


def _unit_rows(rng, n: int, d: int) -> np.ndarray:
    v = rng.standard_normal((n, d)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v


def test_aggregate_mean_unit_norm():
    rng = np.random.default_rng(0)
    v = _unit_rows(rng, 7, 16)
    out = aggregate(v, "mean")
    assert out.shape == (16,)
    assert abs(np.linalg.norm(out) - 1.0) < 1e-5


def test_aggregate_max_unit_norm():
    rng = np.random.default_rng(1)
    v = _unit_rows(rng, 4, 8)
    out = aggregate(v, "max")
    assert abs(np.linalg.norm(out) - 1.0) < 1e-5


def test_aggregate_mean_topk_unit_norm():
    rng = np.random.default_rng(2)
    v = _unit_rows(rng, 6, 8)
    out = aggregate(v, "mean_topk")
    assert abs(np.linalg.norm(out) - 1.0) < 1e-5


def test_aggregate_empty_raises():
    with pytest.raises(ValueError):
        aggregate(np.empty((0, 4), dtype=np.float32), "mean")


def test_aggregate_unknown_method():
    rng = np.random.default_rng(3)
    v = _unit_rows(rng, 3, 4)
    with pytest.raises(ValueError):
        aggregate(v, "bogus")
