import numpy as np

from mcta_stage1.embedding import get_backbone


def _crop(seed: int, h: int = 64, w: int = 32) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def test_dummy_backbone_shape_and_norm():
    bb = get_backbone("dummy")
    crops = [_crop(i) for i in range(5)]
    vecs = bb.embed(crops)
    assert vecs.shape == (5, bb.embedding_dim)
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_dummy_backbone_deterministic():
    bb = get_backbone("dummy")
    crops = [_crop(7), _crop(8)]
    v1 = bb.embed(crops)
    v2 = bb.embed(crops)
    assert np.array_equal(v1, v2)


def test_dummy_backbone_empty():
    bb = get_backbone("dummy")
    out = bb.embed([])
    assert out.shape == (0, bb.embedding_dim)


def test_dummy_backbone_different_inputs_differ():
    bb = get_backbone("dummy")
    v_a = bb.embed([_crop(1)])[0]
    v_b = bb.embed([_crop(2)])[0]
    assert not np.allclose(v_a, v_b)
