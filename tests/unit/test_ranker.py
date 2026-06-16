import numpy as np
import pandas as pd

from mcta_stage1.ranker import rank_query


def _df_for(uids: list[str], rigs: list[str], cams: list[str]) -> pd.DataFrame:
    return pd.DataFrame({
        "tracklet_uid": uids,
        "rig_label": rigs,
        "camera_id": cams,
        "num_valid_frames": [100] * len(uids),
        "mean_bbox_area": [5000.0] * len(uids),
        "track_json_path": [""] * len(uids),
        "video_path": [""] * len(uids),
    })


def _unit(v: np.ndarray) -> np.ndarray:
    return (v / np.linalg.norm(v)).astype(np.float32)


def test_rank_excludes_same_camera_fully():
    # A:0 is query. A:1 is from same camera so must be excluded.
    # B:0 and C:0 are from other cameras.
    ids = np.array(["A:0", "A:1", "B:0", "C:0"], dtype=object)
    q = _unit(np.array([1.0, 0.0, 0.0, 0.0]))
    a1 = _unit(np.array([0.99, 0.01, 0.0, 0.0]))  # near-identical to query
    b0 = _unit(np.array([0.7, 0.7, 0.0, 0.0]))
    c0 = _unit(np.array([0.0, 1.0, 0.0, 0.0]))
    vectors = np.stack([q, a1, b0, c0]).astype(np.float32)
    df = _df_for(
        ["A:0", "A:1", "B:0", "C:0"],
        ["A", "A", "B", "C"],
        ["CAM_01", "CAM_01", "CAM_02", "CAM_03"],
    )

    res = rank_query(df=df, ids=ids, vectors=vectors, query_uid="A:0", top_k=10)
    cand_uids = [r["candidate_uid"] for r in res.rows]
    assert "A:1" not in cand_uids
    assert cand_uids == ["B:0", "C:0"]
    assert res.rows[0]["score"] > res.rows[1]["score"]
    assert res.rows[0]["rank"] == 1


def test_rank_top_k_caps_results():
    ids = np.array(["A:0", "B:0", "B:1", "C:0"], dtype=object)
    q = _unit(np.array([1.0, 0.0]))
    vectors = np.stack([
        q,
        _unit(np.array([0.9, 0.1])),
        _unit(np.array([0.5, 0.5])),
        _unit(np.array([0.1, 0.9])),
    ]).astype(np.float32)
    df = _df_for(
        ["A:0", "B:0", "B:1", "C:0"],
        ["A", "B", "B", "C"],
        ["CAM_01", "CAM_02", "CAM_02", "CAM_03"],
    )
    res = rank_query(df=df, ids=ids, vectors=vectors, query_uid="A:0", top_k=2)
    assert len(res.rows) == 2
    assert [r["rank"] for r in res.rows] == [1, 2]
