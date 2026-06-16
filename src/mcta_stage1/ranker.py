"""Cosine ranking of tracklet embeddings, with full same-camera exclusion."""
from __future__ import annotations

import csv
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


@dataclass
class RankingResult:
    query_uid: str
    query_rig_label: str
    query_camera_id: str
    rows: list[dict]  # ordered top-K candidate dicts


def _load_run(run_dir: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    parquet_path = run_dir / "tracklets.parquet"
    npz_path = run_dir / "embeddings.npz"
    if not parquet_path.exists():
        raise FileNotFoundError(parquet_path)
    if not npz_path.exists():
        raise FileNotFoundError(npz_path)
    df = pd.read_parquet(parquet_path)
    with np.load(npz_path, allow_pickle=True) as data:
        ids = np.asarray(data["ids"], dtype=object)
        vectors = np.asarray(data["vectors"], dtype=np.float32)
    if ids.shape[0] != vectors.shape[0]:
        raise ValueError(
            f"embeddings.npz inconsistent: {ids.shape[0]} ids vs {vectors.shape[0]} vectors"
        )
    return df, ids, vectors


def rank_query(
    *,
    df: pd.DataFrame,
    ids: np.ndarray,
    vectors: np.ndarray,
    query_uid: str,
    top_k: int,
    same_camera: str = "exclude",
) -> RankingResult:
    if vectors.shape[0] == 0:
        raise ValueError("No embeddings available to rank against")
    id_to_pos = {str(uid): i for i, uid in enumerate(ids)}
    if query_uid not in id_to_pos:
        raise KeyError(
            f"Query {query_uid!r} not found among embeddings "
            f"({len(id_to_pos)} valid tracklets)"
        )
    q_pos = id_to_pos[query_uid]
    q_vec = vectors[q_pos]

    q_row = df.loc[df["tracklet_uid"] == query_uid].iloc[0]
    q_rig = str(q_row["rig_label"])
    q_camera = str(q_row["camera_id"])

    scores = vectors @ q_vec
    order = np.argsort(-scores)

    df_indexed = df.set_index("tracklet_uid")
    rows: list[dict] = []
    for pos in order:
        cand_uid = str(ids[pos])
        if cand_uid == query_uid:
            continue
        if cand_uid not in df_indexed.index:
            continue
        cand = df_indexed.loc[cand_uid]
        cand_rig = str(cand["rig_label"])
        if same_camera == "exclude" and cand_rig == q_rig:
            continue
        rows.append(
            {
                "rank": len(rows) + 1,
                "candidate_uid": cand_uid,
                "rig_label": cand_rig,
                "camera_id": str(cand["camera_id"]),
                "score": float(scores[pos]),
                "num_valid_frames": int(cand["num_valid_frames"]),
                "mean_bbox_area": float(cand["mean_bbox_area"]),
            }
        )
        if len(rows) >= top_k:
            break

    return RankingResult(
        query_uid=query_uid,
        query_rig_label=q_rig,
        query_camera_id=q_camera,
        rows=rows,
    )


def _write_outputs(run_dir: Path, result: RankingResult) -> tuple[Path, Path]:
    out_dir = run_dir / "query"
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = result.query_uid.replace(":", "-")
    json_path = out_dir / f"{safe}__ranking.json"
    csv_path = out_dir / f"{safe}__ranking.csv"
    json_path.write_text(
        json.dumps(
            {
                "query_uid": result.query_uid,
                "query_rig_label": result.query_rig_label,
                "query_camera_id": result.query_camera_id,
                "candidates": result.rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "rank", "candidate_uid", "rig_label", "camera_id",
                "score", "num_valid_frames", "mean_bbox_area",
            ],
        )
        writer.writeheader()
        for r in result.rows:
            writer.writerow(r)
    return json_path, csv_path


def run_rank(
    *,
    run_dir: Path,
    queries: list[str],
    query_all: bool,
    top_k: int,
    same_camera: str = "exclude",
) -> list[RankingResult]:
    df, ids, vectors = _load_run(run_dir)
    if query_all:
        targets = [str(uid) for uid in ids]
    else:
        targets = list(queries)
        if not targets:
            raise ValueError("No queries supplied; pass --query or --query-all")

    results: list[RankingResult] = []
    for uid in targets:
        try:
            res = rank_query(
                df=df, ids=ids, vectors=vectors,
                query_uid=uid, top_k=top_k, same_camera=same_camera,
            )
        except KeyError as e:
            log.warning("%s", e)
            continue
        _write_outputs(run_dir, res)
        results.append(res)
    return results
