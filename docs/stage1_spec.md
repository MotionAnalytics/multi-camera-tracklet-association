# Stage 1 Spec — Visual-Only Tracklet Association (Baseline)

Status: **Locked. Awaiting explicit "proceed" before implementation starts.**

Resolved decisions (all 6 §10 questions + 3 follow-ups):
- Backbone default: `osnet_x1_0` (torchreid, MSMT17 pretrained).
- Deps: one root `pyproject.toml` (Option A); `torchreid` under extra `[reid]`.
- CLI framework: `argparse`.
- `--save-crops`: opt-in (default off). Always-on ranking montage replaces it for human review (§7.7).
- Same-camera in `rank`: exclude the entire query camera.
- One recording per run for Stage 1.
- Output root: **outside the repo**, default `C:\Users\nevo\Documents\mcta_stage1_outputs\<session>\<recording>\<run_id>\` (Documents over Downloads — less likely to be cleaned up).
- Tests at repo root: `tests/` alongside `src/`.
- Python: **3.11**.

## 1. Scope & Non-Goals

**In scope**
- Per-tracklet appearance embedding extraction from already-existing tracking outputs.
- Cross-camera ranking of candidate matches for any query tracklet using cosine similarity.
- A pluggable embedding backbone abstraction.
- A single-session, single-recording CLI producing reproducible artifacts.

**Out of scope (Stage 1)**
- Temporal/sync constraints, geometric/epipolar constraints, multi-recording stitching.
- Cluster formation / global identity assignment across all 6 cameras.
- Evaluation against ground-truth IDs (no GT consumed here; Stage 1 outputs ranked lists for inspection).
- Training / fine-tuning of any model.
- Any modification of the production pipeline or the `golden-dataset-tool` repo.

## 2. Inputs

All paths configurable; defaults match the local dev environment.

| Input | Default | Notes |
|---|---|---|
| Session dir | `C:\Users\nevo\Downloads\SES_20260609_131718_125` | Contains CSVs and per-recording dirs. |
| Recording id | `REC_20260609_131725_269` | Selects one recording within the session. |
| Raw videos dir | `C:\Users\nevo\Downloads\raw_videos` | Contains `Cam{A,B,D,H,I,S}-*.MP4`. |
| Output dir | `C:\Users\nevo\Documents\mcta_stage1_outputs\<session>\<recording>\<run_id>\` | Outside the repo; created if missing. Override with `--output-dir`. |

### 2.1 Metadata files consumed (read-only)
- `sessions.csv` — session-level row (validation only).
- `session_cameras.csv` — `camera_id` ↔ `rig_label` mapping (e.g. `CAM_01` → `A`).
- `recording_videos.csv` — `recording_id`, `camera_id`, video filename.

The mapping that matters is `rig_label` → tracklet/video filename prefix `Cam{rig_label}`.

### 2.2 Tracklet files
Path: `<session>/<recording>/tracking_json/tracks/Cam{R}-<clip_stem>-track_{k}.json`

Schema (relevant fields only):
```json
{
  "Box": {
    "data": { "__type__": "ndarray", "data": [[[x1,y1,x2,y2,conf]], ...] },
    "channel_names": ["x1","y1","x2","y2","conf"],
    "fps": 59.94,
    "img_shape": [1920, 1080],
    "metadata": {"first detection": <int>, "last detection": <int>}
  }
}
```
- `Box.data.data` is a dense per-frame array of length = full clip frame count.
- Frames where the track is absent are `[[NaN,NaN,NaN,NaN,NaN]]`.
- `first detection` / `last detection` are inclusive frame indices in the source clip's frame numbering.

### 2.3 Video files
Path: `<raw_videos>/Cam{R}-<clip_stem>.MP4`. Frame index ↔ tracklet array index is 1:1 starting at 0.

## 3. Outputs

Single run directory `outputs/<session>/<recording>/<run_id>/`:

| File | Format | Purpose |
|---|---|---|
| `run_config.json` | JSON | Frozen snapshot of all CLI args + resolved paths + model id + git commit hash if available. |
| `tracklets.parquet` | Parquet | One row per discovered tracklet (valid + invalid). Columns in §6.1. |
| `embeddings.npz` | NPZ | `ids`: array of `tracklet_uid` (str), `vectors`: float32 `[N, D]` L2-normalized. Only valid tracklets. |
| `embeddings_meta.json` | JSON | Backbone id, ReID weights, embedding dim, aggregation method, normalization, crop sampler params, sample counts, per-video resolved `detection_stride`, frame-cleaning `filters` block, and `drop_counts_total` aggregated across all tracklets (`low_conf`, `edge`, `aspect`, `area_outlier`). |
| `crops/<tracklet_uid>/<frame_idx>.jpg` | JPEG | Optional (flag `--save-crops`), default **off**. See §10 Q4. |
| `query/<tracklet_uid>__ranking.json` | JSON | One file per query tracklet executed via the `rank` subcommand. |
| `query/<tracklet_uid>__ranking.csv` | CSV | Same ranking, flat tabular view. |
| `query/<tracklet_uid>__montage.jpg` | JPEG | Visual debugging grid: query crops vs top-K matched tracklet crops, labeled with rank, `camera_id`, `rig_label`, `tracklet_uid`, score. See §7.7. Default **on**, disable with `--no-montage`. |
| `logs/run.log` | Text | Structured log of stages, timings, warnings. |

`tracklet_uid` is `"{rig_label}:{track_index}"`, e.g. `A:17`. Stable within a recording.

## 4. Module Layout

All code lives under a new top-level package; no edits to anything outside it.

```
src/mcta_stage1/
  __init__.py
  config.py              # dataclasses for CLI / run config
  metadata.py            # session/recording CSV loaders, camera mapping
  tracklet_io.py         # tracklet JSON parsing, dense -> sparse frames
  crop_sampler.py        # frame selection + bbox-to-crop extraction
  video_reader.py        # thin wrapper over OpenCV with frame-index access + LRU cache
  embedding/
    __init__.py
    base.py              # EmbeddingBackbone ABC + registry
    dummy.py             # deterministic hash-based backbone (CPU, no deps) for tests/smoke
    torchreid_osnet.py   # default real backbone (lazy import)
  aggregator.py          # crop-level -> tracklet-level (mean+L2 default)
  pipeline.py            # orchestrates: enumerate -> filter -> sample -> embed -> aggregate -> save
  ranker.py              # query a tracklet_uid -> ranked list from other cameras
  cli.py                 # argparse entry point: `embed` and `rank` subcommands
tests/
  unit/...
  fixtures/              # tiny synthetic tracklet JSONs + 1-2 frame video stub
```

## 5. CLI

Two subcommands. Both operate on a single (session, recording) pair.

```
mcta-stage1 embed \
  --session-dir <path> \
  --recording-id <id> \
  --videos-dir <path> \
  --output-dir <path> \
  --backbone {osnet_x1_0, dummy} \
  --reid-weights {msmt17|imagenet|<path/to/.pth>}   # default: msmt17 (HF mirror)
  --device {cpu, cuda} \
  --num-crops 16 \
  --min-track-length 30 \
  --min-bbox-area 1500 \
  --min-conf 0.4 \
  --detection-stride 0           # 0 = auto-detect per video
  --edge-margin-px 12            # drop frames within N px of any image edge; 0 = off
  --min-frame-conf 0.5           # drop per-frame detections below this conf; 0 = off
  --min-aspect 1.5               # drop frames with bbox h/w below this; 0 = no min
  --max-aspect 4.0               # drop frames with bbox h/w above this; 0 = no max
  --area-outlier-lo 0.5          # drop frames with area < lo*median(area); 0 = off
  --area-outlier-hi 2.0          # drop frames with area > hi*median(area); 0 = off
  --crop-selection {quality, uniform}  # default: quality (see §7.3)
  --aggregator {mean, max, mean_topk} \
  --save-crops/--no-save-crops

mcta-stage1 rank \
  --run-dir <path/to/output_run> \
  --query <tracklet_uid>  [--query <tracklet_uid> ...]   # repeatable; or
  --query-all                                              # rank every valid tracklet
  --top-k 10 \
  --same-camera exclude     # locked default per §10 Q5
  --montage/--no-montage    # default on; see §7.7
  --montage-crops 4         # crops per tracklet shown in the montage row
  --montage-top-k 5         # how many matched candidates to render (<= --top-k)
```

`rank` only reads `embeddings.npz` + `tracklets.parquet` from a prior `embed` run; it does not re-decode video.

## 6. Data Structures

### 6.1 `Tracklet` (in-memory + parquet row)

| Field | Type | Notes |
|---|---|---|
| `tracklet_uid` | str | `"{rig}:{idx}"` |
| `session_id` | str | |
| `recording_id` | str | |
| `camera_id` | str | from `session_cameras.csv` (e.g. `CAM_01`) |
| `rig_label` | str | `A`/`B`/`D`/`H`/`I`/`S` |
| `clip_stem` | str | e.g. `26-06-09_19.17.22-GX010215` |
| `video_path` | str | absolute |
| `track_json_path` | str | absolute |
| `fps` | float | from JSON |
| `img_w`, `img_h` | int | from `img_shape` |
| `first_frame`, `last_frame` | int | from metadata |
| `num_valid_frames` | int | non-NaN count |
| `mean_bbox_area`, `mean_conf` | float | summary stats over valid frames |
| `valid` | bool | passes filters in §7.2 |
| `invalid_reason` | str/null | first failing rule |

### 6.2 `CropSample`
In-memory only: `(tracklet_uid, frame_idx, bbox_xyxy: np.ndarray[4], image: np.ndarray[H,W,3] uint8 RGB)`.

### 6.3 `TrackletEmbedding`
`(tracklet_uid, vector: np.ndarray[D] float32, num_crops_used: int)`. Persisted to `embeddings.npz` (vectors stacked) + stats in `embeddings_meta.json`.

## 7. Algorithmic Steps

### 7.1 Tracklet discovery
1. Read `session_cameras.csv`, build `rig_label → camera_id` map.
2. Read `recording_videos.csv` filtered to `recording_id`, build `rig_label → video_path` map by matching `Cam{R}-` prefix in `video_filename`.
3. Scan `<recording>/tracking_json/tracks/*.json`. Parse filename → `(rig_label, clip_stem, track_index)`.
4. For each JSON, load and build a `Tracklet` row.

### 7.2 Validity filters (configurable, defaults shown)

**Frame-level cleaning happens at load time** in `tracklet_io.load_tracklet`, in this
fixed order. Each rule is disabled by passing `0` for its threshold:

1. **NaN drop** (always on): rows encoded as `[[NaN,NaN,NaN,NaN,NaN]]` are removed.
2. **Low-conf drop** (`--min-frame-conf`, default 0.5): drops per-frame detections
   whose `conf` is below the threshold. Different from `--min-conf`, which gates the
   tracklet-level *mean* confidence after cleaning.
3. **Edge drop** (`--edge-margin-px`, default 12): drops frames where the bbox is
   within N px of any image border, i.e.
   `x1 <= margin OR y1 <= margin OR x2 >= W - margin OR y2 >= H - margin`. Filters
   subjects entering/leaving the frame and graze-the-edge partial-body crops.
4. **Aspect drop** (`--min-aspect` 1.5, `--max-aspect` 4.0): drops frames whose
   bbox `h/w` is outside the band — arm-only or leg-only crops typically score
   outside `[1.5, 4.0]` for a standing person.
5. **Area-outlier drop** (`--area-outlier-lo` 0.5, `--area-outlier-hi` 2.0):
   computes `median(area)` over the survivors so far and drops frames whose area
   is outside `[lo * median, hi * median]`. Catches detector blowups and pinprick
   detections relative to the tracklet's typical size.

Per-rule drop counts are kept on `TrackletRaw.drop_counts` and aggregated across all
tracklets into `embeddings_meta.json` → `drop_counts_total`. The surviving indices
define `valid_frame_indices`; all per-tracklet stats (`first_frame`, `last_frame`,
`num_valid_frames`, `mean_bbox_area`, `mean_conf`) are computed from this cleaned set.

A tracklet is `valid` iff all hold (evaluated on the cleaned set):
- `num_valid_frames >= --min-track-length` (default 30 ≈ 0.5 s @ 60 fps).
- `mean_bbox_area >= --min-bbox-area` (default 1500 px²).
- `mean_conf >= --min-conf` (default 0.4).
- `(last_frame - first_frame + 1) > 0` and within `[0, total_frames)` for the video.

Invalid tracklets are still recorded in `tracklets.parquet` with `invalid_reason`, but skipped from embedding.

### 7.3 Crop sampling (`crop_sampler.py`)
For each valid tracklet:
1. Collect `valid_frame_indices` from the cleaned set (§7.2).
2. Pick `--num-crops` positions using `--crop-selection`:
   - `quality` (default): score each surviving frame by
     `z(conf) - z(|area - median_area|) - z(|aspect - median_aspect|)` and keep the
     top-`num_crops`, then sort ascending by frame index. Prefers high-confidence,
     pose-typical frames. Absolute area is already gated in §7.2 so it does not
     enter the score. Deterministic, stable on ties.
   - `uniform`: `np.linspace`-based even spacing across `valid_frame_indices`.
3. For each selected frame:
   - Seek the video to that frame index (LRU video-reader cache keyed by video path),
     applying the per-video `detection_stride` (§7.1).
   - Read frame, BGR→RGB.
   - Crop using clamped integer bbox; if resulting crop area < `--min-bbox-area / 4`, drop the sample.
4. Return list of `CropSample`. If fewer than `max(4, num_crops // 4)` survive, mark tracklet invalid (`invalid_reason="too_few_crops"`).

### 7.4 Embedding backbone (`embedding/base.py`)

```python
class EmbeddingBackbone(Protocol):
    id: str
    embedding_dim: int
    input_size: tuple[int, int]
    def preprocess(self, crops_rgb: list[np.ndarray]) -> "BatchTensor": ...
    def embed(self, batch: "BatchTensor") -> np.ndarray:  # [B, D] float32, L2-normalized
        ...
```

- `dummy`: deterministic hash of resized 32×32 grayscale → fixed 128-d vector; tests, CI smoke, fallback.
- `torchreid_osnet`: default. `torchreid` `osnet_x1_0`, MSMT17 pretrained, input 256×128, torchreid default mean/std. Lazy import; hard error if requested but not installed.

### 7.5 Aggregation (`aggregator.py`)
Input: crop-level embeddings `[K, D]` (already individually L2-normalized).
Default `mean` → L2-normalize the mean → tracklet vector.
Alternatives: `max` (per-dim), `mean_topk` (mean of top-k by norm, k = max(2, K//2)).

### 7.6 Ranking (`ranker.py`)
For a query `q` with vector `v_q`:
1. Load all tracklet vectors `V` and the parquet table.
2. `scores = V @ v_q` (cosine, since L2-normalized).
3. Drop **all** candidates with `rig_label == rig_label(q)` (locked: §10 Q5).
4. Sort desc, take top-K. Emit per-row: `rank, candidate_uid, rig_label, camera_id, score, num_valid_frames, mean_bbox_area`.
5. Write `query/<q>__ranking.{json,csv}`.
6. If `--montage` (default on): call §7.7.

### 7.7 Ranking visualization (`visualize.py`)
For each query `q` and its top-`--montage-top-k` candidates:
1. Re-sample `--montage-crops` (default 4) frames per tracklet using the same deterministic `np.linspace` logic as §7.3, decoding from the original video (the `rank` subcommand therefore needs `--videos-dir`, taken from `run_config.json` by default).
2. Resize each crop to a fixed cell size (default 128×256, person aspect ratio) preserving aspect with letterboxing.
3. Compose a grid:
   - One row per tracklet: row 0 = query (highlighted border), rows 1..K = matches in rank order.
   - Each row shows `montage_crops` cells side by side.
   - A left-side header strip per row prints: `[rank] camera_id rig_label tracklet_uid  score=0.xxx`. Query row reads `[Q]`.
4. Save as `query/<q>__montage.jpg` (single image, JPEG quality 90). Text rendered with OpenCV `putText` (no external font dep).
5. If a tracklet's source video is missing or unreadable, render a gray cell with the text "missing" and continue.

## 8. Determinism, Performance, Resource Use

- Crop sampling: pure `np.linspace` → deterministic given inputs.
- Backbone inference: eval mode; we do not enable `torch.use_deterministic_algorithms` (perf > strict determinism; documented).
- Single GPU optional; CPU path works (slower).
- Video decoding via OpenCV `VideoCapture.set(CAP_PROP_POS_FRAMES, ...)`. Frames sampled in ascending order per tracklet to minimize seeks.
- Expected runtime budget for 1 recording, 6 cams, ~250 tracklets, 16 crops each: < 5 min on CPU with dummy backbone, < 2 min on GPU with osnet.

## 9. Error Handling & Logging

- Missing video for a rig: warn, mark all tracklets for that rig invalid (`invalid_reason="video_missing"`), continue.
- Malformed tracklet JSON: error with path, skip file, continue.
- Frame seek failure: drop that crop sample; cascade to invalid if under min-crops threshold.
- All per-tracklet exceptions are caught and recorded; the run does not abort unless metadata loading itself fails.
- Logs: stdlib `logging`, INFO to stdout + `logs/run.log`, DEBUG only on `--verbose`.

## 10. Open Questions — current state

| # | Question | Answer |
|---|---|---|
| 1 | Backbone default | ✅ `osnet_x1_0` (torchreid, MSMT17 pretrained). |
| 2 | Where do new Python deps go? | ✅ **A** — one root `pyproject.toml` with `mcta-stage1` package; `torchreid` under extra `[reid]`. |
| 3 | CLI framework | ✅ `argparse`. |
| 4 | What is `--save-crops` for? | ✅ Kept **off** by default. Replaced by always-on ranking visualization montage (§7.7, `query/<q>__montage.jpg`). |
| 5 | Same-camera exclusion in `rank` | ✅ Exclude the entire query camera, not just the query tracklet. |
| 6 | Multiple recordings | ✅ One recording per run for Stage 1. |

### Q2 expansion — dependency management
There is no `pyproject.toml` or `requirements.txt` in this repo yet. Two reasonable options:

- **Option A (recommended): one root `pyproject.toml`** at the repo root declaring the Stage 1 package (`mcta-stage1`) and its deps (`numpy`, `opencv-python`, `pandas`, `pyarrow`, `torch`, `torchreid` as an optional extra `[reid]`). Future stages add deps to the same file. One env for the whole repo.
- **Option B: a self-contained `pyproject.toml` under `src/mcta_stage1/`.** Each stage has its own env. More isolation, more friction (separate `pip install` per stage, duplicated common deps).

Recommendation: **A**.

### Q4 resolution — `--save-crops` off, ranking montage on
- `--save-crops` stays opt-in (default off). It dumps every crop fed to the model under `crops/<tracklet_uid>/<frame_idx>.jpg` (~100 MB per recording at defaults). Useful for re-running ranking with a different backbone or for ad-hoc inspection.
- Always-on (unless `--no-montage`): the `rank` subcommand also produces a per-query **visual debugging montage** (§7.7) at `query/<q>__montage.jpg`. Each montage shows the query tracklet (a few of its crops) and the top-K matched tracklets from other cameras, with `camera_id`, `rig_label`, `tracklet_uid`, rank, and cosine score printed on each row. This is the artifact for "did the match make sense" human review.

## 11. Acceptance Criteria

| Requirement | How it's satisfied |
|---|---|
| CLI on one session produces tracklet-level embeddings for valid tracklets | `embed` subcommand → `embeddings.npz` + `tracklets.parquet`. |
| Ranked candidate matches from other cameras for any query | `rank` subcommand → per-query JSON + CSV; query camera fully excluded. |
| Results saved in a readable format | Parquet (tabular), JSON (per-query), CSV (per-query). |
| Embedding model isolated behind an interface | `EmbeddingBackbone` ABC + registry; swap via `--backbone`. |
| Independent from production pipeline | New package `src/mcta_stage1/`, no imports from production code, no edits outside the package. |

## 12. Test Plan (unit-level, fast)

- `test_tracklet_io.py`: parses fixture JSON, returns correct `first_frame`, `last_frame`, `num_valid_frames`, ignores NaN rows.
- `test_crop_sampler.py`: deterministic frame selection given (`num_valid_frames`, `num_crops`); bbox clamping at image edges.
- `test_metadata.py`: rig→camera_id, rig→video_path resolution from CSV fixtures.
- `test_dummy_backbone.py`: deterministic, L2-norm == 1, correct dim.
- `test_aggregator.py`: mean/max/mean_topk produce unit vectors.
- `test_ranker.py`: with hand-crafted vectors, verifies ordering and full same-camera exclusion.
- `test_pipeline_smoke.py`: end-to-end using `dummy` backbone + a 2-frame synthetic mp4 + 2 synthetic tracklets across 2 "cameras".

No integration tests touch the real session data in CI; a manual smoke target runs the real recording on the dev machine.

## 13. Future integration with `golden-dataset-tool`

Stage 1 re-implements only the **minimum** CSV loading it needs, using the same field names as `golden-dataset-tool` (`session_cameras.csv`, `recording_videos.csv`, with `session_id`, `recording_id`, `camera_id`, `rig_label`, `video_filename`). This keeps Stage 1 runnable standalone while making later integration mechanical:

- **Field-name parity**: `metadata.py` mirrors column names from `golden_dataset_tool/csv_store.py` and `golden_dataset_tool/schemas.py`. Any divergence is a bug to fix here, not there.
- **Tracklet path convention parity**: `<recording>/tracking_json/tracks/Cam{R}-<clip_stem>-track_{k}.json` exactly as produced by the tool's tracking step.
- **No coupling**: Stage 1 does **not** `import golden_dataset_tool`. Later, a thin adapter in `metadata.py` can delegate to `golden_dataset_tool.csv_store` / `schemas` once that package is vendored or pip-installed — without touching the rest of the pipeline.
- **Tracklet UIDs**: `"{rig}:{idx}"` is local to a recording. When integrating, we will upgrade to `"{session_id}/{recording_id}/{rig}:{idx}"`; the rest of the code already treats UIDs as opaque strings.
- **Outputs as a contract**: `embeddings.npz` + `tracklets.parquet` + `embeddings_meta.json` are the artifact contract for downstream stages (clustering, GT evaluation, tool-side review UI). Any shape change bumps a `schema_version` field in `embeddings_meta.json`.
