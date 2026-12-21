"""Deterministic unit tests for Stage 2 multi-crop tiling, traceability, and aggregation.

Runs fully offline with synthetic videos and a lightweight fake embedder
(no CLIP weight downloads and no original MP4 footage required).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import pytest
from PIL import Image

from src.clip_model import l2_normalize
from src.multicrop import aggregate_frame_scores, extract_crops, generate_crop_regions
from src.multicrop_indexer import build_multicrop_index
from src.multicrop_retriever import search_multicrop_queries


class _SpatialColorEmbedder:
    """Deterministic fake embedder encoding mean RGB color (mirrors CLIP's 2D vector space)."""

    model_name = "fake/spatial-rgb-test"
    revision = "test-mc-001"
    device_label = "cpu (fake)"
    embedding_dim = 3
    input_image_size = "192x108"

    def encode_images(self, images: Sequence[Image.Image], batch_size: int = 32) -> np.ndarray:
        rows = [np.asarray(im, dtype=np.float32).mean(axis=(0, 1)) for im in images]
        return l2_normalize(np.vstack(rows))

    def encode_texts(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        rows = []
        for txt in texts:
            low = txt.lower()
            if "green" in low:
                rows.append([0.0, 1.0, 0.0])
            elif "red" in low:
                rows.append([1.0, 0.0, 0.0])
            else:
                rows.append([0.5, 0.5, 0.5])
        return l2_normalize(np.array(rows, dtype=np.float32))


def test_generate_crop_regions_covers_all_edges_and_overlaps() -> None:
    width, height = 1920, 1072
    regions = generate_crop_regions(width, height, cols=3, rows=2, overlap=0.20, include_global=True)
    # 1 global + 6 tiles
    assert len(regions) == 7
    assert regions[0].crop_id == "full" and regions[0].is_global

    tiles = [r for r in regions if not r.is_global]
    assert min(t.x1 for t in tiles) == 0
    assert max(t.x2 for t in tiles) == width
    assert min(t.y1 for t in tiles) == 0
    assert max(t.y2 for t in tiles) == height

    # Verify horizontal overlap between adjacent columns.
    c0 = next(t for t in tiles if t.row == 0 and t.col == 0)
    c1 = next(t for t in tiles if t.row == 0 and t.col == 1)
    c2 = next(t for t in tiles if t.row == 0 and t.col == 2)
    assert c0.x2 > c1.x1
    assert c1.x2 > c2.x1

    # Verify vertical overlap between adjacent rows.
    r0 = next(t for t in tiles if t.row == 0 and t.col == 0)
    r1 = next(t for t in tiles if t.row == 1 and t.col == 0)
    assert r0.y2 > r1.y1


def test_aggregate_frame_scores_deduplicates_parent_frames_and_uses_formula() -> None:
    records = [
        {"parent_frame_id": "V4::900", "video_id": "V4", "frame_idx": 900, "time_s": 30.0, "is_global": True, "crop_id": "full", "crop_box": [0, 0, 1920, 1072]},
        {"parent_frame_id": "V4::900", "video_id": "V4", "frame_idx": 900, "time_s": 30.0, "is_global": False, "crop_id": "r1c1", "crop_box": [591, 480, 1329, 1072]},
        {"parent_frame_id": "V4::900", "video_id": "V4", "frame_idx": 900, "time_s": 30.0, "is_global": False, "crop_id": "r1c2", "crop_box": [1182, 480, 1920, 1072]},
        {"parent_frame_id": "V1::120", "video_id": "V1", "frame_idx": 120, "time_s": 4.0, "is_global": True, "crop_id": "full", "crop_box": [0, 0, 1920, 1080]},
        {"parent_frame_id": "V1::120", "video_id": "V1", "frame_idx": 120, "time_s": 4.0, "is_global": False, "crop_id": "r0c0", "crop_box": [0, 0, 738, 600]},
    ]
    # Simulate Q11: V4 has lower global score (0.24) than V1 (0.27), but a high local crop (0.34).
    raw_scores = np.array([0.24, 0.34, 0.31, 0.27, 0.25], dtype=np.float32)

    ranked = aggregate_frame_scores(raw_scores, records, alpha=0.5)
    # Exactly 2 unique parent frames — no duplicate entries from multiple high-scoring V4 crops!
    assert len(ranked) == 2
    assert ranked[0]["parent_frame_id"] == "V4::900"
    assert ranked[0]["video_id"] == "V4"
    assert ranked[0]["time_s"] == 30.0
    assert ranked[0]["best_crop_id"] == "r1c1"
    assert np.isclose(ranked[0]["score_raw"], 0.5 * 0.24 + 0.5 * 0.34, atol=1e-6)
    assert ranked[1]["parent_frame_id"] == "V1::120"
    assert np.isclose(ranked[1]["score_raw"], 0.5 * 0.27 + 0.5 * 0.25, atol=1e-6)


def test_small_target_in_crop_beats_global_distractor_end_to_end(tmp_path: Path) -> None:
    """Reproduces the Q11 failure mode synthetically:
    - V_distractor @ 0.0s has moderately greenish full frame (no bright small patch).
    - V_target @ 1.0s has a neutral gray background with a small bright green patch on the edge
      that gets diluted in the full-frame average but dominates its local spatial tile.
    """
    videos_dir = tmp_path / "videos"
    videos_dir.mkdir()
    w, h, fps = 300, 200, 2.0
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")

    # Distractor video: uniform slightly-greenish frame (BGR)
    vw_d = cv2.VideoWriter(str(videos_dir / "V_distractor.avi"), fourcc, fps, (w, h))
    distractor_frame = np.full((h, w, 3), (60, 120, 60), dtype=np.uint8)
    vw_d.write(distractor_frame)
    vw_d.release()

    # Target video: frame 0 (0.0s) plain gray; frame 2 (1.0s) gray + small pure-green patch on far left edge!
    vw_t = cv2.VideoWriter(str(videos_dir / "V_target.avi"), fourcc, fps, (w, h))
    gray_frame = np.full((h, w, 3), (120, 120, 120), dtype=np.uint8)
    target_frame = gray_frame.copy()
    target_frame[105:195, 5:95] = (0, 255, 0)  # small green target inside bottom-left tile
    vw_t.write(gray_frame)
    vw_t.write(gray_frame)
    vw_t.write(target_frame)
    vw_t.release()

    index_dir = tmp_path / "mc_index"
    embedder = _SpatialColorEmbedder()
    meta = build_multicrop_index(
        videos_dir=videos_dir,
        out_dir=index_dir,
        sample_interval_s=0.5,
        crop_cols=3,
        crop_rows=2,
        crop_overlap=0.20,
        embedder=embedder,
    )

    assert meta["stats"]["num_frames_indexed"] == 4  # 1 distractor + 3 target frames
    assert meta["stats"]["num_global_embeddings"] == 4
    assert meta["stats"]["num_crop_embeddings"] == 24  # 4 * 6 tiles

    # Confirm every crop metadata entry carries valid parent traceability.
    for rec in meta["frames"]:
        assert rec["parent_frame_id"].startswith(rec["video_id"] + "::")
        assert isinstance(rec["time_s"], (int, float))
        assert len(rec["crop_box"]) == 4

    queries_path = tmp_path / "queries.json"
    queries_path.write_text(json.dumps([{"id": "Q_SMALL", "text": "find the small green object"}]), encoding="utf-8")

    # Baseline global-only (alpha=1.0) gets fooled by the distractor's global tint.
    out_global = tmp_path / "answers_global.json"
    res_global, _, _ = search_multicrop_queries(
        index_dir=index_dir,
        queries_path=queries_path,
        out_path=out_global,
        alpha=1.0,
        embedder=embedder,
    )
    assert res_global[0]["video_id"] == "V_distractor"

    # Multi-crop retrieval (alpha=0.5) surfaces the exact target frame V_target @ 1.0s with zero duplicates.
    out_mc = tmp_path / "answers_mc.json"
    details_mc = tmp_path / "details_mc.json"
    res_mc, _, details = search_multicrop_queries(
        index_dir=index_dir,
        queries_path=queries_path,
        out_path=out_mc,
        alpha=0.5,
        embedder=embedder,
        details_out=details_mc,
        top_k_details=10,
    )
    assert res_mc[0]["id"] == "Q_SMALL"
    assert res_mc[0]["status"] == "FOUND"
    assert res_mc[0]["video_id"] == "V_target"
    assert res_mc[0]["time_s"] == 1.0

    top_frames = details[0]["top_frames"]
    parent_ids = [f["parent_frame_id"] for f in top_frames]
    assert len(parent_ids) == len(set(parent_ids)), "Duplicate parent frames found in top-k results!"
    assert top_frames[0]["best_crop_id"] == "r1c0"  # bottom-left tile containing the small green target
    assert top_frames[0]["max_crop_score"] > top_frames[0]["global_score"]
    assert set(res_mc[0].keys()) == {"id", "status", "video_id", "time_s", "score"}


def test_extract_crops_preserves_dimensions_and_edge_pixels() -> None:
    arr = np.zeros((100, 180, 3), dtype=np.uint8)
    arr[99, 179] = [255, 0, 128]  # bottom-right corner pixel
    im = Image.fromarray(arr)
    regions = generate_crop_regions(180, 100, cols=3, rows=2, overlap=0.20, include_global=True)
    crops = extract_crops(im, regions)
    assert len(crops) == 7
    # Bottom-right tile must contain the corner pixel.
    br_crop = crops[-1]
    assert list(br_crop.getpixel((br_crop.width - 1, br_crop.height - 1))) == [255, 0, 128]
