"""Deterministic offline tests for Stage 3 missing-match rejection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest
from PIL import Image

from src.clip_model import l2_normalize
from src.rejection import (
    RejectionConfig,
    compute_diagnostic_signals,
    decide_acceptance,
    extract_focal_phrase,
    format_query_answer,
)
from stage3_main import search_with_rejection


class _DeterministicEmbedder:
    """Offline fake embedder separating genuine vs absent focal-object vectors."""

    model_name = "fake/stage3-rejection-test"
    device_label = "cpu (fake)"

    def encode_texts(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        rows = []
        for t in texts:
            low = t.lower()
            if "yellow motorcycle helmet" in low:
                # High scene overlap with hallway on full query, low isolated helmet vector.
                if "a photo of" in low:
                    rows.append([0.1, 0.99, 0.0])
                else:
                    rows.append([0.95, 0.1, 0.0])
            elif "white bus" in low:
                rows.append([0.98, 0.05, 0.0])
            else:
                rows.append([0.8, 0.2, 0.0])
        return l2_normalize(np.array(rows, dtype=np.float32))


def test_extract_focal_phrase_general_patterns() -> None:
    assert (
        extract_focal_phrase("Find a person in the locker-lined hallway wearing a bright yellow motorcycle helmet.")
        == "bright yellow motorcycle helmet"
    )
    assert (
        extract_focal_phrase("Show a cyclist riding across the wooden floor of the gym.")
        == "a cyclist on a bicycle"
    )
    assert (
        extract_focal_phrase("Find a bright yellow school bus driving past the parked cars.")
        == "bright yellow school bus"
    )
    assert (
        extract_focal_phrase("Show a large white bus passing through the foreground of a parking lot.")
        == "large white bus"
    )


def test_decide_acceptance_threshold_boundaries() -> None:
    cfg = RejectionConfig(mode="focal_object", focal_threshold=0.235)
    # Exact threshold -> accepted (FOUND)
    ok_exact, _ = decide_acceptance({"focal_max_sim": 0.235, "focal_max_sim_raw": 0.235}, cfg)
    assert ok_exact is True

    # Just below threshold -> rejected (NOT_FOUND)
    ok_below, _ = decide_acceptance({"focal_max_sim": 0.2349, "focal_max_sim_raw": 0.2349}, cfg)
    assert ok_below is False

    # Combined threshold mode also respected
    cfg_comb = RejectionConfig(mode="combined_threshold", combined_threshold=0.26)
    ok_c, _ = decide_acceptance({"combined_score": 0.25, "focal_max_sim": 0.9}, cfg_comb)
    assert ok_c is False


def test_format_query_answer_exact_schemas() -> None:
    top1 = {"video_id": "V2", "time_s": 20.0, "score": 0.2863}
    found = format_query_answer("Q02", top1, accepted=True)
    assert found == {"id": "Q02", "status": "FOUND", "video_id": "V2", "time_s": 20.0, "score": 0.2863}

    not_found = format_query_answer("Q18", top1, accepted=False)
    assert not_found == {"id": "Q18", "status": "NOT_FOUND"}
    assert set(not_found.keys()) == {"id", "status"}


def test_search_with_rejection_handles_genuine_and_high_score_negative(tmp_path: Path) -> None:
    # Build tiny valid persisted multi-crop index with 2 parent frames x 2 views each.
    index_dir = tmp_path / "idx"
    index_dir.mkdir()
    embeddings = l2_normalize(
        np.array(
            [
                [0.98, 0.05, 0.0],  # V_bus::0 full
                [0.99, 0.04, 0.0],  # V_bus::0 crop
                [0.95, 0.05, 0.0],  # V_hall::0 full (high scene similarity, NO helmet!)
                [0.95, 0.06, 0.0],  # V_hall::0 crop
            ],
            dtype=np.float32,
        )
    )
    np.save(index_dir / "embeddings.npy", embeddings)
    meta = {
        "model": {"name": "fake/stage3-rejection-test", "embedding_dim": 3},
        "stats": {"num_frames_indexed": 2},
        "frames": [
            {"embedding_idx": 0, "parent_frame_id": "V_bus::0", "video_id": "V_bus", "frame_idx": 0, "time_s": 0.0, "is_global": True, "crop_id": "full", "crop_box": [0, 0, 100, 100]},
            {"embedding_idx": 1, "parent_frame_id": "V_bus::0", "video_id": "V_bus", "frame_idx": 0, "time_s": 0.0, "is_global": False, "crop_id": "r0c0", "crop_box": [0, 0, 50, 50]},
            {"embedding_idx": 2, "parent_frame_id": "V_hall::0", "video_id": "V_hall", "frame_idx": 0, "time_s": 10.0, "is_global": True, "crop_id": "full", "crop_box": [0, 0, 100, 100]},
            {"embedding_idx": 3, "parent_frame_id": "V_hall::0", "video_id": "V_hall", "frame_idx": 0, "time_s": 10.0, "is_global": False, "crop_id": "r0c0", "crop_box": [0, 0, 50, 50]},
        ],
    }
    (index_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    queries_path = tmp_path / "queries.json"
    queries_path.write_text(
        json.dumps(
            [
                {"id": "Q_GEN", "text": "Show a large white bus passing through the lot."},
                {"id": "Q_NEG", "text": "Find a person in the hallway wearing a bright yellow motorcycle helmet."},
                {"id": "Q_EMPTY", "text": "   "},
            ]
        ),
        encoding="utf-8",
    )

    out_path = tmp_path / "answers.json"
    details_path = tmp_path / "details.json"
    cfg = RejectionConfig(mode="focal_object", focal_threshold=0.50)

    results, metrics, details = search_with_rejection(
        index_dir=index_dir,
        queries_path=queries_path,
        out_path=out_path,
        alpha=0.5,
        rejection_config=cfg,
        embedder=_DeterministicEmbedder(),
        details_out=details_path,
    )

    assert len(results) == 3
    # Genuine white bus kept in exact FOUND schema.
    assert results[0]["id"] == "Q_GEN"
    assert results[0]["status"] == "FOUND"
    assert results[0]["video_id"] == "V_bus"
    assert set(results[0].keys()) == {"id", "status", "video_id", "time_s", "score"}

    # High-score hallway distractor for absent yellow helmet rejected in exact NOT_FOUND schema!
    assert results[1] == {"id": "Q_NEG", "status": "NOT_FOUND"}
    assert details[1]["signals"]["combined_score"] > 0.90  # proves raw combined score was high!
    assert details[1]["signals"]["focal_max_sim"] < 0.50  # proves isolated focal signal rejected it!

    # Empty query handled without crashing.
    assert results[2] == {"id": "Q_EMPTY", "status": "INVALID_QUERY"}
    assert metrics["num_found"] == 1
    assert metrics["num_not_found"] == 1
