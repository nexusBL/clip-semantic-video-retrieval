"""Deterministic offline tests for Stage 4 temporal reasoning, spatial check, and text cache."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from src.clip_model import l2_normalize
from src.stage4_retriever import search_stage4
from src.temporal import (
    TemporalQuerySpec,
    detect_posture_transition,
    parse_spatial_relation,
    parse_temporal_query,
    select_temporal_event_pair,
    verify_posture_transition_pair,
    verify_tile_spatial_order,
)
from src.text_cache import TextEmbeddingCache


class _CountingFakeEmbedder:
    """Offline fake embedder counting real encode calls to verify cache hits/misses."""

    model_name = "fake/stage4-test"
    device_label = "cpu (fake)"
    embedding_dim = 4

    def __init__(self) -> None:
        self.encode_calls = 0
        self.encoded_prompts: list[str] = []

    def encode_texts(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        self.encode_calls += len(texts)
        self.encoded_prompts.extend(texts)
        rows = []
        for t in texts:
            low = t.lower()
            if "bus" in low or "truck" in low:
                rows.append([1.0, 0.0, 0.0, 0.0])
            elif "cyclist" in low or "bicycle" in low or "scooter" in low:
                rows.append([0.0, 1.0, 0.0, 0.0])
            elif "bending" in low or "crouching" in low:
                rows.append([0.0, 0.0, 1.0, 0.0])
            elif "upright" in low or "standing" in low:
                rows.append([0.0, 0.0, 0.0, 1.0])
            else:
                rows.append([0.5, 0.5, 0.0, 0.0])
        return l2_normalize(np.array(rows, dtype=np.float32))


def test_parse_temporal_query_before_after_followed_and_unseen() -> None:
    q_before = parse_temporal_query("Show the bus crossing in front of the orange lift, before the cyclist appears.")
    assert q_before is not None and q_before.relation == "before" and q_before.target == "a"
    assert "bus" in q_before.event_a and "cyclist" in q_before.event_b

    q_after_lead = parse_temporal_query(
        "After bending down over a black bag, show the customer upright again with the bag on their shoulder at the snack table."
    )
    assert q_after_lead is not None and q_after_lead.relation == "after" and q_after_lead.target == "b"
    assert "bending" in q_after_lead.event_a and "upright" in q_after_lead.event_b

    q_followed = parse_temporal_query("A red truck passes followed by a scooter entering the lot.")
    assert q_followed is not None and q_followed.relation == "followed_by" and q_followed.target == "b"
    assert "truck" in q_followed.event_a and "scooter" in q_followed.event_b

    # Disappearance clause detection
    q_gone = parse_temporal_query("Show a pedestrian walking left after the bus and bicycle are gone.")
    assert q_gone is not None and q_gone.event_a_is_absence is True

    # Non-temporal query returns None
    assert parse_temporal_query("Find a small red fire hydrant on grass.") is None


def test_select_temporal_event_pair_order_missing_and_multiple_candidates() -> None:
    spec_before = TemporalQuerySpec(relation="before", event_a="bus", event_b="cyclist", target="a")
    spec_after = TemporalQuerySpec(relation="after", event_a="bend", event_b="upright", target="b")

    # Multiple candidates: best valid ordered pair in V2 is (18.0s, 32.0s), NOT reversed (35.0s, 10.0s)!
    ranked_a = [
        {"video_id": "V2", "time_s": 35.0, "frame_idx": 1050, "parent_frame_id": "V2::1050", "score": 0.90, "score_raw": 0.90},
        {"video_id": "V2", "time_s": 18.0, "frame_idx": 540, "parent_frame_id": "V2::540", "score": 0.80, "score_raw": 0.80},
    ]
    ranked_b = [
        {"video_id": "V2", "time_s": 10.0, "frame_idx": 300, "parent_frame_id": "V2::300", "score": 0.95, "score_raw": 0.95},
        {"video_id": "V2", "time_s": 32.0, "frame_idx": 960, "parent_frame_id": "V2::960", "score": 0.85, "score_raw": 0.85},
    ]
    pair_before = select_temporal_event_pair(ranked_a, ranked_b, spec_before, min_gap_s=1.0, min_event_score=0.2)
    assert pair_before is not None
    assert pair_before["time_s"] == 18.0  # returns earlier event A!
    assert pair_before["event_a_time_s"] == 18.0 and pair_before["event_b_time_s"] == 32.0

    pair_after = select_temporal_event_pair(ranked_a, ranked_b, spec_after, min_gap_s=1.0, min_event_score=0.2)
    assert pair_after is not None
    assert pair_after["time_s"] == 32.0  # returns later event B!

    # Reversed order only -> must reject (None)
    rev_a = [{"video_id": "V2", "time_s": 40.0, "frame_idx": 1200, "parent_frame_id": "V2::1200", "score": 0.9, "score_raw": 0.9}]
    rev_b = [{"video_id": "V2", "time_s": 10.0, "frame_idx": 300, "parent_frame_id": "V2::300", "score": 0.9, "score_raw": 0.9}]
    assert select_temporal_event_pair(rev_a, rev_b, spec_before, min_gap_s=1.0, min_event_score=0.2) is None

    # Missing first or second event (below threshold) -> must reject (None)
    weak_b = [{"video_id": "V2", "time_s": 30.0, "frame_idx": 900, "parent_frame_id": "V2::900", "score": 0.10, "score_raw": 0.10}]
    assert select_temporal_event_pair(ranked_a, weak_b, spec_before, min_gap_s=1.0, min_event_score=0.2) is None
    assert select_temporal_event_pair([], ranked_b, spec_before, min_gap_s=1.0, min_event_score=0.2) is None


def test_text_embedding_cache_hits_misses_and_clear() -> None:
    raw = _CountingFakeEmbedder()
    cache = TextEmbeddingCache(raw, enabled=True)

    v1 = cache.encode_texts(["show the bus", "show the cyclist"])
    assert raw.encode_calls == 2
    assert cache.hits == 0 and cache.misses == 2 and cache.stats()["entries"] == 2

    # Repeat lookup -> zero new encode calls!
    v2 = cache.encode_texts(["show the bus", "show the cyclist"])
    assert raw.encode_calls == 2
    assert cache.hits == 2 and cache.misses == 2
    assert np.allclose(v1, v2)

    # Clear resets store and counters
    cache.clear()
    assert cache.stats() == {"enabled": True, "entries": 0, "hits": 0, "misses": 0, "total_lookups": 0, "hit_rate": 0.0}
    _ = cache.encode_texts(["show the bus"])
    assert raw.encode_calls == 3


def test_spatial_relation_parser_and_tile_check() -> None:
    spec = parse_spatial_relation("Find a pedestrian wearing dark clothes, visible to the left of the red SUV on the same driveway.")
    assert spec is not None and spec.direction == "left" and spec.reference_phrase == "red SUV"

    records = [
        {"is_global": False, "crop_id": "r1c0", "crop_box": [0, 480, 600, 1080]},     # left
        {"is_global": False, "crop_id": "r1c2", "crop_box": [1200, 480, 1800, 1080]}, # right
    ]
    vecs = l2_normalize(np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    out_ok = verify_tile_spatial_order(records, vecs, np.array([1.0, 0.0], dtype=np.float32), np.array([0.0, 1.0], dtype=np.float32), spec)
    assert out_ok["status"] == "verified"

    out_bad = verify_tile_spatial_order(records, vecs, np.array([0.0, 1.0], dtype=np.float32), np.array([1.0, 0.0], dtype=np.float32), spec)
    assert out_bad["status"] == "contradicted"


def test_search_stage4_end_to_end_schema_and_cache(tmp_path: Path) -> None:
    index_dir = tmp_path / "idx"
    index_dir.mkdir()
    # V_bus_cyc: 10s=bus, 30s=cyclist (both full + 1 crop each)
    # V_bag: 15s=bending, 40s=upright
    embs = l2_normalize(
        np.array(
            [
                [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0],  # V_bc @ 10s (bus)
                [0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0],  # V_bc @ 30s (cyclist)
                [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0],  # V_bag @ 15s (bending)
                [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0],  # V_bag @ 40s (upright)
            ],
            dtype=np.float32,
        )
    )
    np.save(index_dir / "embeddings.npy", embs)
    frames = [
        {"embedding_idx": 0, "parent_frame_id": "V_bc::300", "video_id": "V_bc", "frame_idx": 300, "time_s": 10.0, "is_global": True, "crop_id": "full", "crop_box": [0, 0, 100, 100]},
        {"embedding_idx": 1, "parent_frame_id": "V_bc::300", "video_id": "V_bc", "frame_idx": 300, "time_s": 10.0, "is_global": False, "crop_id": "r0c0", "crop_box": [0, 0, 50, 50]},
        {"embedding_idx": 2, "parent_frame_id": "V_bc::900", "video_id": "V_bc", "frame_idx": 900, "time_s": 30.0, "is_global": True, "crop_id": "full", "crop_box": [0, 0, 100, 100]},
        {"embedding_idx": 3, "parent_frame_id": "V_bc::900", "video_id": "V_bc", "frame_idx": 900, "time_s": 30.0, "is_global": False, "crop_id": "r0c0", "crop_box": [0, 0, 50, 50]},
        {"embedding_idx": 4, "parent_frame_id": "V_bag::450", "video_id": "V_bag", "frame_idx": 450, "time_s": 15.0, "is_global": True, "crop_id": "full", "crop_box": [0, 0, 100, 100]},
        {"embedding_idx": 5, "parent_frame_id": "V_bag::450", "video_id": "V_bag", "frame_idx": 450, "time_s": 15.0, "is_global": False, "crop_id": "r0c0", "crop_box": [0, 0, 50, 50]},
        {"embedding_idx": 6, "parent_frame_id": "V_bag::1200", "video_id": "V_bag", "frame_idx": 1200, "time_s": 40.0, "is_global": True, "crop_id": "full", "crop_box": [0, 0, 100, 100]},
        {"embedding_idx": 7, "parent_frame_id": "V_bag::1200", "video_id": "V_bag", "frame_idx": 1200, "time_s": 40.0, "is_global": False, "crop_id": "r0c0", "crop_box": [0, 0, 50, 50]},
    ]
    (index_dir / "metadata.json").write_text(
        json.dumps({"model": {"name": "fake/stage4-test", "embedding_dim": 4}, "stats": {"num_frames_indexed": 4}, "frames": frames}),
        encoding="utf-8",
    )

    q_path = tmp_path / "queries.json"
    q_path.write_text(
        json.dumps(
            [
                {"id": "T1", "text": "Show the bus crossing before the cyclist appears."},
                {"id": "T2", "text": "After bending down over a bag, show the person upright again."},
                {"id": "T3", "text": "Show the cyclist before the bus appears."},  # reversed -> NOT_FOUND!
            ]
        ),
        encoding="utf-8",
    )
    out_path = tmp_path / "answers.json"
    embedder = _CountingFakeEmbedder()
    results, metrics, _ = search_stage4(
        index_dir=index_dir,
        queries_path=q_path,
        out_path=out_path,
        enable_cache=True,
        embedder=embedder,
        warmup_passes=1,
        timed_passes=3,
    )

    assert results[0]["status"] == "FOUND" and results[0]["video_id"] == "V_bc" and results[0]["time_s"] == 10.0
    assert results[1]["status"] == "FOUND" and results[1]["video_id"] == "V_bag" and results[1]["time_s"] == 40.0
    assert results[2] == {"id": "T3", "status": "NOT_FOUND"}
    assert set(results[0].keys()) == {"id", "status", "video_id", "time_s", "score"}

    # After 1 warmup pass, ALL 3 timed passes must be 100% cache hits!
    after_stats = metrics["caching_disclosure"]["after_timed_passes_cache_stats"]
    warm_stats = metrics["caching_disclosure"]["after_warmup_cache_stats"]
    assert after_stats["misses"] == warm_stats["misses"]
    assert after_stats["hits"] > 0


def test_shared_scene_propagation_prevents_unrelated_scene_match() -> None:
    """Regression test for Q23: unlocated event_a must inherit trailing scene context from event_b."""
    spec = parse_temporal_query(
        "After bending down over a black bag, show the customer upright again with the bag on their shoulder at the snack table."
    )
    assert spec is not None
    assert spec.shared_scene == "at the snack table"
    assert "at the snack table" in spec.event_a
    assert "at the snack table" in spec.event_b

    # Absence clause ("... after X are gone") must NOT inherit trailing location.
    spec_abs = parse_temporal_query("Show a pedestrian walking left at the lot after the bus is gone.")
    assert spec_abs is not None
    assert spec_abs.event_a_is_absence is True
    assert spec_abs.shared_scene is None

    # Multiple candidate videos: unrelated scene (V_wrong) vs true scene (V_right).
    # V_wrong has slightly weaker scene-conditioned pair than V_right; selector must pick V_right.
    ranked_a = [
        {"video_id": "V_wrong", "time_s": 2.0, "frame_idx": 60, "parent_frame_id": "V_wrong::60", "score": 0.25, "score_raw": 0.25},
        {"video_id": "V_right", "time_s": 20.0, "frame_idx": 600, "parent_frame_id": "V_right::600", "score": 0.27, "score_raw": 0.27},
    ]
    ranked_b = [
        {"video_id": "V_wrong", "time_s": 50.0, "frame_idx": 1500, "parent_frame_id": "V_wrong::1500", "score": 0.24, "score_raw": 0.24},
        {"video_id": "V_right", "time_s": 42.0, "frame_idx": 1260, "parent_frame_id": "V_right::1260", "score": 0.26, "score_raw": 0.26},
    ]
    best = select_temporal_event_pair(ranked_a, ranked_b, spec, min_gap_s=1.0, min_event_score=0.21)
    assert best is not None
    assert best["video_id"] == "V_right"
    assert best["time_s"] == 42.0  # requested later event B in the right scene!


def test_shared_scene_context_does_not_overwrite_existing_location() -> None:
    spec = parse_temporal_query(
        "After walking in the courtyard, show the person seated at the cafe table."
    )
    assert spec is not None
    assert spec.shared_scene is None
    assert "cafe table" not in spec.event_a


def test_posture_transition_rejects_two_standing_frames_and_accepts_genuine_sequence() -> None:
    spec = parse_temporal_query(
        "After bending down over a black bag, show the customer upright again with the bag on their shoulder at the snack table."
    )
    assert spec is not None
    prompts = detect_posture_transition(spec)
    assert prompts == ("a person bending down", "a person standing upright")

    # Orthogonal posture vectors: bending = [1, 0], upright = [0, 1]
    bend_vec = np.array([1.0, 0.0], dtype=np.float32)
    stand_vec = np.array([0.0, 1.0], dtype=np.float32)

    # Case 1: Two ordinary standing frames -> MUST reject!
    standing_a = l2_normalize(np.array([[0.1, 0.99], [0.15, 0.98]], dtype=np.float32))
    standing_b = l2_normalize(np.array([[0.1, 0.99], [0.05, 0.99]], dtype=np.float32))
    res_stand = verify_posture_transition_pair(standing_a, standing_b, bend_vec, stand_vec)
    assert res_stand["verified"] is False
    assert res_stand["margin_at_a"] < 0

    # Case 2: Genuine bending frame followed by upright frame -> MUST accept!
    bending_a = l2_normalize(np.array([[0.95, 0.2], [0.98, 0.1]], dtype=np.float32))
    res_valid = verify_posture_transition_pair(bending_a, standing_b, bend_vec, stand_vec)
    assert res_valid["verified"] is True
    assert res_valid["margin_at_a"] > 0 and res_valid["margin_at_b"] > 0

    # Case 3: Reversed posture (standing at t_a, bending at t_b) -> MUST reject!
    res_rev = verify_posture_transition_pair(standing_b, bending_a, bend_vec, stand_vec)
    assert res_rev["verified"] is False


def test_posture_transition_end_to_end_returns_not_found_for_two_standing_frames(tmp_path: Path) -> None:
    """Proves search_stage4 returns exact NOT_FOUND when posture cannot be distinguished."""
    index_dir = tmp_path / "idx"
    index_dir.mkdir()
    # Both V_hall frames are ordinary "upright/standing" vectors [0, 0, 0, 1]
    embs = l2_normalize(np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float32))
    np.save(index_dir / "embeddings.npy", embs)
    frames = [
        {"embedding_idx": 0, "parent_frame_id": "V_h::300", "video_id": "V_h", "frame_idx": 300, "time_s": 10.0, "is_global": True, "crop_id": "full", "crop_box": [0, 0, 100, 100]},
        {"embedding_idx": 1, "parent_frame_id": "V_h::300", "video_id": "V_h", "frame_idx": 300, "time_s": 10.0, "is_global": False, "crop_id": "r0c0", "crop_box": [0, 0, 50, 50]},
        {"embedding_idx": 2, "parent_frame_id": "V_h::900", "video_id": "V_h", "frame_idx": 900, "time_s": 30.0, "is_global": True, "crop_id": "full", "crop_box": [0, 0, 100, 100]},
        {"embedding_idx": 3, "parent_frame_id": "V_h::900", "video_id": "V_h", "frame_idx": 900, "time_s": 30.0, "is_global": False, "crop_id": "r0c0", "crop_box": [0, 0, 50, 50]},
    ]
    (index_dir / "metadata.json").write_text(
        json.dumps({"model": {"name": "fake/stage4-test", "embedding_dim": 4}, "stats": {"num_frames_indexed": 2}, "frames": frames}),
        encoding="utf-8",
    )
    q_path = tmp_path / "q.json"
    q_path.write_text(json.dumps([{"id": "P1", "text": "After bending down over a black bag, show the customer upright again at the snack table."}]), encoding="utf-8")
    out_path = tmp_path / "a.json"
    res, _, det = search_stage4(index_dir=index_dir, queries_path=q_path, out_path=out_path, embedder=_CountingFakeEmbedder(), temporal_min_event_score=0.0)
    assert res == [{"id": "P1", "status": "NOT_FOUND"}]
    assert det[0]["posture_check"]["verified"] is False
