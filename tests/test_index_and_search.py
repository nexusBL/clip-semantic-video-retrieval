"""Unit tests for embedding normalization, index persistence, retrieval, and CPU fallback."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from PIL import Image

from src.clip_model import l2_normalize, resolve_device
from src.indexer import EMBEDDINGS_FILENAME, METADATA_FILENAME, build_index
from src.retriever import load_index, search_queries


class _FakeEmbedder:
    """Deterministic RGB-channel embedder for fast offline unit testing."""

    model_name = "fake/rgb-test-model"
    revision = "test-rev-000"
    device_label = "cpu (fake)"
    embedding_dim = 3
    input_image_size = "160x120"

    def encode_images(self, images: Sequence[Image.Image], batch_size: int = 32) -> np.ndarray:
        rows = []
        for img in images:
            arr = np.asarray(img, dtype=np.float32)
            rows.append(arr.mean(axis=(0, 1)))
        return l2_normalize(np.vstack(rows))

    def encode_texts(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        rows = []
        for txt in texts:
            low = txt.lower()
            if "red" in low:
                rows.append([1.0, 0.0, 0.0])
            elif "green" in low:
                rows.append([0.0, 1.0, 0.0])
            elif "blue" in low:
                rows.append([0.0, 0.0, 1.0])
            else:
                rows.append([1.0, 1.0, 1.0])
        return l2_normalize(np.array(rows, dtype=np.float32))


def _write_color_video(path: Path, colors_bgr: list[tuple[int, int, int]], fps: float = 2.0) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (64, 48))
    for bgr in colors_bgr:
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        frame[:, :] = bgr
        writer.write(frame)
    writer.release()


def test_l2_normalize_produces_unit_vectors() -> None:
    raw = np.array([[3.0, 4.0], [0.0, 0.0], [1.0, 2.0]], dtype=np.float32)
    normed = l2_normalize(raw)
    assert normed.dtype == np.float32
    assert np.isclose(np.linalg.norm(normed[0]), 1.0, atol=1e-6)
    assert np.allclose(normed[1], [0.0, 0.0])
    assert np.isclose(np.linalg.norm(normed[2]), 1.0, atol=1e-6)


def test_resolve_device_cpu_fallback_when_cuda_unavailable() -> None:
    with patch("torch.cuda.is_available", return_value=False):
        device, label = resolve_device("cuda")
        assert device == "cpu"
        assert "cpu" in label.lower()

        auto_dev, auto_label = resolve_device("auto")
        assert auto_dev == "cpu"
        assert auto_label == "cpu"


def test_index_persistence_skips_corrupt_video_and_search_without_videos(tmp_path: Path) -> None:
    videos_dir = tmp_path / "videos"
    videos_dir.mkdir()
    _write_color_video(
        videos_dir / "V1.avi",
        colors_bgr=[(0, 0, 255), (0, 255, 0), (255, 0, 0)],  # red @ 0s, green @ 0.5s, blue @ 1.0s
        fps=2.0,
    )
    # Corrupt and empty files must be skipped gracefully without breaking valid indexing.
    (videos_dir / "V_corrupt.mp4").write_bytes(b"garbage bytes")
    (videos_dir / "V_empty.mp4").write_bytes(b"")

    index_dir = tmp_path / "index"
    embedder = _FakeEmbedder()
    meta = build_index(
        videos_dir=videos_dir,
        out_dir=index_dir,
        sample_interval_s=0.5,
        embedder=embedder,
    )

    assert (index_dir / EMBEDDINGS_FILENAME).is_file()
    assert (index_dir / METADATA_FILENAME).is_file()
    assert meta["stats"]["num_videos_found"] == 3
    assert meta["stats"]["num_videos_indexed"] == 1
    assert meta["stats"]["num_videos_failed"] == 2
    assert meta["stats"]["num_frames_indexed"] == 3
    assert meta["stats"]["index_size_bytes"] > 0

    embeddings, loaded_meta = load_index(index_dir)
    assert embeddings.shape == (3, 3)
    norms = np.linalg.norm(embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    assert loaded_meta["model"]["name"] == "fake/rgb-test-model"

    # Remove videos directory to prove search does NOT access original videos.
    for p in videos_dir.iterdir():
        p.unlink()
    videos_dir.rmdir()
    assert not videos_dir.exists()

    queries_path = tmp_path / "queries.json"
    queries_path.write_text(
        json.dumps(
            [
                {"id": "Q1", "text": "find the red frame"},
                {"id": "Q2", "text": "find the blue frame"},
                {"id": "Q_BAD_EMPTY", "text": "   "},
                {"id": "Q_BAD_MISSING"},
                "not_a_dict",
            ]
        ),
        encoding="utf-8",
    )
    answers_path = tmp_path / "answers.json"
    metrics_path = tmp_path / "metrics.json"

    results, metrics = search_queries(
        index_dir=index_dir,
        queries_path=queries_path,
        out_path=answers_path,
        embedder=embedder,
        metrics_out=metrics_path,
    )

    assert len(results) == 5
    assert metrics["num_queries_valid"] == 2
    assert metrics["num_queries_invalid"] == 3

    # Verify required output schema and retrieved timestamps.
    q1, q2, q3, q4, q5 = results
    assert set(q1.keys()) == {"id", "status", "video_id", "time_s", "score"}
    assert q1["id"] == "Q1" and q1["status"] == "FOUND" and q1["video_id"] == "V1"
    assert q1["time_s"] == 0.0 and isinstance(q1["score"], float) and q1["score"] > 0.9

    assert q2["id"] == "Q2" and q2["status"] == "FOUND" and q2["video_id"] == "V1"
    assert q2["time_s"] == 1.0 and isinstance(q2["score"], float) and q2["score"] > 0.9

    assert q3["id"] == "Q_BAD_EMPTY" and q3["status"] == "INVALID_QUERY"
    assert q4["id"] == "Q_BAD_MISSING" and q4["status"] == "INVALID_QUERY"
    assert q5["status"] == "INVALID_QUERY"

    saved_answers = json.loads(answers_path.read_text(encoding="utf-8"))
    assert saved_answers == results


def test_empty_queries_file_returns_empty_array(tmp_path: Path) -> None:
    videos_dir = tmp_path / "videos"
    videos_dir.mkdir()
    _write_color_video(videos_dir / "V1.avi", colors_bgr=[(10, 20, 30)], fps=1.0)
    index_dir = tmp_path / "index"
    build_index(videos_dir=videos_dir, out_dir=index_dir, sample_interval_s=1.0, embedder=_FakeEmbedder())

    queries_path = tmp_path / "empty_queries.json"
    queries_path.write_text("[]", encoding="utf-8")
    answers_path = tmp_path / "empty_answers.json"

    results, metrics = search_queries(
        index_dir=index_dir,
        queries_path=queries_path,
        out_path=answers_path,
        embedder=_FakeEmbedder(),
    )
    assert results == []
    assert json.loads(answers_path.read_text(encoding="utf-8")) == []
    assert metrics["num_queries_total"] == 0


def test_load_index_detects_corruption(tmp_path: Path) -> None:
    index_dir = tmp_path / "bad_index"
    index_dir.mkdir()
    np.save(index_dir / EMBEDDINGS_FILENAME, np.ones((2, 3), dtype=np.float32))
    (index_dir / METADATA_FILENAME).write_text(json.dumps({"frames": [{"video_id": "V1", "time_s": 0.0}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch"):
        load_index(index_dir)
