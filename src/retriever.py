"""Load a persisted index and answer natural-language queries via cosine similarity."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np

from src.clip_model import CLIPEmbedder, l2_normalize
from src.indexer import EMBEDDINGS_FILENAME, METADATA_FILENAME

logger = logging.getLogger(__name__)


class TextEmbedder(Protocol):
    """Protocol for text embedding providers (supports lightweight test doubles)."""

    model_name: str
    device_label: str

    def encode_texts(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        ...


def load_index(index_dir: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Load and validate persisted embeddings and metadata from ``index_dir``."""
    emb_path = index_dir / EMBEDDINGS_FILENAME
    meta_path = index_dir / METADATA_FILENAME

    if not index_dir.is_dir():
        raise FileNotFoundError(f"Index directory does not exist: {index_dir}")
    if not emb_path.is_file():
        raise FileNotFoundError(f"Missing embeddings file: {emb_path}")
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing metadata file: {meta_path}")

    embeddings = np.load(emb_path)
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    if embeddings.ndim != 2:
        raise ValueError(f"Expected 2D embeddings matrix, got shape {embeddings.shape}")

    frames = metadata.get("frames", [])
    if embeddings.shape[0] != len(frames):
        raise ValueError(
            f"Index mismatch: embeddings has {embeddings.shape[0]} rows, "
            f"metadata has {len(frames)} frames."
        )
    if embeddings.shape[0] == 0:
        raise ValueError("Loaded index contains 0 frame embeddings.")

    # Ensure float32 and L2-normalized for exact cosine similarity via dot product.
    embeddings = l2_normalize(embeddings.astype(np.float32, copy=False))
    return embeddings, metadata


def load_queries(queries_path: Path) -> list[Any]:
    """Load a JSON array of query objects from ``queries_path``."""
    if not queries_path.is_file():
        raise FileNotFoundError(f"Queries file does not exist: {queries_path}")
    data = json.loads(queries_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Queries file must contain a JSON array, got {type(data).__name__}.")
    return data


def search_queries(
    index_dir: Path,
    queries_path: Path,
    out_path: Path,
    device: str = "auto",
    batch_size: int = 32,
    embedder: TextEmbedder | None = None,
    metrics_out: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Search a saved index for each query in ``queries_path`` without touching videos.

    Returns ``(results, metrics)``.
    """
    load_t0 = time.perf_counter()
    embeddings, metadata = load_index(index_dir)
    index_load_ms = (time.perf_counter() - load_t0) * 1000.0

    raw_queries = load_queries(queries_path)
    if not raw_queries:
        results: list[dict[str, Any]] = []
        _write_json(out_path, results)
        metrics = {
            "index_load_ms": round(index_load_ms, 3),
            "model_load_ms": 0.0,
            "num_queries_total": 0,
            "num_queries_valid": 0,
            "num_queries_invalid": 0,
            "warm_query_latencies_ms": [],
            "avg_warm_query_latency_ms": 0.0,
            "total_search_ms": 0.0,
            "device": metadata.get("environment", {}).get("device", "unknown"),
        }
        if metrics_out is not None:
            _write_json(metrics_out, metrics)
        logger.info("Queries file is empty; wrote empty results array to %s.", out_path)
        return results, metrics

    # Validate queries while preserving exact order and count.
    results = [{} for _ in range(len(raw_queries))]
    valid_positions: list[int] = []
    valid_ids: list[str] = []
    valid_texts: list[str] = []

    for pos, item in enumerate(raw_queries):
        if not isinstance(item, dict):
            logger.warning("Malformed query at index %d (expected object, got %s).", pos, type(item).__name__)
            results[pos] = {
                "id": f"INVALID_{pos}",
                "status": "INVALID_QUERY",
                "video_id": None,
                "time_s": None,
                "score": None,
            }
            continue

        raw_id = item.get("id")
        query_id = str(raw_id).strip() if raw_id is not None and str(raw_id).strip() else f"INVALID_{pos}"
        raw_text = item.get("text")

        if not isinstance(raw_text, str) or not raw_text.strip():
            logger.warning("Invalid/empty query text for id='%s' at index %d.", query_id, pos)
            results[pos] = {
                "id": query_id,
                "status": "INVALID_QUERY",
                "video_id": None,
                "time_s": None,
                "score": None,
            }
            continue

        valid_positions.append(pos)
        valid_ids.append(query_id)
        valid_texts.append(raw_text.strip())

    model_name = metadata.get("model", {}).get("name", "openai/clip-vit-base-patch32")
    model_load_t0 = time.perf_counter()
    active_embedder = embedder
    if valid_texts and active_embedder is None:
        active_embedder = CLIPEmbedder(model_name=model_name, device=device)
    model_load_ms = (time.perf_counter() - model_load_t0) * 1000.0

    frames = metadata["frames"]
    warm_latencies_ms: list[float] = []
    search_t0 = time.perf_counter()

    if valid_texts and active_embedder is not None:
        # Check embedding dimension matches before searching.
        sample_vec = active_embedder.encode_texts([valid_texts[0]], batch_size=1)
        if sample_vec.shape[1] != embeddings.shape[1]:
            raise ValueError(
                f"Embedding dimension mismatch: index has {embeddings.shape[1]}, "
                f"model produced {sample_vec.shape[1]}."
            )
        # Warm-up pass (already encoded query 0 above; ensure GPU kernels are warmed).
        _ = embeddings @ sample_vec[0]

        # Measure per-query warm latency after index and model are loaded.
        for pos, query_id, query_text in zip(valid_positions, valid_ids, valid_texts):
            qt0 = time.perf_counter()
            q_vec = active_embedder.encode_texts([query_text], batch_size=1)[0]
            scores = embeddings @ q_vec
            best_idx = int(np.argmax(scores))
            best_score = float(scores[best_idx])
            best_frame = frames[best_idx]
            qt_ms = (time.perf_counter() - qt0) * 1000.0
            warm_latencies_ms.append(round(qt_ms, 3))

            results[pos] = {
                "id": query_id,
                "status": "FOUND",
                "video_id": str(best_frame["video_id"]),
                "time_s": round(float(best_frame["time_s"]), 3),
                "score": round(best_score, 4),
            }

    total_search_ms = (time.perf_counter() - search_t0) * 1000.0
    avg_warm_ms = float(np.mean(warm_latencies_ms)) if warm_latencies_ms else 0.0

    _write_json(out_path, results)

    metrics = {
        "index_dir": str(index_dir),
        "model_name": model_name,
        "device": active_embedder.device_label if active_embedder is not None else "none",
        "num_frames_searched": len(frames),
        "index_load_ms": round(index_load_ms, 3),
        "model_load_ms": round(model_load_ms, 3),
        "num_queries_total": len(raw_queries),
        "num_queries_valid": len(valid_texts),
        "num_queries_invalid": len(raw_queries) - len(valid_texts),
        "warm_query_latencies_ms": warm_latencies_ms,
        "avg_warm_query_latency_ms": round(avg_warm_ms, 3),
        "total_search_ms": round(total_search_ms, 3),
    }
    if metrics_out is not None:
        _write_json(metrics_out, metrics)

    logger.info(
        "Answered %d/%d valid queries -> %s (avg warm latency: %.2f ms, index load: %.2f ms).",
        len(valid_texts),
        len(raw_queries),
        out_path,
        avg_warm_ms,
        index_load_ms,
    )
    return results, metrics


def _write_json(path: Path, payload: Any) -> None:
    if path.parent and str(path.parent) not in ("", "."):
        path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
