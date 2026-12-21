"""Search a Stage 2 multi-crop CLIP index with deduplicated parent-frame aggregation."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.clip_model import CLIPEmbedder
from src.multicrop import aggregate_frame_scores
from src.retriever import TextEmbedder, _write_json, load_index, load_queries

logger = logging.getLogger(__name__)


def search_multicrop_queries(
    index_dir: Path,
    queries_path: Path,
    out_path: Path,
    alpha: float = 0.5,
    device: str = "auto",
    batch_size: int = 32,
    embedder: TextEmbedder | None = None,
    metrics_out: Path | None = None,
    details_out: Path | None = None,
    top_k_details: int = 10,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Search a multi-crop index without accessing original videos.

    Aggregates per-frame similarity as:
        ``score = alpha * global_similarity + (1 - alpha) * max_crop_similarity``

    Always preserves exact Stage 1 output schema in ``out_path`` and emits zero
    duplicate parent-frame entries in top-k details.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")

    load_t0 = time.perf_counter()
    embeddings, metadata = load_index(index_dir)
    index_load_ms = (time.perf_counter() - load_t0) * 1000.0

    raw_queries = load_queries(queries_path)
    if not raw_queries:
        _write_json(out_path, [])
        metrics = {
            "index_dir": str(index_dir),
            "alpha": float(alpha),
            "index_load_ms": round(index_load_ms, 3),
            "model_load_ms": 0.0,
            "num_queries_total": 0,
            "num_queries_valid": 0,
            "num_queries_invalid": 0,
            "warm_query_latencies_ms": [],
            "avg_warm_query_latency_ms": 0.0,
            "total_search_ms": 0.0,
        }
        if metrics_out is not None:
            _write_json(metrics_out, metrics)
        if details_out is not None:
            _write_json(details_out, [])
        return [], metrics, []

    results: list[dict[str, Any]] = [{} for _ in range(len(raw_queries))]
    details: list[dict[str, Any]] = [{} for _ in range(len(raw_queries))]
    valid_positions: list[int] = []
    valid_ids: list[str] = []
    valid_texts: list[str] = []

    for pos, item in enumerate(raw_queries):
        if not isinstance(item, dict):
            results[pos] = {
                "id": f"INVALID_{pos}",
                "status": "INVALID_QUERY",
                "video_id": None,
                "time_s": None,
                "score": None,
            }
            details[pos] = {"id": f"INVALID_{pos}", "status": "INVALID_QUERY", "top_frames": []}
            continue

        raw_id = item.get("id")
        query_id = str(raw_id).strip() if raw_id is not None and str(raw_id).strip() else f"INVALID_{pos}"
        raw_text = item.get("text")
        if not isinstance(raw_text, str) or not raw_text.strip():
            results[pos] = {
                "id": query_id,
                "status": "INVALID_QUERY",
                "video_id": None,
                "time_s": None,
                "score": None,
            }
            details[pos] = {"id": query_id, "status": "INVALID_QUERY", "top_frames": []}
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

    peak_gpu_mb: float | None = None
    torch_mod = None
    try:
        import torch as _torch

        torch_mod = _torch
    except ImportError:
        pass

    frames = metadata["frames"]
    warm_latencies_ms: list[float] = []
    search_t0 = time.perf_counter()

    if valid_texts and active_embedder is not None:
        sample_vec = active_embedder.encode_texts([valid_texts[0]], batch_size=1)
        if sample_vec.shape[1] != embeddings.shape[1]:
            raise ValueError(
                f"Embedding dimension mismatch: index has {embeddings.shape[1]}, "
                f"model produced {sample_vec.shape[1]}."
            )
        _ = embeddings @ sample_vec[0]

        for pos, query_id, query_text in zip(valid_positions, valid_ids, valid_texts):
            qt0 = time.perf_counter()
            q_vec = active_embedder.encode_texts([query_text], batch_size=1)[0]
            raw_scores = embeddings @ q_vec
            ranked_frames = aggregate_frame_scores(raw_scores, frames, alpha=alpha)
            if not ranked_frames:
                results[pos] = {
                    "id": query_id,
                    "status": "NOT_FOUND",
                    "video_id": None,
                    "time_s": None,
                    "score": None,
                }
                details[pos] = {"id": query_id, "text": query_text, "status": "NOT_FOUND", "top_frames": []}
                continue

            best = ranked_frames[0]
            qt_ms = (time.perf_counter() - qt0) * 1000.0
            warm_latencies_ms.append(round(qt_ms, 3))

            results[pos] = {
                "id": query_id,
                "status": "FOUND",
                "video_id": best["video_id"],
                "time_s": best["time_s"],
                "score": best["score"],
            }
            top_slice = [
                {k: v for k, v in item.items() if k != "score_raw"}
                for item in ranked_frames[:top_k_details]
            ]
            details[pos] = {
                "id": query_id,
                "text": query_text,
                "status": "FOUND",
                "alpha": float(alpha),
                "top1": top_slice[0],
                "top_frames": top_slice,
            }

    total_search_ms = (time.perf_counter() - search_t0) * 1000.0
    avg_warm_ms = float(np.mean(warm_latencies_ms)) if warm_latencies_ms else 0.0

    if torch_mod is not None and torch_mod.cuda.is_available():
        peak_gpu_mb = round(torch_mod.cuda.max_memory_allocated() / 1e6, 2)

    _write_json(out_path, results)
    if details_out is not None:
        _write_json(details_out, details)

    metrics = {
        "index_dir": str(index_dir),
        "model_name": model_name,
        "device": active_embedder.device_label if active_embedder is not None else "none",
        "alpha": float(alpha),
        "multicrop_config": metadata.get("multicrop"),
        "num_parent_frames": int(metadata.get("stats", {}).get("num_frames_indexed", 0)),
        "num_embeddings_searched": len(frames),
        "index_load_ms": round(index_load_ms, 3),
        "model_load_ms": round(model_load_ms, 3),
        "num_queries_total": len(raw_queries),
        "num_queries_valid": len(valid_texts),
        "num_queries_invalid": len(raw_queries) - len(valid_texts),
        "warm_query_latencies_ms": warm_latencies_ms,
        "avg_warm_query_latency_ms": round(avg_warm_ms, 3),
        "total_search_ms": round(total_search_ms, 3),
        "peak_gpu_allocated_mb": peak_gpu_mb,
    }
    if metrics_out is not None:
        _write_json(metrics_out, metrics)

    logger.info(
        "Multi-crop search answered %d/%d queries (alpha=%.2f, %d embeddings) -> %s "
        "(avg warm latency: %.2f ms, index load: %.2f ms).",
        len(valid_texts),
        len(raw_queries),
        alpha,
        len(frames),
        out_path,
        avg_warm_ms,
        index_load_ms,
    )
    return results, metrics, details
