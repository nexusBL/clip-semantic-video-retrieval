"""Stage 4 retrieval integrating temporal event-pair reasoning and text-embedding caching.

Preserves:
- Unchanged Stage 2 ``src.multicrop.aggregate_frame_scores`` (NO vectorization change).
- Unchanged Stage 3 ``src.rejection`` rules and exact FOUND / NOT_FOUND schema.
- One isolated optimization: exact-prompt ``TextEmbeddingCache``.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.clip_model import CLIPEmbedder
from src.multicrop import aggregate_frame_scores
from src.rejection import (
    RejectionConfig,
    compute_diagnostic_signals,
    decide_acceptance,
    extract_focal_phrase,
    format_query_answer,
)
from src.retriever import _write_json, load_index, load_queries
from src.temporal import (
    detect_posture_transition,
    parse_spatial_relation,
    parse_temporal_query,
    select_temporal_event_pair,
    verify_posture_transition_pair,
    verify_tile_spatial_order,
)
from src.text_cache import TextEmbeddingCache

logger = logging.getLogger(__name__)


def _sync_gpu() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def search_stage4(
    index_dir: Path,
    queries_path: Path,
    out_path: Path,
    alpha: float = 0.5,
    rejection_config: RejectionConfig | None = None,
    enable_cache: bool = True,
    temporal_min_gap_s: float = 1.0,
    temporal_min_event_score: float = 0.21,
    device: str = "auto",
    embedder: Any | None = None,
    metrics_out: Path | None = None,
    details_out: Path | None = None,
    warmup_passes: int = 1,
    timed_passes: int = 1,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Run Stage 4 search over a persisted multi-crop index without touching videos."""
    cfg = rejection_config or RejectionConfig()

    cold_t0 = time.perf_counter()
    _sync_gpu()
    idx_t0 = time.perf_counter()
    embeddings, metadata = load_index(index_dir)
    frames = metadata["frames"]
    parent_to_idxs: dict[str, list[int]] = {}
    for idx, rec in enumerate(frames):
        pid = str(rec.get("parent_frame_id", f"{rec['video_id']}::{rec['frame_idx']}"))
        parent_to_idxs.setdefault(pid, []).append(idx)
    index_load_ms = (time.perf_counter() - idx_t0) * 1000.0

    raw_queries = load_queries(queries_path)
    if not raw_queries:
        _write_json(out_path, [])
        if details_out is not None:
            _write_json(details_out, [])
        metrics = {"num_queries_total": 0, "num_found": 0, "num_not_found": 0}
        if metrics_out is not None:
            _write_json(metrics_out, metrics)
        return [], metrics, []

    model_name = metadata.get("model", {}).get("name", "openai/clip-vit-base-patch32")
    mod_t0 = time.perf_counter()
    base_embedder = embedder or CLIPEmbedder(model_name=model_name, device=device)
    _sync_gpu()
    model_load_ms = (time.perf_counter() - mod_t0) * 1000.0
    cold_start_ms = (time.perf_counter() - cold_t0) * 1000.0

    cached_embedder = TextEmbeddingCache(base_embedder, enabled=enable_cache)

    def _run_one(pos: int, item: Any) -> tuple[dict[str, Any], dict[str, Any], float]:
        if not isinstance(item, dict):
            qid = f"INVALID_{pos}"
            return {"id": qid, "status": "INVALID_QUERY"}, {"id": qid, "status": "INVALID_QUERY"}, 0.0

        raw_id = item.get("id")
        qid = str(raw_id).strip() if raw_id is not None and str(raw_id).strip() else f"INVALID_{pos}"
        raw_text = item.get("text")
        if not isinstance(raw_text, str) or not raw_text.strip():
            return {"id": qid, "status": "INVALID_QUERY"}, {"id": qid, "status": "INVALID_QUERY"}, 0.0

        qtext = raw_text.strip()
        _sync_gpu()
        qt0 = time.perf_counter()

        temporal_spec = parse_temporal_query(qtext)
        if temporal_spec is not None:
            # Temporal two-event ordering path (evaluates candidate pairs across each video's timeline).
            prompt_a = temporal_spec.event_a
            prompt_b = temporal_spec.event_b
            vecs = cached_embedder.encode_texts([prompt_a, prompt_b], batch_size=2)
            va, vb = vecs[0], vecs[1]
            ranked_a = aggregate_frame_scores(embeddings @ va, frames, alpha=alpha)
            ranked_b = aggregate_frame_scores(embeddings @ vb, frames, alpha=alpha)

            best_pair = select_temporal_event_pair(
                ranked_a,
                ranked_b,
                temporal_spec,
                min_gap_s=temporal_min_gap_s,
                min_event_score=temporal_min_event_score,
            )

            # Optional contrastive posture check for explicit bend/stand transitions so
            # two ordinary standing frames cannot satisfy a posture-change query.
            posture_check: dict[str, Any] | None = None
            posture_prompts = detect_posture_transition(temporal_spec)
            if best_pair is not None and posture_prompts is not None:
                p_vecs = cached_embedder.encode_texts([posture_prompts[0], posture_prompts[1]], batch_size=2)
                # Build lookup of parent_frame_id -> views for the video's posture verification.
                vid_target = best_pair["video_id"]
                pid_a = f"{vid_target}::{next((r['frame_idx'] for r in ranked_a if r['video_id'] == vid_target and round(float(r['time_s']), 3) == best_pair['event_a_time_s']), 0)}"
                pid_b = f"{vid_target}::{next((r['frame_idx'] for r in ranked_b if r['video_id'] == vid_target and round(float(r['time_s']), 3) == best_pair['event_b_time_s']), 0)}"
                if pid_a in parent_to_idxs and pid_b in parent_to_idxs:
                    posture_check = verify_posture_transition_pair(
                        embeddings[parent_to_idxs[pid_a]],
                        embeddings[parent_to_idxs[pid_b]],
                        p_vecs[0],
                        p_vecs[1],
                        alpha=alpha,
                    )
                    if not posture_check["verified"]:
                        # Check if ANY other ordered pair in the same video satisfies both posture margins.
                        alt_pair = None
                        cand_a_vid = [r for r in ranked_a if r["video_id"] == vid_target and float(r.get("score_raw", r["score"])) >= temporal_min_event_score][:40]
                        cand_b_vid = [r for r in ranked_b if r["video_id"] == vid_target and float(r.get("score_raw", r["score"])) >= temporal_min_event_score][:40]
                        for fa in cand_a_vid:
                            va_e = embeddings[parent_to_idxs[fa["parent_frame_id"]]]
                            for fb in cand_b_vid:
                                if float(fb["time_s"]) - float(fa["time_s"]) < temporal_min_gap_s:
                                    continue
                                vb_e = embeddings[parent_to_idxs[fb["parent_frame_id"]]]
                                chk = verify_posture_transition_pair(va_e, vb_e, p_vecs[0], p_vecs[1], alpha=alpha)
                                if chk["verified"]:
                                    ps = 0.5 * (float(fa.get("score_raw", fa["score"])) + float(fb.get("score_raw", fb["score"])))
                                    if alt_pair is None or ps > alt_pair[0]:
                                        alt_pair = (ps, fa, fb, chk)
                        if alt_pair is not None:
                            ps, fa, fb, posture_check = alt_pair
                            target_f = fa if temporal_spec.target == "a" else fb
                            best_pair = {
                                "video_id": vid_target,
                                "time_s": round(float(target_f["time_s"]), 3),
                                "frame_idx": target_f.get("frame_idx"),
                                "parent_frame_id": target_f.get("parent_frame_id"),
                                "score": round(ps, 4),
                                "score_raw": ps,
                                "event_a_time_s": round(float(fa["time_s"]), 3),
                                "event_a_score": round(float(fa.get("score_raw", fa["score"])), 4),
                                "event_b_time_s": round(float(fb["time_s"]), 3),
                                "event_b_score": round(float(fb.get("score_raw", fb["score"])), 4),
                                "order_gap_s": round(float(fb["time_s"]) - float(fa["time_s"]), 3),
                                "relation": temporal_spec.relation,
                                "target_event": temporal_spec.target,
                                "event_a_is_absence": temporal_spec.event_a_is_absence,
                            }
                        else:
                            # Visual features cannot reliably verify the posture transition -> honestly return NOT_FOUND!
                            rejected_pair = {k: v for k, v in best_pair.items() if k != "score_raw"}
                            best_pair = None
                            _sync_gpu()
                            q_ms = (time.perf_counter() - qt0) * 1000.0
                            ans = format_query_answer(qid, None, accepted=False)
                            det = {
                                "id": qid,
                                "text": qtext,
                                "mode": "temporal",
                                "status": ans["status"],
                                "temporal_spec": temporal_spec.to_dict(),
                                "rejected_temporal_pair": rejected_pair,
                                "posture_check": posture_check,
                                "reason": "posture transition not supported by visual features",
                            }
                            return ans, det, q_ms

            _sync_gpu()
            q_ms = (time.perf_counter() - qt0) * 1000.0

            if best_pair is None:
                ans = format_query_answer(qid, None, accepted=False)
                det = {
                    "id": qid,
                    "text": qtext,
                    "mode": "temporal",
                    "status": ans["status"],
                    "temporal_spec": temporal_spec.to_dict(),
                    "reason": "no valid ordered event pair above min_event_score",
                    "directional_note": (
                        "Static CLIP embeddings cannot reliably verify frame-to-frame motion direction."
                        if re_contains_direction(qtext)
                        else None
                    ),
                }
                return ans, det, q_ms

            ans = format_query_answer(qid, best_pair, accepted=True)
            det = {
                "id": qid,
                "text": qtext,
                "mode": "temporal",
                "status": ans["status"],
                "temporal_spec": temporal_spec.to_dict(),
                "temporal_pair": {k: v for k, v in best_pair.items() if k != "score_raw"},
                "posture_check": posture_check,
                "directional_note": (
                    "Order verified across timestamps; walking direction cannot be confirmed from static CLIP frames alone."
                    if re_contains_direction(qtext)
                    else None
                ),
            }
            return ans, det, q_ms

        # Non-temporal path: exact unchanged Stage 2 aggregation + Stage 3 focal-object rejection.
        qvec = cached_embedder.encode_texts([qtext], batch_size=1)[0]
        ranked = aggregate_frame_scores(embeddings @ qvec, frames, alpha=alpha)
        if not ranked:
            _sync_gpu()
            return format_query_answer(qid, None, accepted=False), {"id": qid, "text": qtext, "status": "NOT_FOUND"}, (time.perf_counter() - qt0) * 1000.0

        top1 = ranked[0]
        focal = extract_focal_phrase(qtext)
        fvec = cached_embedder.encode_texts([cfg.prompt_template.format(phrase=focal)], batch_size=1)[0]
        view_idxs = parent_to_idxs[top1["parent_frame_id"]]
        view_embs = embeddings[view_idxs]
        view_recs = [frames[i] for i in view_idxs]

        signals = compute_diagnostic_signals(ranked, view_embs, focal, fvec)
        accepted, reason = decide_acceptance(signals, cfg)

        # Optional coarse tile-order check for explicit "to the left/right of <ref>" spatial queries.
        spatial_check: dict[str, Any] | None = None
        spatial_spec = parse_spatial_relation(qtext)
        if accepted and spatial_spec is not None:
            s_vecs = cached_embedder.encode_texts(
                [
                    cfg.prompt_template.format(phrase=spatial_spec.subject_phrase),
                    cfg.prompt_template.format(phrase=spatial_spec.reference_phrase),
                ],
                batch_size=2,
            )
            spatial_check = verify_tile_spatial_order(view_recs, view_embs, s_vecs[0], s_vecs[1], spatial_spec)

        _sync_gpu()
        q_ms = (time.perf_counter() - qt0) * 1000.0

        ans = format_query_answer(qid, top1, accepted=accepted)
        det = {
            "id": qid,
            "text": qtext,
            "mode": "single_frame",
            "status": ans["status"],
            "accepted": accepted,
            "reason": reason,
            "top1_candidate": {k: v for k, v in top1.items() if k != "score_raw"},
            "signals": {k: v for k, v in signals.items() if k != "focal_max_sim_raw"},
            "spatial_check": spatial_check,
        }
        return ans, det, q_ms

    # Untimed warm-up pass(es) (populates cache when enable_cache=True).
    warmup_cache_stats: dict[str, Any] | None = None
    for _ in range(max(0, warmup_passes)):
        for pos, item in enumerate(raw_queries):
            _run_one(pos, item)
    warmup_cache_stats = cached_embedder.stats()

    # Timed pass(es) over the full query list.
    passes_data: list[dict[str, Any]] = []
    all_latencies: list[float] = []
    final_results: list[dict[str, Any]] = []
    final_details: list[dict[str, Any]] = []

    for pass_idx in range(max(1, timed_passes)):
        pass_rows: list[dict[str, Any]] = []
        p_results: list[dict[str, Any]] = []
        p_details: list[dict[str, Any]] = []
        for pos, item in enumerate(raw_queries):
            ans, det, q_ms = _run_one(pos, item)
            p_results.append(ans)
            p_details.append(det)
            all_latencies.append(q_ms)
            pass_rows.append({"id": ans["id"], "status": ans["status"], "latency_ms": round(q_ms, 3)})
        passes_data.append(
            {
                "pass": pass_idx + 1,
                "queries": pass_rows,
                "pass_total_ms": round(sum(r["latency_ms"] for r in pass_rows), 3),
            }
        )
        final_results = p_results
        final_details = p_details

    after_cache_stats = cached_embedder.stats()
    num_found = sum(1 for r in final_results if r.get("status") == "FOUND")
    num_not_found = sum(1 for r in final_results if r.get("status") == "NOT_FOUND")

    peak_gpu_mb: float | None = None
    try:
        import torch

        if torch.cuda.is_available():
            peak_gpu_mb = round(torch.cuda.max_memory_allocated() / 1e6, 2)
    except ImportError:
        pass

    _write_json(out_path, final_results)
    if details_out is not None:
        _write_json(details_out, final_details)

    metrics = {
        "pipeline": "stage4_temporal_and_text_cache",
        "index_dir": str(index_dir),
        "model_name": model_name,
        "device": getattr(base_embedder, "device_label", "unknown"),
        "cuda_synchronized": True,
        "alpha": float(alpha),
        "rejection_config": cfg.to_dict(),
        "temporal_config": {
            "min_gap_s": float(temporal_min_gap_s),
            "min_event_score": float(temporal_min_event_score),
        },
        "caching_disclosure": {
            "model_weights_disk_cache": "Hugging Face local cache (local_files_only=True fallback)",
            "query_text_embedding_cache_enabled": bool(enable_cache),
            "cached_prompt_types": [
                "full query text",
                "focal object verification prompt",
                "temporal event sub-clause prompts",
                "spatial subject/reference prompts",
            ],
            "image_embedding_cache": "index embeddings loaded in RAM once",
            "aggregation_algorithm": "unchanged src.multicrop.aggregate_frame_scores (non-vectorized)",
            "after_warmup_cache_stats": warmup_cache_stats,
            "after_timed_passes_cache_stats": after_cache_stats,
        },
        "num_parent_frames": int(metadata.get("stats", {}).get("num_frames_indexed", 0)),
        "num_embeddings_searched": len(frames),
        "cold_start": {
            "index_load_ms": round(index_load_ms, 3),
            "model_load_ms": round(model_load_ms, 3),
            "cold_total_ms": round(cold_start_ms, 3),
        },
        "num_queries": len(raw_queries),
        "num_found": num_found,
        "num_not_found": num_not_found,
        "warmup_passes": int(warmup_passes),
        "timed_passes": int(timed_passes),
        "total_timed_query_samples": len(all_latencies),
        "warm_latency_ms": {
            "mean": round(float(np.mean(all_latencies)), 3) if all_latencies else 0.0,
            "median": round(float(np.median(all_latencies)), 3) if all_latencies else 0.0,
            "p95": round(float(np.percentile(all_latencies, 95)), 3) if all_latencies else 0.0,
            "min": round(float(np.min(all_latencies)), 3) if all_latencies else 0.0,
            "max": round(float(np.max(all_latencies)), 3) if all_latencies else 0.0,
            "avg_pass_total_ms": round(float(np.mean([p["pass_total_ms"] for p in passes_data])), 3),
        },
        "peak_gpu_allocated_mb": peak_gpu_mb,
        "passes": passes_data,
    }
    if metrics_out is not None:
        _write_json(metrics_out, metrics)

    logger.info(
        "Stage 4 search (cache=%s, warmup=%d, passes=%d): %d FOUND, %d NOT_FOUND -> %s "
        "(median=%.2f ms, p95=%.2f ms).",
        enable_cache,
        warmup_passes,
        timed_passes,
        num_found,
        num_not_found,
        out_path,
        metrics["warm_latency_ms"]["median"],
        metrics["warm_latency_ms"]["p95"],
    )
    return final_results, metrics, final_details


def re_contains_direction(text: str) -> bool:
    low = text.lower()
    return any(tok in low for tok in ("walking left", "walking right", "moving left", "moving right"))
