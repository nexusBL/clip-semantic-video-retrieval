"""Build and persist a Stage 2 multi-crop tiled CLIP embedding index."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from src.clip_model import DEFAULT_MODEL_NAME, CLIPEmbedder, l2_normalize
from src.indexer import (
    EMBEDDINGS_FILENAME,
    METADATA_FILENAME,
    ImageEmbedder,
    _collect_environment_versions,
    _directory_size_bytes,
)
from src.multicrop import extract_crops, generate_crop_regions
from src.video_processor import discover_videos, sample_video_frames

logger = logging.getLogger(__name__)

MULTICROP_SCHEMA_VERSION = "2.0-multicrop"


def build_multicrop_index(
    videos_dir: Path,
    out_dir: Path,
    model_name: str = DEFAULT_MODEL_NAME,
    sample_interval_s: float = 0.5,
    batch_size: int = 28,
    device: str = "auto",
    dedup_threshold: float = 0.0,
    crop_cols: int = 3,
    crop_rows: int = 2,
    crop_overlap: float = 0.20,
    embedder: ImageEmbedder | None = None,
) -> dict:
    """Index videos using one full-frame view plus overlapping spatial crops per sampled frame.

    Preserves exact traceability from every crop embedding back to its parent
    ``video_id``, ``frame_idx``, ``time_s``, and ``parent_frame_id``.
    """
    t_start = time.perf_counter()
    video_paths = discover_videos(videos_dir)
    if not video_paths:
        raise FileNotFoundError(f"No supported video files found in: {videos_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)

    model_load_t0 = time.perf_counter()
    active_embedder = embedder or CLIPEmbedder(model_name=model_name, device=device)
    model_load_s = round(time.perf_counter() - model_load_t0, 3)

    peak_gpu_mb: float | None = None
    torch_mod = None
    try:
        import torch as _torch

        torch_mod = _torch
        if _torch.cuda.is_available():
            _torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass

    all_embeddings: list[np.ndarray] = []
    frame_records: list[dict] = []
    videos_meta: dict[str, dict] = {}
    num_videos_indexed = 0
    num_videos_failed = 0
    total_parent_frames = 0
    total_crop_embeddings = 0
    total_global_embeddings = 0
    total_decode_s = 0.0
    total_embed_s = 0.0

    for video_path in video_paths:
        video_id = video_path.stem
        logger.info(
            "Processing video '%s' (%s) with full frame + %dx%d overlapping crops (overlap=%.2f) ...",
            video_id,
            video_path.name,
            crop_cols,
            crop_rows,
            crop_overlap,
        )
        video_t0 = time.perf_counter()

        try:
            frame_iter, meta = sample_video_frames(
                video_path=video_path,
                sample_interval_s=sample_interval_s,
                dedup_threshold=dedup_threshold,
                video_id=video_id,
            )
        except Exception as exc:
            num_videos_failed += 1
            logger.error("Skipping unreadable video '%s': %s", video_path.name, exc)
            videos_meta[video_id] = {
                "video_id": video_id,
                "filename": video_path.name,
                "status": "FAILED",
                "error": str(exc),
            }
            continue

        regions = generate_crop_regions(
            width=meta.width,
            height=meta.height,
            cols=crop_cols,
            rows=crop_rows,
            overlap=crop_overlap,
            include_global=True,
        )

        batch_images: list[Image.Image] = []
        batch_meta: list[dict] = []
        video_parent_frames = 0
        video_embeddings = 0
        video_embed_s = 0.0

        def _flush_batch() -> None:
            nonlocal batch_images, batch_meta, video_embeddings, video_embed_s
            if not batch_images:
                return
            et0 = time.perf_counter()
            vecs = active_embedder.encode_images(batch_images, batch_size=batch_size)
            vecs = l2_normalize(vecs)
            video_embed_s += time.perf_counter() - et0

            all_embeddings.append(vecs.astype(np.float32, copy=False))
            base_idx = len(frame_records)
            for offset, rec in enumerate(batch_meta):
                rec["embedding_idx"] = base_idx + offset
                frame_records.append(rec)
            video_embeddings += len(batch_meta)
            batch_images = []
            batch_meta = []

        try:
            for sampled in frame_iter:
                video_parent_frames += 1
                parent_id = f"{sampled.video_id}::{sampled.frame_idx}"
                crops = extract_crops(sampled.image, regions)
                for reg, crop_img in zip(regions, crops):
                    batch_images.append(crop_img)
                    rec: dict = {
                        "embedding_idx": -1,
                        "parent_frame_id": parent_id,
                        "video_id": sampled.video_id,
                        "frame_idx": sampled.frame_idx,
                        "time_s": round(float(sampled.time_s), 3),
                        "timestamp_source": sampled.timestamp_source,
                        "crop_id": reg.crop_id,
                        "is_global": reg.is_global,
                        "crop_box": reg.to_box(),
                    }
                    if sampled.pos_msec_s is not None:
                        rec["pos_msec_s"] = round(float(sampled.pos_msec_s), 3)
                    batch_meta.append(rec)
                    if reg.is_global:
                        total_global_embeddings += 1
                    else:
                        total_crop_embeddings += 1

                if len(batch_images) >= batch_size:
                    _flush_batch()

            _flush_batch()
        except Exception as exc:
            num_videos_failed += 1
            logger.error("Error while decoding/encoding '%s': %s", video_path.name, exc)
            videos_meta[video_id] = {
                **meta.to_dict(),
                "status": "FAILED",
                "error": str(exc),
            }
            continue

        elapsed_video = time.perf_counter() - video_t0
        video_decode_s = max(0.0, elapsed_video - video_embed_s)
        total_decode_s += video_decode_s
        total_embed_s += video_embed_s

        if video_parent_frames == 0:
            num_videos_failed += 1
            videos_meta[video_id] = {
                **meta.to_dict(),
                "status": "EMPTY",
                "error": "No decodable frames extracted from video.",
            }
            continue

        num_videos_indexed += 1
        total_parent_frames += video_parent_frames
        videos_meta[video_id] = {
            **meta.to_dict(),
            "sampled_frames": video_parent_frames,
            "embeddings_count": video_embeddings,
            "crops_per_frame": len(regions),
            "status": "OK",
            "elapsed_s": round(elapsed_video, 3),
            "decode_s": round(video_decode_s, 3),
            "embed_s": round(video_embed_s, 3),
            "crop_grid_boxes": [r.to_dict() for r in regions],
        }
        logger.info(
            "Indexed '%s': %d parent frames -> %d embeddings in %.2fs (decode=%.2fs, embed=%.2fs).",
            video_id,
            video_parent_frames,
            video_embeddings,
            elapsed_video,
            video_decode_s,
            video_embed_s,
        )

    if not all_embeddings:
        raise RuntimeError(
            f"Multi-crop indexing produced 0 embeddings across {len(video_paths)} video(s)."
        )

    if torch_mod is not None and torch_mod.cuda.is_available():
        peak_gpu_mb = round(torch_mod.cuda.max_memory_allocated() / 1e6, 2)

    embeddings_matrix = l2_normalize(np.vstack(all_embeddings).astype(np.float32, copy=False))
    np.save(out_dir / EMBEDDINGS_FILENAME, embeddings_matrix)
    indexing_time_s = round(time.perf_counter() - t_start, 3)

    metadata: dict = {
        "schema_version": MULTICROP_SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": {
            "name": active_embedder.model_name,
            "revision": active_embedder.revision,
            "embedding_dim": int(embeddings_matrix.shape[1]),
            "normalized": True,
            "similarity_metric": "cosine",
        },
        "sampling": {
            "strategy": "uniform_temporal_multicrop",
            "sample_interval_s": float(sample_interval_s),
            "dedup_threshold": float(dedup_threshold),
            "frame_resolution": f"native decode -> full + {crop_cols}x{crop_rows} crops -> CLIP {active_embedder.input_image_size}",
        },
        "multicrop": {
            "include_global": True,
            "cols": int(crop_cols),
            "rows": int(crop_rows),
            "overlap": float(crop_overlap),
            "views_per_frame": 1 + int(crop_cols) * int(crop_rows),
        },
        "environment": {
            "device": active_embedder.device_label,
            "versions": _collect_environment_versions(),
        },
        "stats": {
            "num_videos_found": len(video_paths),
            "num_videos_indexed": num_videos_indexed,
            "num_videos_failed": num_videos_failed,
            "num_frames_indexed": total_parent_frames,
            "num_global_embeddings": total_global_embeddings,
            "num_crop_embeddings": total_crop_embeddings,
            "num_total_embeddings": int(embeddings_matrix.shape[0]),
            "model_load_s": model_load_s,
            "decode_time_s": round(total_decode_s, 3),
            "embed_time_s": round(total_embed_s, 3),
            "indexing_time_s": indexing_time_s,
            "peak_gpu_allocated_mb": peak_gpu_mb,
            "index_size_bytes": 0,
        },
        "videos": videos_meta,
        "frames": frame_records,
    }

    meta_path = out_dir / METADATA_FILENAME
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    size_bytes = _directory_size_bytes(out_dir)
    metadata["stats"]["index_size_bytes"] = size_bytes
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    final_size = _directory_size_bytes(out_dir)
    if final_size != size_bytes:
        metadata["stats"]["index_size_bytes"] = final_size
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    logger.info(
        "Saved multi-crop index to '%s': %d parent frames (%d global + %d crop = %d vectors), "
        "size=%.2f MB, total_time=%.2fs, peak_gpu=%s MB.",
        out_dir,
        total_parent_frames,
        total_global_embeddings,
        total_crop_embeddings,
        embeddings_matrix.shape[0],
        final_size / (1024.0 * 1024.0),
        indexing_time_s,
        peak_gpu_mb,
    )
    return metadata
