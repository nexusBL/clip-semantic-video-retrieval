"""Build and persist a reproducible CLIP frame embedding index."""

from __future__ import annotations

import json
import logging
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np
from PIL import Image

from src.clip_model import DEFAULT_MODEL_NAME, CLIPEmbedder, l2_normalize
from src.video_processor import discover_videos, sample_video_frames

logger = logging.getLogger(__name__)

EMBEDDINGS_FILENAME = "embeddings.npy"
METADATA_FILENAME = "metadata.json"
INDEX_SCHEMA_VERSION = "1.0"


class ImageEmbedder(Protocol):
    """Protocol for image embedding providers (supports lightweight test doubles)."""

    model_name: str
    revision: str
    device_label: str
    embedding_dim: int
    input_image_size: str

    def encode_images(self, images: Sequence[Image.Image], batch_size: int = 32) -> np.ndarray:
        ...


def _collect_environment_versions() -> dict[str, str]:
    versions: dict[str, str] = {"python": platform.python_version()}
    for mod_name in ("torch", "transformers", "cv2", "numpy", "PIL"):
        try:
            mod = __import__(mod_name)
            versions[mod_name] = str(getattr(mod, "__version__", "installed"))
        except ImportError:
            versions[mod_name] = "not_installed"
    return versions


def _directory_size_bytes(directory: Path) -> int:
    total = 0
    for item in directory.iterdir():
        if item.is_file():
            total += item.stat().st_size
    return total


def build_index(
    videos_dir: Path,
    out_dir: Path,
    model_name: str = DEFAULT_MODEL_NAME,
    sample_interval_s: float = 0.5,
    batch_size: int = 32,
    device: str = "auto",
    dedup_threshold: float = 0.0,
    embedder: ImageEmbedder | None = None,
) -> dict:
    """Index all supported videos in ``videos_dir`` and save embeddings + metadata to ``out_dir``.

    Returns the saved metadata dictionary.
    """
    t_start = time.perf_counter()
    video_paths = discover_videos(videos_dir)
    if not video_paths:
        raise FileNotFoundError(f"No supported video files found in: {videos_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    active_embedder = embedder or CLIPEmbedder(model_name=model_name, device=device)

    all_embeddings: list[np.ndarray] = []
    frame_records: list[dict] = []
    videos_meta: dict[str, dict] = {}
    num_videos_indexed = 0
    num_videos_failed = 0
    total_skipped_dedup = 0

    for video_path in video_paths:
        video_id = video_path.stem
        logger.info("Processing video '%s' (%s) ...", video_id, video_path.name)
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
                "width": 0,
                "height": 0,
                "fps": 0.0,
                "frame_count": 0,
                "duration_s": 0.0,
                "sampled_frames": 0,
                "skipped_dedup_frames": 0,
                "status": "FAILED",
                "error": str(exc),
            }
            continue

        batch_images: list[Image.Image] = []
        batch_meta: list[dict] = []
        video_sampled = 0

        def _flush_batch() -> None:
            nonlocal batch_images, batch_meta
            if not batch_images:
                return
            vecs = active_embedder.encode_images(batch_images, batch_size=batch_size)
            vecs = l2_normalize(vecs)
            all_embeddings.append(vecs.astype(np.float32, copy=False))
            base_idx = len(frame_records)
            for offset, rec in enumerate(batch_meta):
                rec["embedding_idx"] = base_idx + offset
                frame_records.append(rec)
            batch_images = []
            batch_meta = []

        try:
            for sampled in frame_iter:
                video_sampled += 1
                batch_images.append(sampled.image)
                rec: dict = {
                    "embedding_idx": -1,
                    "video_id": sampled.video_id,
                    "frame_idx": sampled.frame_idx,
                    "time_s": round(float(sampled.time_s), 3),
                    "timestamp_source": sampled.timestamp_source,
                }
                if sampled.pos_msec_s is not None:
                    rec["pos_msec_s"] = round(float(sampled.pos_msec_s), 3)
                if sampled.frame_diff is not None:
                    rec["frame_diff"] = round(float(sampled.frame_diff), 3)
                batch_meta.append(rec)

                if len(batch_images) >= batch_size:
                    _flush_batch()

            _flush_batch()
        except Exception as exc:
            num_videos_failed += 1
            logger.error("Error while decoding/encoding '%s': %s", video_path.name, exc)
            videos_meta[video_id] = {
                **meta.to_dict(),
                "sampled_frames": video_sampled,
                "status": "FAILED",
                "error": str(exc),
            }
            continue

        elapsed_video = time.perf_counter() - video_t0
        if video_sampled == 0:
            num_videos_failed += 1
            videos_meta[video_id] = {
                **meta.to_dict(),
                "sampled_frames": 0,
                "status": "EMPTY",
                "error": "No decodable frames extracted from video.",
            }
            logger.warning("Video '%s' yielded 0 sampled frames.", video_id)
            continue

        num_videos_indexed += 1
        total_skipped_dedup += meta.skipped_dedup_frames
        videos_meta[video_id] = {
            **meta.to_dict(),
            "sampled_frames": video_sampled,
            "status": "OK",
            "elapsed_s": round(elapsed_video, 3),
        }
        logger.info(
            "Indexed '%s': %d frames in %.2fs (fps=%.2f, duration=%.2fs, %dx%d).",
            video_id,
            video_sampled,
            elapsed_video,
            meta.fps,
            meta.duration_s,
            meta.width,
            meta.height,
        )

    if not all_embeddings:
        raise RuntimeError(
            f"Indexing produced 0 embeddings across {len(video_paths)} video file(s) in {videos_dir}."
        )

    embeddings_matrix = np.vstack(all_embeddings).astype(np.float32, copy=False)
    embeddings_matrix = l2_normalize(embeddings_matrix)

    emb_path = out_dir / EMBEDDINGS_FILENAME
    meta_path = out_dir / METADATA_FILENAME
    np.save(emb_path, embeddings_matrix)

    indexing_time_s = round(time.perf_counter() - t_start, 3)

    metadata: dict = {
        "schema_version": INDEX_SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": {
            "name": active_embedder.model_name,
            "revision": active_embedder.revision,
            "embedding_dim": int(embeddings_matrix.shape[1]),
            "normalized": True,
            "similarity_metric": "cosine",
            "score_description": (
                "Cosine similarity between L2-normalized CLIP text and image embeddings "
                "(range [-1.0, 1.0]; typical valid CLIP image-text matches fall around 0.15-0.38)."
            ),
        },
        "sampling": {
            "strategy": "uniform_temporal",
            "sample_interval_s": float(sample_interval_s),
            "dedup_threshold": float(dedup_threshold),
            "frame_resolution": f"native decode -> CLIP {active_embedder.input_image_size}",
        },
        "environment": {
            "device": active_embedder.device_label,
            "versions": _collect_environment_versions(),
        },
        "stats": {
            "num_videos_found": len(video_paths),
            "num_videos_indexed": num_videos_indexed,
            "num_videos_failed": num_videos_failed,
            "num_frames_indexed": int(embeddings_matrix.shape[0]),
            "num_frames_skipped_dedup": total_skipped_dedup,
            "indexing_time_s": indexing_time_s,
            "index_size_bytes": 0,
        },
        "videos": videos_meta,
        "frames": frame_records,
    }

    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    # Update exact total disk size after both files are written.
    size_bytes = _directory_size_bytes(out_dir)
    metadata["stats"]["index_size_bytes"] = size_bytes
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    # One final write stabilizes digit-count change if any (always <= 10 bytes diff).
    final_size = _directory_size_bytes(out_dir)
    if final_size != size_bytes:
        metadata["stats"]["index_size_bytes"] = final_size
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    logger.info(
        "Saved index to '%s': %d frames from %d/%d videos, size=%.2f KB, total_time=%.2fs.",
        out_dir,
        embeddings_matrix.shape[0],
        num_videos_indexed,
        len(video_paths),
        final_size / 1024.0,
        indexing_time_s,
    )
    return metadata
