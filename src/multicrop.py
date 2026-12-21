"""Multi-crop spatial tiling utilities and parent-frame score aggregation."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class CropRegion:
    """Pixel bounding box ``[x1, y1, x2, y2)`` inside a source video frame."""

    crop_id: str
    is_global: bool
    x1: int
    y1: int
    x2: int
    y2: int
    row: int | None = None
    col: int | None = None

    def to_box(self) -> list[int]:
        return [self.x1, self.y1, self.x2, self.y2]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_axis_intervals(length: int, count: int, overlap: float) -> list[tuple[int, int]]:
    """Compute ``count`` overlapping integer intervals spanning ``[0, length]`` exactly."""
    if length <= 0:
        raise ValueError(f"Frame dimension must be positive, got {length}")
    if count <= 0:
        raise ValueError(f"Tile count must be positive, got {count}")
    if not (0.0 <= overlap < 1.0):
        raise ValueError(f"overlap must be in [0.0, 1.0), got {overlap}")
    if count == 1:
        return [(0, length)]

    # Solve: tile + (count - 1) * tile * (1 - overlap) = length
    span_factor = float(count) - float(count - 1) * overlap
    tile_size = min(length, max(1, int(math.ceil(length / span_factor))))

    # Distribute starting positions evenly from 0 to (length - tile_size) so both edges are covered.
    max_start = length - tile_size
    intervals: list[tuple[int, int]] = []
    for idx in range(count):
        if max_start <= 0:
            start = 0
        else:
            start = int(round(idx * max_start / (count - 1)))
        end = min(length, start + tile_size)
        # Ensure the final interval reaches the exact far edge.
        if idx == count - 1:
            end = length
            start = max(0, length - tile_size)
        intervals.append((start, end))
    return intervals


def generate_crop_regions(
    width: int,
    height: int,
    cols: int = 3,
    rows: int = 2,
    overlap: float = 0.20,
    include_global: bool = True,
) -> list[CropRegion]:
    """Generate the full-frame region plus overlapping ``cols x rows`` spatial tiles.

    Every edge pixel (left, right, top, bottom) is guaranteed to belong to at
    least one tile.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid frame dimensions: {width}x{height}")
    if cols <= 0 or rows <= 0:
        raise ValueError(f"Invalid crop grid ({cols}x{rows}); both must be positive.")

    regions: list[CropRegion] = []
    if include_global:
        regions.append(CropRegion(crop_id="full", is_global=True, x1=0, y1=0, x2=width, y2=height))

    xs = _compute_axis_intervals(width, cols, overlap)
    ys = _compute_axis_intervals(height, rows, overlap)
    for r_idx, (y1, y2) in enumerate(ys):
        for c_idx, (x1, x2) in enumerate(xs):
            regions.append(
                CropRegion(
                    crop_id=f"r{r_idx}c{c_idx}",
                    is_global=False,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    row=r_idx,
                    col=c_idx,
                )
            )
    return regions


def extract_crops(image: Image.Image, regions: list[CropRegion]) -> list[Image.Image]:
    """Crop a PIL image according to ``regions`` without mutating the source image."""
    crops: list[Image.Image] = []
    for reg in regions:
        if reg.is_global and reg.x1 == 0 and reg.y1 == 0 and reg.x2 == image.width and reg.y2 == image.height:
            crops.append(image)
        else:
            crops.append(image.crop((reg.x1, reg.y1, reg.x2, reg.y2)))
    return crops


def aggregate_frame_scores(
    raw_scores: np.ndarray,
    frame_records: list[dict[str, Any]],
    alpha: float = 0.5,
) -> list[dict[str, Any]]:
    """Aggregate global + crop cosine similarities into deduplicated parent-frame rankings.

    Aggregation formula for each unique parent frame ``f``:
        ``score(f) = alpha * global_similarity(f) + (1 - alpha) * max_crop_similarity(f)``

    If a parent frame has only global entries (no crop tiles), ``max_crop_similarity``
    falls back to ``global_similarity``; if it has only crop entries, ``global_similarity``
    falls back to ``max_crop_similarity``. Multiple hits from the same parent frame
    always collapse into exactly one ranked entry.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")
    if raw_scores.ndim != 1 or len(raw_scores) != len(frame_records):
        raise ValueError(
            f"Score/metadata mismatch: {len(raw_scores)} scores vs {len(frame_records)} records."
        )

    grouped: dict[str, dict[str, Any]] = {}
    for idx, rec in enumerate(frame_records):
        if not isinstance(rec, dict):
            continue
        vid = rec.get("video_id")
        frame_idx = rec.get("frame_idx")
        time_s = rec.get("time_s")
        if vid is None or time_s is None:
            continue

        # Prefer explicit parent_frame_id, falling back cleanly to (video_id, frame_idx/time_s).
        parent_id = str(
            rec.get("parent_frame_id")
            if rec.get("parent_frame_id") is not None
            else f"{vid}::{frame_idx if frame_idx is not None else round(float(time_s), 3)}"
        )
        score = float(raw_scores[idx])
        is_global = bool(rec.get("is_global", rec.get("crop_id", "full") == "full"))
        crop_id = str(rec.get("crop_id", "full" if is_global else f"crop_{idx}"))
        crop_box = rec.get("crop_box")

        entry = grouped.get(parent_id)
        if entry is None:
            entry = {
                "parent_frame_id": parent_id,
                "video_id": str(vid),
                "frame_idx": int(frame_idx) if frame_idx is not None else None,
                "time_s": float(time_s),
                "first_embedding_idx": idx,
                "global_score": None,
                "max_crop_score": None,
                "best_crop_id": None,
                "best_crop_box": None,
                "num_crops_seen": 0,
            }
            grouped[parent_id] = entry

        if is_global:
            if entry["global_score"] is None or score > entry["global_score"]:
                entry["global_score"] = score
        else:
            entry["num_crops_seen"] += 1
            if entry["max_crop_score"] is None or score > entry["max_crop_score"]:
                entry["max_crop_score"] = score
                entry["best_crop_id"] = crop_id
                entry["best_crop_box"] = crop_box

    ranked: list[dict[str, Any]] = []
    for entry in grouped.values():
        g = entry["global_score"]
        c = entry["max_crop_score"]
        if g is None and c is None:
            continue
        if g is None:
            g = c
        if c is None:
            c = g
            best_crop_id = "full"
            best_crop_box = None
        else:
            best_crop_id = entry["best_crop_id"]
            best_crop_box = entry["best_crop_box"]

        combined = alpha * float(g) + (1.0 - alpha) * float(c)
        ranked.append(
            {
                "parent_frame_id": entry["parent_frame_id"],
                "video_id": entry["video_id"],
                "frame_idx": entry["frame_idx"],
                "time_s": round(float(entry["time_s"]), 3),
                "score": round(float(combined), 4),
                "score_raw": float(combined),
                "global_score": round(float(g), 4),
                "max_crop_score": round(float(c), 4),
                "best_crop_id": best_crop_id,
                "best_crop_box": best_crop_box,
                "num_crops_seen": entry["num_crops_seen"],
                "_order": entry["first_embedding_idx"],
            }
        )

    # Deterministic descending sort with earliest frame embedding index as tie-breaker.
    ranked.sort(key=lambda r: (-r["score_raw"], r["_order"]))
    for item in ranked:
        item.pop("_order", None)
    return ranked
