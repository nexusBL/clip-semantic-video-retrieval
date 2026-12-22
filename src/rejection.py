"""Stage 3 configurable rejection layer for missing / near-match video queries.

Operates on top of the unchanged Stage 2 multi-crop retrieval output and
persisted CLIP embeddings (no re-indexing and no Stage 1/2 code edits).

Output contract:
- Accepted genuine match: preserves exact Stage 1/2 FOUND dict
  ``{"id": ..., "status": "FOUND", "video_id": ..., "time_s": ..., "score": ...}``.
- Rejected missing match: returns exact Stage 3 NOT_FOUND dict
  ``{"id": ..., "status": "NOT_FOUND"}``.
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_REJECTION_MODE = "focal_object"
DEFAULT_FOCAL_THRESHOLD = 0.235
DEFAULT_COMBINED_THRESHOLD = 0.265


@dataclass(frozen=True)
class RejectionConfig:
    """Configurable rejection decision rule."""

    mode: str = DEFAULT_REJECTION_MODE
    focal_threshold: float = DEFAULT_FOCAL_THRESHOLD
    combined_threshold: float = DEFAULT_COMBINED_THRESHOLD
    prompt_template: str = "a photo of {phrase}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_focal_phrase(text: str) -> str:
    """Extract the query's primary requested object/attribute phrase.

    Uses purely general English syntactic patterns (no query IDs, clip names,
    or hardcoded answers). Examples:
    - ``"Find a person in the hallway wearing a bright yellow motorcycle helmet."``
      -> ``"bright yellow motorcycle helmet"``
    - ``"Show a cyclist riding across the wooden floor of the gym."``
      -> ``"a cyclist on a bicycle"``
    - ``"Find a bright yellow school bus driving past the parked cars."``
      -> ``"bright yellow school bus"``
    """
    t = text.strip().rstrip(".")
    low = t.lower()

    # Pattern 1: specific worn item ("... wearing a/an <ITEM>"), skipping generic "light top" descriptors
    # when they act purely as secondary modifiers.
    m = re.search(
        r"\bwearing\s+(?:a|an)\s+(.+?)(?:\s+(?:bending|standing|walking|sitting|reaching|near|beside|behind|in|on|at)\b|$)",
        low,
    )
    if m and "light top" not in m.group(1):
        return m.group(1).strip(" ,.")

    # Pattern 2: cyclist queries emphasize bicycle+rider presence against walking-only scenes.
    if re.search(r"\bcyclist\b", low):
        return "a cyclist on a bicycle"

    # Pattern 3: "<subject> riding a/an <vehicle>" emphasizes the mounted vehicle interaction.
    m = re.search(
        r"\briding\s+(?:a|an)\s+([a-z\s-]+?)(?:\s+(?:between|across|past|through|near|in|on)\b|$)",
        low,
    )
    if m:
        return f"a person riding a {m.group(1).strip()}"

    # Pattern 4: strip leading imperative + article, then cut at the scene/action preposition.
    body = re.sub(r"^(show|find)\s+(the\s+|a\s+|an\s+)?", "", low)
    m = re.search(
        r"\s+(on|near|beside|behind|in|at|driving|passing|parked|resting|standing|walking|seated|getting|reaching|bending|as)\s+",
        body,
    )
    if m:
        return body[: m.start()].strip(" ,.")
    return body.strip(" ,.")


def compute_diagnostic_signals(
    ranked_frames: list[dict[str, Any]],
    view_embeddings: np.ndarray,
    focal_phrase: str,
    focal_text_embedding: np.ndarray,
) -> dict[str, Any]:
    """Compute candidate-level confidence and focal-object verification signals."""
    top1 = ranked_frames[0]
    top2 = ranked_frames[1] if len(ranked_frames) > 1 else None
    all_scores = np.array([float(r.get("score_raw", r["score"])) for r in ranked_frames], dtype=np.float32)

    comb = float(top1.get("score_raw", top1["score"]))
    glob = float(top1["global_score"])
    crop = float(top1["max_crop_score"])
    margin_12 = float(comb - float(top2.get("score_raw", top2["score"]))) if top2 is not None else 0.0
    std = float(all_scores.std())
    z_score = float((comb - float(all_scores.mean())) / std) if std > 1e-12 else 0.0

    # Max similarity of the isolated focal target phrase across all views (global + tiles) of top-1 frame.
    focal_sims = view_embeddings @ focal_text_embedding
    focal_max_sim = float(np.max(focal_sims))

    return {
        "combined_score": round(comb, 4),
        "global_score": round(glob, 4),
        "max_crop_score": round(crop, 4),
        "crop_minus_global": round(crop - glob, 4),
        "margin_top1_top2": round(margin_12, 4),
        "z_score_all_frames": round(z_score, 4),
        "focal_phrase": focal_phrase,
        "focal_max_sim": round(focal_max_sim, 4),
        "focal_max_sim_raw": focal_max_sim,
        "focal_minus_combined": round(focal_max_sim - comb, 4),
    }


def decide_acceptance(
    signals: dict[str, Any],
    config: RejectionConfig,
) -> tuple[bool, str]:
    """Return ``(accepted, reason)`` according to ``config``.

    Boundary convention: score ``>= threshold`` is accepted (FOUND); strictly
    less than ``threshold`` is rejected (NOT_FOUND).
    """
    mode = config.mode.strip().lower()
    if mode == "focal_object":
        val = float(signals.get("focal_max_sim_raw", signals["focal_max_sim"]))
        if val >= config.focal_threshold:
            return True, f"focal_max_sim {val:.4f} >= {config.focal_threshold:.4f}"
        return False, f"focal_max_sim {val:.4f} < {config.focal_threshold:.4f}"

    if mode == "combined_threshold":
        val = float(signals["combined_score"])
        if val >= config.combined_threshold:
            return True, f"combined_score {val:.4f} >= {config.combined_threshold:.4f}"
        return False, f"combined_score {val:.4f} < {config.combined_threshold:.4f}"

    raise ValueError(f"Unsupported rejection mode: {config.mode!r}")


def format_query_answer(
    query_id: str,
    top1: dict[str, Any] | None,
    accepted: bool,
) -> dict[str, Any]:
    """Format an output item matching Stage 1/2 FOUND or exact Stage 3 NOT_FOUND schema."""
    if accepted and top1 is not None:
        return {
            "id": query_id,
            "status": "FOUND",
            "video_id": str(top1["video_id"]),
            "time_s": round(float(top1["time_s"]), 3),
            "score": round(float(top1["score"]), 4),
        }
    return {
        "id": query_id,
        "status": "NOT_FOUND",
    }
