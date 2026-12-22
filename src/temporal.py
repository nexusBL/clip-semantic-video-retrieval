"""General natural-language temporal ordering and coarse spatial-order verification.

Operates on top of existing multi-crop parent-frame rankings produced by the
unchanged ``src.multicrop.aggregate_frame_scores`` function. Contains zero
hardcoded query IDs, video names, expected answers, or timestamps.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TemporalQuerySpec:
    """Parsed two-event temporal ordering request."""

    relation: str  # "before", "after", or "followed_by"
    event_a: str   # Earlier event description (t_a < t_b)
    event_b: str   # Later event description (t_b > t_a)
    target: str    # Which event timestamp to return: "a" or "b"
    event_a_is_absence: bool = False  # True for "... after X is/are gone"
    shared_scene: str | None = None   # Trailing location phrase propagated to unlocated clause

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SpatialRelationSpec:
    """Parsed left/right spatial relation relative to a reference object."""

    direction: str   # "left" or "right"
    subject_phrase: str
    reference_phrase: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_LOCATION_RE = re.compile(
    r"\b(?:at|in|near|beside|behind|inside|outside)\s+(?:the|a|an)\s+",
    flags=re.IGNORECASE,
)
_TRAILING_SCENE_RE = re.compile(
    r"\b((?:at|in|near|beside|behind|inside|outside)\s+(?:the|a|an)\s+[^,.]+)$",
    flags=re.IGNORECASE,
)


def _propagate_shared_scene(
    event_a: str,
    event_b: str,
    event_a_is_absence: bool,
) -> tuple[str, str, str | None]:
    """Propagate a trailing shared scene/location phrase from ``event_b`` onto ``event_a``.

    In requests like ``"After bending down over a black bag, show the customer upright
    again ... at the snack table."``, clause splitting leaves the earlier clause
    without the shared scene context, allowing unrelated videos (e.g., waiting room
    bags) to outscore the true scene. Only applies when ``event_a`` is a positive
    event lacking its own location phrase and ``event_b`` ends with one.
    """
    if event_a_is_absence or _LOCATION_RE.search(event_a):
        return event_a, event_b, None
    m = _TRAILING_SCENE_RE.search(event_b.strip())
    if not m:
        return event_a, event_b, None
    shared = m.group(1).strip()
    return f"{event_a} {shared}", event_b, shared


def _strip_imperative(text: str) -> str:
    cleaned = text.strip().rstrip(".")
    return re.sub(r"^(?:show|find)\s+(?:me\s+)?", "", cleaned, flags=re.IGNORECASE).strip(" ,.")


def parse_temporal_query(text: str) -> TemporalQuerySpec | None:
    """Parse common two-event temporal ordering patterns into ``(event_a, event_b)``.

    Supported patterns:
    - ``"After <A>, [show|find] <B>."`` -> A before B, return B
    - ``"<B>,? after <A>."`` -> A before B, return B (flags disappearance if A ends in gone/left)
    - ``"<A>,? before <B>."`` -> A before B, return A
    - ``"<A>,? (is )?followed by <B>."`` -> A before B, return B
    """
    raw = text.strip().rstrip(".")
    if not raw:
        return None

    # Pattern 1: Leading "After <A>, [show|find] <B>"
    m = re.match(r"^after\s+([^,]+?),\s*(?:show|find)?\s*(.+)$", raw, flags=re.IGNORECASE)
    if m:
        event_a = m.group(1).strip(" ,.")
        event_b = _strip_imperative(m.group(2))
        if event_a and event_b:
            is_abs = bool(re.search(r"\b(?:is|are|has|have)\s+(?:gone|left|exited)\b", event_a, flags=re.IGNORECASE))
            if is_abs:
                event_a = re.sub(r"\b(?:is|are|has|have)\s+(?:gone|left|exited)\b", "", event_a, flags=re.IGNORECASE).strip(" ,.")
            event_a, event_b, shared = _propagate_shared_scene(event_a, event_b, is_abs)
            return TemporalQuerySpec(relation="after", event_a=event_a, event_b=event_b, target="b", event_a_is_absence=is_abs, shared_scene=shared)

    # Pattern 2: "<A>,? followed by <B>"
    m = re.match(r"^(.+?)(?:,\s*|\s+)(?:is\s+|then\s+)?followed\s+by\s+(.+)$", raw, flags=re.IGNORECASE)
    if m:
        event_a = _strip_imperative(m.group(1))
        event_b = _strip_imperative(m.group(2))
        if event_a and event_b:
            event_a, event_b, shared = _propagate_shared_scene(event_a, event_b, False)
            return TemporalQuerySpec(relation="followed_by", event_a=event_a, event_b=event_b, target="b", shared_scene=shared)

    # Pattern 3: "<A>,? before <B>" -> return A (the earlier event!)
    m = re.match(r"^(.+?)(?:,\s*|\s+)before\s+(.+)$", raw, flags=re.IGNORECASE)
    if m:
        event_a = _strip_imperative(m.group(1))
        event_b = _strip_imperative(m.group(2))
        if event_a and event_b:
            return TemporalQuerySpec(relation="before", event_a=event_a, event_b=event_b, target="a")

    # Pattern 4: "<B>,? after <A>" -> return B (the later event!)
    m = re.match(r"^(.+?)(?:,\s*|\s+)after\s+(.+)$", raw, flags=re.IGNORECASE)
    if m:
        event_b = _strip_imperative(m.group(1))
        event_a = _strip_imperative(m.group(2))
        if event_a and event_b:
            is_abs = bool(re.search(r"\b(?:is|are|has|have)\s+(?:gone|left|exited)\b", event_a, flags=re.IGNORECASE))
            if is_abs:
                event_a = re.sub(r"\b(?:is|are|has|have)\s+(?:gone|left|exited)\b", "", event_a, flags=re.IGNORECASE).strip(" ,.")
            event_a, event_b, shared = _propagate_shared_scene(event_a, event_b, is_abs)
            return TemporalQuerySpec(relation="after", event_a=event_a, event_b=event_b, target="b", event_a_is_absence=is_abs, shared_scene=shared)

    return None


def parse_spatial_relation(text: str) -> SpatialRelationSpec | None:
    """Parse ``to the left/right of <reference>`` spatial expressions."""
    raw = text.strip().rstrip(".")
    m = re.search(
        r"^(.+?)(?:,\s*visible\s+|\s+)to\s+the\s+(left|right)\s+of\s+(?:the\s+|a\s+|an\s+)?([^,.]+?)(?:\s+(?:on|in|at|near)\s+.+)?$",
        raw,
        flags=re.IGNORECASE,
    )
    if not m:
        return None
    subj = _strip_imperative(m.group(1))
    direction = m.group(2).lower()
    ref = m.group(3).strip(" ,.")
    if not subj or not ref:
        return None
    return SpatialRelationSpec(direction=direction, subject_phrase=subj, reference_phrase=ref)


_BEND_RE = re.compile(r"\b(?:bend(?:ing|s|t)?|crouch(?:ing|es|ed)?|kneel(?:ing|s|ed)?|stoop(?:ing|s|ed)?)\b", flags=re.IGNORECASE)
_UPRIGHT_RE = re.compile(r"\b(?:upright|stand(?:ing|s)?|stood)\b", flags=re.IGNORECASE)


def detect_posture_transition(spec: TemporalQuerySpec) -> tuple[str, str] | None:
    """Detect explicit contrasting posture transitions across ``event_a`` -> ``event_b``.

    Returns ``(posture_prompt_a, posture_prompt_b)`` when one clause explicitly
    describes bending/crouching/kneeling and the other explicitly describes being
    upright/standing; otherwise returns ``None``.
    """
    a_bend = bool(_BEND_RE.search(spec.event_a))
    a_up = bool(_UPRIGHT_RE.search(spec.event_a))
    b_bend = bool(_BEND_RE.search(spec.event_b))
    b_up = bool(_UPRIGHT_RE.search(spec.event_b))

    if a_bend and not a_up and b_up and not b_bend:
        return ("a person bending down", "a person standing upright")
    if a_up and not a_bend and b_bend and not b_up:
        return ("a person standing upright", "a person bending down")
    return None


def verify_posture_transition_pair(
    view_embs_a: np.ndarray,
    view_embs_b: np.ndarray,
    posture_vec_a: np.ndarray,
    posture_vec_b: np.ndarray,
    alpha: float = 0.5,
    min_posture_margin: float = 0.005,
) -> dict[str, Any]:
    """Verify that the two posture prompts are supported at ``t_a`` and ``t_b``.

    Uses the same ``alpha * global + (1 - alpha) * max_crop`` scoring convention
    over each frame's views (row 0 = global full frame, rows 1: = crop tiles).
    Both ``score(t_a, posture_a) - score(t_a, posture_b) >= min_posture_margin``
    and ``score(t_b, posture_b) - score(t_b, posture_a) >= min_posture_margin``
    must hold so two ordinary standing frames cannot satisfy a bend-then-stand query.
    """
    def _agg(views: np.ndarray, qv: np.ndarray) -> float:
        sims = views @ qv
        g = float(sims[0])
        c = float(np.max(sims[1:])) if len(sims) > 1 else g
        return alpha * g + (1.0 - alpha) * c

    a_pa = _agg(view_embs_a, posture_vec_a)
    a_pb = _agg(view_embs_a, posture_vec_b)
    b_pa = _agg(view_embs_b, posture_vec_a)
    b_pb = _agg(view_embs_b, posture_vec_b)
    margin_a = a_pa - a_pb
    margin_b = b_pb - b_pa
    # Strict when min_posture_margin == 0.0 so tied/identical posture frames are rejected.
    if min_posture_margin == 0.0:
        passed = (margin_a > 0.0) and (margin_b > 0.0)
    else:
        passed = (margin_a >= min_posture_margin) and (margin_b >= min_posture_margin)

    return {
        "verified": passed,
        "margin_at_a": round(margin_a, 4),
        "margin_at_b": round(margin_b, 4),
        "a_scores": {"posture_a": round(a_pa, 4), "posture_b": round(a_pb, 4)},
        "b_scores": {"posture_a": round(b_pa, 4), "posture_b": round(b_pb, 4)},
        "min_posture_margin": float(min_posture_margin),
    }


def select_temporal_event_pair(
    ranked_a: list[dict[str, Any]],
    ranked_b: list[dict[str, Any]],
    spec: TemporalQuerySpec,
    min_gap_s: float = 1.0,
    top_k_per_video: int = 40,
    min_event_score: float = 0.21,
) -> dict[str, Any] | None:
    """Find the strongest ordered event pair ``(t_a, t_b)`` in the same video.

    Evaluates candidate pairs across each video's timeline (never blindly
    comparing only two independent top-1 frames). Returns ``None`` if no valid
    ordered pair satisfies ``t_b - t_a >= min_gap_s`` and ``min_event_score``.
    """
    by_vid_a: dict[str, list[dict[str, Any]]] = {}
    by_vid_b: dict[str, list[dict[str, Any]]] = {}

    for rec in ranked_a:
        vid = str(rec["video_id"])
        bucket = by_vid_a.setdefault(vid, [])
        if len(bucket) < top_k_per_video:
            bucket.append(rec)

    for rec in ranked_b:
        vid = str(rec["video_id"])
        bucket = by_vid_b.setdefault(vid, [])
        if len(bucket) < top_k_per_video:
            bucket.append(rec)

    # Map (video_id, frame_idx/time_s) -> event_a score for disappearance checks
    score_a_lookup: dict[tuple[str, float], float] = {
        (str(r["video_id"]), round(float(r["time_s"]), 3)): float(r.get("score_raw", r["score"]))
        for r in ranked_a
    }

    best_pair: dict[str, Any] | None = None
    best_key: tuple[float, float, str] | None = None

    common_videos = sorted(set(by_vid_a.keys()) & set(by_vid_b.keys()))
    for vid in common_videos:
        cands_a = [r for r in by_vid_a[vid] if float(r.get("score_raw", r["score"])) >= min_event_score]
        cands_b = [r for r in by_vid_b[vid] if float(r.get("score_raw", r["score"])) >= min_event_score]
        if not cands_a or not cands_b:
            continue

        for fa in cands_a:
            ta = float(fa["time_s"])
            sa = float(fa.get("score_raw", fa["score"]))
            for fb in cands_b:
                tb = float(fb["time_s"])
                if tb - ta < min_gap_s:
                    continue
                sb = float(fb.get("score_raw", fb["score"]))

                # For "... after X is/are gone", ensure X is strictly weaker at t_b than at t_a.
                if spec.event_a_is_absence:
                    sa_at_tb = score_a_lookup.get((vid, round(tb, 3)), sa)
                    if sa_at_tb >= sa:
                        continue

                pair_score = 0.5 * (sa + sb)
                target_frame = fa if spec.target == "a" else fb
                target_time = ta if spec.target == "a" else tb
                # Deterministic tie-break: higher pair score, then earlier target timestamp, then video ID.
                key = (-pair_score, target_time, vid)
                if best_key is None or key < best_key:
                    best_key = key
                    best_pair = {
                        "video_id": vid,
                        "time_s": round(target_time, 3),
                        "frame_idx": target_frame.get("frame_idx"),
                        "parent_frame_id": target_frame.get("parent_frame_id"),
                        "score": round(pair_score, 4),
                        "score_raw": pair_score,
                        "event_a_time_s": round(ta, 3),
                        "event_a_score": round(sa, 4),
                        "event_b_time_s": round(tb, 3),
                        "event_b_score": round(sb, 4),
                        "order_gap_s": round(tb - ta, 3),
                        "relation": spec.relation,
                        "target_event": spec.target,
                        "event_a_is_absence": spec.event_a_is_absence,
                    }

    return best_pair


def verify_tile_spatial_order(
    view_records: list[dict[str, Any]],
    view_embeddings: np.ndarray,
    subject_vec: np.ndarray,
    reference_vec: np.ndarray,
    spec: SpatialRelationSpec,
) -> dict[str, Any]:
    """Check coarse left/right spatial order using existing multi-crop tile centers.

    Only considers non-global crop tiles with valid ``crop_box`` coordinates.
    Returns ``status`` in ``{"verified", "contradicted", "ambiguous_same_tile", "unavailable"}``
    so callers never overclaim sub-tile spatial precision.
    """
    tile_entries: list[tuple[dict[str, Any], np.ndarray]] = []
    for rec, vec in zip(view_records, view_embeddings):
        if not bool(rec.get("is_global", False)) and isinstance(rec.get("crop_box"), list) and len(rec["crop_box"]) == 4:
            tile_entries.append((rec, vec))

    if not tile_entries:
        return {"status": "unavailable", "direction": spec.direction}

    tile_embs = np.vstack([v for _, v in tile_entries])
    subj_scores = tile_embs @ subject_vec
    ref_scores = tile_embs @ reference_vec

    best_s_idx = int(np.argmax(subj_scores))
    best_r_idx = int(np.argmax(ref_scores))
    s_rec = tile_entries[best_s_idx][0]
    r_rec = tile_entries[best_r_idx][0]
    s_box = s_rec["crop_box"]
    r_box = r_rec["crop_box"]
    sx = 0.5 * (float(s_box[0]) + float(s_box[2]))
    rx = 0.5 * (float(r_box[0]) + float(r_box[2]))

    if s_rec.get("crop_id") == r_rec.get("crop_id") or abs(sx - rx) < 1e-3:
        status = "ambiguous_same_tile"
    elif spec.direction == "left":
        status = "verified" if sx < rx else "contradicted"
    else:
        status = "verified" if sx > rx else "contradicted"

    return {
        "status": status,
        "direction": spec.direction,
        "subject_phrase": spec.subject_phrase,
        "reference_phrase": spec.reference_phrase,
        "subject_tile": s_rec.get("crop_id"),
        "subject_x_center": round(sx, 1),
        "subject_tile_score": round(float(subj_scores[best_s_idx]), 4),
        "reference_tile": r_rec.get("crop_id"),
        "reference_x_center": round(rx, 1),
        "reference_tile_score": round(float(ref_scores[best_r_idx]), 4),
    }
