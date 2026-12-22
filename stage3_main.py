"""Stage 3 CLI entrypoint adding configurable missing-match rejection.

Leaves Stage 1 (``main.py``) and Stage 2 (``stage2_main.py``) completely
unchanged while reusing the persisted multi-crop index and CLIP embedder.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src.clip_model import CLIPEmbedder
from src.multicrop import aggregate_frame_scores
from src.rejection import (
    DEFAULT_COMBINED_THRESHOLD,
    DEFAULT_FOCAL_THRESHOLD,
    DEFAULT_REJECTION_MODE,
    RejectionConfig,
    compute_diagnostic_signals,
    decide_acceptance,
    extract_focal_phrase,
    format_query_answer,
)
from src.retriever import _write_json, load_index, load_queries
from src.video_processor import discover_videos, extract_frame_at_timestamp
from src.visualization import _load_font

logger = logging.getLogger(__name__)


def _configure_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def search_with_rejection(
    index_dir: Path,
    queries_path: Path,
    out_path: Path,
    alpha: float = 0.5,
    rejection_config: RejectionConfig | None = None,
    device: str = "auto",
    embedder: Any | None = None,
    metrics_out: Path | None = None,
    details_out: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Run Stage 2 multi-crop ranking plus Stage 3 focal-object rejection."""
    cfg = rejection_config or RejectionConfig()

    load_t0 = time.perf_counter()
    embeddings, metadata = load_index(index_dir)
    index_load_ms = (time.perf_counter() - load_t0) * 1000.0
    frames = metadata["frames"]

    # Map every parent_frame_id to all of its indexed view rows (global + tiles).
    parent_to_idxs: dict[str, list[int]] = {}
    for idx, rec in enumerate(frames):
        pid = str(rec.get("parent_frame_id", f"{rec['video_id']}::{rec['frame_idx']}"))
        parent_to_idxs.setdefault(pid, []).append(idx)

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
    model_t0 = time.perf_counter()
    active_embedder = embedder or CLIPEmbedder(model_name=model_name, device=device)
    model_load_ms = (time.perf_counter() - model_t0) * 1000.0

    results: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    warm_latencies_ms: list[float] = []
    num_found = 0
    num_not_found = 0

    # Warm-up pass using first valid text query.
    first_text = next(
        (str(q["text"]).strip() for q in raw_queries if isinstance(q, dict) and isinstance(q.get("text"), str) and q["text"].strip()),
        None,
    )
    if first_text is not None:
        wvec = active_embedder.encode_texts([first_text], batch_size=1)[0]
        _ = embeddings @ wvec

    search_t0 = time.perf_counter()
    for pos, item in enumerate(raw_queries):
        if not isinstance(item, dict):
            qid = f"INVALID_{pos}"
            results.append({"id": qid, "status": "INVALID_QUERY"})
            details.append({"id": qid, "status": "INVALID_QUERY"})
            continue

        raw_id = item.get("id")
        qid = str(raw_id).strip() if raw_id is not None and str(raw_id).strip() else f"INVALID_{pos}"
        raw_text = item.get("text")
        if not isinstance(raw_text, str) or not raw_text.strip():
            results.append({"id": qid, "status": "INVALID_QUERY"})
            details.append({"id": qid, "status": "INVALID_QUERY"})
            continue

        qtext = raw_text.strip()
        qt0 = time.perf_counter()
        qvec = active_embedder.encode_texts([qtext], batch_size=1)[0]
        raw_scores = embeddings @ qvec
        ranked = aggregate_frame_scores(raw_scores, frames, alpha=alpha)

        if not ranked:
            ans = format_query_answer(qid, None, accepted=False)
            results.append(ans)
            details.append({"id": qid, "text": qtext, "decision": "NOT_FOUND", "reason": "empty ranking"})
            num_not_found += 1
            continue

        top1 = ranked[0]
        focal = extract_focal_phrase(qtext)
        focal_prompt = cfg.prompt_template.format(phrase=focal)
        fvec = active_embedder.encode_texts([focal_prompt], batch_size=1)[0]
        view_embs = embeddings[parent_to_idxs[top1["parent_frame_id"]]]

        signals = compute_diagnostic_signals(ranked, view_embs, focal, fvec)
        accepted, reason = decide_acceptance(signals, cfg)
        qt_ms = (time.perf_counter() - qt0) * 1000.0
        warm_latencies_ms.append(round(qt_ms, 3))

        ans = format_query_answer(qid, top1, accepted=accepted)
        results.append(ans)
        if accepted:
            num_found += 1
        else:
            num_not_found += 1

        details.append(
            {
                "id": qid,
                "text": qtext,
                "status": ans["status"],
                "accepted": accepted,
                "reason": reason,
                "top1_candidate": {k: v for k, v in top1.items() if k != "score_raw"},
                "signals": {k: v for k, v in signals.items() if k != "focal_max_sim_raw"},
            }
        )

    total_search_ms = (time.perf_counter() - search_t0) * 1000.0
    avg_warm_ms = float(np.mean(warm_latencies_ms)) if warm_latencies_ms else 0.0

    peak_gpu_mb: float | None = None
    try:
        import torch

        if torch.cuda.is_available():
            peak_gpu_mb = round(torch.cuda.max_memory_allocated() / 1e6, 2)
    except ImportError:
        pass

    _write_json(out_path, results)
    if details_out is not None:
        _write_json(details_out, details)

    metrics = {
        "index_dir": str(index_dir),
        "model_name": model_name,
        "device": getattr(active_embedder, "device_label", "unknown"),
        "alpha": float(alpha),
        "rejection_config": cfg.to_dict(),
        "num_parent_frames": int(metadata.get("stats", {}).get("num_frames_indexed", 0)),
        "num_embeddings_searched": len(frames),
        "index_load_ms": round(index_load_ms, 3),
        "model_load_ms": round(model_load_ms, 3),
        "num_queries_total": len(raw_queries),
        "num_found": num_found,
        "num_not_found": num_not_found,
        "warm_query_latencies_ms": warm_latencies_ms,
        "avg_warm_query_latency_ms": round(avg_warm_ms, 3),
        "total_search_ms": round(total_search_ms, 3),
        "peak_gpu_allocated_mb": peak_gpu_mb,
    }
    if metrics_out is not None:
        _write_json(metrics_out, metrics)

    logger.info(
        "Stage 3 search (%s, tau=%.3f): %d FOUND, %d NOT_FOUND -> %s (avg warm latency: %.2f ms).",
        cfg.mode,
        cfg.focal_threshold if cfg.mode == "focal_object" else cfg.combined_threshold,
        num_found,
        num_not_found,
        out_path,
        avg_warm_ms,
    )
    return results, metrics, details


def generate_stage3_contact_sheet(
    videos_dir: Path,
    details_path: Path,
    out_path: Path,
    thumb_width: int = 800,
    columns: int = 2,
) -> Path:
    """Render all 20 Stage 3 decisions showing FOUND frames and NOT_FOUND rejections."""
    details = json.loads(details_path.read_text(encoding="utf-8"))
    video_map = {p.stem: p for p in discover_videos(videos_dir)}
    font_title = _load_font(20)
    font_body = _load_font(15)
    header_h = 92
    pad = 12
    cards: list[Image.Image] = []

    for d in details:
        qid = d["id"]
        status = d["status"]
        qtext = d.get("text", "")
        t1 = d.get("top1_candidate", {})
        sig = d.get("signals", {})
        vid = t1.get("video_id")
        ts = t1.get("time_s")
        fidx = t1.get("frame_idx")

        if vid in video_map and ts is not None:
            bgr = extract_frame_at_timestamp(video_map[vid], float(ts), frame_idx=fidx)
            img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            th = int(round(thumb_width * img.height / img.width))
            img = img.resize((thumb_width, th), Image.Resampling.LANCZOS)
        else:
            th = int(round(thumb_width * 9 / 16))
            img = Image.new("RGB", (thumb_width, th), (40, 40, 45))

        if status == "NOT_FOUND":
            # Subtle dark red tint overlay + banner to make rejected candidates unmistakable.
            overlay = Image.new("RGBA", img.size, (160, 20, 20, 75))
            img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
            od = ImageDraw.Draw(img)
            od.rectangle([0, th - 36, thumb_width, th], fill=(150, 25, 25))
            od.text(
                (pad, th - 29),
                f"REJECTED (NOT_FOUND) | focal='{sig.get('focal_phrase', '')}' sim={sig.get('focal_max_sim', 0):.4f}",
                fill=(255, 255, 255),
                font=font_body,
            )

        bg_header = (24, 34, 28) if status == "FOUND" else (48, 22, 22)
        title_color = (120, 235, 160) if status == "FOUND" else (255, 130, 130)
        card = Image.new("RGB", (thumb_width, th + header_h), bg_header)
        draw = ImageDraw.Draw(card)
        headline = (
            f"{qid} | {status} | {vid} @ {ts:.1f}s | comb={sig.get('combined_score', 0):.4f} "
            f"| focal={sig.get('focal_max_sim', 0):.4f}"
        )
        draw.text((pad, 10), headline, fill=title_color, font=font_title)
        y = 38
        for line in textwrap.wrap(qtext, width=92)[:2]:
            draw.text((pad, y), line, fill=(240, 242, 245), font=font_body)
            y += 20
        card.paste(img, (0, header_h))
        cards.append(card)

    cols = max(1, min(columns, len(cards)))
    rows = (len(cards) + cols - 1) // cols
    cw = max(c.width for c in cards)
    ch = max(c.height for c in cards)
    gap = 16
    canvas = Image.new("RGB", (cols * cw + (cols + 1) * gap, rows * ch + (rows + 1) * gap + 46), (14, 15, 18))
    cd = ImageDraw.Draw(canvas)
    cd.text(
        (gap, 12),
        "Stage 3 Multi-Crop CLIP + Focal-Object Rejection — Q01–Q20 (Green=FOUND, Red=NOT_FOUND)",
        fill=(255, 255, 255),
        font=_load_font(22),
    )
    for i, c in enumerate(cards):
        canvas.paste(c, (gap + (i % cols) * (cw + gap), 46 + gap + (i // cols) * (ch + gap)))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=90)
    logger.info("Saved Stage 3 contact sheet -> %s", out_path)
    return out_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stage3_main.py",
        description="Stage 3 multi-crop CLIP retrieval with configurable missing-match rejection.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_search = sub.add_parser("search", help="Search saved multi-crop index with rejection.")
    p_search.add_argument("--index", type=Path, required=True)
    p_search.add_argument("--queries", type=Path, required=True)
    p_search.add_argument("--out", type=Path, required=True)
    p_search.add_argument("--alpha", type=float, default=0.5)
    p_search.add_argument(
        "--rejection-mode",
        type=str,
        default=DEFAULT_REJECTION_MODE,
        choices=["focal_object", "combined_threshold"],
    )
    p_search.add_argument("--focal-threshold", type=float, default=DEFAULT_FOCAL_THRESHOLD)
    p_search.add_argument("--combined-threshold", type=float, default=DEFAULT_COMBINED_THRESHOLD)
    p_search.add_argument("--device", type=str, default="auto")
    p_search.add_argument("--metrics-out", type=Path, default=None)
    p_search.add_argument("--details-out", type=Path, default=None)
    p_search.add_argument("--log-level", type=str, default="INFO")

    p_vis = sub.add_parser("visualize", help="Render contact sheet of FOUND and NOT_FOUND decisions.")
    p_vis.add_argument("--videos", type=Path, required=True)
    p_vis.add_argument("--details", type=Path, required=True)
    p_vis.add_argument("--out", type=Path, required=True)
    p_vis.add_argument("--thumb-width", type=int, default=800)
    p_vis.add_argument("--columns", type=int, default=2)
    p_vis.add_argument("--log-level", type=str, default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _configure_logging(args.log_level)

    if args.command == "search":
        cfg = RejectionConfig(
            mode=args.rejection_mode,
            focal_threshold=args.focal_threshold,
            combined_threshold=args.combined_threshold,
        )
        search_with_rejection(
            index_dir=args.index,
            queries_path=args.queries,
            out_path=args.out,
            alpha=args.alpha,
            rejection_config=cfg,
            device=args.device,
            metrics_out=args.metrics_out,
            details_out=args.details_out,
        )
        return 0

    if args.command == "visualize":
        generate_stage3_contact_sheet(
            videos_dir=args.videos,
            details_path=args.details,
            out_path=args.out,
            thumb_width=args.thumb_width,
            columns=args.columns,
        )
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
