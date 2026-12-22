"""Stage 4 CLI entrypoint preserving the exact two-command contract (index / search).

Wraps Stage 2 multi-crop indexing and Stage 4 temporal reasoning + rejection +
exact-prompt query text-embedding caching.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from src.clip_model import DEFAULT_MODEL_NAME
from src.multicrop_indexer import build_multicrop_index
from src.rejection import DEFAULT_COMBINED_THRESHOLD, DEFAULT_FOCAL_THRESHOLD, DEFAULT_REJECTION_MODE, RejectionConfig
from src.stage4_retriever import search_stage4


def _configure_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stage4_main.py",
        description="Stage 4 semantic video retrieval with temporal event ordering and text-embedding caching.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="Build a multi-crop tiled embedding index.")
    p_index.add_argument("--videos", type=Path, required=True)
    p_index.add_argument("--out", type=Path, required=True)
    p_index.add_argument("--model", type=str, default=DEFAULT_MODEL_NAME)
    p_index.add_argument("--interval", type=float, default=0.5)
    p_index.add_argument("--batch-size", type=int, default=28)
    p_index.add_argument("--device", type=str, default="auto")
    p_index.add_argument("--dedup-threshold", type=float, default=0.0)
    p_index.add_argument("--crop-cols", type=int, default=3)
    p_index.add_argument("--crop-rows", type=int, default=2)
    p_index.add_argument("--crop-overlap", type=float, default=0.20)
    p_index.add_argument("--log-level", type=str, default="INFO")

    p_search = sub.add_parser("search", help="Search a persisted multi-crop index with temporal reasoning & caching.")
    p_search.add_argument("--index", type=Path, required=True)
    p_search.add_argument("--queries", type=Path, required=True)
    p_search.add_argument("--out", type=Path, required=True)
    p_search.add_argument("--alpha", type=float, default=0.5)
    p_search.add_argument("--rejection-mode", type=str, default=DEFAULT_REJECTION_MODE, choices=["focal_object", "combined_threshold"])
    p_search.add_argument("--focal-threshold", type=float, default=DEFAULT_FOCAL_THRESHOLD)
    p_search.add_argument("--combined-threshold", type=float, default=DEFAULT_COMBINED_THRESHOLD)
    p_search.add_argument("--temporal-min-gap", type=float, default=1.0)
    p_search.add_argument("--temporal-min-score", type=float, default=0.21)
    p_search.add_argument("--disable-cache", action="store_true", help="Disable query text-embedding cache.")
    p_search.add_argument("--warmup-passes", type=int, default=1)
    p_search.add_argument("--timed-passes", type=int, default=1)
    p_search.add_argument("--device", type=str, default="auto")
    p_search.add_argument("--metrics-out", type=Path, default=None)
    p_search.add_argument("--details-out", type=Path, default=None)
    p_search.add_argument("--log-level", type=str, default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _configure_logging(args.log_level)

    if args.command == "index":
        build_multicrop_index(
            videos_dir=args.videos,
            out_dir=args.out,
            model_name=args.model,
            sample_interval_s=args.interval,
            batch_size=args.batch_size,
            device=args.device,
            dedup_threshold=args.dedup_threshold,
            crop_cols=args.crop_cols,
            crop_rows=args.crop_rows,
            crop_overlap=args.crop_overlap,
        )
        return 0

    if args.command == "search":
        cfg = RejectionConfig(
            mode=args.rejection_mode,
            focal_threshold=args.focal_threshold,
            combined_threshold=args.combined_threshold,
        )
        search_stage4(
            index_dir=args.index,
            queries_path=args.queries,
            out_path=args.out,
            alpha=args.alpha,
            rejection_config=cfg,
            enable_cache=not args.disable_cache,
            temporal_min_gap_s=args.temporal_min_gap,
            temporal_min_event_score=args.temporal_min_score,
            device=args.device,
            metrics_out=args.metrics_out,
            details_out=args.details_out,
            warmup_passes=args.warmup_passes,
            timed_passes=args.timed_passes,
        )
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
