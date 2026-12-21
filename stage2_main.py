"""Stage 2 CLI entrypoint for multi-crop tiled CLIP semantic video retrieval.

Keeps the exact Stage 1 ``index``, ``search``, and ``visualize`` command contract
while adding configurable spatial tiling (``--crop-cols``, ``--crop-rows``,
``--crop-overlap``) and similarity aggregation (``--alpha``).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from src.clip_model import DEFAULT_MODEL_NAME
from src.indexer import METADATA_FILENAME
from src.multicrop_indexer import build_multicrop_index
from src.multicrop_retriever import search_multicrop_queries
from src.visualization import generate_contact_sheet


def _configure_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stage2_main.py",
        description="Stage 2 multi-crop tiled CLIP semantic video retrieval CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_index = subparsers.add_parser("index", help="Build a multi-crop tiled embedding index.")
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

    p_search = subparsers.add_parser("search", help="Search a multi-crop index without videos.")
    p_search.add_argument("--index", type=Path, required=True)
    p_search.add_argument("--queries", type=Path, required=True)
    p_search.add_argument("--out", type=Path, required=True)
    p_search.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Weight on global full-frame similarity: alpha*global + (1-alpha)*max_crop.",
    )
    p_search.add_argument("--device", type=str, default="auto")
    p_search.add_argument("--batch-size", type=int, default=32)
    p_search.add_argument("--metrics-out", type=Path, default=None)
    p_search.add_argument("--details-out", type=Path, default=None)
    p_search.add_argument("--top-k-details", type=int, default=10)
    p_search.add_argument("--log-level", type=str, default="INFO")

    p_vis = subparsers.add_parser("visualize", help="Generate a contact sheet for retrieved answers.")
    p_vis.add_argument("--videos", type=Path, required=True)
    p_vis.add_argument("--answers", type=Path, required=True)
    p_vis.add_argument("--queries", type=Path, required=True)
    p_vis.add_argument("--out", type=Path, required=True)
    p_vis.add_argument("--index", type=Path, default=None)
    p_vis.add_argument("--thumb-width", type=int, default=800)
    p_vis.add_argument("--columns", type=int, default=2)
    p_vis.add_argument("--log-level", type=str, default="INFO")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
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
        search_multicrop_queries(
            index_dir=args.index,
            queries_path=args.queries,
            out_path=args.out,
            alpha=args.alpha,
            device=args.device,
            batch_size=args.batch_size,
            metrics_out=args.metrics_out,
            details_out=args.details_out,
            top_k_details=args.top_k_details,
        )
        return 0

    if args.command == "visualize":
        meta_path = (args.index / METADATA_FILENAME) if args.index is not None else None
        generate_contact_sheet(
            videos_dir=args.videos,
            answers_path=args.answers,
            queries_path=args.queries,
            out_path=args.out,
            index_metadata_path=meta_path,
            thumb_width=args.thumb_width,
            columns=args.columns,
        )
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
