"""CLI entrypoint for Stage 1 CLIP semantic video retrieval."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from src.clip_model import DEFAULT_MODEL_NAME
from src.indexer import METADATA_FILENAME, build_index
from src.retriever import search_queries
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
        prog="main.py",
        description="Semantic video retrieval baseline using CLIP image/text embeddings.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Required subcommand: index
    p_index = subparsers.add_parser("index", help="Index videos into a persistent embedding store.")
    p_index.add_argument("--videos", type=Path, required=True, help="Directory containing input video files.")
    p_index.add_argument("--out", type=Path, required=True, help="Output directory for the saved index.")
    p_index.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help=f"Pretrained CLIP model identifier (default: {DEFAULT_MODEL_NAME}).",
    )
    p_index.add_argument(
        "--interval",
        type=float,
        default=0.5,
        help="Uniform temporal sampling interval in seconds (default: 0.5).",
    )
    p_index.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for image encoding (default: 16; conservative for low-RAM hosts).",
    )
    p_index.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device: auto, cpu, or cuda (default: auto).",
    )
    p_index.add_argument(
        "--dedup-threshold",
        type=float,
        default=0.0,
        help="Optional grayscale MAD threshold (0-255) to skip near-duplicate frames (default: 0.0 disabled).",
    )
    p_index.add_argument("--log-level", type=str, default="INFO", help="Logging level (default: INFO).")

    # Required subcommand: search
    p_search = subparsers.add_parser("search", help="Search a saved index using natural-language queries.")
    p_search.add_argument("--index", type=Path, required=True, help="Path to the saved index directory.")
    p_search.add_argument("--queries", type=Path, required=True, help="Path to input queries JSON array.")
    p_search.add_argument("--out", type=Path, required=True, help="Path to output answers JSON file.")
    p_search.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device: auto, cpu, or cuda (default: auto).",
    )
    p_search.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for text encoding (default: 32).",
    )
    p_search.add_argument(
        "--metrics-out",
        type=Path,
        default=None,
        help="Optional path to write JSON timing/latency metrics.",
    )
    p_search.add_argument("--log-level", type=str, default="INFO", help="Logging level (default: INFO).")

    # Helper subcommand: visualize
    p_vis = subparsers.add_parser(
        "visualize",
        help="Generate a contact sheet image of the top retrieved frame per query.",
    )
    p_vis.add_argument("--videos", type=Path, required=True, help="Directory containing input video files.")
    p_vis.add_argument("--answers", type=Path, required=True, help="Path to search output answers JSON.")
    p_vis.add_argument("--queries", type=Path, required=True, help="Path to input queries JSON.")
    p_vis.add_argument("--out", type=Path, required=True, help="Output JPEG path for the contact sheet.")
    p_vis.add_argument(
        "--index",
        type=Path,
        default=None,
        help="Optional index directory (used to look up exact frame_idx for each timestamp).",
    )
    p_vis.add_argument("--thumb-width", type=int, default=960, help="Frame width in pixels per card.")
    p_vis.add_argument("--columns", type=int, default=1, help="Number of columns in the contact sheet grid.")
    p_vis.add_argument("--log-level", type=str, default="INFO", help="Logging level (default: INFO).")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.log_level)

    if args.command == "index":
        build_index(
            videos_dir=args.videos,
            out_dir=args.out,
            model_name=args.model,
            sample_interval_s=args.interval,
            batch_size=args.batch_size,
            device=args.device,
            dedup_threshold=args.dedup_threshold,
        )
        return 0

    if args.command == "search":
        search_queries(
            index_dir=args.index,
            queries_path=args.queries,
            out_path=args.out,
            device=args.device,
            batch_size=args.batch_size,
            metrics_out=args.metrics_out,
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
