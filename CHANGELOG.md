# Changelog

All notable changes after the initial Stage 1 assessment materials commit (`7ea5295`) are recorded here.

## [Stage 1 Baseline] - 2026-12-21

### Added
- `main.py` CLI supporting required `index` and `search` subcommands plus `visualize` contact sheet generation.
- `src/video_processor.py` with video discovery, sequential `grab()`/`retrieve()` uniform temporal sampling (`0.5 s` default), `frame_idx / fps` timestamp preservation, optional grayscale MAD deduplication, corrupt/empty video error handling, and exact sequential frame extraction.
- `src/clip_model.py` wrapping `openai/clip-vit-base-patch32` via Hugging Face `transformers` with single-load-per-process lifecycle, `inference_mode()`, L2 normalization, automatic CUDA/CPU resolution with CPU fallback, exact HF revision SHA capture, and cache-first loading (`local_files_only=True` fallback).
- `src/indexer.py` persisting `index/embeddings.npy` and `index/metadata.json` (model revision, sampling config, versions, stats, per-video status, frame-to-timestamp map).
- `src/retriever.py` loading persisted index without accessing video files, validating malformed/empty queries without crashing, computing exact cosine similarity, preserving query IDs/order, and logging warm query latencies.
- `src/visualization.py` rendering `outputs/contact_sheet.jpg` with query ID, query text, video ID, timestamp, cosine score, and retrieved frame.
- `requirements.txt` declaring minimal Python dependencies.
- `tests/` suite (12 automated unit and fresh-process subprocess integration tests).
- `reports/stage1_report.md` documenting measurements, visual verification, `Q05` ablation experiment, test results, and agent log.
- Generated Stage 1 artifacts: `index/embeddings.npy`, `index/metadata.json`, `answers.json`, `outputs/answers.json`, `outputs/search_metrics.json`, `outputs/contact_sheet.jpg`.

### Changed
- Cleaned up PowerShell here-string artifacts from `.gitignore` and expanded media exclusions (`.mkv`, `.webm`, `.m4v`, `Thumbs.db`, `*.log`).
- Replaced placeholder `README.md` with complete setup, architecture, usage, performance, and reproducibility documentation.

### Fixed
- Fixed closure variable rebinding in `src/video_processor.py` (`VideoMetadata` made mutable) so `skipped_dedup_frames` and fallback `frame_count`/`duration_s` propagate properly to `src/indexer.py`.
- Added cache-first model loading in `src/clip_model.py` after subprocess testing caught `180s` startup stall from repeated Hugging Face Hub metadata checks (fresh-process CPU test now passes in `16.53s`).
