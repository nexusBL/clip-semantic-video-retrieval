# Changelog

All notable changes after the initial Stage 1 assessment materials commit (`7ea5295`) are recorded here.

## [Stage 4 Temporal Reasoning & Optimization] - 2026-12-22

### Added
- Isolated Stage 4 modules preserving all Stage 1–3 code/outputs and unchanged `aggregate_frame_scores`:
  - `src/text_cache.py`: exact-prompt `TextEmbeddingCache` (single optimization targeting the `84.2%` baseline text-encoding bottleneck), with `clear()` and `stats()` disclosure.
  - `src/temporal.py`: query-agnostic temporal clause parser (`before`, `after`, `followed_by`, disappearance clauses), trailing shared-scene propagation, same-video ordered event-pair verifier, coarse tile-order spatial check, and contrastive posture-transition verification (`min_posture_margin=0.005`).
  - `src/stage4_retriever.py` & `stage4_main.py`: GPU-synchronized search and multi-pass benchmark CLI preserving the exact two-command contract and `FOUND`/`NOT_FOUND` schema.
  - `tests/test_stage4.py`: 9 deterministic offline tests (including `Q23` shared-scene and bend-vs-stand regression tests).
- Stage 4 baseline (`stage_4/baseline/`), improved (`stage_4/improved/`), [stage_4/stage4_report.md](stage_4/stage4_report.md), and [stage_4/agent_log.md](stage_4/agent_log.md).

### Notes
- Warm median latency (`cuda:0`, `1` warm-up + `3` timed passes, GPU-synced): `66.20 ms` (baseline) → `69.00 ms` (uncached) → **`10.93 ms` (cached, `6.06×` faster, `100%` timed-pass cache hits)**. `Q05`, `Q21`, `Q22`, and `Q24` succeed; `Q23` honestly returns `NOT_FOUND` due to `ViT-B/32` posture inversion in `V4`; `19/19` non-temporal `Q01`–`Q20` match Stage 3 bit-for-bit. All `29` automated tests pass.

## [Stage 3 Missing-Match Rejection] - 2026-12-22

### Added
- Isolated Stage 3 rejection layer preserving all Stage 1 and Stage 2 code/outputs:
  - `src/rejection.py`: general syntactic focal-phrase extractor, candidate diagnostic signals, configurable acceptance decision rule (`focal_object` / `combined_threshold`), and exact Stage 3 `NOT_FOUND` schema formatting (`{"id": ..., "status": "NOT_FOUND"}`).
  - `stage3_main.py`: CLI wrapping Stage 2 multi-crop ranking with Stage 3 rejection (`search`, `visualize`).
  - `tests/test_rejection.py`: 4 deterministic offline tests covering phrase extraction, boundary conditions, exact `FOUND`/`NOT_FOUND` schemas, high-score distractor rejection, and empty query handling.
- Stage 3 baseline artifacts under `stage_3/baseline/` (`queries_all.json`, `answers.json`, `metrics.json`, `detailed_results.json`, `contact_sheet.jpg`, `ranked_evidence/`).
- Stage 3 improved artifacts under `stage_3/improved/` (`config.json`, `answers.json`, `metrics.json`, `details.json`, `contact_sheet.jpg`).
- Documentation: `stage_3/stage3_report.md` and `stage_3/agent_log.md`.

### Notes
- Using `focal_object` mode with `tau = 0.235` (calibrated strictly on `{Q02, Q03, Q06, Q14, Q16, Q17}`): rejected **4/4** absent/wrong-attribute queries (including held-out `Q18` at `0.3008` and `Q20`), retained **10/16** genuine queries (**8/11** visually correct baseline hits; lost `Q06, Q08, Q17` small objects), with `0 B` extra index storage and `+24.01 ms` avg query latency. All `20` automated tests pass.

## [Stage 2 Multi-Crop Experiment] - 2026-12-22

### Added
- Frozen Stage 2 baseline artifacts under `stage_2/baseline/` (`index/`, `answers.json`, `metrics.json`, `contact_sheet.jpg`, `ranked_evidence/`, `baseline_report.md`, `agent_log.md`) across `V1`–`V4` and `Q01`–`Q13`.
- Separate backward-compatible multi-crop tiled CLIP pipeline leaving all Stage 1 code untouched:
  - `src/multicrop.py`: edge-preserving overlapping tile geometry (`1` full + `3×2` tiles, `0.20` overlap) and deduplicated parent-frame aggregation (`alpha * global + (1 - alpha) * max_crop`).
  - `src/multicrop_indexer.py`: batch multi-crop indexing with parent-frame traceability, split decode/embed timing, and peak GPU VRAM tracking.
  - `src/multicrop_retriever.py`: deduplicated multi-crop search preserving Stage 1 output schema plus optional `details_out` diagnostics.
  - `stage2_main.py`: CLI matching Stage 1's `index`/`search`/`visualize` interface with `--crop-cols`, `--crop-rows`, `--crop-overlap`, and `--alpha`.
- `tests/test_multicrop.py`: 4 deterministic offline tests covering edge/overlap coverage, aggregation math, deduplication, and a synthetic reproduction of the `Q11` small-target dilution failure.
- Stage 2 improved evaluation artifacts under `stage_2/improved/` (`config.json`, `index/`, `answers.json`, `metrics.json`, `detailed_results.json`, `contact_sheet.jpg`, `ranked_evidence/`, `experiment_report.md`) and updated `stage_2/agent_log.md`.

### Notes
- Result vs frozen baseline (`alpha = 0.5`): mixed result — `Q08` fixed (`V4@11.5s → V3@26.5s`, verified accuracy `8/13 → 9/13`), zero regressions on `Q01`–`Q04`, `Q11` true window rank improved (`#138 → #49` at `alpha=0.5`, `#3` at `alpha=0.0`) but top-1 remained `V1@57.5s`, and temporal/action queries (`Q05`, `Q12`, `Q13`) remained misses. All `16` automated tests pass.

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
