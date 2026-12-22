# CLIP Semantic Video Retrieval

A reproducible Stage 1 semantic video retrieval baseline built with PyTorch, Hugging Face Transformers (`openai/clip-vit-base-patch32`), OpenCV, and NumPy. It indexes a directory of videos once into a persistent on-disk embedding store and answers natural-language queries in a separate process without reprocessing video files.

## Project Status

- Stage 0: Research — Completed
- Stage 1: Baseline semantic retrieval — Completed
- Stage 2: Multi-crop tiled CLIP retrieval & evaluation — Completed (mixed result; see below)
- Stage 3: Missing-match rejection (`Q01`–`Q20`) — Completed (`4/4` negatives rejected, `8/11` visually correct hits retained; see below)
- Stage 4: Temporal reasoning & repeated-search optimization (`Q01`–`Q24`) — Completed (`6.06×` warm median speedup via text cache; see below)

## Architecture

```
videos/*.mp4
    │
    ▼  (src/video_processor.py — sequential grab()/retrieve() @ 0.5s)
Sampled PIL Frames + Exact Original Timestamps (frame_idx / fps)
    │
    ▼  (src/clip_model.py — openai/clip-vit-base-patch32, inference_mode, L2-norm)
Normalized 512-d float32 Image Embeddings
    │
    ▼  (src/indexer.py — NumPy + JSON persistence)
index/
  ├── embeddings.npy   # shape (240, 512), float32, unit L2 norm
  └── metadata.json    # frame IDs, timestamps, model SHA, sampling config, stats
    │
    ▼  (src/retriever.py — fresh process, never touches videos/)
queries.json ──► CLIP Text Encoder (L2-norm) ──► Cosine Similarity (embeddings @ q)
    │
    ▼
answers.json  (one result per input query, preserving query ID and order)
    │
    ▼  (src/visualization.py — sequential frame decode at winning frame_idx)
outputs/contact_sheet.jpg
```

### Repository Structure

```text
clip-semantic-video-retrieval/
├── main.py                      # CLI entrypoint (index, search, visualize)
├── requirements.txt             # Python dependencies
├── README.md                    # Setup, architecture, usage, measurements
├── CHANGELOG.md                 # Checkpoint change history
├── START_HERE.md                # Original assessment brief (preserved)
├── CREDIT.txt                   # MEVA dataset attribution (preserved)
├── queries.json                 # Stage 1 input queries (preserved)
├── answers.json                 # Generated baseline search output
├── .gitignore                   # Excludes videos/, *.mp4, secrets, caches
├── src/
│   ├── __init__.py
│   ├── video_processor.py       # Video discovery, sequential sampling, frame extraction
│   ├── clip_model.py            # Pretrained CLIP wrapper, cache-first loading, CPU fallback
│   ├── indexer.py               # Batch embedding and persistent index writer
│   ├── retriever.py             # Index loader, query validation, cosine retrieval
│   └── visualization.py         # Annotated JPEG contact sheet generator
├── index/
│   ├── embeddings.npy           # Saved normalized frame embeddings
│   └── metadata.json            # Full index metadata and frame-to-timestamp mapping
├── outputs/
│   ├── answers.json             # Copy of answers.json
│   ├── contact_sheet.jpg        # Top-1 retrieved frame per query
│   └── search_metrics.json      # Measured index-load and warm query latencies
├── reports/
│   └── stage1_report.md         # Experimentation, ablation, performance, and agent log
└── tests/
    ├── __init__.py
    ├── test_video_processor.py
    ├── test_index_and_search.py
    └── test_cli_subprocess.py
```

## Installation

Python 3.10+ (tested on Python 3.13.7, Windows 11).

1. (Recommended) Install PyTorch with CUDA support if an NVIDIA GPU is available:

   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cu126
   ```

   CPU-only PyTorch also works automatically via CPU fallback.

2. Install the remaining dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Place your input videos (named by video ID, e.g., `V1.mp4`, `V2.mp4`) inside `videos/`. Do not commit video files to Git.

## Required CLI Commands

Run from the repository root:

### 1. Index

```bash
python main.py index --videos videos --out index
```

Optional flags: `--model` (default `openai/clip-vit-base-patch32`), `--interval` (default `0.5` seconds), `--batch-size` (default `16`), `--device` (`auto`, `cpu`, `cuda`), `--dedup-threshold` (default `0.0` disabled).

### 2. Search (Fresh Process, No Videos Required)

```bash
python main.py search --index index --queries queries.json --out answers.json
```

Optional flags: `--device` (`auto`, `cpu`, `cuda`), `--batch-size` (default `32`), `--metrics-out` (path to save timing JSON).

### 3. Visual Verification Contact Sheet

```bash
python main.py visualize --videos videos --answers answers.json --queries queries.json --index index --out outputs/contact_sheet.jpg
```

## Model Details

- **Model ID**: `openai/clip-vit-base-patch32` (via Hugging Face `transformers`)
- **Weight Revision SHA**: `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`
- **Embedding Dimension**: `512` (`float32`, L2-normalized)
- **Image Input Resolution**: `224×224` (standard `CLIPProcessor` resize/center-crop + normalization)
- **Inference**: Single model load per process, `model.eval()`, `torch.inference_mode()`.
- **Cache-First Loading**: Attempts `local_files_only=True` before hitting the network, preventing slow/flaky Hub metadata checks during repeated searches.
- **Similarity Backend**: Exact NumPy dot product (`embeddings @ query_vec`) over L2-normalized vectors. At 240 frames (or even 100k frames), exact NumPy search runs in sub-millisecond time without requiring an external ANN library such as FAISS; FAISS `IndexFlatIP` can replace the matrix multiply if the archive grows to millions of frames.

## Frame Sampling Strategy

- **Strategy**: Uniform temporal sampling at `0.5 s` intervals (`2 fps`).
- **Justification**: Both supplied clips are 60 s at 30 fps (1,800 frames each, 3,600 total). Sampling every 15th frame yields 120 frames per clip (240 total), keeping the index tiny (`525.69 KB`) and indexing fast while offering 2× better temporal resolution than 1 fps so brief moving objects (cyclist, pedestrian) are not missed. Static-camera CCTV footage makes aggressive rates (e.g., 10 fps) highly redundant for a Stage 1 baseline.
- **Near-Duplicate Skipping**: Disabled by default (`--dedup-threshold 0.0`) because subtle motion from small/distant pedestrians on fixed surveillance cameras produces low whole-frame pixel differences and could otherwise be skipped. Optional grayscale MAD deduplication is implemented and tested.
- **Decoding & Timestamps**: OpenCV `grab()` skips intermediate frames and `retrieve()` decodes only target frames to minimize RAM pressure (important on 7.35 GB RAM hosts). Timestamps are computed relative to the clip start via `frame_idx / fps`, avoiding OpenCV's random-seek `CAP_PROP_POS_MSEC` drift quirk. Verified against post-retrieve `CAP_PROP_POS_MSEC` on both `V1.mp4` and `V2.mp4`: `max|frame_idx/fps - pos_msec_s| = 0.0000s`.

## Output Format & Score Interpretation

Input (`queries.json`):

```json
[
  {"id": "Q01", "text": "Find the indoor waiting area with several rows of benches."}
]
```

Output (`answers.json`):

```json
[
  {
    "id": "Q01",
    "status": "FOUND",
    "video_id": "V1",
    "time_s": 47.0,
    "score": 0.2887
  }
]
```

- **Preserves input order and count**: Always emits exactly one item per input query.
- **Score meaning**: Cosine similarity between L2-normalized CLIP text and image embeddings, bounded in `[-1.0, 1.0]`. Because CLIP's vision-language space exhibits a known modality gap, raw cosine scores for valid matches typically fall around `0.15–0.38` rather than near `1.0`. Higher values indicate stronger visual-text alignment.
- **Malformed queries**: Non-object entries, missing `text`, or blank `text` emit `status: "INVALID_QUERY"` with `null` values rather than crashing the search batch.

## Hardware & Measured Performance

Measured on Windows 11, AMD Ryzen 5 5600H, 7.35 GB RAM, Python 3.13.7, `torch 2.14.1+cu126`, `transformers 5.27.1`, `opencv-python 4.12.0`, `numpy 2.2.6`.

| Metric | Measured Value |
|---|---|
| Device used | `cuda:0 (NVIDIA GeForce RTX 3050 Laptop GPU)` |
| Videos processed | 2 (`V1.mp4`, `V2.mp4`, both 1920×1080, 30 fps, 60 s) |
| Frames indexed | 240 (120 per video) |
| Sampling interval | `0.5 s` |
| Frame resolution | Native `1920×1080` decode → CLIP `224×224` |
| Index size on disk | `538,308 bytes` (`525.69 KB`) |
| Video decode + GPU embed time | `28.146 s` (`V1`: `14.763 s`, `V2`: `13.383 s`) |
| Cold `index` total time (incl. 1st HF download) | `162.519 s` |
| Index load time (search process) | `3.461 ms` |
| Model load time (cache-first, GPU) | `16,818.25 ms` (down from `31,949.61 ms` before cache-first fix) |
| Warm query latency (avg, 5 queries, after load) | `21.313 ms` (`16.072–27.875 ms` range) |

See [reports/stage1_report.md](reports/stage1_report.md) for visual verification notes, the `Q05` ablation experiment, limitations, and the agent log.

## Reproducibility

1. Exact model weights are pinned/recorded via Hugging Face commit SHA `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` in `index/metadata.json`.
2. Video discovery sorts filenames deterministically; frame sampling uses fixed `round(k * interval * fps)` indices with no randomness.
3. Run the automated verification suite:

   ```bash
   python -m pytest -v
   ```

   Latest verified result: **16 passed** (12 Stage 1 tests + 4 Stage 2 multi-crop tests, including an isolated fresh-process Stage 1 CLI search test with `videos/` absent).

## Stage 2 — Multi-Crop Tiled CLIP Retrieval

Stage 2 extends evaluation to four videos (`V1`–`V4`, 480 frames at `0.5 s`) and thirteen queries (`Q01`–`Q05` from Stage 1 + `Q06`–`Q13` from `stage_2/queries.json`). All Stage 1 source files, outputs, and `stage_2/baseline/` remain untouched; the multi-crop experiment runs through separate modules (`src/multicrop.py`, `src/multicrop_indexer.py`, `src/multicrop_retriever.py`, and `stage2_main.py`).

### Why Multi-Crop Was Introduced

On the frozen Stage 1 baseline (`stage_2/baseline/`), `Q11` (*person in a black jacket, green shoes, and high bun bending over a bag on the floor*) missed completely (`V1 @ 4.0s`, all top-10 from `V1`, true window `V4 @ 27–35s` ranked `#138 / 480`). The subject occupies only `~1.6%` of the `1920×1072` frame (`~28×52 px` in CLIP's `224×224` center crop). A read-only crop probe raised `V4 @ 30.0s` from `0.2396` to `0.2842`, motivating overlapping spatial tiling.

### Architecture & Commands

Each sampled frame emits `7` L2-normalized `512`-d CLIP embeddings: `1` full-frame view (`crop_id="full"`) plus a `3×2` overlapping tile grid (`overlap=0.20`, covering all four edges). Every embedding records `parent_frame_id`, `video_id`, `frame_idx`, `time_s`, `crop_id`, and `crop_box`. Search scores each unique parent frame once with:

```text
score = alpha * global_similarity + (1 - alpha) * max_crop_similarity
```

Run from the repository root (supplying a directory containing `V1.mp4`–`V4.mp4`):

```bash
# 1. Build multi-crop index
python stage2_main.py index --videos <videos_v1_to_v4> --out stage_2/improved/index --interval 0.5 --batch-size 28 --crop-cols 3 --crop-rows 2 --crop-overlap 0.20

# 2. Search (fresh process, no videos required)
python stage2_main.py search --index stage_2/improved/index --queries stage_2/baseline/queries_all.json --out stage_2/improved/answers.json --alpha 0.5 --metrics-out stage_2/improved/metrics.json --details-out stage_2/improved/detailed_results.json --top-k-details 10

# 3. Generate contact sheet
python stage2_main.py visualize --videos <videos_v1_to_v4> --answers stage_2/improved/answers.json --queries stage_2/baseline/queries_all.json --index stage_2/improved/index --out stage_2/improved/contact_sheet.jpg --thumb-width 800 --columns 2
```

### Stage 2 Output Locations

- Frozen baseline: `stage_2/baseline/` (`index/`, `answers.json`, `metrics.json`, `contact_sheet.jpg`, `ranked_evidence/`, `baseline_report.md`, `agent_log.md`)
- Multi-crop improved: `stage_2/improved/` (`config.json`, `index/`, `answers.json`, `metrics.json`, `detailed_results.json`, `contact_sheet.jpg`, `ranked_evidence/`, `experiment_report.md`)
- Combined Stage 2 log: [stage_2/agent_log.md](stage_2/agent_log.md)

### Key Experimental Findings & Costs (`alpha = 0.5`)

- **Mixed result (`8/13` → `9/13` visually correct)**: **`Q08` fixed** (`V4 @ 11.5s` → `V3 @ 26.5s`, silver drink dispensers near gym bleachers); zero visual regressions on `Q01`–`Q04` (`Q01` regresses to `V4 @ 45.0s` when `alpha <= 0.3`).
- **`Q11` improved in rank, not top-1**: True window `V4 @ 27–35s` climbed from `#138 / 480` to `#49 / 480` at `alpha = 0.5` (`#3 / 480` at `alpha = 0.0`), while top-1 remained `V1 @ 57.5s`.
- **Unchanged action/temporal misses**: `Q05` (negation/temporal order), `Q12` (reaching toward drinks), and `Q13` (getting up from chair) remain misses because static tiles lack motion and temporal reasoning.
- **Measured costs vs frozen baseline**:

| Metric | Baseline (`480` vecs) | Multi-Crop (`3,360` vecs) |
|---|---:|---:|
| Index size on disk | `1,075,379 B` (`1.03 MiB`) | `8,112,117 B` (`7.74 MiB`) |
| Total indexing time | `77.745 s` | `162.232 s` |
| Index load / avg warm query latency | `29.160 ms` / `30.065 ms` | `69.481 ms` / `42.310 ms` |
| Peak GPU VRAM (indexing) | `613.6 MB` alloc *(search probe)* | `699.46 MB` peak alloc |

See [stage_2/improved/experiment_report.md](stage_2/improved/experiment_report.md) for same-frame comparisons, the `alpha` sensitivity sweep, and visual verification details.

### Stage 2 Tests

```bash
python -m pytest tests/test_multicrop.py -v
```

## Stage 3 — Missing-Match Rejection (`Q01`–`Q20`)

Stage 3 adds seven new queries (`Q14`–`Q20`), four of which describe absent or wrong-attribute targets (`Q14`, `Q16`, `Q18`, `Q20`). Because raw CLIP similarity fails to separate hard distractors (e.g., `Q18` scores `0.3008`), `src/rejection.py` and `stage3_main.py` add a separate **focal-object verification gate** on top of the existing `stage_2/improved/index/` embeddings without modifying Stage 1 or Stage 2 code.

```bash
# Search with configurable rejection (outputs exact {"id": "...", "status": "NOT_FOUND"} on rejection)
python stage3_main.py search --index stage_2/improved/index --queries stage_3/baseline/queries_all.json --out stage_3/improved/answers.json --alpha 0.5 --rejection-mode focal_object --focal-threshold 0.235 --metrics-out stage_3/improved/metrics.json --details-out stage_3/improved/details.json

# Visualize FOUND (green) and NOT_FOUND (red) decisions
python stage3_main.py visualize --videos videos --details stage_3/improved/details.json --out stage_3/improved/contact_sheet.jpg --thumb-width 800 --columns 2

# Run all 29 automated tests (Stages 1–4)
python -m pytest -v
```

- **Key results (`tau = 0.235`, calibrated strictly on `{Q02, Q03, Q06, Q14, Q16, Q17}`)**:
  - False positives rejected: **`4 / 4`** (`2/2` calibration + `2/2` held-out including `Q18` at `0.3008` and `Q20`).
  - Genuine queries retained: **`10 / 16`** (**`8 / 11`** visually correct baseline hits; lost small objects `Q06`, `Q08`, `Q17`).
  - Cost: `0 B` extra index storage, `0 MB` extra GPU VRAM, `+24.01 ms` avg warm query latency (`48.40 → 72.41 ms`).
- See [stage_3/stage3_report.md](stage_3/stage3_report.md) and [stage_3/agent_log.md](stage_3/agent_log.md).

## Stage 4 — Temporal Reasoning & Repeated-Search Optimization (`Q01`–`Q24`)

Stage 4 adds four temporal/spatial queries (`Q21`–`Q24`, combined in `stage_4/all_public.json`) and one measured repeated-search optimization (**exact-prompt `TextEmbeddingCache`**) in isolated modules (`src/text_cache.py`, `src/temporal.py`, `src/stage4_retriever.py`, `stage4_main.py`) without modifying Stage 1–3 code or outputs or `src.multicrop.aggregate_frame_scores`.

```bash
# Search with temporal ordering, posture/spatial checks, and text-embedding cache (default ON)
python stage4_main.py search --index stage_2/improved/index --queries stage_4/all_public.json --out stage_4/improved/answers.json --warmup-passes 1 --timed-passes 3 --metrics-out stage_4/improved/metrics.json --details-out stage_4/improved/detailed_results.json

# Disable cache for uncached comparison
python stage4_main.py search --index stage_2/improved/index --queries stage_4/all_public.json --out stage_4/improved/answers_uncached.json --disable-cache --warmup-passes 1 --timed-passes 3
```

- **Benchmark (`cuda:0`, `480` frames / `3,360` views, `7.74 MiB`, GPU-synced, `1` warm-up + `3` timed passes)**:
  - Baseline (Stage 3): `66.20 ms` median, `78.83 ms` p95 (`16,345.8 ms` cold start).
  - Stage 4 uncached: `69.00 ms` median, `112.11 ms` p95.
  - Stage 4 cached: **`10.93 ms` median** (**`6.06×` faster vs baseline**), **`35.25 ms` p95** (`165/216` cumulative hits; `100%` during timed passes).
- **Key retrieval results (`14 FOUND`, `10 NOT_FOUND`)**: `Q05` (`V2 @ 52.0s`), `Q21` (`V2 @ 56.5s`, `SPATIAL=verified`), `Q22` (`V2 @ 20.0s`), and `Q24` (`V3 @ 53.5s`, order verified; walking direction caveat disclosed) succeed; `Q23` honestly returns `NOT_FOUND` because `ViT-B/32` cannot distinguish bending from standing in `V4`.
- See [stage_4/stage4_report.md](stage_4/stage4_report.md), [stage_4/agent_log.md](stage_4/agent_log.md), and [stage_4/improved/visual_inspection.md](stage_4/improved/visual_inspection.md).

## Key Limitations

1. **No temporal or negation reasoning**: Single-frame CLIP treats negated/temporal clauses like `"after the bus and bicycle are gone"` as positive keywords, causing `Q05` to return `V2 @ 19.0s` (bus still visible).
2. **No motion direction awareness**: Direction words (`"walking left"`) cannot be inferred from a single still frame.
3. **Low CLIP input resolution (`224×224`)**: Small or distant objects in `1920×1080` surveillance frames can lose detail after downscaling.
4. **Always returns `FOUND` for valid queries**: Stage 1 baseline has no rejection threshold for negative/out-of-archive queries.

## Attribution

Sample videos are excerpts from MEVA (Multiview Extended Video with Activities) under CC BY 4.0. See [CREDIT.txt](CREDIT.txt).
