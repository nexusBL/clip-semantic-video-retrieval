# CLIP Semantic Video Retrieval

A reproducible Stage 1 semantic video retrieval baseline built with PyTorch, Hugging Face Transformers (`openai/clip-vit-base-patch32`), OpenCV, and NumPy. It indexes a directory of videos once into a persistent on-disk embedding store and answers natural-language queries in a separate process without reprocessing video files.

## Project Status

- Stage 0: Research — Completed
- Stage 1: Baseline semantic retrieval — Completed
- Stage 2: Pending
- Stage 3: Pending
- Stage 4: Pending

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

   Latest verified result: **12 passed in 46.83s** (includes an isolated fresh-process CLI search test with `videos/` absent).

## Key Limitations

1. **No temporal or negation reasoning**: Single-frame CLIP treats negated/temporal clauses like `"after the bus and bicycle are gone"` as positive keywords, causing `Q05` to return `V2 @ 19.0s` (bus still visible).
2. **No motion direction awareness**: Direction words (`"walking left"`) cannot be inferred from a single still frame.
3. **Low CLIP input resolution (`224×224`)**: Small or distant objects in `1920×1080` surveillance frames can lose detail after downscaling.
4. **Always returns `FOUND` for valid queries**: Stage 1 baseline has no rejection threshold for negative/out-of-archive queries.

## Attribution

Sample videos are excerpts from MEVA (Multiview Extended Video with Activities) under CC BY 4.0. See [CREDIT.txt](CREDIT.txt).
