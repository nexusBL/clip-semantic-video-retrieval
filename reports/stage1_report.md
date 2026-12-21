# Stage 1 Report — CLIP Semantic Video Retrieval Baseline

## 1. Objective

Build a reliable, reproducible Stage 1 semantic video retrieval baseline that indexes supplied MP4 clips once, persists embeddings and metadata to disk, answers natural-language queries in a separate process without reprocessing videos, visually verifies retrieved moments, and diagnoses at least one weak result with a testable explanation.

## 2. Environment & Model Configuration

| Item | Value |
|---|---|
| OS / CPU / RAM | Windows 11 / AMD Ryzen 5 5600H / 7.35 GB RAM |
| GPU / Device | `cuda:0 (NVIDIA GeForce RTX 3050 Laptop GPU)` (4096 MiB VRAM) |
| Python | `3.13.7` |
| Key packages | `torch 2.14.1+cu126`, `transformers 5.27.1`, `safetensors 0.8.0`, `huggingface_hub 2.8.0`, `opencv-python 4.12.0`, `numpy 2.2.6`, `pillow 12.2.0`, `pytest 9.0.1` |
| Model identifier | `openai/clip-vit-base-patch32` |
| Exact weight revision SHA | `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` |
| Embedding dimension | `512` (`float32`, L2-normalized) |
| Similarity metric | Cosine similarity (`embeddings @ query_vec`) |

## 3. Dataset & Sampling

| Video ID | Resolution | FPS | Frame Count | Duration | Sampled Frames (`0.5 s`) | Max `|frame_idx/fps - pos_msec_s|` |
|---|---|---|---|---|---|---|
| `V1` | 1920×1080 | 30.0 | 1800 | 60.0 s | 120 | `0.0000 s` |
| `V2` | 1920×1080 | 30.0 | 1800 | 60.0 s | 120 | `0.0000 s` |

- **Total frames indexed**: 240
- **Sampling strategy**: Uniform temporal sampling at `0.5 s` interval (2 fps) using sequential `cv2.VideoCapture.grab()` / `retrieve()`.
- **Timestamp verification**: Initial random seek probing showed OpenCV returning a stale `CAP_PROP_POS_MSEC = 116.9 ms` before `read()`. Sequential decoding avoided this completely, with `0.0000 s` discrepancy between `frame_idx / fps` and post-retrieve `CAP_PROP_POS_MSEC / 1000.0` across all 240 sampled frames.

## 4. Performance Measurements

| Metric | Value |
|---|---|
| Index size on disk (`embeddings.npy` + `metadata.json`) | `538,308 bytes` (`525.69 KB`) |
| `V1` decode + GPU embed time | `14.763 s` |
| `V2` decode + GPU embed time | `13.383 s` |
| Total video processing + embedding time | `28.146 s` |
| Cold `index` wall time (including 1st-run HF download) | `162.519 s` |
| `search` index load time | `3.461 ms` |
| `search` model load time (before cache-first fix) | `31,949.61 ms` |
| `search` model load time (after cache-first fix) | `16,818.25 ms` |
| Warm query latencies (`Q01`–`Q05`, after load, GPU) | `23.305, 19.435, 16.072, 19.879, 27.875 ms` |
| Average warm query latency | `21.313 ms` |

> Note: Warm query latency includes CLIP text tokenization, GPU text encoding, L2 normalization, exact matrix multiplication over 240 frame embeddings, and `argmax`. Model loading and Python/CUDA startup occur once per process outside the warm measurement.

## 5. Retrieval Results & Visual Verification

Contact sheet inspected at `outputs/contact_sheet.jpg`.

| Query ID | Query Text | Video ID | Time (s) | Cosine Score | Visual Assessment |
|---|---|---|---|---|---|
| `Q01` | Find the indoor waiting area with several rows of benches. | `V1` | `47.0` | `0.2887` | **Correct** — Indoor waiting room with multiple rows of black benches and pink/red bench visible. |
| `Q02` | Show a large white bus passing through the foreground of a parking lot. | `V2` | `18.5` | `0.2943` | **Correct** — Large white coach bus centered in parking lot foreground. |
| `Q03` | Find someone riding a bicycle between parked cars. | `V2` | `35.5` | `0.2926` | **Correct** — Cyclist clearly riding between foreground dark SUV and parked cars on the right. |
| `Q04` | Find a person seated on a pink or red bench near a window. | `V1` | `8.5` | `0.2686` | **Correct** — Person seated on the pink/red bench directly beneath the bright back window. |
| `Q05` | Show a pedestrian walking left across the foreground after the bus and bicycle are gone. | `V2` | `19.0` | `0.2220` | **Weak / Failure** — Shows the large white bus still occupying the foreground (0.5 s after `Q02`, 16.5 s before `Q03`) with no pedestrian walking left. |

## 6. Deep Dive on Weak Result: `Q05`

### What the model retrieved
`V2 @ 19.0s` (cosine score `0.2220`). The top-5 frames in `V2` for the original prompt were `19.0s (0.2220)`, `20.5s (0.2215)`, `21.0s (0.2204)`, `20.0s (0.2193)`, and `18.5s (0.2185)` — all containing the large white bus.

### Why it failed (hypothesis)
1. **Negation blindness**: Single-frame CLIP behaves like a soft bag-of-concepts encoder. Mentioning `"bus"` and `"bicycle"` inside the negated clause `"after the bus and bicycle are gone"` acts as a positive lexical cue that pulls similarity toward frames containing the visually dominant white bus.
2. **Temporal-order and motion blindness**: A single static frame embedding cannot evaluate *"after X and Y"* ordering across time or determine motion direction (*"walking left"*).

### Verifying Experiment (Read-Only Prompt Ablation on `V2`)

We scored the saved `V2` embeddings (no code or answer modification) against four controlled diagnostic prompts:

| Diagnostic Prompt | Top-1 Time | Score | Top-5 V2 Times | Best `t ≥ 40s` |
|---|---|---|---|---|
| Original `Q05`: *"Show a pedestrian walking left across the foreground after the bus and bicycle are gone."* | `19.0s` | `0.2220` | `19.0s, 20.5s, 21.0s, 20.0s, 18.5s` | `56.5s (0.2050)` |
| *"a large white bus in a parking lot"* | `18.0s` | `0.3196` | `18.0s, 18.5s, 17.5s, 19.0s, 20.0s` | `42.0s (0.2655)` |
| *"a person riding a bicycle in a parking lot"* | `32.5s` | `0.3050` | `32.5s, 34.0s, 35.5s, 35.0s, 34.5s` | `52.0s (0.2798)` |
| *"a pedestrian walking across the foreground of a parking lot"* | **`52.0s`** | **`0.2852`** | `52.0s, 51.0s, 56.5s, 56.0s, 51.5s` | **`52.0s (0.2852)`** |
| *"a parking lot driveway with no bus"* | `18.0s` | `0.3063` | `18.0s, 15.0s, 17.5s, 18.5s, 20.5s` | `42.5s (0.2803)` |

### Interpretation
- The negation probe `"a parking lot driveway with no bus"` still peaks at `18.0s` (`0.3063`), matching the peak of `"a large white bus in a parking lot"` (`18.0s`, `0.3196`), directly confirming negation blindness.
- Removing the negated temporal clause jumped top-1 retrieval to **`V2 @ 52.0s` (`0.2852`, `+0.0632` cosine gain)**. Visually inspecting `V2 @ 52.0s` confirmed a pedestrian in dark clothing walking left across the foreground after the bicycle has exited and the bus has moved to the far background.
- The unmodified baseline output (`answers.json`) intentionally retains `V2 @ 19.0s` to faithfully reflect baseline performance without hardcoded query overrides.

### Recommended Next Experiment (Stage 2)
Decompose temporal/negation queries into (a) positive target clauses, (b) forbidden/prerequisite event detectors scored across the timeline, and (c) explicit temporal constraint filtering (e.g., `t > max(t_bus_end, t_bicycle_end)`), plus optical-flow or track-based motion direction verification (`dx < 0` for *"walking left"*).

## 7. Automated Test Verification

Executed `python -m pytest -v`: **12 passed in 46.83s**.

- Video discovery filtering & sorting (`test_discover_videos_filters_and_sorts`)
- Uniform sampling & exact timestamp calculation (`test_sample_video_frames_timestamps_and_interval`)
- Optional near-duplicate frame skipping (`test_dedup_threshold_skips_identical_frames`)
- Corrupt, empty, and missing video error handling (`test_corrupt_and_empty_videos_raise_cleanly`)
- Invalid sampling argument validation (`test_invalid_sampling_arguments_raise`)
- Exact frame extraction for contact sheet (`test_extract_frame_at_timestamp_returns_expected_frame`)
- L2 embedding normalization (`test_l2_normalize_produces_unit_vectors`)
- CPU fallback when CUDA unavailable (`test_resolve_device_cpu_fallback_when_cuda_unavailable`)
- Index persistence, corrupt-video skipping, malformed/empty query handling, schema checks, and search with `videos/` deleted (`test_index_persistence_skips_corrupt_video_and_search_without_videos`)
- Empty query list handling (`test_empty_queries_file_returns_empty_array`)
- Corrupted index mismatch detection (`test_load_index_detects_corruption`)
- Fresh-process CLI search using only a copied `index/` and `queries.json` on CPU with no `videos/` directory (`test_search_runs_in_fresh_process_without_videos_dir`)

## 8. Short Agent Log

- **Instruction**: Implement a reproducible Stage 1 CLIP semantic video retrieval baseline with persistent indexing, fresh-process search, visual verification, and unit/subprocess tests without exposing original MP4s or hardcoding answers.
- **Check actually executed**:
  1. Probed `videos/V1.mp4` and `videos/V2.mp4` with OpenCV random seek (`CAP_PROP_POS_FRAMES = 1795`) and read `CAP_PROP_POS_MSEC` before `read()`, observing a stale `116.9 ms` timestamp; then verified sequential `grab()`/`retrieve()` timestamps against post-retrieve `CAP_PROP_POS_MSEC` across all 240 frames (`max_diff = 0.0000s`).
  2. Ran `pytest -v` including an isolated CPU subprocess search test (`test_cli_subprocess.py`), which initially timed out at `180s` because `CLIPModel.from_pretrained` performed ~10 HTTP metadata checks against Hugging Face Hub on startup.
- **Decision made from check**:
  1. Used sequential `grab()`/`retrieve()` decoding with `frame_idx / fps` timestamps (and sequential decoding in `extract_frame_at_timestamp`) instead of random seeking.
  2. Updated `src/clip_model.py` to load with `local_files_only=True` first and fall back to downloading only when missing from the local cache. Re-running `test_cli_subprocess.py` passed in `16.53s`, and GPU `model_load_ms` dropped from `31,949.61 ms` to `16,818.25 ms`.
