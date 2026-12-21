# Stage 2 Frozen Baseline Report — CLIP Semantic Video Retrieval

## 1. Executive Summary

This report records the controlled, **frozen Stage 1 baseline** run across all four assessment videos (`V1`–`V4`) and all thirteen queries (`Q01`–`Q13`), executed from commit `fac25d06a666ca9079495f053bf0bbb811dc3316` with **zero modifications** to Stage 1 source code, model weights, preprocessing, sampling parameters, embedding normalization, or ranking logic.

- **Index**: 480 normalized 512-d `float32` frame embeddings (`1,075,379 bytes` / `1,050.17 KB`) built in `77.745 s` total (`49.07 s` video processing + GPU embedding; `17.03 s` pure OpenCV decoding).
- **Stage 1 regression parity (`Q01`–`Q05`)**: 5/5 bit-for-bit identical to Stage 1 `answers.json` (same video ID, timestamp, and cosine score).
- **Stage 2 visual evaluation (`Q06`–`Q13`)**:
  - **Visually correct (4/8)**: `Q06` (`V1 @ 39.5s`), `Q07` (`V2 @ 55.0s`), `Q09` (`V4 @ 21.0s`), `Q10` (`V3 @ 0.0s`).
  - **Visually missed — wrong video (2/8)**: `Q08` (`V4 @ 11.5s`, target is in `V3`), `Q11` (`V1 @ 4.0s`, target is in `V4 @ ~27s–35s`).
  - **Visually missed — right video, wrong moment (2/8)**: `Q12` (`V3 @ 8.0s`, actual reaching moment around `V3 @ 45s–54s`), `Q13` (`V4 @ 58.0s`, actual rising-from-chair moment around `V4 @ 10.0s–10.5s`).
- **Selected failure investigated in depth**: **`Q11`** (*"Find a person in a black jacket, green shoes and a high bun bending over a bag on the floor."*). A controlled read-only diagnostic confirmed that CLIP's default global `224×224` center-crop shrinks the bending woman to ~`1.6%` of the frame (green shoes ~`3.8 px` tall), causing background hallway dominance; cropping to the subject region (`300×430 px`) raises `V4 @ 30.0s` similarity from `0.2396` to `0.2842` (`+0.0446`), surpassing `V1 @ 4.0s` (`0.2748` full / `0.2793` cropped).

No improvement has been implemented yet. This document establishes the reproducible baseline pending review and approval.

---

## 2. Assessment Objective

Execute the Stage 2 official baseline protocol before making any code edits:
1. Combine `V3.mp4` and `V4.mp4` with the original `V1.mp4` and `V2.mp4` without modifying or committing video footage.
2. Answer all original Stage 1 queries (`Q01`–`Q05`) alongside all new Stage 2 queries (`Q06`–`Q13`) across all four videos.
3. Preserve all Stage 1 artifacts and save Stage 2 baseline outputs separately under `stage_2/baseline/`.
4. Visually inspect the retrieved frames and original footage for at least one miss, separate observed facts from hypotheses, and state one testable improvement hypothesis and predicted impact.

---

## 3. Baseline System Architecture

The frozen Stage 1 implementation (`fac25d06a666ca9079495f053bf0bbb811dc3316`) consists of:
- `main.py`: CLI supporting `index`, `search`, and `visualize`.
- `src/video_processor.py`: Sequential `cv2.VideoCapture.grab()` / `retrieve()` frame sampler at uniform `0.5 s` intervals (`frame_idx / fps` timestamps).
- `src/clip_model.py`: Hugging Face `CLIPModel` + `CLIPProcessor` wrapper (`openai/clip-vit-base-patch32`), cache-first loading (`local_files_only=True` fallback), `torch.inference_mode()`, L2 normalization.
- `src/indexer.py`: Persists `embeddings.npy` (`float32`, unit norm) and `metadata.json` (model revision SHA, sampling config, versions, per-video metadata, frame-to-timestamp table).
- `src/retriever.py`: Loads the persisted index in a fresh process (never accesses video files), validates queries, and ranks frames via exact NumPy cosine similarity (`embeddings @ query_vec`).
- `src/visualization.py`: Decodes winning frames sequentially and renders an annotated JPEG contact sheet.

---

## 4. Experimental Environment

| Component | Measured Value |
|---|---|
| OS / CPU | Windows 11 / AMD Ryzen 5 5600H |
| RAM | `7.35 GB` total (`0.73 GB` free at pre-run check) |
| GPU / Driver | `NVIDIA GeForce RTX 3050 Laptop GPU` (`4096 MiB` VRAM, `3962 MiB` free, driver `610.91`) |
| Execution Device | `cuda:0 (NVIDIA GeForce RTX 3050 Laptop GPU)` |
| Disk Free | `40.91 GB` free on `C:` |
| Python | `3.13.7` |
| Libraries | `torch 2.14.1+cu126`, `transformers 5.27.1`, `opencv-python 4.12.0`, `numpy 2.2.6`, `pillow 12.2.0` |
| Model & Revision | `openai/clip-vit-base-patch32` @ `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` |

---

## 5. Dataset and Video Characteristics

Original footage remained untouched in `videos/` (`V1`, `V2`) and `stage_2/videos/` (`V3`, `V4`); NTFS hard links in an external scratch directory provided a unified four-video folder for the unchanged CLI.

| Video ID | Resolution | FPS | Frames | Duration | Codec | File Size | Indexed Frames (`0.5 s`) | Pure Decode Time | Total Index Time (Decode + GPU Embed) |
|---|---|---|---|---|---|---|---|---:|---:|
| `V1` | `1920×1080` | `30.0` | `1800` | `60.0 s` | H.264 | `24.94 MB` | `120` | `4.45 s` | `13.57 s` |
| `V2` | `1920×1080` | `30.0` | `1800` | `60.0 s` | H.264 | `28.09 MB` | `120` | `4.31 s` | `11.98 s` |
| `V3` | `1920×1080` | `30.0` | `1800` | `60.0 s` | H.264 | `31.74 MB` | `120` | `4.88 s` | `12.56 s` |
| `V4` | `1920×1072` | `30.0` | `1800` | `60.0 s` | H.264 | `18.46 MB` | `120` | `3.39 s` | `10.96 s` |
| **Total** | — | — | **`7200`** | **`240.0 s`** | — | **`103.23 MB`** | **`480`** | **`17.03 s`** | **`49.07 s`** |

> Note: `V4.mp4` has native height `1072` (not `1080`). Scene summaries from visual inspection: `V1` = indoor waiting room with black/pink benches; `V2` = outdoor parking lot; `V3` = gymnasium with bleachers, drink table, and center chairs; `V4` = school hallway with lockers and snack table.

---

## 6. Query Set

Combined verbatim into `stage_2/baseline/queries_all.json` without rewriting or query-specific logic:
- **Stage 1 (`Q01`–`Q05`)**: Copied verbatim from `queries.json`.
- **Stage 2 (`Q06`–`Q13`)**: Copied verbatim from `stage_2/queries.json`.

| ID | Query Text | Origin |
|---|---|---|
| `Q01` | Find the indoor waiting area with several rows of benches. | Stage 1 |
| `Q02` | Show a large white bus passing through the foreground of a parking lot. | Stage 1 |
| `Q03` | Find someone riding a bicycle between parked cars. | Stage 1 |
| `Q04` | Find a person seated on a pink or red bench near a window. | Stage 1 |
| `Q05` | Show a pedestrian walking left across the foreground after the bus and bicycle are gone. | Stage 1 |
| `Q06` | Find a camouflage-pattern backpack resting on a black bench. | Stage 2 |
| `Q07` | Show a small red fire hydrant on grass at the edge of a parking lot. | Stage 2 |
| `Q08` | Find the silver drink dispensers on a table near the gym bleachers. | Stage 2 |
| `Q09` | Find the orange snack packets on a folding table near lockers. | Stage 2 |
| `Q10` | Show a person in a red top standing on the wooden gym floor to the left of the entire block of chairs. | Stage 2 |
| `Q11` | Find a person in a black jacket, green shoes and a high bun bending over a bag on the floor. | Stage 2 |
| `Q12` | Find someone in light blue reaching toward the drinks on the table next to the gym bleachers. | Stage 2 |
| `Q13` | Find a person in a blue shirt getting up from the chair behind the snack table. | Stage 2 |

---

## 7. Frozen Baseline Methodology

- **Sampling**: Uniform temporal sampling at `0.5 s` (`2 fps`), `dedup_threshold = 0.0` (disabled), sequential `grab()`/`retrieve()`.
- **Preprocessing**: Default `CLIPProcessor` resize (shortest edge → `224`) + `224×224` center crop + CLIP normalization.
- **Embeddings**: `512`-d `float32`, L2-normalized (`||v||_2 = 1`).
- **Ranking**: Exact cosine similarity (`embeddings @ query_vec`), single top-1 argmax across all `480` frames.
- **Score meaning**: Raw CLIP text-image cosine similarity in `[-1.0, 1.0]` (valid matches typically lie around `0.15–0.38` due to the modality gap).
- **Index artifacts**: Stored separately under `stage_2/baseline/index/` (`embeddings.npy`: `983,168 bytes`; `metadata.json`: `92,211 bytes`; total: `1,075,379 bytes` / `1,050.17 KB`). Original `index/` from Stage 1 was never touched.
- **Evidence preservation**: All 13 top-ranked frames saved at native resolution under `stage_2/baseline/ranked_evidence/` with `manifest.json`; composite grid saved at `stage_2/baseline/contact_sheet.jpg`.

---

## 8. Baseline Results

### 8.1 Full Ranked Top-1 Results (`Q01`–`Q13`)

| ID | Origin | Video | Time (s) | Cosine Score | Stage 1 Parity | Visual Assessment (Observed Fact) |
|---|---|---|---:|---:|---|---|
| `Q01` | S1 | `V1` | `47.0` | `0.2887` | Identical | **Correct** — indoor waiting room with multiple rows of benches. |
| `Q02` | S1 | `V2` | `18.5` | `0.2943` | Identical | **Correct** — large white bus passing through foreground of parking lot. |
| `Q03` | S1 | `V2` | `35.5` | `0.2926` | Identical | **Correct** — cyclist riding between parked cars. |
| `Q04` | S1 | `V1` | `8.5` | `0.2686` | Identical | **Correct** — person seated on pink/red bench under bright window. |
| `Q05` | S1 | `V2` | `19.0` | `0.2220` | Identical | **Miss (carried over from S1)** — white bus still in foreground; temporal/negation failure. |
| `Q06` | S2 | `V1` | `39.5` | `0.2262` | N/A | **Correct** — camouflage-pattern backpack resting on the right black bench. |
| `Q07` | S2 | `V2` | `55.0` | `0.2395` | N/A | **Correct** — small red fire hydrant visible on the grass edge at far left behind the parked SUV. |
| `Q08` | S2 | `V4` | `11.5` | `0.2586` | N/A | **Miss (wrong video)** — hallway snack table with no bleachers or silver drink dispensers. Actual dispensers sit on the folding table next to the red gym bleachers in `V3` (all top-10 baseline hits were `V4`; best `V3` was `47.0s` at `0.2493`). |
| `Q09` | S2 | `V4` | `21.0` | `0.2887` | N/A | **Correct** — orange snack packets clearly visible on the folding table near grey lockers. |
| `Q10` | S2 | `V3` | `0.0` | `0.3084` | N/A | **Correct** — person in dark red top on the wooden gym floor to the left of the entire block of chairs. |
| `Q11` | S2 | `V1` | `4.0` | `0.2791` | N/A | **Miss (wrong video)** — indoor waiting room; no person with green shoes/high bun bending over a bag on the floor. Actual event is in **`V4` (~`27s–35s`)**. |
| `Q12` | S2 | `V3` | `8.0` | `0.2821` | N/A | **Miss (wrong moment)** — person in light blue is standing next to the center chairs, not reaching toward drinks. Actual reaching moment occurs in **`V3` around `45s–54s`** (verified visually at `45.0s`). |
| `Q13` | S2 | `V4` | `58.0` | `0.2943` | N/A | **Miss (wrong moment)** — blue-shirted person is already standing behind the table. Actual rising-from-chair moment occurs in **`V4` around `10.0s–10.5s`** (seated at `8.0s`, mid-rise at `10.5s`, standing at `12.0s`). |

### 8.2 Performance & Resource Measurements

| Metric | Measured Value |
|---|---|
| Total indexing wall time (incl. model load, 4 videos, cache-first) | `77.745 s` |
| Pure OpenCV sequential decode time (`V1`–`V4`, `480` frames) | `17.03 s` |
| Video decode + preprocessing + GPU embed time (`V1`–`V4`) | `49.07 s` |
| Index size on disk (`embeddings.npy` + `metadata.json`) | `1,075,379 bytes` (`1,050.17 KB`) |
| Search index load time | `29.160 ms` |
| Search model load time (cache-first, GPU) | `25,353.765 ms` |
| Warm query latencies (`Q01`–`Q13`, after load) | `26.30, 31.73, 25.66, 26.07, 36.04, 26.32, 24.77, 26.27, 46.36, 33.07, 35.28, 26.42, 26.55 ms` |
| Average warm query latency (`13` queries, `480` frames) | `30.065 ms` |
| Total search loop time (incl. warmup) | `1,331.214 ms` |
| Measured GPU VRAM during inference (`torch.cuda`) | `613.6 MB` allocated / `660.6 MB` reserved / `614.4 MB` peak allocated |

---

## 9. Failure Investigation: `Q11`

### 9.1 Selected Query & Baseline Output
- **Query (`Q11`)**: *"Find a person in a black jacket, green shoes and a high bun bending over a bag on the floor."*
- **Baseline Top-1**: `V1 @ 4.0s`, cosine score `0.2791`.
- **Full top-10 ranking**: Every single frame in the top 10 came from **`V1`** (`4.0s: 0.2791`, `3.5s: 0.2765`, `57.5s: 0.2750`, `8.0s: 0.2737`, `8.5s: 0.2701`, `56.0s: 0.2693`, `3.0s: 0.2689`, `59.0s: 0.2683`, `5.0s: 0.2683`, `58.5s: 0.2680`).
- **Best score per video**: `V1: 0.2791 (4.0s)`, `V4: 0.2613 (55.5s)`, `V3: 0.2600 (49.5s)`, `V2: 0.2161 (52.0s)`.

### 9.2 Visual Inspection — Observed Facts
1. **In the retrieved frame (`V1 @ 4.0s`)**: A person wearing a black jacket and dark pants walks across the foreground of the indoor waiting room; a navy/red bag rests near the pink bench. There are no green shoes, no high bun, and nobody bending over a bag on the floor.
2. **In the original `V4` footage (`v4_crop_timeline.jpg`, `0.0s–58.0s` at `2.0 s` step, and full-res `V4 @ 30.0s`)**:
   - The woman wearing a **black jacket**, **green/teal shoes**, and a **high bun** stands near the snack table throughout `V4` (`0s–58s`).
   - From approximately **`27s–35s`** (clearly visible in `28.0s`, `30.0s`, `32.0s`, `34.0s`), she **bends deeply over her black bag on the floor** with both hands inside/opening it. (During the deepest bend at `30.0s`, the crown of her head faces downward so the bun is partially occluded from the camera angle, while the black jacket and green/teal shoes remain clearly visible at native resolution.)
3. **Why the baseline scored `V4 @ 27s–35s` so low**:
   - Every frame in `V4 @ 25.0s–36.0s` scored only **`0.2361–0.2509`** — **~`0.03–0.04` below** `V1 @ 4.0s` (`0.2791`) and even below `V4 @ 55.5s` (`0.2613`, when she is standing upright, not bending!).
4. **Pixel footprint & CLIP input inspection**:
   - In the `1920×1072` native frame, the bending woman and bag occupy roughly `135×250 px` (**`~1.64%`** of the image area).
   - After `CLIPProcessor`'s default resize (shortest edge → `224`) and center crop (`224×224`), she shrinks to approximately **`28×52 px`** — smaller than a single `32×32` ViT-B/32 patch horizontally — and her green shoes shrink to **`~3.8 px` tall**.
   - Most of the `224×224` square (`v4_30s_clip_input_224.png`) is filled with blank beige hallway wall, grey drop-ceiling tiles, lockers, and empty floor tiles.
5. **Read-only diagnostic crop test** (measuring `Q11` against the exact same frames, no code/index changes):

| Image Variant | Cosine Score vs `Q11` |
|---|---:|
| `V4 @ 30.0s` full frame (native → CLIP `224×224`) | `0.2396` |
| `V4 @ 30.0s` subject crop (`x=900..1200, y=420..850`, `300×430 px`) | **`0.2842`** (`+0.0446`) |
| `V1 @ 4.0s` full frame | `0.2748` |
| `V1 @ 4.0s` subject crop (`x=600..1050, y=200..700`, `450×500 px`) | `0.2793` (`+0.0045`) |

> Note: Minor differences between recomputed `0.2396` / `0.2748` and indexed `0.2404` / `0.2791` reflect JPEG re-encoding of the saved evidence frames versus raw decoded BGR frames during indexing.

*(Also noted briefly: `Q08` fails for a related global-scene-embedding reason — the hallway snack table/lighting in `V4` outscores the gymnasium's small left-edge drink table in `V3` by `+0.0093` across all top-10 frames. `Q12` and `Q13` select the correct video but wrong action timestamps because single-frame global CLIP does not isolate the reaching/rising person pose.)*

---

## 10. Root-Cause Hypothesis

**Observed facts vs hypothesis:**
- *Observed facts*: `Q11`'s target person+bag occupy `~1.6%` of `V4 @ 30.0s` (`~28×52 px` in CLIP's `224×224` input, green shoes `~3.8 px`). Blank hallway walls/ceiling/floor dominate the frame. Cropping around the subject immediately raises `V4 @ 30.0s` cosine similarity by `+0.0446` (`0.2396 → 0.2842`), flipping the ranking ahead of `V1 @ 4.0s` (`0.2748` full / `0.2793` cropped).
- *Root-cause hypothesis*: **Multi-scale global embedding dilution & patch-size bottleneck**. `openai/clip-vit-base-patch32` produces one global vector over a single `224×224` center-crop divided into coarse `32×32` patches. Fine-grained attributes (`"green shoes"`, `"high bun"`) and small-scale human-object poses (`"bending over a bag on the floor"`) are averaged out by dominant background context, causing distractor frames with larger/closer foreground subjects (`V1 @ 4.0s`, black jacket walking near a bag) to systematically outrank the true frame.

Frame sampling interval (`0.5 s`) is **ruled out** as the cause for `Q11` because the bending event spans ~`8 seconds` (`~16` consecutive indexed frames in `V4`).

---

## 11. Proposed Improvement (Not Yet Implemented)

**Multi-crop tiled CLIP indexing (spatial region embeddings)** — keep the exact CLI interface and retrieval semantics, and augment each sampled frame with overlapping spatial crops (e.g., `2×2` or `2×3` overlapping tiles covering the full `16:9` aspect ratio without losing left/right edges) alongside the full frame. Each frame's score against a query is aggregated using **max-pooling** (or weighted `alpha * global + (1 - alpha) * max_crop`) across the full frame and its tiles, still recording the exact original `video_id` and `time_s` of the parent frame.

*(Optional follow-on if evaluated separately later: upgrading the vision backbone from `ViT-B/32` to `ViT-B/14` / `SigLIP-SO400M` or adding person/object detector crops, though multi-crop tiling is cheaper, model-agnostic, and directly tests the spatial-resolution/background-dilution hypothesis first.)*

---

## 12. Predicted Impact

If the global-dilution / patch-size hypothesis is correct, adding overlapping spatial tile embeddings to the Stage 1 baseline (holding model weights and `0.5 s` sampling fixed) is predicted to:
1. **Improve `Q11`**: Raise `V4 @ 27s–35s` above `V1 @ 4.0s` because a tile isolating the snack-table / bending-person region increases effective resolution ~`2×–3×` and removes most beige wall and drop-ceiling tiles.
2. **Improve `Q08` and `Q12`**: Help isolate the left-edge drink table with silver dispensers and reaching person in `V3` (which are also small and near the left border where CLIP's default center-crop partially clips wide `16:9` content).
3. **Preserve or minimally regress `Q01`–`Q04`, `Q06`, `Q07`, `Q09`, `Q10`**: Small risk that a background tile triggers a false high score on broad scene queries (`Q01`, `Q02`), which can be checked directly against identical ranked frames and mitigated with `global + max_crop` scoring if needed.
4. **Cost tradeoff**: Roughly `4×–7×` increase in image embeddings (from `480` frames to `~2,400–3,360` vectors), increasing index size from `1.05 MB` to `~5–7 MB` (still tiny) and GPU indexing time from `~49 s` to `~2–4 minutes`. Warm query latency stays sub-`50 ms` since text encoding dominates over a `3k × 512` matrix multiply.
5. **What will likely NOT improve**: `Q05` (temporal negation) and `Q13` (rising action vs standing pose) require temporal/motion modeling beyond spatial crops.

---

## 13. Reproducibility Information

- **Frozen Git Commit**: `fac25d06a666ca9079495f053bf0bbb811dc3316`
- **Model & Exact Weight SHA**: `openai/clip-vit-base-patch32` @ `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`
- **Saved Baseline Artifacts** (under `stage_2/baseline/`):
  - `queries_all.json` (`Q01`–`Q13` combined verbatim)
  - `index/embeddings.npy` & `index/metadata.json` (`480 × 512`, `float32`, L2-normalized)
  - `answers.json` (baseline top-1 output for `Q01`–`Q13`)
  - `metrics.json` (index/model load times and warm query latencies)
  - `contact_sheet.jpg` (`1654×4028`, 13 cards)
  - `ranked_evidence/` (13 native-resolution JPEGs + `manifest.json`)
  - `agent_log.md` (Stage 2 baseline execution log)
- **Commands Executed**:
  ```powershell
  python main.py index --videos <videos_v1_to_v4> --out stage_2/baseline/index
  python main.py search --index stage_2/baseline/index --queries stage_2/baseline/queries_all.json --out stage_2/baseline/answers.json --metrics-out stage_2/baseline/metrics.json
  python main.py visualize --videos <videos_v1_to_v4> --answers stage_2/baseline/answers.json --queries stage_2/baseline/queries_all.json --index stage_2/baseline/index --out stage_2/baseline/contact_sheet.jpg --thumb-width 800 --columns 2
  ```
- **Stage 1 Code Integrity**: Confirmed unchanged — zero tracked Stage 1 files modified.
