# Stage 2 Experiment Report — Multi-Crop Tiled CLIP Retrieval

## 1. Problem Statement

On the four-video Stage 2 corpus (`V1`–`V4`, 480 frames sampled at `0.5 s`), the frozen Stage 1 CLIP baseline (`openai/clip-vit-base-patch32`) correctly retrieved 8/13 queries visually (`Q01`–`Q04`, `Q06`, `Q07`, `Q09`, `Q10`) but missed 5/13:
- **`Q05`** (Stage 1 carry-over): temporal/negation failure (`V2 @ 19.0s`, bus still visible).
- **`Q08`**: wrong video (`V4 @ 11.5s`, hallway snack table instead of `V3` gym bleachers + silver drink dispensers).
- **`Q11`**: wrong video (`V1 @ 4.0s`, waiting room instead of `V4 @ ~27s–35s`).
- **`Q12`**: right video (`V3`), wrong moment (`8.0s`, standing near chairs instead of `~45s–54s` reaching toward drinks).
- **`Q13`**: right video (`V4`), wrong moment (`58.0s`, already standing instead of `~10.0s–10.5s` rising from chair).

This experiment evaluates one targeted architectural change — **multi-crop tiled CLIP embeddings** — while keeping the model weights, preprocessing, sampling interval, queries, and Stage 1 source code unchanged.

---

## 2. Baseline Failure Evidence (`Q11`)

- **Query**: *"Find a person in a black jacket, green shoes and a high bun bending over a bag on the floor."*
- **Frozen baseline top-1**: `V1 @ 4.0s` (`0.2791`); all top-10 baseline hits came from `V1` (`0.2680–0.2791`).
- **True event location** (verified in `V4` footage): `V4 @ ~27s–35s` (`~16` consecutive indexed frames; bending deeply over black bag on the floor, green/teal shoes visible at native resolution, high bun partially occluded during deepest bend).
- **Baseline score on true window**: `V4 @ 25s–36s` scored only `0.2361–0.2509` (best frame in window ranked **`#138 / 480`**).
- **Read-only diagnostic probe**: `V4 @ 30.0s` full frame (`0.2396`) jumped to **`0.2842`** (`+0.0446`) when cropped to `300×430 px`, surpassing `V1 @ 4.0s` (`0.2748` full / `0.2793` cropped).

---

## 3. Root-Cause Hypothesis

`openai/clip-vit-base-patch32` resizes the shortest image edge to `224 px` and center-crops to `224×224`, discarding ~`22%` of both left and right edges on `16:9` frames and shrinking small subjects (`V4`'s bending woman: `~135×250 px` / `1.64%` native area) to `~28×52 px` (`green shoes ~3.8 px` tall). Background walls, ceiling tiles, and empty floor dilute the single global vector, allowing distractor frames with larger foreground subjects (`V1 @ 4.0s`) or stronger global scene cues (`V4 @ 11.5s` for `Q08`) to outrank the true target.

---

## 4. Proposed Architectural Change

Implemented as a **separate, backward-compatible Stage 2 pipeline** (`src/multicrop.py`, `src/multicrop_indexer.py`, `src/multicrop_retriever.py`, `stage2_main.py`) leaving all Stage 1 files (`main.py`, `src/clip_model.py`, `src/indexer.py`, `src/retriever.py`, `src/video_processor.py`, `src/visualization.py`) and `stage_2/baseline/` completely untouched.

---

## 5. Crop Generation and Aggregation Strategy

- **Views per sampled frame (`7` total)**:
  1. **1 global full-frame embedding** (`crop_id = "full"`, `[0, 0, W, H]`), identical to Stage 1 baseline preprocessing.
  2. **`3×2` overlapping spatial tiles** (`overlap = 0.20`):
     - On `1920×1080` (`V1`–`V3`): tile size `739×600 px` (aspect `1.23:1`), covering `x ∈ [0, 1920]` and `y ∈ [0, 1080]` with left/right/top/bottom edges guaranteed inside tiles.
     - On `1920×1072` (`V4`): tile size `739×596 px`.
     - Increases effective resolution of subjects inside a tile by ~`1.8×` linear (`~3.2×` pixel area) inside CLIP's `224×224` input while preserving `~81%` of each tile (vs `~56%` of a full `16:9` frame).
- **Traceability**: Every embedding stores `parent_frame_id` (`"<video_id>::<frame_idx>"`), `video_id`, `frame_idx`, `time_s`, `crop_id`, `is_global`, and `crop_box`.
- **Scoring & deduplication**: For each unique parent frame `f`:
  ```text
  score(f, q) = alpha * global_similarity(f, q) + (1 - alpha) * max_crop_similarity(f, q)
  ```
  Multiple high-scoring crops from the same frame always collapse to **exactly one** ranked parent-frame entry. Primary evaluation uses balanced **`alpha = 0.5`**; sensitivity sweep checks `alpha ∈ {1.0, 0.7, 0.5, 0.3, 0.0}` without re-indexing.

---

## 6. Experimental Configuration

Saved verbatim in `stage_2/improved/config.json`:
- **Model**: `openai/clip-vit-base-patch32` @ `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`
- **Device**: `cuda:0 (NVIDIA GeForce RTX 3050 Laptop GPU)`
- **Videos**: `V1`, `V2`, `V3`, `V4` (same hard-linked inputs as baseline)
- **Queries**: `stage_2/baseline/queries_all.json` (`Q01`–`Q13`, verbatim)
- **Sampling**: Uniform temporal, `0.5 s` interval, `dedup_threshold = 0.0`
- **Tiling**: `include_global = true`, `crop_cols = 3`, `crop_rows = 2`, `crop_overlap = 0.20` (`7` views/frame)
- **Primary aggregation**: `alpha = 0.5`
- **Index batch size**: `28` (4 frames × 7 views)

---

## 7. Baseline vs Improved Results (`Q01`–`Q13`, Primary `alpha = 0.5`)

> **Important**: Top-1 timestamps shifted for 12 of 13 queries, so the top-1 columns are **not** always the same frame. Section 7.2 provides the exact **same-frame** before/after scores for every baseline top-1 frame.

### 7.1 Top-1 Comparison Table

| ID | Baseline Top-1 (Score) | Improved Top-1 `α=0.5` (Score, Best Tile) | Same Frame? | Baseline Visual | Improved Visual | Status Change |
|---|---|---|---|---|---|---|
| `Q01` | `V1 @ 47.0s` (`0.2887`) | `V1 @ 39.0s` (`0.2766`, `r0c2`) | No | Correct | Correct | Preserved |
| `Q02` | `V2 @ 18.5s` (`0.2943`) | `V2 @ 20.0s` (`0.2863`, `r1c1`) | No | Correct | Correct | Preserved |
| `Q03` | `V2 @ 35.5s` (`0.2926`) | `V2 @ 34.0s` (`0.2991`, `r1c1`) | No | Correct | Correct | Preserved |
| `Q04` | `V1 @ 8.5s` (`0.2686`) | `V1 @ 35.5s` (`0.2687`, `r0c1`) | No | Correct | Correct | Preserved |
| `Q05` | `V2 @ 19.0s` (`0.2220`) | `V2 @ 20.5s` (`0.2225`, `r1c2`) | No | Miss (bus visible) | Miss (bus visible) | Unchanged (miss) |
| `Q06` | `V1 @ 39.5s` (`0.2262`) | `V1 @ 56.0s` (`0.2447`, `r1c1`) | No | Correct | Correct (camo bag visible) | Preserved |
| `Q07` | `V2 @ 55.0s` (`0.2395`) | `V2 @ 49.0s` (`0.2399`, `r1c2`) | No | Correct | Correct (hydrant visible) | Preserved |
| `Q08` | `V4 @ 11.5s` (`0.2586`) | **`V3 @ 26.5s`** (`0.2727`, **`r1c0`**) | No | **Miss (wrong video)** | **Correct (gym + dispensers)** | **FIXED** |
| `Q09` | `V4 @ 21.0s` (`0.2887`) | `V4 @ 17.5s` (`0.2868`, `r1c1`) | No | Correct | Correct | Preserved |
| `Q10` | `V3 @ 0.0s` (`0.3084`) | `V3 @ 1.0s` (`0.3112`, `r0c2`) | No | Correct | Correct | Preserved |
| `Q11` | `V1 @ 4.0s` (`0.2791`) | `V1 @ 57.5s` (`0.2809`, `r0c1`) | No | Miss (wrong video) | Miss (wrong video) | Unchanged top-1 (rank `#138→#49`) |
| `Q12` | `V3 @ 8.0s` (`0.2821`) | `V3 @ 8.0s` (`0.2992`, `r1c0`) | **Yes** | Miss (wrong moment) | Miss (wrong moment) | Unchanged (miss) |
| `Q13` | `V4 @ 58.0s` (`0.2943`) | `V4 @ 39.0s` (`0.2944`, `r1c1`) | No | Miss (wrong moment) | Miss (wrong moment) | Unchanged (miss) |

**Visual accuracy summary**: `8/13` (frozen baseline) → **`9/13`** (multi-crop, `alpha = 0.5`).

### 7.2 Same-Frame Before/After Score Diagnostic (`alpha = 0.5`)

Scores on the **exact baseline top-1 parent frame** compared to the improved top-1:

| ID | Exact Baseline Frame | Global (`g`) | Max Crop (`c`, Tile) | Combined (`α=0.5`) | Improved Top-1 (`g`, `c`, `comb`) |
|---|---|---:|---:|---:|---|
| `Q01` | `V1 @ 47.0s` | `0.2887` | `0.2495` (`r0c1`) | `0.2691` | `V1 @ 39.0s` (`0.2881`, `0.2650`, `0.2766`) |
| `Q02` | `V2 @ 18.5s` | `0.2943` | `0.2714` (`r1c1`) | `0.2829` | `V2 @ 20.0s` (`0.2942`, `0.2784`, `0.2863`) |
| `Q03` | `V2 @ 35.5s` | `0.2926` | `0.3050` (`r1c1`) | `0.2988` | `V2 @ 34.0s` (`0.2862`, `0.3120`, `0.2991`) |
| `Q04` | `V1 @ 8.5s` | `0.2686` | `0.2684` (`r0c1`) | `0.2685` | `V1 @ 35.5s` (`0.2550`, `0.2824`, `0.2687`) |
| `Q05` | `V2 @ 19.0s` | `0.2220` | `0.2135` (`r0c2`) | `0.2178` | `V2 @ 20.5s` (`0.2215`, `0.2235`, `0.2225`) |
| `Q06` | `V1 @ 39.5s` | `0.2262` | `0.2630` (`r1c1`) | `0.2446` | `V1 @ 56.0s` (`0.2202`, `0.2692`, `0.2447`) |
| `Q07` | `V2 @ 55.0s` | `0.2395` | `0.2399` (`r1c2`) | `0.2397` | `V2 @ 49.0s` (`0.2340`, `0.2458`, `0.2399`) |
| `Q08` | `V4 @ 11.5s` | `0.2586` | `0.2803` (`r1c1`) | `0.2694` | **`V3 @ 26.5s`** (`0.2459`, `0.2995`, `0.2727`) |
| `Q09` | `V4 @ 21.0s` | `0.2887` | `0.2760` (`r1c1`) | `0.2823` | `V4 @ 17.5s` (`0.2810`, `0.2926`, `0.2868`) |
| `Q10` | `V3 @ 0.0s` | `0.3084` | `0.3053` (`r0c2`) | `0.3068` | `V3 @ 1.0s` (`0.3038`, `0.3185`, `0.3112`) |
| `Q11` | `V1 @ 4.0s` | `0.2791` | `0.2778` (`r1c1`) | `0.2785` | `V1 @ 57.5s` (`0.2750`, `0.2868`, `0.2809`) |
| `Q12` | `V3 @ 8.0s` | `0.2821` | `0.3163` (`r1c0`) | `0.2992` | `V3 @ 8.0s` (`0.2821`, `0.3163`, `0.2992`) |
| `Q13` | `V4 @ 58.0s` | `0.2943` | `0.2915` (`r1c1`) | `0.2929` | `V4 @ 39.0s` (`0.2840`, `0.3048`, `0.2944`) |

### 7.3 Alpha Sensitivity Sweep (Same Index, Zero Re-Indexing)

| Query | `α = 1.0` (Global Baseline) | `α = 0.7` | `α = 0.5` (Primary) | `α = 0.3` | `α = 0.0` (Pure Max-Crop) |
|---|---|---|---|---|---|
| `Q01` | `V1@47.0` (`0.2887`) | `V1@39.0` (`0.2812`) | `V1@39.0` (`0.2766`) | **`V4@45.0`** (`0.2780`) ⚠️ | **`V4@45.0`** (`0.2855`) ⚠️ |
| `Q08` | `V4@11.5` (`0.2586`) | `V4@11.5` (`0.2651`) | **`V3@26.5`** (`0.2727`) ✅ | **`V3@26.5`** (`0.2834`) ✅ | **`V3@1.5`** (`0.2999`) ✅ |
| `Q11` | `V1@4.0` (`0.2791`) | `V1@4.0` (`0.2787`) | `V1@57.5` (`0.2809`) | `V1@57.5` (`0.2833`) | `V4@47.0` (`0.2984`) *(right video, standing)* |
| `Q11` `V4@27–35s` best rank | **`#138 / 480`** (`27.5s`) | — | **`#49 / 480`** (`33.5s`) | — | **`#3 / 480`** (`32.5s`, `c=0.2911`) |
| `Q12` `V3@44–55s` best rank | `#14 / 480` (`54.0s`) | — | `#51 / 480` (`53.0s`) | — | `#78 / 480` (`53.0s`) |
| `Q13` `V4@9–12.5s` best rank | `#3 / 480` (`9.5s`) | — | `#18 / 480` (`11.5s`) | — | `#20 / 480` (`11.5s`) |

---

## 8. Visual Evidence and Interpretation

Inspected `stage_2/improved/contact_sheet.jpg` and full-resolution JPEGs (`Q03`, `Q04`, `Q06`, `Q07`, `Q08`, `Q11`, `Q12`, `Q13`):
- **`Q08` (`V3 @ 26.5s`, tile `r1c0`) — Genuine Fix**: Tile `r1c0` directly isolates the left-edge folding table with silver thermal drink dispensers next to the red wooden gym bleachers (`c = 0.2995` vs `V4 @ 11.5s` `c = 0.2803`). This validates the hypothesis that CLIP's default `224×224` center-crop was suppressing edge-localized objects in `16:9` frames.
- **`Q11` (`V1 @ 57.5s`, tile `r0c1`) — Top-1 Still Wrong, Underlying Rank Strongly Improved**: At `V1 @ 57.5s`, a woman in a black jacket is bent slightly over a black bag held near the pink bench — closer in pose/jacket cue than `V1 @ 4.0s`, **but still wrong** (no green shoes, no high bun, bag not on floor, wrong video). Meanwhile, `r1c1` **lifted the true window (`V4 @ 27–35s`) by `+89` ranks at `α=0.5` (`#138 → #49`) and `+135` ranks at `α=0.0` (`#138 → #3`, `V4 @ 32.5s`, `c = 0.2911`)**. Two reasons stopped it from reaching `#1`:
  1. At `α = 0.5`, the global term still penalizes `V4` (`g = 0.2452`) relative to `V1` (`g = 0.2750`).
  2. Even at `α = 0.0`, `V4 @ 47.0s` (`0.2984`) and `V4 @ 54.5s` (`0.2936`) show the **same person** standing upright inside the **same tile `r1c1`** with her high bun fully visible — whereas during the deep bend at `32.5s`, her bun is partially occluded from above.
- **`Q12` & `Q13` — Honest Non-Improvements (Within-Video Action Dilution)**: Tile `r1c0` (`Q12`) and tile `r1c1` (`Q13`) consistently contain the static objects (`drink table + bleachers`, `snack table + blue shirt`) in every frame, increasing raw scores across the whole video (`Q12`: `0.2821 → 0.2992`) while actually **worsening** the relative rank of the true action windows (`Q12`: `#14 → #51`; `Q13`: `#3 → #18`). Static multi-crop tiling improves *spatial object localization* (`Q08`, `Q11` video/rank) but cannot recognize *transient actions or poses*.

---

## 9. Regression Analysis (`Q01`–`Q05`)

- At primary **`alpha = 0.5`**: **0 visual regressions** on `Q01`–`Q04`. All four remain visually correct in the exact right video (`V1`/`V2`). `Q05` remains the expected temporal-negation miss (`V2 @ 20.5s`, bus still visible).
- At **`alpha ≤ 0.3`**: **`Q01` regresses** from `V1` (indoor waiting area with rows of benches) to `V4 @ 45.0s` (hallway tile `r1c2`). This proves why retaining a substantial global weight (`alpha = 0.5`) is necessary to prevent local tiles from overpowering broad scene queries.

---

## 10. Performance and Memory Trade-offs

| Metric | Frozen Baseline (`stage_2/baseline`) | Improved Multi-Crop (`stage_2/improved`) | Overhead Ratio |
|---|---:|---:|---:|
| Parent frames indexed | `480` | `480` | `1.00×` |
| Total embeddings indexed | `480` | `3,360` (`480` global + `2,880` crop) | `7.00×` |
| Index size on disk | `1,075,379 B` (`1.03 MiB`) | `8,112,117 B` (`7.74 MiB`) | `7.54×` |
| Total indexing time | `77.745 s` | `162.232 s` | `2.09×` |
| Decode time (within indexing) | `17.03 s` *(standalone probe)* | `23.709 s` *(incl. PIL crops)* | `1.39×` |
| Model load time (search) | `25,353.765 ms` | `24,018.746 ms` | `0.95×` |
| Index load time (search) | `29.160 ms` | `69.481 ms` | `2.38×` |
| Avg warm query latency (13 q) | `30.065 ms` | `42.310 ms` | `1.41×` |
| Peak GPU VRAM (indexing) | `613.6 MB` alloc *(search probe)* | `699.46 MB` peak alloc | `+~86 MB` |
| Peak GPU VRAM (search) | `614.4 MB` peak alloc | `614.45 MB` peak alloc | `~1.00×` |

> Efficiency note: `7×` more embeddings took only `2.09×` total indexing wall time because GPU batching (`batch_size = 28`) and single-pass frame decoding amortized fixed overhead cleanly.

---

## 11. Automated Test Description and Results

Added [tests/test_multicrop.py](../../tests/test_multicrop.py) (4 deterministic offline tests, no CLIP downloads or MP4 files required):
1. `test_generate_crop_regions_covers_all_edges_and_overlaps`: verifies `1 + 6 = 7` views, full coverage of all four borders on `1920×1072`, and adjacent horizontal/vertical overlap.
2. `test_aggregate_frame_scores_deduplicates_parent_frames_and_uses_formula`: verifies exact `alpha * global + (1 - alpha) * max_crop` math, winning-tile attribution, and deduplication of multiple crops per parent frame.
3. `test_small_target_in_crop_beats_global_distractor_end_to_end`: synthetic reproduction of the `Q11` failure mode using a small bright edge target diluted in global average; confirms `alpha = 1.0` returns `V_distractor` while `alpha = 0.5` retrieves `V_target @ 1.0s` via tile `r1c0` with zero duplicate parent frames in top-k.
4. `test_extract_crops_preserves_dimensions_and_edge_pixels`: confirms far-corner pixels survive cropping intact.

**Full test suite result (`python -m pytest -v`)**: **`16 passed in 47.50s`** (all 12 Stage 1 tests + all 4 new Stage 2 tests).

---

## 12. Limitations and Remaining Failure Cases

1. **Coarse fixed grid & `ViT-B/32` backbone**: A `3×2` grid still leaves `~739×600 px` tiles; tighter subject-focused crops (e.g., person/object detector boxes) or a finer-patch model (`ViT-B/14` / `SigLIP`) are needed to cleanly separate fine clothing/shoe attributes in `Q11`.
2. **No temporal/action modeling**: Static frames (even cropped) cannot distinguish *"bending over"* from *"standing beside"* (`Q11`), *"reaching toward drinks"* from *"standing near drinks table"* (`Q12`), *"getting up from chair"* from *"standing behind table"* (`Q13`), or *"after bus and bicycle are gone"* (`Q05`).
3. **Static-camera background dominance**: On fixed CCTV, unchanging tiles with target objects receive high scores on every frame, flattening temporal discrimination for interaction queries.

---

## 13. Final Conclusion

**Result: Mixed result (net positive on spatial localization, partial on `Q11`, neutral on temporal actions).**

- **Clear win**: **`Q08` fixed** (wrong video `V4` → correct video `V3`, silver drink dispensers near gym bleachers), raising verified top-1 accuracy from `8/13` to **`9/13`** with **zero regressions** on `Q01`–`Q04` at `alpha = 0.5` and moderate overhead (`2.09×` index time, `7.74 MiB` index, `42.31 ms` avg warm query).
- **Partial win on `Q11`**: The true window (`V4 @ 27–35s`) climbed from **`#138 / 480` → `#49 / 480`** at `α = 0.5` (**`#3 / 480`** at `α = 0.0`), strongly supporting the spatial-dilution hypothesis — yet **did not reach `#1`**, because `α = 0.5` still favors `V1`'s global scene cue and `V4`'s upright frames share the same person/tile with a less occluded bun.
- **No gain on temporal/action queries**: `Q05`, `Q12`, and `Q13` remain misses (and `Q12`/`Q13` true-action ranks slightly worsened inside their videos under static tiling).
