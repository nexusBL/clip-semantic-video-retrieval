# Stage 4 Report — Temporal Reasoning & Repeated-Search Optimization

## 1. Problem & Approach

Checkpoint 4 extends the public evaluation to all **24 queries** (`Q01`–`Q24`) across **`V1`–`V4`**, adding temporal/relational requests (`Q21`–`Q24`) and requiring one measured optimization in indexing or repeated search.

Stage 1–3 code, saved indexes, and outputs remain **100% untouched**. Isolated Stage 4 modules (`src/temporal.py`, `src/text_cache.py`, `src/stage4_retriever.py`, `stage4_main.py`) preserve the exact two-command interface (`index` / `search`), unchanged `src.multicrop.aggregate_frame_scores`, and exact `FOUND` / `NOT_FOUND` JSON schemas.

## 2. Temporal, Spatial & Cache Design

- **Temporal event-pair reasoning (`src/temporal.py`)**: Query-agnostic parser handles `before`, `after` (leading or mid-sentence), `followed by`, and absence (`is/are gone`). Scores both clauses across every frame in each video using unchanged `aggregate_frame_scores`, evaluates same-video ordered pairs (`t_b - t_a >= 1.0 s`, both scores `>= 0.21`), maximizes `0.5 * (s_a + s_b)`, and returns the **requested** event (`t_a` for `before`, `t_b` for `after`/`followed_by`). Propagates a trailing shared scene phrase (e.g., `"at the snack table"`) to an unlocated positive clause. For explicit bend/stand transitions, requires contrastive posture evidence (`bend - stand >= 0.005` at `t_a`, `stand - bend >= 0.005` at `t_b`) so two standing frames cannot pass.
- **Spatial order check (`Q21`, `Q10`)**: Parses `"to the left/right of <ref>"` and compares non-global multi-crop tile centers (`verified`, `contradicted`, `ambiguous_same_tile`, `unavailable`). Static CLIP cannot prove walking direction (`Q05`, `Q24`), disclosed via `directional_note`.
- **Single optimization — exact-prompt text cache (`src/text_cache.py`)**: Profiling the unchanged Stage 3 baseline revealed **84.2%** of median query latency (`55.16 / 66.20 ms`) came from two uncached `batch_size=1` CLIP text encodes (`text_enc_query = 27.97 ms`, `text_enc_focal = 27.19 ms`, vs `9.74 ms` Python aggregation). `TextEmbeddingCache` caches read-only `float32` text embeddings keyed by exact prompt string (full queries, focal prompts, temporal sub-clauses, spatial prompts). It does **not** vectorize `aggregate_frame_scores` or cache image embeddings.

## 3. Benchmark Results (GPU-Synchronized, Identical Setup)

- **Index provenance** (`stage_2/improved/index/`, reused without rebuild): **`480` parent frames**, **`3,360` views** (`1` full + `3×2` tiles, `0.5 s` interval), original build time **`162.232 s`**, on-disk size **`8,112,117 B` (`7.74 MiB`)**, model `openai/clip-vit-base-patch32` @ `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`.
- **Protocol**: `cuda:0 (NVIDIA GeForce RTX 3050 Laptop GPU)`, `stage_4/all_public.json` (`24` queries), `torch.cuda.synchronize()` before every timing read, **`1` untimed warm-up + `3` timed passes (`72` samples)**. Cache starts empty per process; warm-up populates all `51` distinct prompts (`hits=3, misses=51`), so all `3` timed passes (`162` lookups) are **100% cache hits** (cumulative `165/216 = 76.39%`). Hugging Face local model disk cache used across all runs.

| Configuration | Cold Start (idx / mod) | Warm Median | Warm p95 | Warm Mean | Avg 24-q Pass | Peak GPU |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline (Stage 3 unchanged)** | `16,345.8 ms` (`40.8 / 14,570.0`) | **`66.20 ms`** | **`78.83 ms`** | `66.37 ms` | `1,592.9 ms` | `614.58 MB` |
| **Stage 4 Uncached (`--disable-cache`)** | `23,532.5 ms` (`41.0 / 15,657.7`) | `69.00 ms` (`+4.2%`) | `112.11 ms` (`+42.2%`) | `72.64 ms` | `1,743.4 ms` | `614.88 MB` |
| **Stage 4 Cached (default ON)** | `23,075.6 ms` (`33.9 / 15,425.4`) | **`10.93 ms`** (`-83.5%`, **`6.06×`**) | **`35.25 ms`** (`-55.3%`, **`2.24×`**) | `15.37 ms` | **`368.8 ms`** | `614.88 MB` |

*(Cached vs Uncached: median **`-84.2%` / `6.31×` faster**, p95 **`-68.6%` / `3.18×` faster**. `answers_uncached.json == answers.json` bit-for-bit. Uncached Stage 4 is slightly slower due to extra temporal/spatial/posture prompts on the first pass — cold/first-pass cost increases when queries are never repeated.)*

## 4. Retrieval Results & Trade-offs (`14 FOUND`, `10 NOT_FOUND`)

- **`Q01`–`Q04`, `Q06`–`Q20`**: **`19/19` bit-for-bit identical** to Stage 3 baseline (`Q06`, `Q08`, `Q17` small-object rejections remain an honest Stage 3 recall trade-off).
- **`Q05` (Fixed)**: `NOT_FOUND` → **`FOUND V2 @ 52.0s` (`0.2477`)**, `a=32.5s → b=52.0s` (`gap=19.5s`, disappearance verified).
- **`Q21` (Preserved + Spatial Check)**: `FOUND V2 @ 56.5s` (`0.2941`), **`SPATIAL=verified`** (`r1c0 x=369.5 < r1c2 x=1550.5`). *(Note: `Q10` returned `ambiguous_same_tile`, both `x=1550.5`.)*
- **`Q22` (Fixed)**: `NOT_FOUND` → **`FOUND V2 @ 20.0s` (`0.2752`)**, bus crosses orange lift (`20.0s`) before cyclist appears (`32.5s`, `gap=12.5s`).
- **`Q24` (Order Verified)**: `V3 @ 54.5s` → **`FOUND V3 @ 53.5s` (`0.2813`)**, light-blue arrival (`50.0s`) before dark-clothed person walks across gym floor (`53.5s`, `gap=3.5s`). Walking direction `"left"` cannot be confirmed from static CLIP alone.
- **`Q23` (Honest `NOT_FOUND`)**: NOT retrieved. Visual features cannot reliably identify the bending pose in `V4` (see Failure Analysis #1).

## 5. Two Timestamped Failure Analyses

1. **`Q23` (`V4`: actual bend `27.5–35.0s`, upright with bag `39.5–53.0s` → returned `NOT_FOUND`)**:
   - Without shared scene context, `event_a` matched `V1 @ 1.5s` (`0.2759`) and paired with `V1 @ 59.0s` (wrong video). Propagating `"at the snack table"` moved selection to `V4 @ 20.5s` (`a=17.5s, b=20.5s`), which is still *before* the actual bend. Probing `"a person bending down"` minus `"a person standing upright"` yielded **`-0.0054`** at `17.5s`, **`-0.0164` to `-0.0174`** during the *actual deep bend* (`28–35s`), and `+0.0031` while standing at `50.0s`. Because `ViT-B/32` literally inverts bending vs standing in `V4`, `verify_posture_transition_pair` (`min_posture_margin=0.005`) honestly returns `NOT_FOUND`.
2. **`Q11` (`V1 @ 57.5s` returned instead of `V4 @ 27.5–35.0s`)**:
   - Multi-crop tiling lifted `V4 @ 27–35s` from `#138` to `#49`, yet Stage 3/4 still returns `V1 @ 57.5s` (`0.2809`) because `focal_phrase` reduces to generic `"person"` and `V1`'s waiting-room pose distractor outscores the small hallway subject at `alpha=0.5`.

## 6. AI Suggestion Accepted, Changed, or Rejected (with Evidence)

- **Rejected suggestion**: *Require mutual event distinctiveness (`s_a(t_a) > s_b(t_a)` and `s_b(t_b) > s_a(t_b)`) on all temporal queries.* **Evidence**: Measuring `Q24` across all `120` frames of `V3` showed `event_b` outscored `event_a` on **every** frame due to constant prompt-length bias (`a@ta - b@ta = -0.0606`), producing **`0` valid pairs in `V3`**. Rejected in favor of targeted contrastive posture verification only when explicit opposing posture verbs occur.
- **Accepted suggestion**: *Exact-prompt query text-embedding cache (without vectorizing `aggregate_frame_scores`).* **Evidence**: Baseline profiling showed text encoding was `84.2%` of latency; caching cut warm median latency from `66.20 ms` to **`10.93 ms`** (`6.06×`).
- **Changed suggestion**: *`min_posture_margin` raised from `0.0` to `0.005`.* **Evidence**: At `0.0`, `Q23` leaked through at `V4 @ 57.0s` on a floating-point noise tie (`0.2462` vs `0.2462`, rounded `margin_at_a=0.0`).

## 7. Tests & Reproducibility

`python -m pytest -v` → **`29 passed in 46.49s`** (`12` Stage 1 + `4` Stage 2 + `4` Stage 3 + `9` Stage 4 tests including `Q23` shared-scene and bend-vs-stand regression tests). Reproduce search via `python stage4_main.py search --index stage_2/improved/index --queries stage_4/all_public.json --out stage_4/improved/answers.json --warmup-passes 1 --timed-passes 3`.
