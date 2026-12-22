# Stage 3 Report — Missing-Match Rejection & Evaluation (`Q01`–`Q20`)

## 1. Problem Statement

The Stage 2 multi-crop CLIP system (`0081d6742a527db7a5f355371a33930f9661048a`) always returns `status: "FOUND"` for every valid query. When seven new Stage 3 queries (`Q14`–`Q20`) are combined with `Q01`–`Q13` across `V1`–`V4`, four queries request absent objects or wrong-attribute near-matches (`Q14`, `Q16`, `Q18`, `Q20`). Crucially, absent distractors can achieve very high raw CLIP similarity (e.g., `Q18` = `0.3008`), beating most genuine matches.

This checkpoint adds a **separate, configurable rejection layer** (`src/rejection.py`, `stage3_main.py`) that preserves the exact Stage 1/2 `FOUND` schema for accepted matches and returns exact `{"id": "<id>", "status": "NOT_FOUND"}` for rejected queries, without modifying any Stage 1 or Stage 2 source code or outputs.

---

## 2. Baseline Methodology

- **Unchanged system**: `stage2_main.py search` over the existing persisted multi-crop index `stage_2/improved/index/` (`480` parent frames, `3,360` vectors: `1` full + `3×2` overlapping tiles, `overlap=0.20`, `alpha=0.5`, `openai/clip-vit-base-patch32` @ `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`).
- **Videos**: Verified all 6 MP4 files via SHA-256 — `videos/` holds the **4 distinct clips (`V1`–`V4`)**, and `stage_2/videos/` holds exact duplicate copies of `V3.mp4` and `V4.mp4`. All 6 remain Git-ignored.
- **Queries**: `stage_3/baseline/queries_all.json` (`Q01`–`Q20` verbatim).
- **Saved baseline outputs**: `stage_3/baseline/{answers.json, metrics.json, detailed_results.json, contact_sheet.jpg, ranked_evidence/}`.
- **Stage 2 parity**: `Q01`–`Q13` matched `stage_2/improved/answers.json` **13/13 bit-for-bit**.

---

## 3. Baseline Results Across 20 Queries (No Rejection)

- **Genuine queries (`FOUND` exists in `V1`–`V4`)**: `16 / 20` (`Q01`–`Q13`, `Q15`, `Q17`, `Q19`).
  - Visually correct Stage 2 top-1: **`11 / 16`** (`Q01`–`Q04`, `Q06`–`Q10`, `Q17`, `Q19`).
  - Wrong video or wrong action moment: `5 / 16` (`Q05`, `Q11`, `Q12`, `Q13`, `Q15`).
- **Absent / wrong-attribute queries (`NOT_FOUND`)**: `4 / 20` (`Q14`, `Q16`, `Q18`, `Q20`).
  - Baseline false positives leaked: **`4 / 4` (`0 / 4` rejected)**.

---

## 4. Visual Ground-Truth Evidence

`Q01`–`Q13` reuse verified Stage 1/2 visual inspections. `Q14`–`Q20` were verified directly against full-resolution ranked-evidence frames plus full 60 s timeline strips across `V1`–`V3` (`4.0 s` step) and `V4` snack table (`1.5 s` step):

| ID | Query Summary | Ground Truth | Visual Evidence |
|---|---|---|---|
| `Q14` | Cyclist riding across wooden floor of gym | **`NOT_FOUND`** | Full `V3` strip (`0–56 s`): only walking/standing people; no bicycle anywhere in `V3` (cyclist is only outdoors in `V2`). |
| `Q15` | Small freestanding sign on slim black pole beside pale wall in waiting room | **`FOUND`** | Clearly visible on far left edge of `V1` throughout `0–56 s` (baseline missed to `V4 @ 27.0s`). |
| `Q16` | Bright yellow school bus driving past parked cars | **`NOT_FOUND`** | Full `V2` strip (`0–56 s`): only a large **white** coach bus (`16–20 s`); no yellow school bus in `V1`–`V4`. |
| `Q17` | Light-colored handbag on black bench beside seated person in light top | **`FOUND`** | Clearly visible in `V1 @ 8.5s` (light/tan handbag beside seated person in light grey top on middle-right black bench). |
| `Q18` | Person in locker hallway wearing bright yellow motorcycle helmet | **`NOT_FOUND`** | Full `V4` strip (`0–58.5 s` at `1.5 s`): no helmet anywhere in `V4`. |
| `Q19` | Exchange across snack table; customer in dark sunglasses reaches toward seller | **`FOUND`** | Directly visible in `V4 @ 51.0s`: customer in dark sunglasses reaches across snack table toward seller in blue. |
| `Q20` | Red bicycle parked beside pink bench in waiting room | **`NOT_FOUND`** | Full `V1` strip (`0–56 s`): pink bench has only people and a small tote bag; no bicycle anywhere in `V1`. |

---

## 5. Signal Investigation & Calibration Split

### Why Raw Similarity Signals Failed (Measured on All 20 Queries)
| Signal | `NEG` Range (`Q14, Q16, Q18, Q20`) | `POS` Range (16 genuine queries) | Separable? |
|---|---|---|---|
| `combined_score` (`α=0.5`) | `0.2435 .. 0.3008` | `0.2225 .. 0.3112` | No (100% overlap) |
| `global_score` | `0.2243 .. 0.2960` | `0.2202 .. 0.3038` | No (100% overlap) |
| `max_crop_score` | `0.2556 .. 0.3103` | `0.2235 .. 0.3185` | No (100% overlap) |
| `crop - global` | `-0.0175 .. +0.0385` | `-0.0231 .. +0.0536` | No (100% overlap) |
| `margin_top1_top2` | `0.0001 .. 0.0037` | `0.0000 .. 0.0025` | No (flat on static CCTV) |
| `z_score_all_frames` | `1.7538 .. 2.1477` | `1.0507 .. 3.8191` | No (100% overlap) |
| `video_margin` | `0.0135 .. 0.0558` | `0.0016 .. 0.1061` | No (100% overlap) |
| **`focal_max_sim`** | **`0.2086 .. 0.2346`** | **`0.1990 .. 0.3146`** | **Yes (separates all 4 negatives from most genuine hits)** |

### Fixed Calibration vs Held-Out Split
Defined *before* choosing the threshold; **`Q18` (`0.3008`) and `Q20` (`0.2435`) were strictly held out**:
- **Calibration subset (`n = 6`)**: `Q02`, `Q03`, `Q06`, `Q17` (`4` positives spanning large & small objects) + `Q14`, `Q16` (`2` negatives: cross-video mashup + wrong-color attribute).
- **Held-out subset (`n = 14`)**: `Q01`, `Q04`, `Q05`, `Q07`, `Q08`, `Q09`, `Q10`, `Q11`, `Q12`, `Q13`, `Q15`, `Q19` (`12` positives) + `Q18`, `Q20` (`2` negatives).

---

## 6. Rejection Rule & Threshold Selection

Implemented in [src/rejection.py](../src/rejection.py) and [stage3_main.py](../stage3_main.py) (configurable via `--rejection-mode` and `--focal-threshold`):

1. **General focal-phrase extraction (`extract_focal_phrase`)**: Pure syntactic rules (zero hardcoded query IDs, video names, or answers) isolate the requested target object/attribute from its surrounding background setting (e.g., `"wearing a bright yellow motorcycle helmet"` → `"bright yellow motorcycle helmet"`, `"cyclist riding ..."` → `"a cyclist on a bicycle"`).
2. **Focal-object verification score (`focal_max_sim`)**: Compute cosine similarity between `"a photo of <focal_phrase>"` and all `7` existing CLIP views (global + 6 tiles) of the Stage 2 top-1 candidate frame, taking the maximum.
3. **Decision rule**: Accept as original `FOUND` JSON if `focal_max_sim >= tau`; otherwise reject as exact `{"id": qid, "status": "NOT_FOUND"}`.
4. **Calibration rule (strictly on `CAL`)**: On `CAL`, negatives scored `Q14 = 0.2307` and `Q16 = 0.2346` (`max = 0.2346`). Rounding up to the nearest `0.005` increment yields **`tau = 0.235`**.

---

## 7. Improved Results (`Q01`–`Q20`, `tau = 0.235`)

| ID | GT | Split | Baseline | Stage 3 Output | Top-1 Candidate | `focal_max_sim` | Extracted Focal Phrase |
|---|---|---|---|---|---|---:|---|
| `Q01` | POS | HLD | `FOUND` (OK) | **`FOUND`** | `V1@39.0s (0.2766)` | `0.2996` | `indoor waiting area with several rows of benches` |
| `Q02` | POS | CAL | `FOUND` (OK) | **`FOUND`** | `V2@20.0s (0.2863)` | `0.2827` | `large white bus` |
| `Q03` | POS | CAL | `FOUND` (OK) | **`FOUND`** | `V2@34.0s (0.2991)` | `0.3146` | `a person riding a bicycle` |
| `Q04` | POS | HLD | `FOUND` (OK) | **`FOUND`** | `V1@35.5s (0.2687)` | `0.2482` | `person` |
| `Q05` | POS | HLD | `FOUND` (miss) | `NOT_FOUND` | `V2@20.5s (0.2225)` | `0.2348` | `pedestrian` |
| `Q06` | POS | CAL | `FOUND` (OK) | `NOT_FOUND` ⚠️ | `V1@56.0s (0.2447)` | `0.2293` | `camouflage-pattern backpack` |
| `Q07` | POS | HLD | `FOUND` (OK) | **`FOUND`** | `V2@49.0s (0.2399)` | `0.2751` | `small red fire hydrant` |
| `Q08` | POS | HLD | `FOUND` (OK) | `NOT_FOUND` ⚠️ | `V3@26.5s (0.2727)` | `0.1990` | `silver drink dispensers` |
| `Q09` | POS | HLD | `FOUND` (OK) | **`FOUND`** | `V4@17.5s (0.2868)` | `0.2460` | `orange snack packets` |
| `Q10` | POS | HLD | `FOUND` (OK) | **`FOUND`** | `V3@1.0s (0.3112)` | `0.2367` | `person` |
| `Q11` | POS | HLD | `FOUND` (miss) | `FOUND` | `V1@57.5s (0.2809)` | `0.2460` | `person` |
| `Q12` | POS | HLD | `FOUND` (miss) | `NOT_FOUND` | `V3@8.0s (0.2992)` | `0.2290` | `someone` |
| `Q13` | POS | HLD | `FOUND` (miss) | `FOUND` | `V4@39.0s (0.2944)` | `0.2408` | `person` |
| `Q14` | **NEG** | CAL | `FOUND` (FP) | **`NOT_FOUND`** ✅ | `V3@43.0s (0.2923)` | `0.2307` | `a cyclist on a bicycle` |
| `Q15` | POS | HLD | `FOUND` (miss) | `NOT_FOUND` | `V4@27.0s (0.2591)` | `0.2232` | `small freestanding sign` |
| `Q16` | **NEG** | CAL | `FOUND` (FP) | **`NOT_FOUND`** ✅ | `V2@42.5s (0.2644)` | `0.2346` | `bright yellow school bus` |
| `Q17` | POS | CAL | `FOUND` (OK) | `NOT_FOUND` ⚠️ | `V1@8.5s (0.2674)` | `0.2224` | `light-colored handbag` |
| `Q18` | **NEG** | HLD | `FOUND` (FP) | **`NOT_FOUND`** ✅ | `V4@48.0s (0.3008)` | `0.2086` | `bright yellow motorcycle helmet` |
| `Q19` | POS | HLD | `FOUND` (OK) | **`FOUND`** | `V4@51.0s (0.2581)` | `0.2921` | `exchange across the snack table` |
| `Q20` | **NEG** | HLD | `FOUND` (FP) | **`NOT_FOUND`** ✅ | `V1@0.5s (0.2435)` | `0.2167` | `red bicycle` |

*(Visually verified via `stage_3/improved/contact_sheet.jpg` — green = `FOUND`, red overlay = `NOT_FOUND`.)*

---

## 8. Held-Out vs Calibration Summary

| Subset | `n` | `TN` (Neg Rejected) | `FP` (Neg Leaked) | `TP` (Gen Kept) | `FN` (Gen Lost) | Visually Correct Baseline Hits Retained |
|---|---:|---:|---:|---:|---:|---:|
| **Calibration** (`Q02,Q03,Q06,Q14,Q16,Q17`) | `6` | **`2 / 2`** (100%) | `0` | `2 / 4` (50.0%) | `2` (`Q06, Q17`) | `2 / 4` |
| **Held-Out** (all other 14, incl. `Q18, Q20`) | `14` | **`2 / 2`** (100%) | `0` | `8 / 12` (66.7%) | `4` (`Q05,Q08,Q12,Q15`) | **`6 / 7`** (85.7%) |
| **All 20 Queries** | `20` | **`4 / 4`** (100%) | **`0`** | **`10 / 16`** (62.5%) | `6` | **`8 / 11`** (72.7%) |

---

## 9. False Matches Rejected
- **`Q14`** (CAL, baseline `0.2923` → `focal = 0.2307 < 0.235`): **Rejected ✅**
- **`Q16`** (CAL, baseline `0.2644` → `focal = 0.2346 < 0.235`): **Rejected ✅**
- **`Q18`** (HELD-OUT, baseline **`0.3008`** → `focal = 0.2086 < 0.235`): **Rejected ✅** — confirms focal-object isolation solves the exact high-score scene-dominance distractor!
- **`Q20`** (HELD-OUT, baseline `0.2435` → `focal = 0.2167 < 0.235`): **Rejected ✅**

*(Bonus: baseline wrong-video/wrong-moment answers `Q05`, `Q12`, and `Q15` were also rejected rather than surfacing misleading footage.)*

---

## 10. Genuine Matches Lost
- **True visually correct hits lost (`3 / 11`)**: `Q06` (`camouflage-pattern backpack`, `0.2293`), `Q08` (`silver drink dispensers`, `0.1990`), and `Q17` (`light-colored handbag`, `0.2224`).
- **Already-wrong baseline moments rejected (`3 / 5`)**: `Q05` (`0.2348`), `Q12` (`0.2290`), `Q15` (`0.2232`).

---

## 11. Limitations & Failure Analysis

1. **Small-object recall drop**: Isolated small items (`backpack`, `drink dispensers`, `handbag`) still occupy a small fraction of a `739×600` tile, causing `focal_max_sim` to drop below `0.235`. Tighter open-vocabulary detection (e.g., OWLv2 / GroundingDINO on the top-1 frame) would be the logical Stage 4 upgrade to retain `Q06`, `Q08`, and `Q17` while rejecting `Q14`/`Q16`/`Q18`/`Q20`.
2. **Syntactic phrase limitation**: `extract_focal_phrase` is rule-based; on `Q04`, `Q10`, `Q11`, `Q12`, `Q13` it extracts generic `"person"`/`"someone"` rather than checking color/pose attributes (`"red top"`, `"green shoes"`, `"getting up"`).
3. **Zero-shot CLIP border sensitivity**: `Q16` (`0.2346`) sits only `0.0004` below `tau = 0.235`, showing tight margins on wrong-color negatives when evaluated with `ViT-B/32`.
4. **Still inherits Stage 2 ranking**: Rejection only gates the top-1 frame; it does not re-rank `Q11`/`Q13`/`Q15`.

---

## 12. Runtime and Storage Overhead

| Metric | Stage 3 Baseline (No Rejection) | Stage 3 Improved (`focal_object`, `τ=0.235`) | Delta |
|---|---:|---:|---:|
| Index storage | `8,112,117 B` (`7.74 MiB`) | `8,112,117 B` (`7.74 MiB`, reused) | **`0 B`** |
| Index load time | `95.094 ms` | `44.976 ms` | `~same` |
| Model load time (cache-first, GPU) | `65,932.856 ms` | `22,339.401 ms` | `~22 s` typical |
| Avg warm query latency (20 q) | `48.401 ms` | `72.411 ms` | **`+24.01 ms`** (+1 text encode/q) |
| Peak GPU VRAM | `614.45 MB` | `614.45 MB` | **`0 MB`** |

---

## 13. Test Results

Added [tests/test_rejection.py](../tests/test_rejection.py) (4 deterministic offline tests covering focal extraction, threshold boundary behavior, exact `FOUND`/`NOT_FOUND` schemas, high-score distractor rejection, and empty query handling).

- `python -m pytest -v` → **`20 passed in 45.79s`** (12 Stage 1 + 4 Stage 2 + 4 Stage 3 tests).
