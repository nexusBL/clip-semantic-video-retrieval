# Stage 4 Agent Log — Temporal Reasoning & Repeated-Search Optimization

- **Date**: 2026-12-22
- **Base Commit**: `f52208f8339f0122fa254accbd275ec60b435f16` (Stage 3 complete)
- **Scope**: Step-by-step inspection, GPU-synchronized baseline benchmark (`Q01`–`Q24`), visual timeline inspection (`Q21`–`Q24`), isolated temporal/spatial reasoning + single text-cache optimization, `Q23` root-cause diagnosis & posture-transition check, testing, documentation, commit, and push.

## Decisions & Evidence Log
1. **Baseline profiling (Step 2)**: Unchanged Stage 3 on `stage_2/improved/index` (`480` frames / `3,360` views, `7.74 MiB`, `162.232 s` original build time) measured `66.20 ms` median / `78.83 ms` p95 (`text_enc_query = 27.97 ms`, `text_enc_focal = 27.19 ms`, `matmul_and_python_agg = 9.74 ms`). Selected exact-prompt `TextEmbeddingCache` as the **single optimization** (targeting the `84.2%` text-encoding bottleneck), keeping `src.multicrop.aggregate_frame_scores` untouched.
2. **Temporal + spatial implementation (Step 3)**: Created `src/text_cache.py`, `src/temporal.py`, `src/stage4_retriever.py`, `stage4_main.py`, and `tests/test_stage4.py`. Verified `Q05` (`V2 @ 52.0s`), `Q22` (`V2 @ 20.0s`), `Q24` (`V3 @ 53.5s`), and `Q21` (`V2 @ 56.5s`, `SPATIAL=verified`).
3. **`Q23` Iteration 1 (Shared scene context)**: Clause extraction dropped `"at the snack table"` from `event_a`, letting `V1 @ 1.5s` (`0.2759`) beat `V4 @ 17.5s` (`0.2437`). Added generic `_propagate_shared_scene` → flipped pair from `V1 @ 59.0s` to `V4 @ 20.5s` (right video, still before actual deep bend `27.5–35.0s`).
4. **Rejected idea (Mutual distinctiveness across all temporal queries)**: Tested `s_a(t_a) > s_b(t_a)` and `s_b(t_b) > s_a(t_b)`; failed on `Q24` (`0` valid pairs in `V3` due to prompt-length bias `-0.0606`). Rejected.
5. **`Q23` Iteration 2 (Contrastive posture check)**: Measured `"a person bending down"` minus `"a person standing upright"` in `V4`: `-0.0054` at `17.5s`, `-0.0164..-0.0174` during actual deep bend (`28–35s`), `+0.0031` while standing at `50.0s`. Added `detect_posture_transition` + `verify_posture_transition_pair` (`min_posture_margin=0.005`, raised from `0.0` after a `0.2462 vs 0.2462` tie leaked `V4 @ 57.0s`). `Q23` now honestly returns `{"id": "Q23", "status": "NOT_FOUND"}`.
6. **Final verification**: `python -m pytest -v` → **`29 passed in 46.49s`**. Cached (`10.93 ms` med / `35.25 ms` p95, `165/216` hits) == Uncached (`69.00 ms` med / `112.11 ms` p95) bit-for-bit. `Q01`–`Q04`, `Q06`–`Q20` (`19/19`) identical to Stage 3 baseline.
