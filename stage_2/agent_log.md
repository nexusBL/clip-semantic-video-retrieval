# Stage 2 Agent Log

## Session 1 — Frozen Baseline Execution (2026-12-22)
*(Full execution details also preserved unmodified in `stage_2/baseline/agent_log.md`.)*
- Verified frozen Stage 1 commit `fac25d06a666ca9079495f053bf0bbb811dc3316` with zero tracked changes.
- Staged `V1`–`V4` via NTFS hard links into scratch space; combined `Q01`–`Q13` verbatim into `stage_2/baseline/queries_all.json`.
- Executed unchanged Stage 1 CLI (`main.py`) saving outputs under `stage_2/baseline/`.
- Result: 5/5 bit-for-bit Stage 1 parity on `Q01`–`Q05`; `8/13` visually correct (`Q05`, `Q08`, `Q11`, `Q12`, `Q13` missed).
- Investigated `Q11` on original `V4` footage: located bending-over-bag window (`~27s–35s`, baseline rank `#138 / 480`), measured `~1.64%` native pixel footprint, and ran read-only subject-crop probe (`0.2396 → 0.2842`).

## Session 2 — Multi-Crop Tiled CLIP Improvement & Evaluation (2026-12-22)
### Files Created / Modified
- **Created (Stage 2 isolated implementation)**: `src/multicrop.py`, `src/multicrop_indexer.py`, `src/multicrop_retriever.py`, `stage2_main.py`, `tests/test_multicrop.py`.
- **Generated outputs**: `stage_2/improved/config.json`, `stage_2/improved/index/{embeddings.npy, metadata.json}`, `stage_2/improved/answers.json`, `stage_2/improved/metrics.json`, `stage_2/improved/detailed_results.json`, `stage_2/improved/contact_sheet.jpg`, `stage_2/improved/ranked_evidence/` (13 JPEGs + `manifest.json`), `stage_2/improved/experiment_report.md`.
- **Updated**: `CHANGELOG.md`, `stage_2/agent_log.md`.
- **Untouched**: All Stage 1 `.py` files, `index/`, `answers.json`, `outputs/`, `reports/stage1_report.md`, `stage_2/baseline/`, and all MP4 files.

### Commands Executed
1. `python -m pytest -v` → **`16 passed in 47.50s`**.
2. `python stage2_main.py index --videos <videos_v1_to_v4> --out stage_2/improved/index --interval 0.5 --batch-size 28 --crop-cols 3 --crop-rows 2 --crop-overlap 0.20`
3. `python stage2_main.py search --index stage_2/improved/index --queries stage_2/baseline/queries_all.json --out stage_2/improved/answers.json --alpha 0.5 --metrics-out stage_2/improved/metrics.json --details-out stage_2/improved/detailed_results.json --top-k-details 10`
4. `python stage2_main.py visualize --videos <videos_v1_to_v4> --answers stage_2/improved/answers.json --queries stage_2/baseline/queries_all.json --index stage_2/improved/index --out stage_2/improved/contact_sheet.jpg --thumb-width 800 --columns 2`
5. Exported 13 native-resolution improved evidence frames + `manifest.json`.
6. Executed read-only `alpha` sensitivity sweep (`1.0, 0.7, 0.5, 0.3, 0.0`), same-frame diagnostic comparison, and `Q08`/`Q11`/`Q12`/`Q13` rank shift analysis.
7. Visually inspected `stage_2/improved/contact_sheet.jpg` and full-resolution JPEGs (`Q03`, `Q04`, `Q06`, `Q07`, `Q08`, `Q11`, `Q12`, `Q13`).

### Key Findings & Decisions
- Kept all Stage 1 source files untouched by isolating multi-crop logic in new modules (`src/multicrop*.py`, `stage2_main.py`).
- Selected `alpha = 0.5` as the principled primary operating point (equal weight on global context and local max-crop evidence); sensitivity sweep confirmed `alpha <= 0.3` causes `Q01` to regress to `V4 @ 45.0s`.
- Reported the outcome honestly as a **mixed result**: `Q08` was cleanly fixed (`V4 → V3`, `8/13 → 9/13` visually correct, 0 regressions on `Q01`–`Q04`), `Q11`'s true window jumped from `#138` to `#49` (`#3` at `alpha=0.0`) without reaching `#1`, and static tiling did not solve temporal/action queries (`Q05`, `Q12`, `Q13`).
- Did not commit, push, or submit anything; awaiting user review.
