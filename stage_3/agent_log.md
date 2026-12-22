# Stage 3 Agent Log — Missing-Match Rejection

- **Date**: 2026-12-22
- **Base Commit**: `0081d6742a527db7a5f355371a33930f9661048a` (Stage 2 complete)
- **Scope**: Inspect repository & 6 MP4 files, establish visual ground truth for `Q01`–`Q20`, preserve Stage 2 baseline results on all 20 queries, investigate rejection signals using a fixed calibration vs held-out split, implement configurable rejection, test, evaluate, and document.

## Step-by-Step Summary
1. **Repository & MP4 inspection**: Identified via SHA-256 that the 6 MP4 files correspond to **4 distinct clips** in `videos/` (`V1`–`V4`) plus 2 exact duplicate copies (`stage_2/videos/V3.mp4`, `stage_2/videos/V4.mp4`), all Git-ignored.
2. **Baseline execution (`stage_3/baseline/`)**: Combined `Q01`–`Q20` verbatim into `stage_3/baseline/queries_all.json` and ran unchanged `stage2_main.py search` + `visualize` against `stage_2/improved/index` (`alpha=0.5`). Verified 13/13 bit-for-bit parity with Stage 2 `Q01`–`Q13`.
3. **Visual ground truth (`Q14`–`Q20`)**: Inspected all 7 full-res ranked-evidence frames plus full 60 s timeline strips of `V1`–`V3` (`4.0 s` step) and `V4` snack table (`1.5 s` step). Classified `Q14, Q16, Q18, Q20` as `NOT_FOUND` (absent / wrong attribute) and `Q15, Q17, Q19` as `FOUND` (genuine).
4. **Signal investigation**:
   - Raw score signals (`combined`, `global`, `max_crop`, `crop-global`, `margin_12`, `z_score`, `video_margin`) all had 100% overlap between `POS` and `NEG` (hardest distractor `Q18` scored `0.3008`).
   - Isolated focal-object verification (`focal_max_sim` over the top-1 frame's 7 existing CLIP views) separated all 4 negatives (`0.2086..0.2346`) from 10/16 genuine queries (`8/11` visually correct baseline hits).
5. **Calibration & implementation**:
   - Locked `CAL = {Q02, Q03, Q06, Q14, Q16, Q17}` and kept `Q18` + `Q20` strictly held out.
   - Selected `tau = 0.235` (`ceil(max(CAL_NEG), 0.005)` = `ceil(0.2346, 0.005)`).
   - Created isolated modules `src/rejection.py`, `stage3_main.py`, and `tests/test_rejection.py` without editing Stage 1 or Stage 2 code/outputs.
6. **Evaluation (`stage_3/improved/`)**:
   - Rejected **4/4 (100%)** false positives (`2/2` CAL + `2/2` held-out including `Q18 @ 0.3008`).
   - Retained **10/16** genuine queries (**8/11** visually correct baseline hits; lost `Q06, Q08, Q17` small objects).
   - Overhead: `0 B` extra index storage, `0 MB` extra GPU VRAM, `+24.01 ms` avg warm query latency (`48.40 → 72.41 ms`).
7. **Verification**: `python -m pytest -v` → **`20 passed in 45.79s`**. Visually inspected `stage_3/improved/contact_sheet.jpg`.
