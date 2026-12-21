# Stage 2 Agent Log — Frozen Baseline Execution

## Metadata
- **Date**: 2026-12-22
- **Repository Commit (Frozen Baseline)**: `fac25d06a666ca9079495f053bf0bbb811dc3316`
- **Task Scope**: Baseline-only execution on `V1`–`V4` and `Q01`–`Q13`, failure investigation, hypothesis formulation, and reporting. No Stage 1 source modifications and no improvement implementation.

## 1. Files Inspected
- Repository state: `git rev-parse HEAD`, `git log -n 5 --oneline`, `git status -u`, `git ls-files`, `git check-ignore -v stage_2/videos/V3.mp4 stage_2/videos/V4.mp4`.
- Stage 1 code: `main.py`, `src/clip_model.py`, `src/indexer.py`, `src/retriever.py` (CLI verified before execution).
- Stage 2 pack: `stage_2/READ_ME.md`, `stage_2/CREDIT.txt`, `stage_2/queries.json`, `stage_2/videos/V3.mp4`, `stage_2/videos/V4.mp4`.
- Original Stage 1 inputs/outputs preserved untouched: `queries.json`, `answers.json`, `index/`, `outputs/`, `reports/stage1_report.md`, `CHANGELOG.md`.

## 2. Commands Executed
1. Video metadata probe across `V1.mp4`–`V4.mp4` via OpenCV (recorded `V4.mp4` native height as `1072`, not `1080`).
2. System resource check (`Get-PSDrive C`, `Win32_OperatingSystem`, `nvidia-smi`).
3. Created NTFS hard links for `V1`–`V4` inside an external scratch folder (`videos_v1_to_v4`) so the original footage remained untouched and no extra disk space was consumed.
4. Built combined query file `stage_2/baseline/queries_all.json` by concatenating `queries.json` (`Q01`–`Q05`) and `stage_2/queries.json` (`Q06`–`Q13`) verbatim.
5. Ran unchanged Stage 1 CLI:
   - `python main.py index --videos <videos_v1_to_v4> --out stage_2/baseline/index`
   - `python main.py search --index stage_2/baseline/index --queries stage_2/baseline/queries_all.json --out stage_2/baseline/answers.json --metrics-out stage_2/baseline/metrics.json`
   - `python main.py visualize --videos <videos_v1_to_v4> --answers stage_2/baseline/answers.json --queries stage_2/baseline/queries_all.json --index stage_2/baseline/index --out stage_2/baseline/contact_sheet.jpg --thumb-width 800 --columns 2`
6. Exported all 13 native-resolution top-1 evidence frames + `manifest.json` under `stage_2/baseline/ranked_evidence/`.
7. Ran read-only investigation script (`investigate_s2.py` in scratch space): top-10 rankings & per-video best scores for `Q08`, `Q11`, `Q12`, `Q13`; GPU VRAM measurement; pure OpenCV decode benchmark; sequential timeline contact strips for `V4` and `V3`.
8. Ran read-only diagnostic script (`diagnose_q11.py` in scratch space): exact `V4 @ 25s–36s` baseline scores for `Q11`, exact `224×224` CLIP center-crop preview images, and full-frame vs subject-crop similarity test on `V4 @ 30.0s` and `V1 @ 4.0s`.
9. Verified exact Stage 1 vs Stage 2 parity on `Q01`–`Q05` and verified index file sizes.

## 3. Model & Configuration Used
- Model: `openai/clip-vit-base-patch32`
- Exact weight revision SHA: `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`
- Device: `cuda:0 (NVIDIA GeForce RTX 3050 Laptop GPU)`
- Sampling: Uniform temporal, `0.5 s` interval, `dedup_threshold = 0.0`, sequential `grab()`/`retrieve()`.
- Preprocessing: Default `CLIPProcessor` resize + `224×224` center crop.
- Index format: `embeddings.npy` (`480 × 512`, `float32`, L2-normalized) + `metadata.json`.

## 4. Outputs Generated
- `stage_2/baseline/queries_all.json`
- `stage_2/baseline/index/embeddings.npy` (`983,168 bytes`)
- `stage_2/baseline/index/metadata.json` (`92,211 bytes`)
- `stage_2/baseline/answers.json` (`Q01`–`Q13`)
- `stage_2/baseline/metrics.json`
- `stage_2/baseline/contact_sheet.jpg` (`1654×4028`, 13 cards)
- `stage_2/baseline/ranked_evidence/` (13 native-resolution JPEGs + `manifest.json`)
- `stage_2/baseline/baseline_report.md`
- `stage_2/baseline/agent_log.md`

## 5. Issues / Failures Encountered
- **Shell quoting issues**: Minor PowerShell 5.1 quoting errors on inline `python -c` commands (`investigate_s2` and parity check); resolved immediately by running scripts from scratch files or piping here-strings to `python -`.
- **`PYTHONPATH` missing on scratch script**: Fixed by setting `$env:PYTHONPATH = (Get-Location).Path`.
- **No model, decode, or pipeline failures**: All 4 videos decoded cleanly (480 frames), search answered 13/13 queries, and contact sheet + evidence frames rendered cleanly.
- **Observed retrieval failures (baseline limitations, not code bugs)**:
  - `Q05` (Stage 1 carry-over): `V2 @ 19.0s` (bus still in foreground).
  - `Q08`: `V4 @ 11.5s` (wrong video; silver drink dispensers near bleachers are in `V3`).
  - `Q11`: `V1 @ 4.0s` (wrong video; target bending-over-bag event is in `V4 @ ~27s–35s`).
  - `Q12`: `V3 @ 8.0s` (wrong moment; reaching moment is in `V3 @ ~45s–54s`).
  - `Q13`: `V4 @ 58.0s` (wrong moment; rising-from-chair moment is in `V4 @ ~10.0s–10.5s`).

## 6. Decisions & Rationale
- **Hard links in scratch folder instead of copying/moving MP4s**: Preserves original paths, uses 0 extra disk space, and keeps all MP4 files completely excluded from Git.
- **Separate `stage_2/baseline/` directory**: Protects Stage 1 `index/`, `answers.json`, `outputs/`, `reports/`, and `CHANGELOG.md` from being overwritten so before/after comparisons remain clean and auditable.
- **Selected `Q11` for primary deep-dive investigation**: It is an unambiguous wrong-video miss across all top-10 frames, spans ~8 seconds (ruling out `0.5 s` sampling), and showed a decisive `+0.0446` cosine jump (`0.2396 → 0.2842`) in our read-only subject-crop test — directly pointing to a clean, testable Stage 2 improvement (multi-crop tiled CLIP indexing) while predicting both expected wins and likely non-improvements (`Q05`, `Q13`).
- **Stopped before implementing any improvement**: Per task instructions, awaiting user review and approval before editing code.
