# Stage 4 Baseline Visual Inspection (`Q21`–`Q24`)

Inspected directly against full-resolution baseline frames and fine sequential timeline strips (`V2: 14–38s @ 1.5s`, `V2: 38–59s @ 1.5s`, `V4: 26–54s @ 1.5s`, `V3: 40–59.5s @ 1.0s`).

| Query | Baseline Output (Stage 3 Unchanged) | Relevant Video | Event A Window | Event B / Target Window | Spatial/Temporal Order Verified? | Assessment |
|---|---|---|---|---|---|---|
| **`Q21`** | `FOUND` `V2 @ 56.5s` (`comb=0.2941`, `focal=0.2914`) | `V2` | Red SUV parked foreground-right | Dark-clothed pedestrian **left** of red SUV on same driveway: **`47.0s–59.0s`** *(was RIGHT of SUV at `39.5–41.0s`, behind SUV at `42.5–45.5s`)* | **Yes** (`x_ped < x_SUV` at `56.5s`) | **CORRECT** |
| **`Q22`** | `NOT_FOUND` (top-1 was `V2 @ 20.0s`, `comb=0.2333`, `focal=0.2168` on `'a cyclist on a bicycle'`) | `V2` | Bus crosses in front of orange lift: **`17.0s–20.0s`** (clears by `24.5s`) | Cyclist appears: **`29.0s–39.5s`** (enters frame at `29.0s`) | **Yes** (`17.0–20.0s < 29.0s`); target timestamp **`~18.5s–20.0s`** | **FAILURE** — parser extracted `'cyclist'` from the `before` clause, rejecting the valid bus frame (`V2 @ 20.0s`) because no cyclist is present yet |
| **`Q23`** | `NOT_FOUND` (top-1 was `V1 @ 15.0s`, `comb=0.2583`, `focal=0.2261` on `'after'`) | `V4` | Customer bends down over black bag: **`27.5s–35.0s`** | Customer upright again with bag on shoulder at snack table: **`39.5s–53.0s`** *(putting bag on at `36.5–38.0s`)* | **Yes** (`27.5–35.0s < 39.5–53.0s`); target timestamp **`~39.5s–53.0s`** | **FAILURE** — parser extracted `'after'` as focal object and searched wrong video (`V1`) |
| **`Q24`** | `FOUND` `V3 @ 54.5s` (`comb=0.3023`, `focal=0.2401`) | `V3` | Person in light blue arrives at drinks table: **`42.0s–43.0s`** | Dark-clothed person walks left across open gym floor toward drinks table: **`49.0s–56.0s`** (reaches table `57–59s`) | **Yes** (`42.0–43.0s < 54.5s`) | **CORRECT** |

## Summary
- **`Q01`–`Q20` parity**: **20/20 bit-for-bit identical** to `stage_3/improved/answers.json`.
- **`Q21`–`Q24`**: **2/4 correct** (`Q21`, `Q24`), **2/4 false rejections** (`Q22`, `Q23`) directly caused by Stage 3's single-frame focal-phrase extractor failing on temporal `before`/`after` clauses.
