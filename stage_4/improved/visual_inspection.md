# Stage 4 Final Visual Inspection (`Q01`–`Q24`)

Inspected directly against full-resolution frames from `videos/` and sequential timeline strips (`V2: 14–38s`, `V2: 38–59s`, `V4: 26–54s`, `V3: 40–59.5s`).

## Changed Answers vs Stage 3 Baseline (`3` changed; `21/24` identical)

| ID | Baseline (Stage 3) | Stage 4 Final | Verification Signal | Visual Verdict |
|---|---|---|---|---|
| **`Q05`** | `NOT_FOUND` | **`FOUND` `V2 @ 52.0s`** (`0.2477`) | `after` (`is_absence=True`): `a=32.5s (0.2465)`, `b=52.0s (0.2488)`, `gap=19.5s` | **FIXED (Visual Hit)** — dark-clothed pedestrian on foreground driveway after cyclist exited and bus reached far background road. *(Algorithmic caveat: static CLIP cannot confirm leftward motion; timeline strip confirms it.)* |
| **`Q22`** | `NOT_FOUND` (`focal='cyclist'`) | **`FOUND` `V2 @ 20.0s`** (`0.2752`) | `before`: `a=20.0s (0.2672)`, `b=32.5s (0.2833)`, `gap=12.5s` | **FIXED (Visual Hit)** — white coach bus crosses directly in front of the orange boom lift at `20.0s`, clearly before the cyclist rides across at `32.5s`. |
| **`Q24`** | `FOUND` `V3 @ 54.5s` (`0.3023`) | **`FOUND` `V3 @ 53.5s`** (`0.2813`) | `after`: `a=50.0s (0.2470)`, `b=53.5s (0.3156)`, `gap=3.5s` | **Visual Hit (Order Verified)** — light-blue person arrived at drinks table (`~42–43s`, still there at `50.0s`) and dark-clothed person is mid-stride across gym floor at `53.5s`. *(Caveat: walking direction `"left"` is verified manually, not by static CLIP.)* |

## Other Key Queries

- **`Q23` (`NOT_FOUND`, matching Stage 3 status, improved rationale)**: True event is in `V4` (bend `~27.5–35.0s` → upright with bag on shoulder `~39.5–53.0s`). Shared-scene propagation moved the best pair from wrong video `V1 @ 59.0s` to right video `V4 @ 20.5s` (`a=17.5s, b=20.5s`), **but** posture verification proved CLIP `ViT-B/32` cannot distinguish bending from standing (`bend - stand = -0.0054` at `17.5s`, `-0.0164..-0.0174` during the actual deep bend `28–35s`). Rejected honestly as exact `{"id": "Q23", "status": "NOT_FOUND"}` (`min_posture_margin=0.005`).
- **`Q21` (`V2 @ 56.5s`, `FOUND`, `0.2941`)**: **`SPATIAL=verified`** (`subject=r1c0 x=369.5 px < ref=r1c2 x=1550.5 px`). Full-resolution inspection confirms pedestrian left of red SUV on same driveway.
- **`Q10` (`V3 @ 1.0s`, `FOUND`, `0.3112`)**: **`SPATIAL=ambiguous_same_tile`** (both `r1c2`/`r0c2` have `x_center=1550.5 px`), accurately flagging coarse-tile ambiguity.
- **`Q01`–`Q04`, `Q06`–`Q20` (`19/19` non-temporal)**: **Bit-for-bit identical** to Stage 3 baseline.
