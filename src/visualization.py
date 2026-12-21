"""Generate annotated contact sheets for visual verification of retrieved frames."""

from __future__ import annotations

import json
import logging
import textwrap
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.video_processor import discover_videos, extract_frame_at_timestamp

logger = logging.getLogger(__name__)


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def generate_contact_sheet(
    videos_dir: Path,
    answers_path: Path,
    queries_path: Path,
    out_path: Path,
    index_metadata_path: Path | None = None,
    thumb_width: int = 960,
    columns: int = 1,
) -> Path:
    """Create a JPEG contact sheet showing each query's top retrieved frame and metadata."""
    answers = json.loads(answers_path.read_text(encoding="utf-8"))
    queries = json.loads(queries_path.read_text(encoding="utf-8"))
    query_text_map = {str(q.get("id")): str(q.get("text", "")) for q in queries if isinstance(q, dict)}

    video_map = {p.stem: p for p in discover_videos(videos_dir)}

    # Optional exact frame_idx lookup from index metadata so we extract the exact indexed frame.
    frame_lookup: dict[tuple[str, float], int] = {}
    if index_metadata_path and index_metadata_path.is_file():
        meta = json.loads(index_metadata_path.read_text(encoding="utf-8"))
        for rec in meta.get("frames", []):
            key = (str(rec["video_id"]), round(float(rec["time_s"]), 3))
            frame_lookup[key] = int(rec["frame_idx"])

    font_title = _load_font(22)
    font_body = _load_font(18)

    cards: list[Image.Image] = []
    header_h = 98
    pad = 16

    for ans in answers:
        qid = str(ans.get("id", "?"))
        status = str(ans.get("status", "UNKNOWN"))
        vid = ans.get("video_id")
        time_s = ans.get("time_s")
        score = ans.get("score")
        qtext = query_text_map.get(qid, "")

        if status == "FOUND" and vid in video_map and time_s is not None:
            key = (str(vid), round(float(time_s), 3))
            frame_idx = frame_lookup.get(key)
            frame_bgr = extract_frame_at_timestamp(video_map[str(vid)], float(time_s), frame_idx=frame_idx)
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            aspect = img.height / img.width
            thumb_h = int(round(thumb_width * aspect))
            img = img.resize((thumb_width, thumb_h), Image.Resampling.LANCZOS)
        else:
            thumb_h = int(round(thumb_width * 9 / 16))
            img = Image.new("RGB", (thumb_width, thumb_h), color=(45, 45, 48))
            draw_miss = ImageDraw.Draw(img)
            draw_miss.text(
                (pad, thumb_h // 2 - 12),
                f"No frame available (status={status}, video_id={vid})",
                fill=(235, 190, 90),
                font=font_title,
            )

        card = Image.new("RGB", (thumb_width, thumb_h + header_h), color=(24, 26, 30))
        draw = ImageDraw.Draw(card)

        score_str = f"{float(score):.4f}" if isinstance(score, (int, float)) else "N/A"
        time_str = f"{float(time_s):.3f}s" if isinstance(time_s, (int, float)) else "N/A"
        headline = f"{qid}  |  {status}  |  video: {vid}  |  time: {time_str}  |  cosine score: {score_str}"
        draw.text((pad, 12), headline, fill=(130, 220, 255), font=font_title)

        wrapped_lines = textwrap.wrap(qtext, width=95)[:2]
        y_text = 46
        for line in wrapped_lines:
            draw.text((pad, y_text), line, fill=(240, 242, 245), font=font_body)
            y_text += 24

        card.paste(img, (0, header_h))
        cards.append(card)

    if not cards:
        raise ValueError("No answers available to render contact sheet.")

    cols = max(1, min(columns, len(cards)))
    rows = (len(cards) + cols - 1) // cols
    card_w = max(c.width for c in cards)
    card_h = max(c.height for c in cards)
    gap = 18

    canvas_w = cols * card_w + (cols + 1) * gap
    canvas_h = rows * card_h + (rows + 1) * gap + 48
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(14, 15, 18))
    cdraw = ImageDraw.Draw(canvas)
    cdraw.text(
        (gap, 14),
        "Stage 1 CLIP Semantic Video Retrieval — Top-1 Frame per Query (Contact Sheet)",
        fill=(255, 255, 255),
        font=_load_font(24),
    )

    for idx, card in enumerate(cards):
        r = idx // cols
        c = idx % cols
        x = gap + c * (card_w + gap)
        y = 48 + gap + r * (card_h + gap)
        canvas.paste(card, (x, y))

    if out_path.parent and str(out_path.parent) not in ("", "."):
        out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=92)
    logger.info("Saved contact sheet (%dx%d, %d cards) -> %s", canvas.width, canvas.height, len(cards), out_path)
    return out_path
