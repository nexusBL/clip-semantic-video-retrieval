"""Video discovery, metadata inspection, and sequential frame sampling."""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

SUPPORTED_VIDEO_EXTENSIONS = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"})


@dataclass
class VideoMetadata:
    """Basic stream metadata for a single video file."""

    video_id: str
    filename: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_s: float
    status: str = "OK"
    sampled_frames: int = 0
    skipped_dedup_frames: int = 0
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SampledFrame:
    """A decoded video frame paired with its original clip timestamp."""

    video_id: str
    frame_idx: int
    time_s: float
    timestamp_source: str
    image: Image.Image
    pos_msec_s: float | None = None
    frame_diff: float | None = None


def discover_videos(videos_dir: Path) -> list[Path]:
    """Return sorted supported video files inside ``videos_dir``."""
    if not videos_dir.exists():
        raise FileNotFoundError(f"Videos directory does not exist: {videos_dir}")
    if not videos_dir.is_dir():
        raise NotADirectoryError(f"Videos path is not a directory: {videos_dir}")

    videos = [
        path
        for path in videos_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
    ]
    videos.sort(key=lambda p: p.name.lower())
    return videos


def _is_valid_fps(fps: float) -> bool:
    return math.isfinite(fps) and fps > 0.0 and fps < 1000.0


def _compute_thumbnail_gray(frame_bgr: np.ndarray, size: tuple[int, int] = (64, 36)) -> np.ndarray:
    small = cv2.resize(frame_bgr, size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)


def sample_video_frames(
    video_path: Path,
    sample_interval_s: float = 0.5,
    dedup_threshold: float = 0.0,
    video_id: str | None = None,
) -> tuple[Iterator[SampledFrame], VideoMetadata]:
    """Open a video and return a lazy iterator of uniformly sampled frames.

    Uses sequential ``grab()`` for skipped frames and ``retrieve()`` only at
    target timestamps to avoid unnecessary decoding overhead and memory pressure.
    Timestamps are computed relative to the start of the original clip as
    ``frame_idx / fps`` when ``fps`` is valid, falling back to OpenCV's
    post-retrieve ``CAP_PROP_POS_MSEC / 1000.0`` otherwise.

    Raises:
        ValueError: If ``sample_interval_s`` is non-positive or ``dedup_threshold`` is negative.
        RuntimeError: If the video cannot be opened or contains no readable metadata.
    """
    if not math.isfinite(sample_interval_s) or sample_interval_s <= 0.0:
        raise ValueError(f"sample_interval_s must be positive, got {sample_interval_s}")
    if not math.isfinite(dedup_threshold) or dedup_threshold < 0.0:
        raise ValueError(f"dedup_threshold must be non-negative, got {dedup_threshold}")

    resolved_id = video_id if video_id is not None else video_path.stem

    if not video_path.exists() or not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    if video_path.stat().st_size == 0:
        raise RuntimeError(f"Video file is empty (0 bytes): {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open video with OpenCV: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps_valid = _is_valid_fps(raw_fps)
    duration_s = round(frame_count / raw_fps, 4) if (fps_valid and frame_count > 0) else 0.0

    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError(f"Invalid video dimensions ({width}x{height}) for {video_path}")

    meta = VideoMetadata(
        video_id=resolved_id,
        filename=video_path.name,
        width=width,
        height=height,
        fps=round(raw_fps, 4) if fps_valid else 0.0,
        frame_count=frame_count,
        duration_s=duration_s,
    )

    def _iter_frames() -> Iterator[SampledFrame]:
        sampled_count = 0
        skipped_dedup = 0
        prev_thumb: np.ndarray | None = None
        next_target_time_s = 0.0
        frame_idx = 0

        try:
            if fps_valid:
                # Sample frame indices closest to k * sample_interval_s without drifting.
                next_sample_idx = 0
                sample_step_k = 0
                while True:
                    grabbed = cap.grab()
                    if not grabbed:
                        break
                    if frame_idx >= next_sample_idx:
                        ok, frame_bgr = cap.retrieve()
                        if not ok or frame_bgr is None:
                            logger.warning(
                                "Failed to retrieve frame %d in video %s", frame_idx, resolved_id
                            )
                        else:
                            pos_msec_raw = float(cap.get(cv2.CAP_PROP_POS_MSEC))
                            pos_msec_s = (
                                round(pos_msec_raw / 1000.0, 4)
                                if math.isfinite(pos_msec_raw) and pos_msec_raw >= 0.0
                                else None
                            )
                            time_s = round(frame_idx / raw_fps, 4)
                            frame_diff: float | None = None
                            keep = True
                            if dedup_threshold > 0.0:
                                thumb = _compute_thumbnail_gray(frame_bgr)
                                if prev_thumb is not None:
                                    frame_diff = float(np.mean(np.abs(thumb - prev_thumb)))
                                    if frame_diff < dedup_threshold:
                                        keep = False
                                        skipped_dedup += 1
                                if keep:
                                    prev_thumb = thumb
                            if keep:
                                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                                pil_image = Image.fromarray(frame_rgb)
                                sampled_count += 1
                                yield SampledFrame(
                                    video_id=resolved_id,
                                    frame_idx=frame_idx,
                                    time_s=time_s,
                                    timestamp_source="frame_idx/fps",
                                    image=pil_image,
                                    pos_msec_s=pos_msec_s,
                                    frame_diff=round(frame_diff, 4) if frame_diff is not None else None,
                                )
                        while next_sample_idx <= frame_idx:
                            sample_step_k += 1
                            next_sample_idx = int(round(sample_step_k * sample_interval_s * raw_fps))
                    frame_idx += 1
            else:
                logger.warning(
                    "Invalid FPS (%.4f) for %s; falling back to CAP_PROP_POS_MSEC timestamps.",
                    raw_fps,
                    resolved_id,
                )
                while True:
                    ok, frame_bgr = cap.read()
                    if not ok or frame_bgr is None:
                        break
                    pos_msec_raw = float(cap.get(cv2.CAP_PROP_POS_MSEC))
                    pos_msec_s = pos_msec_raw / 1000.0 if math.isfinite(pos_msec_raw) else -1.0
                    if pos_msec_s >= next_target_time_s:
                        time_s = round(max(0.0, pos_msec_s), 4)
                        frame_diff = None
                        keep = True
                        if dedup_threshold > 0.0:
                            thumb = _compute_thumbnail_gray(frame_bgr)
                            if prev_thumb is not None:
                                frame_diff = float(np.mean(np.abs(thumb - prev_thumb)))
                                if frame_diff < dedup_threshold:
                                    keep = False
                                    skipped_dedup += 1
                            if keep:
                                prev_thumb = thumb
                        if keep:
                            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                            pil_image = Image.fromarray(frame_rgb)
                            sampled_count += 1
                            yield SampledFrame(
                                video_id=resolved_id,
                                frame_idx=frame_idx,
                                time_s=time_s,
                                timestamp_source="cap_prop_pos_msec",
                                image=pil_image,
                                pos_msec_s=time_s,
                                frame_diff=round(frame_diff, 4) if frame_diff is not None else None,
                            )
                        next_target_time_s = pos_msec_s + sample_interval_s
                    frame_idx += 1
        finally:
            cap.release()
            if meta.frame_count <= 0:
                meta.frame_count = frame_idx
            if fps_valid and meta.duration_s <= 0.0 and frame_idx > 0:
                meta.duration_s = round(frame_idx / raw_fps, 4)
            meta.status = "OK" if sampled_count > 0 else "EMPTY"
            meta.sampled_frames = sampled_count
            meta.skipped_dedup_frames = skipped_dedup

    return _iter_frames(), meta


def extract_frame_at_timestamp(video_path: Path, time_s: float, frame_idx: int | None = None) -> np.ndarray:
    """Decode a single BGR frame from ``video_path`` matching ``frame_idx`` or ``time_s``.

    Uses sequential ``grab()`` from the start of the clip to avoid OpenCV MP4
    random-seek drift and returns the exact decoded BGR frame.
    """
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open video: {video_path}")

    try:
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if frame_idx is not None and frame_idx >= 0:
            target_idx = int(frame_idx)
        elif _is_valid_fps(raw_fps):
            target_idx = max(0, int(round(time_s * raw_fps)))
        else:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, time_s) * 1000.0)
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                raise RuntimeError(f"Could not decode frame at {time_s}s from {video_path}")
            return frame_bgr

        idx = 0
        while idx < target_idx:
            if not cap.grab():
                raise RuntimeError(
                    f"Reached end of video before target frame {target_idx} in {video_path}"
                )
            idx += 1

        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            raise RuntimeError(f"Failed to decode target frame {target_idx} in {video_path}")
        return frame_bgr
    finally:
        cap.release()
