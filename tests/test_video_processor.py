"""Unit tests for video discovery, frame extraction, timestamps, and error handling."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.video_processor import discover_videos, extract_frame_at_timestamp, sample_video_frames


def _create_synthetic_video(path: Path, fps: float = 10.0, num_frames: int = 30, size: tuple[int, int] = (160, 120)) -> None:
    """Write a deterministic synthetic AVI/MJPG video where frame color encodes frame index."""
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, fps, size)
    assert writer.isOpened(), f"Failed to initialize VideoWriter for {path}"
    w, h = size
    for idx in range(num_frames):
        # Encode frame index deterministically into the blue channel so frames are distinguishable.
        val = int(idx * 255 / max(1, num_frames - 1))
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:, :, 0] = val
        frame[:, :, 1] = (val * 2) % 255
        frame[:, :, 2] = 255 - val
        writer.write(frame)
    writer.release()


def test_discover_videos_filters_and_sorts(tmp_path: Path) -> None:
    (tmp_path / "V2.mp4").write_bytes(b"a")
    (tmp_path / "v1.avi").write_bytes(b"b")
    (tmp_path / "notes.txt").write_text("ignore", encoding="utf-8")
    (tmp_path / "subdir").mkdir()

    found = discover_videos(tmp_path)
    assert [p.name for p in found] == ["v1.avi", "V2.mp4"]


def test_sample_video_frames_timestamps_and_interval(tmp_path: Path) -> None:
    video_path = tmp_path / "sample.avi"
    _create_synthetic_video(video_path, fps=10.0, num_frames=30)  # 3.0s clip

    frame_iter, meta = sample_video_frames(video_path, sample_interval_s=0.5)
    frames = list(frame_iter)

    # Expected sample indices at 10 fps with 0.5s interval: 0, 5, 10, 15, 20, 25 -> 6 frames.
    assert [f.frame_idx for f in frames] == [0, 5, 10, 15, 20, 25]
    assert [f.time_s for f in frames] == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    assert all(f.timestamp_source == "frame_idx/fps" for f in frames)
    assert meta.status == "OK"
    assert meta.sampled_frames == 6
    assert meta.width == 160
    assert meta.height == 120
    assert meta.skipped_dedup_frames == 0


def test_dedup_threshold_skips_identical_frames(tmp_path: Path) -> None:
    video_path = tmp_path / "static.avi"
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(video_path), fourcc, 10.0, (128, 96))
    static_frame = np.full((96, 128, 3), 120, dtype=np.uint8)
    for _ in range(25):
        writer.write(static_frame)
    writer.release()

    frame_iter, meta = sample_video_frames(video_path, sample_interval_s=0.5, dedup_threshold=1.0)
    frames = list(frame_iter)

    assert len(frames) == 1
    assert frames[0].frame_idx == 0
    assert meta.skipped_dedup_frames == 4


def test_corrupt_and_empty_videos_raise_cleanly(tmp_path: Path) -> None:
    empty_video = tmp_path / "empty.mp4"
    empty_video.write_bytes(b"")
    with pytest.raises(RuntimeError, match="empty"):
        sample_video_frames(empty_video)

    corrupt_video = tmp_path / "corrupt.mp4"
    corrupt_video.write_bytes(b"not a real video file payload")
    with pytest.raises(RuntimeError):
        sample_video_frames(corrupt_video)

    missing_video = tmp_path / "missing.mp4"
    with pytest.raises(FileNotFoundError):
        sample_video_frames(missing_video)


def test_invalid_sampling_arguments_raise(tmp_path: Path) -> None:
    video_path = tmp_path / "ok.avi"
    _create_synthetic_video(video_path, fps=10.0, num_frames=10)
    with pytest.raises(ValueError):
        sample_video_frames(video_path, sample_interval_s=0.0)
    with pytest.raises(ValueError):
        sample_video_frames(video_path, sample_interval_s=-1.0)
    with pytest.raises(ValueError):
        sample_video_frames(video_path, dedup_threshold=-0.5)


def test_extract_frame_at_timestamp_returns_expected_frame(tmp_path: Path) -> None:
    video_path = tmp_path / "exact.avi"
    _create_synthetic_video(video_path, fps=10.0, num_frames=20)
    frame_bgr = extract_frame_at_timestamp(video_path, time_s=1.0, frame_idx=10)
    assert frame_bgr.shape == (120, 160, 3)
    # Blue channel should be roughly 10 * 255 / 19 ~= 134 (allowing MJPG compression tolerance).
    mean_blue = float(frame_bgr[:, :, 0].mean())
    assert abs(mean_blue - (10 * 255 / 19)) < 15.0
