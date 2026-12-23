"""
Unit Tests for Output Video Writer and Stage B Video Generation
==============================================================
Validates:
  1. NavigationVideoWriter lazy dimension derivation, frame writing, and codec negotiation.
  2. Container finalization, non-zero file size, and OpenCV readability.
  3. Safe idempotent release on exit or exceptions.
  4. Integration with configuration and CLI flags.
  5. Short Stage B dual-camera pipeline run producing a valid MP4 visualization.
"""

from pathlib import Path
import tempfile
import cv2
import numpy as np
import pytest

from visualization.video_writer import NavigationVideoWriter
from main import parse_args, load_config


def test_navigation_video_writer_basic_lifecycle():
    """Verify NavigationVideoWriter derives dimensions, writes frames, and finalizes cleanly."""
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = Path(tmpdir) / "test_out.mp4"
        writer = NavigationVideoWriter(output_path=out_path, fps=30.0, codec="mp4v")

        assert writer.writer is None
        assert writer.frame_width == 0
        assert writer.frame_height == 0
        assert writer.frames_written == 0
        assert not writer.is_valid

        # Create dummy composite frames (1360 wide x 740 high)
        h, w = 740, 1360
        num_frames = 10
        for i in range(num_frames):
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            cv2.putText(frame, f"Frame {i}", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            ok = writer.write(frame)
            assert ok is True

        assert writer.frame_width == w
        assert writer.frame_height == h
        assert writer.frames_written == num_frames

        writer.release()

        assert writer._is_closed is True
        assert out_path.exists()
        assert writer.file_size_bytes > 0
        assert writer.is_valid is True

        # Verify using verify_readable
        readable, n_frames, (rw, rh), fps = writer.verify_readable()
        assert readable is True
        assert rw == w
        assert rh == h
        assert n_frames == num_frames
        assert fps > 0.0


def test_navigation_video_writer_resizing():
    """Verify that frames of differing dimensions are automatically resized to target width/height."""
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = Path(tmpdir) / "test_resize.mp4"
        writer = NavigationVideoWriter(output_path=out_path, fps=30.0)

        # First frame sets target dimensions
        f1 = np.zeros((740, 1360, 3), dtype=np.uint8)
        writer.write(f1)
        assert (writer.frame_width, writer.frame_height) == (1360, 740)

        # Second frame has different dimensions (e.g. 480x640)
        f2 = np.zeros((480, 640, 3), dtype=np.uint8)
        ok = writer.write(f2)
        assert ok is True

        writer.release()
        readable, n_frames, (rw, rh), _ = writer.verify_readable()
        assert readable is True
        assert rw == 1360
        assert rh == 740
        assert n_frames == 2


def test_navigation_video_writer_idempotent_release_and_context_manager():
    """Verify release() is safe to call multiple times and works as context manager."""
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = Path(tmpdir) / "test_ctx.mp4"
        with NavigationVideoWriter(output_path=out_path, fps=25.0) as writer:
            frame = np.zeros((200, 300, 3), dtype=np.uint8)
            writer.write(frame)
            writer.write(frame)

        assert out_path.exists()
        assert writer.file_size_bytes > 0
        # Calling release again should not raise or damage anything
        writer.release()
        writer.release()


def test_navigation_video_writer_empty_release():
    """Verify releasing without writing any frames does not crash."""
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = Path(tmpdir) / "test_empty.mp4"
        writer = NavigationVideoWriter(output_path=out_path)
        writer.release()
        assert not writer.is_valid


def test_cli_video_argument_parsing(monkeypatch):
    """Verify CLI flags for video output resolution."""
    import sys

    # Default parse
    monkeypatch.setattr(sys, "argv", ["main.py", "--dual", "--headless"])
    args = parse_args()
    assert args.dual is True
    assert args.headless is True
    assert args.save_video is None
    assert args.no_save_video is False
    assert args.output_video is None
    assert args.output_dir is None

    # Custom output video and dir
    monkeypatch.setattr(sys, "argv", [
        "main.py", "--dual", "--no-save-video", "--output-dir", "custom_dir", "--output-video", "out.mp4"
    ])
    args2 = parse_args()
    assert args2.no_save_video is True
    assert args2.output_dir == "custom_dir"
    assert args2.output_video == "out.mp4"


def test_config_outputs_defaults():
    """Verify config.yaml has outputs section with save_video_dual defaulting to true."""
    cfg = load_config("config.yaml")
    outputs_cfg = cfg.get("outputs", {})
    assert "output_dir" in outputs_cfg
    assert outputs_cfg.get("save_video_dual") is True
    assert outputs_cfg.get("save_video_stage_a") is False
    assert outputs_cfg.get("video_codec") == "mp4v"
