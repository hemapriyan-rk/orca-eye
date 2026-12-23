"""
ORCA EYE — Output Video Writer
==============================
Saves the complete, rendered navigation visualization composite as an MP4 video.

Features:
  - Lazy initialization on first frame: derives exact output dimensions (WxH)
    directly from the actual rendered composite frames without hardcoding.
  - Robust codec negotiation: defaults to 'mp4v', with automatic fallbacks
    ('avc1', 'XVID', 'MJPG') if platform encoder fails.
  - Exception-safe lifecycle: reliably finalizes and releases the video container
    even during interrupts or runtime errors.
  - File verification: validates that the resulting MP4 exists, has non-zero size,
    and is readable by OpenCV VideoCapture.
"""

import logging
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class NavigationVideoWriter:
    """
    Manages writing rendered ORCA-EYE visualization frames to an MP4 video file.
    """

    def __init__(
        self,
        output_path: Union[str, Path],
        fps: float = 30.0,
        codec: str = "mp4v",
    ) -> None:
        self.output_path = Path(output_path).resolve()
        self.fps = float(fps) if fps and fps > 0 else 30.0
        self.codec = codec
        self.writer: Optional[cv2.VideoWriter] = None
        self.frame_width: int = 0
        self.frame_height: int = 0
        self.frames_written: int = 0
        self._is_closed: bool = False

    def write(self, frame: np.ndarray) -> bool:
        """
        Write a single rendered BGR composite frame to the video container.
        Derives output dimensions on the first frame written.
        """
        if frame is None or self._is_closed:
            return False

        h, w = frame.shape[:2]
        if self.writer is None:
            self._init_writer(w, h)

        if not self.writer or not self.writer.isOpened():
            return False

        if w != self.frame_width or h != self.frame_height:
            frame = cv2.resize(frame, (self.frame_width, self.frame_height), interpolation=cv2.INTER_LINEAR)

        self.writer.write(frame)
        self.frames_written += 1
        return True

    def _init_writer(self, width: int, height: int) -> None:
        """Initialize cv2.VideoWriter with target dimensions and fallback codecs."""
        self.frame_width = int(width)
        self.frame_height = int(height)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        codec_candidates = [self.codec, "mp4v", "avc1", "XVID", "MJPG"]
        # Deduplicate while preserving order
        unique_codecs = []
        for c in codec_candidates:
            if c not in unique_codecs:
                unique_codecs.append(c)

        for candidate in unique_codecs:
            try:
                fourcc = cv2.VideoWriter_fourcc(*candidate)
                writer = cv2.VideoWriter(
                    str(self.output_path),
                    fourcc,
                    self.fps,
                    (self.frame_width, self.frame_height),
                    isColor=True,
                )
                if writer.isOpened():
                    self.writer = writer
                    self.codec = candidate
                    logger.info(
                        "VideoWriter opened: %s (%dx%d @ %.1f fps, codec=%s)",
                        self.output_path, self.frame_width, self.frame_height, self.fps, self.codec
                    )
                    return
                else:
                    writer.release()
            except Exception as exc:
                logger.debug("Failed initializing codec '%s': %s", candidate, exc)

        logger.error("Failed to open cv2.VideoWriter for %s with tested codecs %s", self.output_path, unique_codecs)
        self.writer = None

    def release(self) -> None:
        """Finalize container headers and close the file."""
        if self._is_closed:
            return
        self._is_closed = True
        if self.writer is not None:
            try:
                self.writer.release()
            except Exception as exc:
                logger.warning("Error releasing VideoWriter: %s", exc)
            self.writer = None

        if self.output_path.exists():
            size = self.file_size_bytes
            logger.info(
                "Closed VideoWriter: %s (%d frames, %d bytes)",
                self.output_path, self.frames_written, size
            )
        else:
            logger.warning("VideoWriter closed but file does not exist: %s", self.output_path)

    @property
    def file_size_bytes(self) -> int:
        """Current file size on disk in bytes."""
        try:
            if self.output_path.exists():
                return self.output_path.stat().st_size
        except OSError:
            pass
        return 0

    @property
    def is_valid(self) -> bool:
        """True if the video file exists and has non-zero size with at least 1 written frame."""
        return self.output_path.exists() and self.file_size_bytes > 0 and self.frames_written > 0

    def verify_readable(self) -> Tuple[bool, int, Tuple[int, int], float]:
        """
        Diagnostic verification: attempts to open the written file using cv2.VideoCapture.
        Returns: (is_readable, frame_count, (width, height), fps)
        """
        if not self.output_path.exists():
            return False, 0, (0, 0), 0.0

        cap = cv2.VideoCapture(str(self.output_path))
        if not cap.isOpened():
            cap.release()
            return False, 0, (0, 0), 0.0

        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        cap.release()
        return True, n_frames, (w, h), fps

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
