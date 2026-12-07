"""Demo VideoFileSource (video or image, loops seamlessly at EOF)."""

from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np

from neo.capture.frame_source import (
    FrameData,
    FrameSource,
    compute_gray_64x36,
    is_frame_stale,
)

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class VideoFileSource(FrameSource):
    """Plays a local video or static image in a loop for Mac/headless testing."""

    def __init__(
        self,
        file_path: Optional[str | Path] = None,
        target_fps: float = 30.0,
        max_width: int = 640,
    ) -> None:
        self._file_path: Optional[Path] = Path(file_path) if file_path else None
        self._target_fps = max(1.0, float(target_fps))
        self._max_width = max(0, int(max_width))

        self._lock = threading.Lock()
        self._cap: Optional[cv2.VideoCapture] = None
        self._static_image: Optional[np.ndarray] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        self._latest: Optional[FrameData] = None
        self._seq: int = 0
        self._consumed_seq: int = 0
        self._dropped: int = 0
        self._prev_gray: Optional[np.ndarray] = None
        self._last_fresh_ts: float = 0.0

    def set_file(self, file_path: str | Path) -> None:
        self._file_path = Path(file_path)

    def start(self) -> bool:
        if self._file_path is None or not self._file_path.is_file():
            return False
        self.stop()

        ext = self._file_path.suffix.lower()
        if ext in _IMAGE_EXTS:
            img = cv2.imread(str(self._file_path))
            if img is None:
                return False
            self._static_image = self._maybe_resize(img)
            self._cap = None
        else:
            cap = cv2.VideoCapture(str(self._file_path))
            if not cap.isOpened():
                return False
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps and 1.0 <= fps <= 120.0:
                self._target_fps = float(fps)
            self._cap = cap
            self._static_image = None

        self._seq = 0
        self._consumed_seq = 0
        self._dropped = 0
        self._prev_gray = None
        self._last_fresh_ts = time.monotonic()
        self._stop_event.clear()
        self._running = True
        self._thread = threading.Thread(
            target=self._reader_loop, name="VideoFileSourceThread", daemon=True
        )
        self._thread.start()
        return True

    def _maybe_resize(self, frame: np.ndarray) -> np.ndarray:
        if self._max_width <= 0:
            return frame
        h, w = frame.shape[:2]
        if w <= self._max_width:
            return frame
        scale = self._max_width / float(w)
        new_h = max(2, int(round(h * scale)) & ~1)
        return cv2.resize(frame, (self._max_width, new_h), interpolation=cv2.INTER_AREA)

    def _reader_loop(self) -> None:
        period = 1.0 / self._target_fps
        while not self._stop_event.is_set():
            t0 = time.monotonic()
            frame: Optional[np.ndarray] = None
            if self._static_image is not None:
                frame = self._static_image.copy()
            elif self._cap is not None:
                ok, raw = self._cap.read()
                if not ok or raw is None:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, raw = self._cap.read()
                if ok and raw is not None:
                    frame = self._maybe_resize(raw)

            if frame is not None:
                t_dec = time.monotonic()
                gray = compute_gray_64x36(frame)
                stale = False if self._static_image is not None else is_frame_stale(self._prev_gray, gray)
                self._prev_gray = gray
                if not stale:
                    self._last_fresh_ts = t_dec
                with self._lock:
                    if self._latest is not None and self._seq > self._consumed_seq:
                        self._dropped += 1
                    self._seq += 1
                    self._latest = FrameData(
                        frame=frame,
                        seq=self._seq,
                        t_arrival=t0,
                        t_decoded=t_dec,
                        is_stale=stale,
                    )

            elapsed = time.monotonic() - t0
            remain = period - elapsed
            if remain > 0.0:
                self._stop_event.wait(remain)

    def stop(self) -> None:
        self._stop_event.set()
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._static_image = None

    def get_latest_frame(self) -> Tuple[bool, Optional[FrameData]]:
        with self._lock:
            if self._latest is None:
                return (False, None)
            self._consumed_seq = self._latest.seq
            return (True, self._latest)

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def dropped_frames(self) -> int:
        return self._dropped

    @property
    def last_fresh_frame_ts(self) -> float:
        return self._last_fresh_ts
