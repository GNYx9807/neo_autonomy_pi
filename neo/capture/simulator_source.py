"""Phase 5 Simulator: sliding crop window over a large video with configurable latency injection."""

from __future__ import annotations

from collections import deque
from pathlib import Path
import threading
import time
from typing import Deque, Optional, Tuple

import cv2
import numpy as np

from neo.actuator.base import AxisCommand
from neo.capture.frame_source import FrameData, FrameSource


class SlidingCropSimulatorSource(FrameSource):
    """Simulates drone camera pan/zoom over a large video/image with latency injection."""

    def __init__(
        self,
        media_path: Optional[str | Path] = None,
        out_w: int = 640,
        out_h: int = 360,
        latency_ms: float = 80.0,
        pan_speed_px_per_sec: float = 320.0,
        zoom_speed_per_sec: float = 0.35,
    ) -> None:
        self._media_path = Path(media_path) if media_path else None
        self._out_w = int(out_w)
        self._out_h = int(out_h)
        self._latency_sec = max(0.0, float(latency_ms) / 1000.0)
        self._pan_speed = float(pan_speed_px_per_sec)
        self._zoom_speed = float(zoom_speed_per_sec)

        self._lock = threading.Lock()
        self._cap: Optional[cv2.VideoCapture] = None
        self._static_img: Optional[np.ndarray] = None
        self._running = False
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._cmd = AxisCommand()
        self._cx = 0.0
        self._cy = 0.0
        self._zoom = 1.0
        self._seq = 0
        self._last_fresh_ts = 0.0
        self._delay_queue: Deque[Tuple[float, FrameData]] = deque()
        self._latest: Optional[FrameData] = None

    def apply_command(self, cmd: AxisCommand) -> None:
        with self._lock:
            self._cmd = cmd.clamped()

    def set_latency_ms(self, latency_ms: float) -> None:
        with self._lock:
            self._latency_sec = max(0.0, float(latency_ms) / 1000.0)

    def start(self) -> bool:
        if self._media_path is not None and self._media_path.is_file():
            ext = self._media_path.suffix.lower()
            if ext in {".jpg", ".jpeg", ".png", ".bmp"}:
                self._static_img = cv2.imread(str(self._media_path))
                if self._static_img is None:
                    return False
            else:
                self._cap = cv2.VideoCapture(str(self._media_path))
                if not self._cap.isOpened():
                    return False
        else:
            # Synthetic 1920x1080 arena with a moving bright target if no file given
            canvas = np.zeros((1080, 1920, 3), dtype=np.uint8)
            cv2.rectangle(canvas, (900, 480), (1020, 600), (0, 220, 255), -1)
            self._static_img = canvas

        self._cx = 960.0
        self._cy = 540.0
        self._zoom = 1.0
        self._stop_event.clear()
        self._running = True
        self._last_fresh_ts = time.monotonic()
        self._thread = threading.Thread(target=self._loop, name="SimSourceThread", daemon=True)
        self._thread.start()
        return True

    def _loop(self) -> None:
        period = 1.0 / 30.0
        while not self._stop_event.is_set():
            t0 = time.monotonic()
            src_frame = None
            if self._static_img is not None:
                src_frame = self._static_img
            elif self._cap is not None:
                ok, raw = self._cap.read()
                if not ok or raw is None:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, raw = self._cap.read()
                if ok:
                    src_frame = raw

            if src_frame is not None:
                sh, sw = src_frame.shape[:2]
                with self._lock:
                    cmd = self._cmd
                    lat = self._latency_sec
                    self._cx = max(self._out_w * 0.5, min(sw - self._out_w * 0.5, self._cx + (cmd.roll + cmd.yaw) * self._pan_speed * period))
                    self._cy = max(self._out_h * 0.5, min(sh - self._out_h * 0.5, self._cy - cmd.throttle * self._pan_speed * period))
                    self._zoom = max(0.5, min(2.0, self._zoom + cmd.pitch * self._zoom_speed * period))
                    vw = max(160, int(round(self._out_w / self._zoom)))
                    vh = max(90, int(round(self._out_h / self._zoom)))
                    x1 = max(0, min(sw - vw, int(round(self._cx - vw * 0.5))))
                    y1 = max(0, min(sh - vh, int(round(self._cy - vh * 0.5))))
                crop = cv2.resize(src_frame[y1 : y1 + vh, x1 : x1 + vw], (self._out_w, self._out_h))
                self._seq += 1
                fd = FrameData(frame=crop, seq=self._seq, t_arrival=t0, t_decoded=time.monotonic(), is_stale=False)
                self._delay_queue.append((t0 + lat, fd))

            now = time.monotonic()
            while self._delay_queue and self._delay_queue[0][0] <= now:
                _ready_ts, ready_fd = self._delay_queue.popleft()
                self._last_fresh_ts = now
                with self._lock:
                    self._latest = ready_fd

            remain = period - (time.monotonic() - t0)
            if remain > 0:
                self._stop_event.wait(remain)

    def stop(self) -> None:
        self._stop_event.set()
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def get_latest_frame(self) -> Tuple[bool, Optional[FrameData]]:
        with self._lock:
            if self._latest is None:
                return (False, None)
            return (True, self._latest)

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def dropped_frames(self) -> int:
        return 0

    @property
    def last_fresh_frame_ts(self) -> float:
        return self._last_fresh_ts
