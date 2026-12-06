"""FrameSource interface, timestamped FrameData, and stale-frame detector."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class FrameData:
    """Single decoded BGR frame with arrival and decode timestamps."""

    frame: np.ndarray
    seq: int
    t_arrival: float
    t_decoded: float
    is_stale: bool = False


def compute_gray_64x36(frame: np.ndarray) -> np.ndarray:
    """Downscale frame to 64x36 grayscale for cheap stale-frame comparison."""
    small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
    if small.ndim == 3:
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return small


def is_frame_stale(
    prev_gray_64x36: Optional[np.ndarray],
    curr_gray_64x36: np.ndarray,
    threshold: float = 0.05,
) -> bool:
    """Return True if mean absolute pixel difference on 64x36 gray is below threshold."""
    if prev_gray_64x36 is None:
        return False
    diff = float(np.mean(np.abs(curr_gray_64x36.astype(np.float32) - prev_gray_64x36.astype(np.float32))))
    return diff < threshold


class FrameSource(ABC):
    """Abstract video frame source ("latest frame wins")."""

    @abstractmethod
    def start(self) -> bool:
        """Start frame acquisition."""

    @abstractmethod
    def stop(self) -> None:
        """Stop frame acquisition."""

    @abstractmethod
    def get_latest_frame(self) -> Tuple[bool, Optional[FrameData]]:
        """Return (ok, FrameData) for the newest available frame."""

    @property
    @abstractmethod
    def is_running(self) -> bool:
        """Return True if the source is actively producing frames."""

    @property
    @abstractmethod
    def dropped_frames(self) -> int:
        """Return count of dropped/overwritten frames."""

    @property
    @abstractmethod
    def last_fresh_frame_ts(self) -> float:
        """Return monotonic timestamp of the last non-stale frame."""

    def close(self) -> None:
        self.stop()
