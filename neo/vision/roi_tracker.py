"""Lightweight visual ROI trackers for inter-frame tracking and visual fallback."""

from __future__ import annotations

from typing import Any, Optional, Tuple

import cv2
import numpy as np


class TemplateROITracker:
    """Fast pure-OpenCV local-window matchTemplate ROI tracker."""

    def __init__(self) -> None:
        self._tmpl: Optional[np.ndarray] = None
        self._bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)

    def init(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> None:
        x, y, w, h = [int(v) for v in bbox]
        fh, fw = frame.shape[:2]
        x = max(0, min(fw - 2, x))
        y = max(0, min(fh - 2, y))
        w = max(2, min(fw - x, w))
        h = max(2, min(fh - y, h))
        self._bbox = (x, y, w, h)
        self._tmpl = frame[y : y + h, x : x + w].copy()

    def update(self, frame: np.ndarray) -> Tuple[bool, Tuple[int, int, int, int]]:
        if self._tmpl is None:
            return (False, self._bbox)
        fh, fw = frame.shape[:2]
        x, y, w, h = self._bbox
        if w <= 1 or h <= 1 or w >= fw or h >= fh:
            return (False, self._bbox)

        pad_x = max(32, w)
        pad_y = max(32, h)
        sx1 = max(0, x - pad_x)
        sy1 = max(0, y - pad_y)
        sx2 = min(fw, x + w + pad_x)
        sy2 = min(fh, y + h + pad_y)
        search = frame[sy1:sy2, sx1:sx2]
        if search.shape[0] < h or search.shape[1] < w:
            return (False, self._bbox)

        res = cv2.matchTemplate(search, self._tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val < 0.45:
            return (False, self._bbox)

        nx = sx1 + int(max_loc[0])
        ny = sy1 + int(max_loc[1])
        self._bbox = (nx, ny, w, h)
        if max_val >= 0.75:
            patch = frame[ny : ny + h, nx : nx + w]
            if patch.shape == self._tmpl.shape:
                self._tmpl = cv2.addWeighted(self._tmpl, 0.85, patch, 0.15, 0.0)
        return (True, self._bbox)


def create_roi_tracker(tracker_type: str = "template") -> Any:
    """Create a lightweight ROI tracker ('template', 'kcf', 'mosse', 'csrt')."""
    kind = str(tracker_type or "template").lower()
    legacy = getattr(cv2, "legacy", None)
    if kind == "mosse":
        if legacy is not None and hasattr(legacy, "TrackerMOSSE_create"):
            return legacy.TrackerMOSSE_create()
    elif kind == "kcf":
        if hasattr(cv2, "TrackerKCF_create"):
            return cv2.TrackerKCF_create()
        if legacy is not None and hasattr(legacy, "TrackerKCF_create"):
            return legacy.TrackerKCF_create()
    elif kind == "csrt":
        if hasattr(cv2, "TrackerCSRT_create"):
            return cv2.TrackerCSRT_create()
        if legacy is not None and hasattr(legacy, "TrackerCSRT_create"):
            return legacy.TrackerCSRT_create()
    return TemplateROITracker()
