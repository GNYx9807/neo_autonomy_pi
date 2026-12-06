"""FakeDetector for deterministic unit tests and Mac demo mode without weights."""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence

import cv2
import numpy as np

from neo.vision.detector_base import CLASS_NAMES, Detection, Detector


class FakeDetector(Detector):
    """Synthetic or scripted detector with zero external model dependencies."""

    def __init__(
        self,
        callback: Optional[Callable[[np.ndarray, float, Sequence[int]], List[Detection]]] = None,
        detect_bright_blobs: bool = True,
    ) -> None:
        self._callback = callback
        self._detect_bright_blobs = detect_bright_blobs
        self._ready = False
        self._scripted: Optional[List[Detection]] = None

    def set_scripted_detections(self, detections: Optional[List[Detection]]) -> None:
        self._scripted = detections

    def load(self) -> None:
        self._ready = True

    @property
    def is_ready(self) -> bool:
        return self._ready

    def detect(
        self,
        frame: np.ndarray,
        conf_threshold: float = 0.25,
        classes: Sequence[int] = (0, 2, 3, 5, 7),
    ) -> List[Detection]:
        if self._scripted is not None:
            return [
                d for d in self._scripted
                if d.conf >= conf_threshold and (not classes or d.cls_id in classes)
            ]
        if self._callback is not None:
            return self._callback(frame, conf_threshold, classes)
        if not self._detect_bright_blobs or frame is None or frame.size == 0:
            return []

        # Simple color/contour blob detector for synthetic demo videos on Mac
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (0, 80, 80), (180, 255, 255))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        fh, fw = frame.shape[:2]
        dets: List[Detection] = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w < 18 or h < 18 or (w * h) > (fw * fh * 0.7):
                continue
            cls_id = 2 if w >= h else 0
            if classes and cls_id not in classes:
                cls_id = int(classes[0])
            dets.append(
                Detection(
                    track_id=-1,
                    cls_id=cls_id,
                    label=CLASS_NAMES.get(cls_id, "Hedef"),
                    conf=0.85,
                    x1=float(x),
                    y1=float(y),
                    x2=float(x + w),
                    y2=float(y + h),
                )
            )
        return dets
