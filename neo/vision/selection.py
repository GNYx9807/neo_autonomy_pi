"""Target selection helpers: click-to-select, auto-select, and next-target cycling."""

from __future__ import annotations

import math
from typing import List, Optional

from neo.vision.detector_base import Detection


def select_at_point(detections: List[Detection], x: float, y: float) -> Optional[Detection]:
    """Return smallest-area detection containing (x, y)."""
    hits = [d for d in detections if d.x1 <= x <= d.x2 and d.y1 <= y <= d.y2]
    if not hits:
        return None
    return min(hits, key=lambda d: d.area)


def select_auto(
    detections: List[Detection],
    frame_w: int,
    frame_h: int,
    prefer: str = "center",
) -> Optional[Detection]:
    """Automatically select target closest to frame center (or largest area)."""
    if not detections:
        return None
    if prefer == "largest":
        return max(detections, key=lambda d: d.area)
    cx = frame_w * 0.5
    cy = frame_h * 0.5
    diag = max(1.0, math.hypot(frame_w, frame_h))
    return min(
        detections,
        key=lambda d: (math.hypot(d.cx - cx, d.cy - cy) / diag) - 0.15 * min(1.0, d.area / max(1.0, frame_w * frame_h * 0.25)),
    )


def select_next_target(
    detections: List[Detection],
    current_track_id: Optional[int],
) -> Optional[Detection]:
    """Cycle to the next tracked detection (used by gamepad 'next target' button)."""
    valid = sorted([d for d in detections if d.track_id >= 0], key=lambda d: d.cx)
    if not valid:
        return None
    if current_track_id is None:
        return valid[0]
    ids = [d.track_id for d in valid]
    if current_track_id not in ids:
        return valid[0]
    idx = ids.index(current_track_id)
    return valid[(idx + 1) % len(valid)]
