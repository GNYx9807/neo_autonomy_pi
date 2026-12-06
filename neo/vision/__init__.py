"""Vision package: detectors, Kalman2D, ROI tracker, selection, and TargetTracker."""

from neo.vision.detector_base import CLASS_NAMES, Detection, Detector, decode_yolo_output, letterbox, nms_boxes
from neo.vision.detector_fake import FakeDetector
from neo.vision.kalman import Kalman2D
from neo.vision.roi_tracker import TemplateROITracker, create_roi_tracker
from neo.vision.selection import select_at_point, select_auto, select_next_target
from neo.vision.tracker import SimpleByteTracker, TargetTracker, TrackResult

__all__ = [
    "CLASS_NAMES",
    "Detection",
    "Detector",
    "FakeDetector",
    "Kalman2D",
    "SimpleByteTracker",
    "TargetTracker",
    "TemplateROITracker",
    "TrackResult",
    "create_roi_tracker",
    "decode_yolo_output",
    "letterbox",
    "nms_boxes",
    "select_at_point",
    "select_auto",
    "select_next_target",
]
