"""Detector base interface, Detection dataclass, and pure-NumPy letterbox/NMS."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import cv2
import numpy as np

CLASS_NAMES = {
    0: "Insan",
    1: "Bisiklet",
    2: "Arac",
    3: "Motosiklet",
    5: "Otobus",
    7: "Kamyon",
}


@dataclass
class Detection:
    """Single detected/tracked object bounding box in frame pixel coordinates."""

    track_id: int
    cls_id: int
    label: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) * 0.5

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) * 0.5

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height


def letterbox(
    img: np.ndarray,
    new_shape: int | Tuple[int, int] = 320,
    color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Resize and pad image to square/target shape while preserving aspect ratio.

    Returns (padded_img, scale_ratio, (pad_x, pad_y)).
    """
    h, w = img.shape[:2]
    if isinstance(new_shape, int):
        new_h, new_w = new_shape, new_shape
    else:
        new_h, new_w = int(new_shape[0]), int(new_shape[1])

    r = min(new_h / max(1, h), new_w / max(1, w))
    unpad_w = int(round(w * r))
    unpad_h = int(round(h * r))
    dw = (new_w - unpad_w) * 0.5
    dh = (new_h - unpad_h) * 0.5

    if (w, h) != (unpad_w, unpad_h):
        resized = cv2.resize(img, (unpad_w, unpad_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = img

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return padded, r, (dw, dh)


def nms_boxes(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.45,
) -> List[int]:
    """Pure-NumPy greedy Non-Maximum Suppression on [N, 4] (x1, y1, x2, y2) boxes."""
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        union = areas[i] + areas[order[1:]] - inter
        iou = np.where(union > 1e-6, inter / union, 0.0)
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    return keep


def decode_yolo_output(
    raw_output: np.ndarray,
    orig_shape: Tuple[int, int],
    ratio: float,
    pad: Tuple[float, float],
    conf_threshold: float,
    classes: Sequence[int],
    iou_threshold: float = 0.45,
) -> List[Detection]:
    """Decode YOLOv8/YOLO11 [1, 4+C, N] or [N, 4+C] output into Detection list."""
    arr = np.asarray(raw_output)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.size == 0:
        return []
    # YOLOv8/11 exports as (4+num_classes, num_boxes); transpose if needed
    if arr.shape[0] < arr.shape[1] and arr.shape[0] <= 100:
        arr = arr.T

    if arr.shape[1] < 5:
        return []

    boxes_xywh = arr[:, :4]
    cls_scores = arr[:, 4:]
    cls_ids = np.argmax(cls_scores, axis=1)
    confs = cls_scores[np.arange(len(arr)), cls_ids]

    allowed = set(int(c) for c in classes)
    mask = confs >= float(conf_threshold)
    if allowed:
        cls_mask = np.isin(cls_ids, list(allowed))
        mask = mask & cls_mask

    if not np.any(mask):
        return []

    boxes_xywh = boxes_xywh[mask]
    confs = confs[mask]
    cls_ids = cls_ids[mask]

    # xywh -> xyxy in letterboxed coords
    cx = boxes_xywh[:, 0]
    cy = boxes_xywh[:, 1]
    bw = boxes_xywh[:, 2]
    bh = boxes_xywh[:, 3]
    x1 = cx - bw * 0.5
    y1 = cy - bh * 0.5
    x2 = cx + bw * 0.5
    y2 = cy + bh * 0.5

    pad_x, pad_y = pad
    inv_r = 1.0 / max(1e-6, ratio)
    orig_h, orig_w = orig_shape
    x1 = np.clip((x1 - pad_x) * inv_r, 0.0, float(orig_w))
    y1 = np.clip((y1 - pad_y) * inv_r, 0.0, float(orig_h))
    x2 = np.clip((x2 - pad_x) * inv_r, 0.0, float(orig_w))
    y2 = np.clip((y2 - pad_y) * inv_r, 0.0, float(orig_h))

    xyxy = np.stack([x1, y1, x2, y2], axis=1)
    keep = nms_boxes(xyxy, confs, iou_threshold=iou_threshold)

    out: List[Detection] = []
    for idx in keep:
        cid = int(cls_ids[idx])
        out.append(
            Detection(
                track_id=-1,
                cls_id=cid,
                label=CLASS_NAMES.get(cid, "Arac"),
                conf=float(confs[idx]),
                x1=float(xyxy[idx, 0]),
                y1=float(xyxy[idx, 1]),
                x2=float(xyxy[idx, 2]),
                y2=float(xyxy[idx, 3]),
            )
        )
    return out


class Detector(ABC):
    """Abstract object detector interface."""

    @abstractmethod
    def load(self) -> None:
        """Load model weights into memory."""

    @abstractmethod
    def detect(
        self,
        frame: np.ndarray,
        conf_threshold: float = 0.25,
        classes: Sequence[int] = (0, 2, 3, 5, 7),
    ) -> List[Detection]:
        """Run object detection on a BGR frame."""

    @property
    @abstractmethod
    def is_ready(self) -> bool:
        """Return True if detector is loaded and ready."""
