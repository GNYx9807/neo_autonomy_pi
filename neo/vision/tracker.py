"""Lightweight ByteTrack-like ID tracker + TargetTracker with Kalman, EMA, Coasting & Re-ID."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from neo.config import VisionConfig
from neo.vision.detector_base import Detection, Detector
from neo.vision.kalman import Kalman2D
from neo.vision.roi_tracker import create_roi_tracker
from neo.vision.selection import select_at_point, select_auto, select_next_target


@dataclass
class TrackResult:
    """Frame tracking output including locked/coasting target, EMA coords, and timing."""

    detections: List[Detection]
    locked_target: Optional[Detection]
    target_lost: bool
    missing_duration_sec: float
    smooth_cx: Optional[float] = None
    smooth_cy: Optional[float] = None
    smooth_area: Optional[float] = None
    smooth_height: Optional[float] = None
    is_coasting: bool = False
    reacquired: bool = False
    track_state: str = "LOST"  # LOCKED | VISUAL_FALLBACK | KALMAN_COAST | LOST
    yolo_conf: float = 0.0
    hsv_score: float = 0.0
    iou_score: float = 0.0
    raw_bbox: Optional[Tuple[float, float, float, float]] = None
    ema_bbox: Optional[Tuple[float, float, float, float]] = None
    kalman_pred: Optional[Tuple[float, float]] = None
    target_vel_x: float = 0.0
    target_vel_y: float = 0.0
    bbox_aspect_ratio: float = 0.0
    reject_reason: str = ""
    frame_luma: float = 0.0
    blur_score: float = 0.0
    dynamic_conf_thresh: float = 0.25
    frame_ts: float = 0.0
    inference_ms: float = 0.0
    seq: int = 0
    ego_motion_px: float = 0.0
    coast_taper: float = 0.0


def _compute_iou(
    box_a: Tuple[float, float, float, float],
    box_b: Tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter)


class _TrackSlot:
    def __init__(self, track_id: int, det: Detection, ts: float) -> None:
        self.track_id = track_id
        self.det = replace(det, track_id=track_id)
        self.last_ts = ts
        self.missed = 0


class SimpleByteTracker:
    """Two-stage (high/low conf) IoU + center-distance multi-object ID associator."""

    def __init__(
        self,
        high_conf: float = 0.25,
        iou_thresh: float = 0.25,
        max_lost_sec: float = 1.5,
    ) -> None:
        self._high_conf = high_conf
        self._iou_thresh = iou_thresh
        self._max_lost_sec = float(max_lost_sec)
        self._next_id = 1
        self._tracks: Dict[int, _TrackSlot] = {}

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def update(self, detections: List[Detection], now: float) -> List[Detection]:
        if not detections:
            to_del = []
            for tid, slot in self._tracks.items():
                slot.missed += 1
                if (now - slot.last_ts) > self._max_lost_sec:
                    to_del.append(tid)
            for tid in to_del:
                del self._tracks[tid]
            return []

        high = [d for d in detections if d.conf >= self._high_conf]
        low = [d for d in detections if d.conf < self._high_conf]

        matched_tids = set()
        out: List[Detection] = []

        def _match(pool: List[Detection], min_iou: float) -> List[Detection]:
            unmatched: List[Detection] = []
            for det in pool:
                if det.track_id >= 0 and det.track_id in self._tracks and det.track_id not in matched_tids:
                    slot = self._tracks[det.track_id]
                    slot.det = replace(det, track_id=det.track_id)
                    slot.last_ts = now
                    slot.missed = 0
                    matched_tids.add(det.track_id)
                    out.append(slot.det)
                    continue

                best_tid = -1
                best_iou = min_iou
                det_box = (det.x1, det.y1, det.x2, det.y2)
                for tid, slot in self._tracks.items():
                    if tid in matched_tids:
                        continue
                    sbox = (slot.det.x1, slot.det.y1, slot.det.x2, slot.det.y2)
                    iou = _compute_iou(det_box, sbox)
                    if iou >= best_iou:
                        best_iou = iou
                        best_tid = tid
                if best_tid >= 0:
                    slot = self._tracks[best_tid]
                    slot.det = replace(det, track_id=best_tid)
                    slot.last_ts = now
                    slot.missed = 0
                    matched_tids.add(best_tid)
                    out.append(slot.det)
                else:
                    unmatched.append(det)
            return unmatched

        unmatched_high = _match(high, self._iou_thresh)
        _ = _match(low, max(0.15, self._iou_thresh * 0.7))

        for det in unmatched_high:
            tid = det.track_id if det.track_id >= 0 and det.track_id not in self._tracks else self._next_id
            if tid >= self._next_id:
                self._next_id = tid + 1
            else:
                self._next_id += 1
            assigned = replace(det, track_id=tid)
            self._tracks[tid] = _TrackSlot(tid, assigned, now)
            matched_tids.add(tid)
            out.append(assigned)

        to_del = []
        for tid, slot in self._tracks.items():
            if tid not in matched_tids:
                slot.missed += 1
                if (now - slot.last_ts) > self._max_lost_sec:
                    to_del.append(tid)
        for tid in to_del:
            del self._tracks[tid]

        return out


class TargetTracker:
    """Single-target lock, Kalman2D, EMA, 1.2s coasting, HSV Re-ID, and inter-frame ROI tracking."""

    _ROI_TRACK_ID = 9999
    _COMPAT_CLASS_GROUPS = (
        {2, 5, 7},  # car, bus, truck
        {1, 3},     # bicycle, motorcycle
    )

    def __init__(
        self,
        config: Optional[VisionConfig] = None,
        detector: Optional[Detector] = None,
    ) -> None:
        self.config = config or VisionConfig()
        self.detector = detector
        self._lock = threading.RLock()
        self._byte = SimpleByteTracker(high_conf=self.config.conf_threshold)

        self.locked_track_id: Optional[int] = None
        self.target_area: Optional[float] = None
        self.base_target_area: Optional[float] = None
        self.target_height: Optional[float] = None
        self.base_target_height: Optional[float] = None
        self.target_class_id: Optional[int] = None
        self._last_seen_ts: Optional[float] = None
        self._last_detections: List[Detection] = []
        self._last_box_w: float = 80.0
        self._last_frame: Optional[np.ndarray] = None
        self._last_frame_w: int = 640
        self._last_frame_h: int = 360

        self._roi_mode: bool = False
        self._roi_tracker = None

        self._kalman = Kalman2D()
        self._target_hist: Optional[np.ndarray] = None
        self._hybrid_tracker = None
        self._visual_fallback_start_ts: Optional[float] = None
        self._last_hybrid_init_ts: float = 0.0
        self._yaw_search_active: bool = False
        self._in_kalman_coast: bool = False

        self._current_frame_luma: float = 120.0
        self._current_blur_score: float = 100.0
        self._current_conf_thresh: float = float(self.config.conf_threshold)
        self._seq_counter: int = 0
        self._ego_motion_px: float = 0.0

        self.alpha_pos: float = self.config.ema_alpha_pos
        self.alpha_area: float = self.config.ema_alpha_area
        self._smooth_cx: Optional[float] = None
        self._smooth_cy: Optional[float] = None
        self._smooth_area: Optional[float] = None
        self._smooth_height: Optional[float] = None
        self._vel_x: float = 0.0
        self._vel_y: float = 0.0

    def set_ema_alphas(self, alpha_pos: float, alpha_area: float) -> None:
        with self._lock:
            self.alpha_pos = max(0.02, min(1.0, float(alpha_pos)))
            self.alpha_area = max(0.02, min(1.0, float(alpha_area)))

    def set_relative_distance_offset(self, offset: int) -> None:
        with self._lock:
            if self.base_target_area is None or self.base_target_area <= 0.0:
                return
            clamped = max(-50, min(50, int(offset)))
            scale = 2.0 ** (clamped / 50.0)
            self.target_area = self.base_target_area * scale
            if self.base_target_height is not None and self.base_target_height > 0.0:
                self.target_height = self.base_target_height * math.sqrt(scale)

    def set_yaw_search_active(self, active: bool) -> None:
        with self._lock:
            self._yaw_search_active = bool(active)

    def set_ego_motion_px(self, px: float) -> None:
        with self._lock:
            self._ego_motion_px = float(px) if math.isfinite(float(px)) else 0.0

    def clear_target(self) -> None:
        with self._lock:
            self.locked_track_id = None
            self.target_area = None
            self.base_target_area = None
            self.target_height = None
            self.base_target_height = None
            self.target_class_id = None
            self._last_seen_ts = None
            self._smooth_cx = None
            self._smooth_cy = None
            self._smooth_area = None
            self._smooth_height = None
            self._vel_x = 0.0
            self._vel_y = 0.0
            self._roi_mode = False
            self._roi_tracker = None
            self._kalman.reset()
            self._target_hist = None
            self._hybrid_tracker = None
            self._visual_fallback_start_ts = None
            self._last_hybrid_init_ts = 0.0
            self._in_kalman_coast = False
            self._yaw_search_active = False

    def select_target_at(
        self, x: float, y: float, detections: Optional[List[Detection]] = None
    ) -> Optional[Detection]:
        with self._lock:
            candidates = detections if detections is not None else list(self._last_detections)
            chosen = select_at_point(candidates, x, y)
            if chosen is None:
                return None
            self._lock_detection(chosen)
            return chosen

    def select_auto_target(
        self, frame_w: int, frame_h: int, prefer: str = "center"
    ) -> Optional[Detection]:
        with self._lock:
            chosen = select_auto(self._last_detections, frame_w, frame_h, prefer=prefer)
            if chosen is None:
                return None
            self._lock_detection(chosen)
            return chosen

    def select_next(self) -> Optional[Detection]:
        with self._lock:
            chosen = select_next_target(self._last_detections, self.locked_track_id)
            if chosen is None:
                return None
            self._lock_detection(chosen)
            return chosen

    def select_roi(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        detections: Optional[List[Detection]] = None,
        frame: Optional[np.ndarray] = None,
    ) -> Optional[Detection]:
        rx1, rx2 = min(x1, x2), max(x1, x2)
        ry1, ry2 = min(y1, y2), max(y1, y2)
        rw, rh = rx2 - rx1, ry2 - ry1
        roi_area = rw * rh
        if rw < 20.0 or rh < 20.0 or roi_area <= 0.0:
            return None

        with self._lock:
            candidates = detections if detections is not None else list(self._last_detections)
            best_det: Optional[Detection] = None
            best_overlap = 0.50
            for det in candidates:
                ix1, iy1 = max(rx1, det.x1), max(ry1, det.y1)
                ix2, iy2 = min(rx2, det.x2), min(ry2, det.y2)
                if ix2 <= ix1 or iy2 <= iy1:
                    continue
                inter = (ix2 - ix1) * (iy2 - iy1)
                overlap = max(inter / roi_area, inter / max(1.0, det.area))
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_det = det

            if best_det is not None:
                self._lock_detection(best_det, frame=frame)
                return best_det

            src_frame = frame if frame is not None else self._last_frame
            if src_frame is None:
                return None
            tracker = create_roi_tracker(self.config.roi_tracker_type)
            fh, fw = src_frame.shape[:2]
            bx = max(0, min(fw - 2, int(round(rx1))))
            by = max(0, min(fh - 2, int(round(ry1))))
            bw = max(2, min(fw - bx, int(round(rw))))
            bh = max(2, min(fh - by, int(round(rh))))
            tracker.init(src_frame, (bx, by, bw, bh))
            self._roi_tracker = tracker
            self._roi_mode = True
            det = Detection(
                track_id=self._ROI_TRACK_ID,
                cls_id=-1,
                label="ROI",
                conf=1.0,
                x1=float(bx),
                y1=float(by),
                x2=float(bx + bw),
                y2=float(by + bh),
            )
            self._lock_detection(det, frame=src_frame, is_roi=True)
            return det

    def _lock_detection(
        self,
        chosen: Detection,
        frame: Optional[np.ndarray] = None,
        is_roi: bool = False,
    ) -> None:
        if not is_roi:
            self._roi_mode = False
            self._roi_tracker = None
        self.locked_track_id = chosen.track_id
        self.base_target_area = chosen.area
        self.target_area = chosen.area
        self.base_target_height = chosen.height
        self.target_height = chosen.height
        self.target_class_id = chosen.cls_id if chosen.cls_id >= 0 else None
        self._last_box_w = max(20.0, chosen.width)
        self._smooth_cx = chosen.cx
        self._smooth_cy = chosen.cy
        self._smooth_area = chosen.area
        self._smooth_height = chosen.height
        self._vel_x = 0.0
        self._vel_y = 0.0
        self._last_seen_ts = time.monotonic()
        self._visual_fallback_start_ts = None
        self._in_kalman_coast = False
        self._kalman.init_state(chosen.cx, chosen.cy)
        src = frame if frame is not None else self._last_frame
        self._target_hist = self._extract_hsv_hist(src, chosen.x1, chosen.y1, chosen.x2, chosen.y2)
        if not is_roi:
            self._init_hybrid_tracker(src, chosen, now=self._last_seen_ts)

    def _is_class_compatible(self, cls_id: int) -> bool:
        if self.target_class_id is None or self.target_class_id < 0:
            return True
        if cls_id == self.target_class_id:
            return True
        return any(
            self.target_class_id in grp and cls_id in grp
            for grp in self._COMPAT_CLASS_GROUPS
        )

    @staticmethod
    def _is_bgr_frame(frame: Optional[np.ndarray]) -> bool:
        shape = getattr(frame, "shape", None)
        return shape is not None and len(shape) == 3 and shape[0] >= 8 and shape[1] >= 8

    @staticmethod
    def _extract_hsv_hist(
        frame: Optional[np.ndarray], x1: float, y1: float, x2: float, y2: float
    ) -> Optional[np.ndarray]:
        if not TargetTracker._is_bgr_frame(frame):
            return None
        assert frame is not None
        fh, fw = frame.shape[:2]
        w = max(4.0, x2 - x1)
        h = max(4.0, y2 - y1)
        cx1 = max(0, min(fw - 2, int(round(x1 + w * 0.125))))
        cy1 = max(0, min(fh - 2, int(round(y1 + h * 0.125))))
        cx2 = max(cx1 + 2, min(fw, int(round(x2 - w * 0.125))))
        cy2 = max(cy1 + 2, min(fh, int(round(y2 - h * 0.125))))
        try:
            patch = frame[cy1:cy2, cx1:cx2]
            if patch.size == 0:
                return None
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist, 0.0, 1.0, cv2.NORM_MINMAX)
            return hist
        except Exception:
            return None

    @staticmethod
    def _compare_hsv_hist(h1: Optional[np.ndarray], h2: Optional[np.ndarray]) -> float:
        if h1 is None or h2 is None:
            return 0.0
        try:
            return float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))
        except Exception:
            return 0.0

    @staticmethod
    def _compute_luma_blur(frame: np.ndarray) -> Tuple[float, float]:
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            h, w = gray.shape[:2]
            if w > 160 or h > 90:
                small = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
            else:
                small = gray
            return (float(np.mean(small)), float(cv2.Laplacian(small, cv2.CV_64F).var()))
        except Exception:
            return (120.0, 100.0)

    def _init_hybrid_tracker(
        self, frame: Optional[np.ndarray], det: Detection, now: Optional[float] = None
    ) -> None:
        if not self._is_bgr_frame(frame):
            self._hybrid_tracker = None
            return
        assert frame is not None
        fh, fw = frame.shape[:2]
        w, h = max(8.0, det.width), max(8.0, det.height)
        bx = max(0, min(fw - 4, int(round(det.x1 + w * 0.125))))
        by = max(0, min(fh - 4, int(round(det.y1 + h * 0.125))))
        bw = max(4, min(fw - bx, int(round(w * 0.75))))
        bh = max(4, min(fh - by, int(round(h * 0.75))))
        trk = create_roi_tracker(self.config.roi_tracker_type)
        try:
            trk.init(frame, (bx, by, bw, bh))
            self._hybrid_tracker = trk
            self._last_hybrid_init_ts = time.monotonic() if now is None else now
        except Exception:
            self._hybrid_tracker = None

    def _filter_by_roi(self, dets: List[Detection], fw: int, fh: int) -> List[Detection]:
        roi = self.config.roi
        if roi is None or len(roi) != 4:
            return dets
        rx1, ry1, rx2, ry2 = roi[0] * fw, roi[1] * fh, roi[2] * fw, roi[3] * fh
        return [d for d in dets if rx1 <= d.cx <= rx2 and ry1 <= d.cy <= ry2]

    def update(
        self,
        frame: np.ndarray,
        frame_ts: Optional[float] = None,
        now: Optional[float] = None,
    ) -> TrackResult:
        """Run detector + ByteTrack-like association + TargetTracker state machine."""
        t0 = time.perf_counter()
        cur_ts = time.monotonic() if now is None else float(now)
        fts = float(frame_ts) if frame_ts is not None else cur_ts
        fh, fw = frame.shape[:2]

        with self._lock:
            self._last_frame = frame
            self._last_frame_w = fw
            self._last_frame_h = fh
            roi_active = self._roi_mode and self._roi_tracker is not None
            roi_trk = self._roi_tracker

        if roi_active and roi_trk is not None:
            luma, blur = self._compute_luma_blur(frame)
            with self._lock:
                self._current_frame_luma = luma
                self._current_blur_score = blur
            ok, bbox = roi_trk.update(frame)
            dets: List[Detection] = []
            if ok:
                bx, by, bw, bh = [float(v) for v in bbox]
                dets.append(
                    Detection(
                        track_id=self._ROI_TRACK_ID,
                        cls_id=-1,
                        label="ROI",
                        conf=1.0,
                        x1=bx,
                        y1=by,
                        x2=bx + bw,
                        y2=by + bh,
                    )
                )
            inf_ms = (time.perf_counter() - t0) * 1000.0
            return self.evaluate_detections(dets, now=cur_ts, frame_ts=fts, inference_ms=inf_ms)

        luma, blur = self._compute_luma_blur(frame)
        extreme_luma = (
            luma > self.config.luma_glare_threshold or luma < self.config.luma_shadow_threshold
        )
        with self._lock:
            self._current_frame_luma = luma
            self._current_blur_score = blur
            eff_conf = (
                float(self.config.min_conf_gated)
                if (self.locked_track_id is not None and extreme_luma)
                else float(self.config.conf_threshold)
            )
            self._current_conf_thresh = eff_conf

        raw_dets: List[Detection] = []
        if self.detector is not None and self.detector.is_ready:
            raw_dets = self.detector.detect(frame, conf_threshold=eff_conf, classes=self.config.classes)
            raw_dets = self._filter_by_roi(raw_dets, fw, fh)

        tracked_dets = self._byte.update(raw_dets, cur_ts)
        # Filter low-conf gated detections via triple check
        filtered_dets: List[Detection] = []
        with self._lock:
            pred_cx = self._kalman.cx if self._kalman.initialized else (self._smooth_cx or 0.0)
            pred_cy = self._kalman.cy if self._kalman.initialized else (self._smooth_cy or 0.0)
            for det in tracked_dets:
                if det.conf < self.config.conf_threshold:
                    if not (
                        self.locked_track_id is not None
                        and self._is_in_kalman_gate_locked(det, pred_cx, pred_cy)
                        and self._passes_low_conf_triple_check_locked(det)
                    ):
                        continue
                filtered_dets.append(det)

        inf_ms = (time.perf_counter() - t0) * 1000.0
        return self.evaluate_detections(filtered_dets, now=cur_ts, frame_ts=fts, inference_ms=inf_ms)

    def update_interframe(self, frame: np.ndarray, frame_ts: float) -> Optional[TrackResult]:
        """Lightweight >=30Hz inter-frame update using ROI tracker + Kalman between detector runs."""
        with self._lock:
            if self.locked_track_id is None or self._smooth_cx is None or self._smooth_cy is None:
                return None
            if self._hybrid_tracker is None or self._in_kalman_coast:
                return None
            try:
                ok_vis, bbox_vis = self._hybrid_tracker.update(frame)
            except Exception:
                return None
            if not ok_vis:
                return None
            bx, by, bw, bh = [float(v) for v in bbox_vis]
            fw_f, fh_f = bw / 0.75, bh / 0.75
            vx1 = bx - bw * (0.125 / 0.75)
            vy1 = by - bh * (0.125 / 0.75)
            vx2, vy2 = vx1 + fw_f, vy1 + fh_f
            cx, cy = (vx1 + vx2) * 0.5, (vy1 + vy2) * 0.5
            k_cx, k_cy = self._kalman.update(cx, cy, dt=0.033)
            ap = self.alpha_pos
            self._smooth_cx = ap * k_cx + (1.0 - ap) * self._smooth_cx
            self._smooth_cy = ap * k_cy + (1.0 - ap) * self._smooth_cy
            self._last_seen_ts = time.monotonic()
            self._seq_counter += 1
            det = Detection(
                track_id=self.locked_track_id,
                cls_id=self.target_class_id if self.target_class_id is not None else -1,
                label="ROI-Fast",
                conf=0.80,
                x1=vx1,
                y1=vy1,
                x2=vx2,
                y2=vy2,
            )
            return TrackResult(
                detections=list(self._last_detections),
                locked_target=det,
                target_lost=False,
                missing_duration_sec=0.0,
                smooth_cx=self._smooth_cx,
                smooth_cy=self._smooth_cy,
                smooth_area=self._smooth_area,
                smooth_height=self._smooth_height,
                track_state="LOCKED",
                raw_bbox=(vx1, vy1, vx2, vy2),
                ema_bbox=self._current_ema_bbox(),
                kalman_pred=(self._kalman.cx, self._kalman.cy),
                target_vel_x=self._vel_x,
                target_vel_y=self._vel_y,
                frame_ts=frame_ts,
                seq=self._seq_counter,
            )

    def _is_in_kalman_gate_locked(self, det: Detection, pred_cx: float, pred_cy: float) -> bool:
        bw = max(40.0, self._last_box_w)
        bh = max(40.0, self._smooth_height if self._smooth_height else bw)
        return abs(det.cx - pred_cx) <= (0.9 * bw) and abs(det.cy - pred_cy) <= (0.9 * bh)

    def _passes_low_conf_triple_check_locked(self, det: Detection) -> bool:
        if det.cls_id not in self.config.classes or not self._is_class_compatible(det.cls_id):
            return False
        if self._smooth_area is None or self._smooth_area <= 0.0:
            return False
        ar = det.area / self._smooth_area
        if ar < 0.45 or ar > 1.85:
            return False
        if self._smooth_height and self._last_box_w > 0.0:
            ta = self._last_box_w / max(1.0, self._smooth_height)
            ca = det.width / max(1.0, det.height)
            if abs(ca - ta) / max(1e-6, ta) > 0.35:
                return False
        cand_hist = self._extract_hsv_hist(self._last_frame, det.x1, det.y1, det.x2, det.y2)
        return self._compare_hsv_hist(self._target_hist, cand_hist) >= 0.40

    def _current_ema_bbox(self) -> Optional[Tuple[float, float, float, float]]:
        if (
            self._smooth_cx is None
            or self._smooth_cy is None
            or self._last_box_w <= 0.0
            or self._smooth_height is None
            or self._smooth_height <= 0.0
        ):
            return None
        hw, hh = self._last_box_w * 0.5, self._smooth_height * 0.5
        return (self._smooth_cx - hw, self._smooth_cy - hh, self._smooth_cx + hw, self._smooth_cy + hh)

    def _get_reid_max_sec_locked(self) -> float:
        base = float(self.config.target_lost_timeout_sec)
        return base + 1.6 if self._yaw_search_active else base

    def _try_reid_locked(
        self, detections: List[Detection], pred_cx: float, pred_cy: float
    ) -> Tuple[Optional[Detection], str, float]:
        if self._smooth_area is None or self._smooth_area <= 0.0:
            return (None, "", 0.0)

        reid_min_px = self.config.reid_min_distance_ratio * max(320, self._last_frame_w)
        max_dist = max(self._last_box_w * 1.8, reid_min_px)
        target_aspect = (
            self._last_box_w / max(1.0, self._smooth_height)
            if (self._smooth_height and self._last_box_w > 0.0)
            else None
        )
        vx = self._kalman.vx if self._kalman.initialized and abs(self._kalman.vx) > 1e-3 else self._vel_x
        vy = self._kalman.vy if self._kalman.initialized and abs(self._kalman.vy) > 1e-3 else self._vel_y
        vel_mag = math.hypot(vx, vy)
        prev_box = self._current_ema_bbox()

        scored: List[Tuple[float, Detection, float]] = []
        nearest_reason = ""
        nearest_dist = float("inf")

        for det in detections:
            if det.track_id < 0:
                continue
            dx_p, dy_p = det.cx - pred_cx, det.cy - pred_cy
            dist = math.hypot(dx_p, dy_p)
            if det.cls_id not in self.config.classes or not self._is_class_compatible(det.cls_id):
                if dist < max_dist and dist < nearest_dist:
                    nearest_dist, nearest_reason = dist, "CLASS_MISMATCH"
                continue
            ar = det.area / self._smooth_area
            if ar < 0.45 or ar > 1.85:
                if dist < max_dist and dist < nearest_dist:
                    nearest_dist, nearest_reason = dist, "AREA_JUMP"
                continue
            if target_aspect is not None:
                ca = det.width / max(1.0, det.height)
                if abs(ca - target_aspect) / max(1e-6, target_aspect) > 0.35:
                    if dist < max_dist and dist < nearest_dist:
                        nearest_dist, nearest_reason = dist, "ASPECT_MISMATCH"
                    continue

            in_win = (
                (abs(dx_p) <= max(max_dist * 2.5, 160.0) and abs(dy_p) <= max_dist * 1.25)
                if self._yaw_search_active
                else (dist <= max_dist)
            )
            if not in_win:
                if dist < nearest_dist:
                    nearest_dist, nearest_reason = dist, "DIST_JUMP"
                continue

            if vel_mag >= 30.0 and self._smooth_cx is not None and self._smooth_cy is not None:
                dx, dy = det.cx - self._smooth_cx, det.cy - self._smooth_cy
                disp = math.hypot(dx, dy)
                if disp >= 15.0 and ((dx * vx + dy * vy) / (disp * vel_mag)) < -0.25:
                    if dist < nearest_dist:
                        nearest_dist, nearest_reason = dist, "DIR_MISMATCH"
                    continue

            corr = 0.0
            if self._target_hist is not None and self._last_frame is not None:
                cand_hist = self._extract_hsv_hist(self._last_frame, det.x1, det.y1, det.x2, det.y2)
                corr = self._compare_hsv_hist(self._target_hist, cand_hist)
                if corr < 0.40:
                    if dist < nearest_dist:
                        nearest_dist, nearest_reason = dist, "HSV_MISMATCH"
                    continue
                hsv_factor = 1.5 - 0.5 * corr
            else:
                hsv_factor = 1.0

            iou_val = _compute_iou(prev_box, (det.x1, det.y1, det.x2, det.y2)) if prev_box else 0.0
            score = (dist - (0.25 * iou_val * 40.0)) * hsv_factor
            scored.append((score, det, corr))

        if not scored:
            return (None, nearest_reason, 0.0)
        scored.sort(key=lambda item: item[0])
        if len(scored) >= 2 and scored[1][0] <= max(scored[0][0] * 1.25, scored[0][0] + 20.0):
            return (None, "AMBIGUOUS_CANDIDATE", 0.0)
        return (scored[0][1], "", scored[0][2])

    def _update_visible_locked(self, target: Detection, current_ts: float, force_hybrid: bool = False) -> None:
        if self._smooth_cx is None or self._smooth_cy is None or self._smooth_area is None:
            self._smooth_cx, self._smooth_cy = target.cx, target.cy
            self._smooth_area, self._smooth_height = target.area, target.height
            self._vel_x = self._vel_y = 0.0
            self._kalman.init_state(target.cx, target.cy)
        else:
            prev_cx, prev_cy = self._smooth_cx, self._smooth_cy
            dt = max(1e-3, current_ts - self._last_seen_ts) if self._last_seen_ts is not None else 0.033
            k_cx, k_cy = self._kalman.update(target.cx, target.cy, dt=dt)
            ap = self.alpha_pos
            aa = self.alpha_area * 0.5 if self._current_blur_score < self.config.blur_low_threshold else self.alpha_area
            self._smooth_cx = ap * k_cx + (1.0 - ap) * prev_cx
            self._smooth_cy = ap * k_cy + (1.0 - ap) * prev_cy
            self._smooth_area = aa * target.area + (1.0 - aa) * self._smooth_area
            prev_h = self._smooth_height if self._smooth_height is not None else target.height
            self._smooth_height = aa * target.height + (1.0 - aa) * prev_h
            if self._last_seen_ts is not None and 0.005 <= dt <= 1.0:
                ivx = max(-1200.0, min(1200.0, (self._smooth_cx - prev_cx) / dt))
                ivy = max(-1200.0, min(1200.0, (self._smooth_cy - prev_cy) / dt))
                self._vel_x = 0.35 * ivx + 0.65 * self._vel_x
                self._vel_y = 0.35 * ivy + 0.65 * self._vel_y

        self._last_box_w = max(20.0, target.width)
        self._last_seen_ts = current_ts
        self._visual_fallback_start_ts = None
        self._in_kalman_coast = False

        if (
            target.conf >= 0.55
            and self._current_blur_score >= self.config.blur_low_threshold
            and 45.0 <= self._current_frame_luma <= 210.0
            and target.track_id != self._ROI_TRACK_ID
        ):
            new_hist = self._extract_hsv_hist(self._last_frame, target.x1, target.y1, target.x2, target.y2)
            if new_hist is not None:
                if self._target_hist is None:
                    self._target_hist = new_hist
                else:
                    blended = 0.95 * self._target_hist + 0.05 * new_hist
                    cv2.normalize(blended, blended, 0.0, 1.0, cv2.NORM_MINMAX)
                    self._target_hist = blended

        if force_hybrid or self._hybrid_tracker is None or (current_ts - self._last_hybrid_init_ts) >= 1.5:
            self._init_hybrid_tracker(self._last_frame, target, now=current_ts)

    def evaluate_detections(
        self,
        detections: List[Detection],
        now: Optional[float] = None,
        frame_ts: Optional[float] = None,
        inference_ms: float = 0.0,
    ) -> TrackResult:
        current_ts = time.monotonic() if now is None else float(now)
        fts = float(frame_ts) if frame_ts is not None else current_ts
        with self._lock:
            self._last_detections = detections
            self._seq_counter += 1
            seq_now = self._seq_counter
            ego_px = self._ego_motion_px

            if self.locked_track_id is None:
                self._in_kalman_coast = False
                return TrackResult(
                    detections=detections,
                    locked_target=None,
                    target_lost=False,
                    missing_duration_sec=0.0,
                    frame_luma=self._current_frame_luma,
                    blur_score=self._current_blur_score,
                    dynamic_conf_thresh=self._current_conf_thresh,
                    frame_ts=fts,
                    inference_ms=inference_ms,
                    seq=seq_now,
                    ego_motion_px=ego_px,
                )

            locked_target = next(
                (
                    d
                    for d in detections
                    if d.track_id >= 0
                    and d.track_id == self.locked_track_id
                    and self._is_class_compatible(d.cls_id)
                ),
                None,
            )

            if locked_target is not None:
                prev_box = self._current_ema_bbox()
                raw_box = (locked_target.x1, locked_target.y1, locked_target.x2, locked_target.y2)
                iou_val = _compute_iou(prev_box, raw_box) if prev_box is not None else 1.0
                self._update_visible_locked(locked_target, current_ts)
                return TrackResult(
                    detections=detections,
                    locked_target=locked_target,
                    target_lost=False,
                    missing_duration_sec=0.0,
                    smooth_cx=self._smooth_cx,
                    smooth_cy=self._smooth_cy,
                    smooth_area=self._smooth_area,
                    smooth_height=self._smooth_height,
                    track_state="LOCKED",
                    yolo_conf=locked_target.conf,
                    hsv_score=1.0,
                    iou_score=iou_val,
                    raw_bbox=raw_box,
                    ema_bbox=self._current_ema_bbox(),
                    kalman_pred=(self._kalman.cx, self._kalman.cy) if self._kalman.initialized else None,
                    target_vel_x=self._vel_x,
                    target_vel_y=self._vel_y,
                    bbox_aspect_ratio=locked_target.width / max(1.0, locked_target.height),
                    frame_luma=self._current_frame_luma,
                    blur_score=self._current_blur_score,
                    dynamic_conf_thresh=self._current_conf_thresh,
                    frame_ts=fts,
                    inference_ms=inference_ms,
                    seq=seq_now,
                    ego_motion_px=ego_px,
                )

            if self._last_seen_ts is None:
                self._last_seen_ts = current_ts
            missing_sec = max(0.0, current_ts - self._last_seen_ts)

            base_cx = self._smooth_cx if self._smooth_cx is not None else 0.0
            base_cy = self._smooth_cy if self._smooth_cy is not None else 0.0
            decay = math.exp(-self.config.coasting_velocity_decay * missing_sec)
            lin_cx = base_cx + (self._vel_x * missing_sec * decay)
            lin_cy = base_cy + (self._vel_y * missing_sec * decay)
            if self._kalman.initialized:
                k_cx, k_cy = self._kalman.predict(max(0.01, min(0.1, missing_sec)))
                pred_cx = 0.5 * k_cx + 0.5 * lin_cx + ego_px
                pred_cy = 0.5 * k_cy + 0.5 * lin_cy
            else:
                pred_cx, pred_cy = lin_cx + ego_px, lin_cy

            reject_reason = ""
            reid_max_sec = self._get_reid_max_sec_locked()
            if missing_sec < reid_max_sec:
                reid_match, reject_reason, reid_hsv = self._try_reid_locked(detections, pred_cx, pred_cy)
                if reid_match is not None:
                    prev_box = self._current_ema_bbox()
                    raw_box = (reid_match.x1, reid_match.y1, reid_match.x2, reid_match.y2)
                    iou_val = _compute_iou(prev_box, raw_box) if prev_box is not None else 0.0
                    self.locked_track_id = reid_match.track_id
                    self._update_visible_locked(reid_match, current_ts, force_hybrid=True)
                    return TrackResult(
                        detections=detections,
                        locked_target=reid_match,
                        target_lost=False,
                        missing_duration_sec=0.0,
                        smooth_cx=self._smooth_cx,
                        smooth_cy=self._smooth_cy,
                        smooth_area=self._smooth_area,
                        smooth_height=self._smooth_height,
                        reacquired=True,
                        track_state="LOCKED",
                        yolo_conf=reid_match.conf,
                        hsv_score=reid_hsv,
                        iou_score=iou_val,
                        raw_bbox=raw_box,
                        ema_bbox=self._current_ema_bbox(),
                        kalman_pred=(pred_cx, pred_cy),
                        target_vel_x=self._vel_x,
                        target_vel_y=self._vel_y,
                        bbox_aspect_ratio=reid_match.width / max(1.0, reid_match.height),
                        frame_luma=self._current_frame_luma,
                        blur_score=self._current_blur_score,
                        dynamic_conf_thresh=self._current_conf_thresh,
                        frame_ts=fts,
                        inference_ms=inference_ms,
                        seq=seq_now,
                        ego_motion_px=ego_px,
                    )

            if missing_sec >= reid_max_sec:
                self._in_kalman_coast = False
                return TrackResult(
                    detections=detections,
                    locked_target=None,
                    target_lost=True,
                    missing_duration_sec=missing_sec,
                    track_state="LOST",
                    kalman_pred=(pred_cx, pred_cy),
                    target_vel_x=self._vel_x,
                    target_vel_y=self._vel_y,
                    reject_reason=reject_reason,
                    frame_luma=self._current_frame_luma,
                    blur_score=self._current_blur_score,
                    dynamic_conf_thresh=self._current_conf_thresh,
                    frame_ts=fts,
                    inference_ms=inference_ms,
                    seq=seq_now,
                    ego_motion_px=ego_px,
                )

            self._in_kalman_coast = True
            coast_taper = 0.5 * (1.0 + math.cos(math.pi * (missing_sec / 0.5))) if missing_sec <= 0.5 else 0.0
            return TrackResult(
                detections=detections,
                locked_target=None,
                target_lost=False,
                missing_duration_sec=missing_sec,
                smooth_cx=pred_cx,
                smooth_cy=pred_cy,
                smooth_area=self._smooth_area,
                is_coasting=True,
                track_state="KALMAN_COAST",
                ema_bbox=self._current_ema_bbox(),
                kalman_pred=(pred_cx, pred_cy),
                target_vel_x=self._vel_x,
                target_vel_y=self._vel_y,
                reject_reason=reject_reason,
                frame_luma=self._current_frame_luma,
                blur_score=self._current_blur_score,
                dynamic_conf_thresh=self._current_conf_thresh,
                frame_ts=fts,
                inference_ms=inference_ms,
                seq=seq_now,
                ego_motion_px=ego_px,
                coast_taper=coast_taper,
            )
