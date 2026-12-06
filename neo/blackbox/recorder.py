"""Asynchronous forensic BlackBox recorder adapted for Raspberry Pi 4B."""

from __future__ import annotations

import csv
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path
import platform
import queue
import re
import subprocess
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from neo.blackbox.report import render_flight_report_html
from neo.config import BlackBoxConfig


@dataclass
class BlackBoxSample:
    """Single telemetry sample pushed lock-free from the 60 Hz control loop."""

    timestamp_ms: int
    t_arrival_ms: float = 0.0
    t_decoded_ms: float = 0.0
    t_inference_ms: float = 0.0
    t_control_send_ms: float = 0.0
    dt_ms: float = 0.0
    frame_age_ms: float = 0.0
    vision_inf_ms: float = 0.0
    send_ms: float = 0.0
    dropped_frames: int = 0

    track_state: str = "LOST"
    target_class: str = ""
    conf: float = 0.0
    raw_bbox: Optional[Tuple[float, float, float, float]] = None
    ema_bbox: Optional[Tuple[float, float, float, float]] = None
    reject_reason: str = ""

    flight_mode: str = "FOLLOW"
    orbit_dir: int = 1
    orbit_speed: float = 0.0
    err_x: float = 0.0
    err_dist: float = 0.0
    roll_cmd: float = 0.0
    pitch_cmd: float = 0.0
    yaw_cmd: float = 0.0
    throttle_cmd: float = 0.0
    cmd_jerk: float = 0.0
    saturated_axes: str = ""

    frame_w: int = 640
    frame_h: int = 360
    frame_luma: float = 0.0
    blur_score: float = 0.0
    thermal_state: str = "NOMINAL"
    throttled_flags: str = "0x0"

    @property
    def e2e_latency_ms(self) -> float:
        if self.t_control_send_ms > self.t_arrival_ms > 0.0:
            return self.t_control_send_ms - self.t_arrival_ms
        return self.frame_age_ms


@dataclass
class _PendingIncident:
    event_type: str
    reason: str
    trigger_ts_ms: int
    post_deadline_mono: float
    pre_frames: List[Tuple[int, bytes]]
    post_frames: List[Tuple[int, bytes]] = field(default_factory=list)


class BlackBoxRecorder:
    """Asynchronous CSV + RAM ring-buffer incident recorder with SD-wear cap."""

    CSV_HEADERS = [
        "timestamp_ms", "t_arrival_ms", "t_decoded_ms", "t_inference_ms", "t_control_send_ms",
        "dt_ms", "frame_age_ms", "vision_inf_ms", "send_ms", "dropped_frames",
        "thermal_state", "throttled_flags", "frame_luma", "blur_score",
        "track_state", "target_class", "conf", "reject_reason",
        "flight_mode", "orbit_dir", "orbit_speed", "err_x", "err_dist",
        "roll_cmd", "pitch_cmd", "yaw_cmd", "throttle_cmd", "cmd_jerk", "saturated_axes",
    ]
    _TEMP_RE = re.compile(r"temp=([0-9.]+)")

    def __init__(self, config: Optional[BlackBoxConfig] = None, base_dir: Optional[Path] = None) -> None:
        self.config = config or BlackBoxConfig()
        self._base_dir = Path(base_dir) if base_dir is not None else Path.cwd()
        max_q = max(1, int(self.config.max_queue_size))
        self._queue: queue.Queue = queue.Queue(maxsize=max_q)
        self._dropped_blackbox_samples: int = 0
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._active = False

        self._session_dir: Optional[Path] = None
        self._incidents_dir: Optional[Path] = None
        self._csv_file = None
        self._csv_writer = None
        self._last_report_path: Optional[Path] = None

        pre_max = max(30, int(round(self.config.ring_pre_sec * 30)))
        self._ring_buffer: Deque[Tuple[int, bytes]] = deque(maxlen=pre_max)
        self._pending_incidents: List[_PendingIncident] = []
        self._csv_batch: List[List[Any]] = []
        self._last_flush_mono: float = 0.0
        self._last_thermal_mono: float = 0.0
        self._thermal_state: str = "NOMINAL"
        self._throttled_flags: str = "0x0"
        self._exported_incidents_count: int = 0

        self._session_start_mono: float = 0.0
        self._session_start_iso: str = ""
        self._session_meta: Dict[str, Any] = {}

        # Anomaly detector state
        self._prev_track_state: str = "LOST"
        self._low_conf_start_mono: Optional[float] = None
        self._saturation_start_mono: Optional[float] = None
        self._degraded_streak: int = 0
        self._yaw_signs: Deque[Tuple[float, int]] = deque(maxlen=64)
        self._pitch_signs: Deque[Tuple[float, int]] = deque(maxlen=64)
        self._incident_cooldowns: Dict[str, float] = {}

        # Report summary accumulators
        self._sample_count: int = 0
        self._err_x_samples: List[float] = []
        self._e2e_lat_samples: List[float] = []
        self._jerk_samples: List[float] = []
        self._target_loss_count: int = 0
        self._saturation_frames: int = 0
        self._thermal_history: List[str] = []
        self._throttle_events: List[str] = []
        self._incident_log: List[Dict[str, Any]] = []
        self.bookmark_count: int = 0

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def dropped_blackbox_samples(self) -> int:
        return self._dropped_blackbox_samples

    @property
    def last_report_path(self) -> Optional[Path]:
        return self._last_report_path

    def start_session(self, session_meta: Optional[Dict[str, Any]] = None) -> Optional[Path]:
        if not self.config.enabled or self._active:
            return self._session_dir

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        logs_root = self._base_dir / self.config.logs_dir
        session_dir = logs_root / f"flight_{stamp}"
        suffix = 1
        while session_dir.exists():
            session_dir = logs_root / f"flight_{stamp}_{suffix}"
            suffix += 1
        incidents_dir = session_dir / "incidents"
        incidents_dir.mkdir(parents=True, exist_ok=True)

        self._session_dir = session_dir
        self._incidents_dir = incidents_dir
        self._csv_file = open(session_dir / "telemetry.csv", "w", newline="", encoding="utf-8")
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow(self.CSV_HEADERS)
        self._csv_file.flush()

        self._session_start_mono = time.monotonic()
        self._session_start_iso = datetime.now().isoformat(timespec="seconds")
        self._session_meta = dict(session_meta or {})
        self._session_meta.setdefault("started_at", self._session_start_iso)
        self._session_meta.setdefault("platform", platform.system())
        (session_dir / "session_meta.json").write_text(
            json.dumps(self._session_meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        self._queue = queue.Queue(maxsize=max(1, int(self.config.max_queue_size)))
        self._dropped_blackbox_samples = 0
        self._ring_buffer.clear()
        self._pending_incidents.clear()
        self._csv_batch.clear()
        self._incident_cooldowns.clear()
        self._exported_incidents_count = 0
        self._prev_track_state = "LOST"
        self._low_conf_start_mono = None
        self._saturation_start_mono = None
        self._degraded_streak = 0
        self._yaw_signs.clear()
        self._pitch_signs.clear()

        self._sample_count = 0
        self._err_x_samples.clear()
        self._e2e_lat_samples.clear()
        self._jerk_samples.clear()
        self._target_loss_count = 0
        self._saturation_frames = 0
        self._thermal_history.clear()
        self._throttle_events.clear()
        self._incident_log.clear()
        self.bookmark_count = 0

        self._last_flush_mono = time.monotonic()
        self._last_thermal_mono = 0.0
        self._stop_event.clear()
        self._active = True
        self._thread = threading.Thread(target=self._worker_loop, name="BlackBoxWorker", daemon=True)
        self._thread.start()
        return self._session_dir

    def _enqueue_bounded(self, item: Tuple[Any, ...]) -> None:
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._dropped_blackbox_samples += 1
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(item)
            except queue.Full:
                self._dropped_blackbox_samples += 1

    def submit_sample(self, sample: BlackBoxSample, small_frame: Optional[np.ndarray] = None) -> None:
        if not self._active:
            return
        self._enqueue_bounded(("sample", sample, small_frame))

    def trigger_incident(self, event_type: str, reason: str = "") -> None:
        if not self._active:
            return
        if event_type == "MANUAL_BOOKMARK":
            self.bookmark_count += 1
        self._enqueue_bounded(("incident", event_type, reason, int(time.time() * 1000)))

    def stop_session(self) -> Optional[Path]:
        if not self._active:
            return self._last_report_path
        self._active = False
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=4.0)
        self._thread = None

        for pending in list(self._pending_incidents):
            self._write_incident_to_disk(pending)
        self._pending_incidents.clear()
        self._flush_csv_batch()

        if self._csv_file is not None:
            try:
                self._csv_file.close()
            except Exception:
                pass
            self._csv_file = None
            self._csv_writer = None

        self._last_report_path = self._write_html_report()
        return self._last_report_path

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set() or not self._queue.empty():
            processed = False
            while not self._queue.empty():
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    break
                processed = True
                if item[0] == "sample":
                    self._process_sample(item[1], item[2])
                elif item[0] == "incident":
                    self._schedule_incident(item[1], item[2], item[3])

            now_mono = time.monotonic()
            if (now_mono - self._last_flush_mono) >= self.config.flush_interval_sec:
                self._flush_csv_batch()
                self._last_flush_mono = now_mono
            self._finalize_ready_incidents(now_mono)
            if not processed:
                self._stop_event.wait(0.05)

    def _poll_pi_thermal_1hz(self, now_mono: float) -> Tuple[str, str]:
        if (now_mono - self._last_thermal_mono) < 1.0:
            return (self._thermal_state, self._throttled_flags)
        self._last_thermal_mono = now_mono

        if platform.system() != "Linux":
            return (self._thermal_state, self._throttled_flags)

        try:
            t_res = subprocess.run(["vcgencmd", "measure_temp"], capture_output=True, text=True, timeout=0.3)
            if t_res.returncode == 0:
                m = self._TEMP_RE.search(t_res.stdout or "")
                if m:
                    temp_c = float(m.group(1))
                    if temp_c >= 80.0:
                        self._thermal_state = f"CRITICAL({temp_c:.1f}C)"
                    elif temp_c >= 70.0:
                        self._thermal_state = f"WARM({temp_c:.1f}C)"
                    else:
                        self._thermal_state = f"NOMINAL({temp_c:.1f}C)"
            th_res = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=0.3)
            if th_res.returncode == 0 and "=" in (th_res.stdout or ""):
                self._throttled_flags = th_res.stdout.strip().split("=", 1)[1]
                if self._throttled_flags not in ("0x0", "0") and self._throttled_flags not in self._throttle_events:
                    self._throttle_events.append(self._throttled_flags)
        except Exception:
            pass

        if self._thermal_state not in self._thermal_history:
            self._thermal_history.append(self._thermal_state)
        return (self._thermal_state, self._throttled_flags)

    def _process_sample(self, sample: BlackBoxSample, small_frame: Optional[np.ndarray]) -> None:
        now_mono = time.monotonic()
        sample.thermal_state, sample.throttled_flags = self._poll_pi_thermal_1hz(now_mono)

        if small_frame is not None and getattr(small_frame, "size", 0) > 0:
            annotated = self._draw_hud_overlay(small_frame, sample)
            ok, buf = cv2.imencode(
                ".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), int(self.config.jpeg_quality)]
            )
            if ok:
                jpeg_bytes = buf.tobytes()
                self._ring_buffer.append((sample.timestamp_ms, jpeg_bytes))
                for pending in self._pending_incidents:
                    pending.post_frames.append((sample.timestamp_ms, jpeg_bytes))

        self._sample_count += 1
        self._err_x_samples.append(sample.err_x)
        self._e2e_lat_samples.append(sample.e2e_latency_ms)
        self._jerk_samples.append(sample.cmd_jerk)
        if sample.saturated_axes:
            self._saturation_frames += 1

        self._csv_batch.append([
            sample.timestamp_ms, round(sample.t_arrival_ms, 2), round(sample.t_decoded_ms, 2),
            round(sample.t_inference_ms, 2), round(sample.t_control_send_ms, 2),
            round(sample.dt_ms, 2), round(sample.frame_age_ms, 2), round(sample.vision_inf_ms, 2),
            round(sample.send_ms, 2), sample.dropped_frames, sample.thermal_state, sample.throttled_flags,
            round(sample.frame_luma, 1), round(sample.blur_score, 1), sample.track_state,
            sample.target_class, round(sample.conf, 3), sample.reject_reason, sample.flight_mode,
            sample.orbit_dir, round(sample.orbit_speed, 3), round(sample.err_x, 4), round(sample.err_dist, 4),
            round(sample.roll_cmd, 4), round(sample.pitch_cmd, 4), round(sample.yaw_cmd, 4),
            round(sample.throttle_cmd, 4), round(sample.cmd_jerk, 4), sample.saturated_axes,
        ])
        self._evaluate_auto_incidents(sample, now_mono)

    def _draw_hud_overlay(self, frame: np.ndarray, sample: BlackBoxSample) -> np.ndarray:
        canvas = frame.copy()
        h, w = canvas.shape[:2]
        sx, sy = w / max(1.0, float(sample.frame_w)), h / max(1.0, float(sample.frame_h))
        if sample.ema_bbox is not None:
            x1, y1, x2, y2 = sample.ema_bbox
            cv2.rectangle(canvas, (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy)), (0, 220, 120), 2)
        l_cx, l_cy, r_cx, r_cy, rad = 46, h - 38, w - 46, h - 38, 22
        cv2.circle(canvas, (l_cx, l_cy), rad, (180, 180, 180), 1)
        cv2.circle(canvas, (r_cx, r_cy), rad, (180, 180, 180), 1)
        cv2.circle(canvas, (l_cx + int(sample.yaw_cmd * rad), l_cy - int(sample.throttle_cmd * rad)), 4, (0, 220, 255), -1)
        cv2.circle(canvas, (r_cx + int(sample.roll_cmd * rad), r_cy - int(sample.pitch_cmd * rad)), 4, (0, 255, 140), -1)
        cv2.putText(
            canvas,
            f"{sample.flight_mode} | {sample.track_state} | e2e:{sample.e2e_latency_ms:.0f}ms",
            (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA,
        )
        return canvas

    def _evaluate_auto_incidents(self, sample: BlackBoxSample, now_mono: float) -> None:
        if sample.track_state == "LOST" and self._prev_track_state != "LOST":
            self._target_loss_count += 1
            self._schedule_incident("TRACK_LOST", "Hedef kilidi koptu", sample.timestamp_ms, cooldown=3.0)
        self._prev_track_state = sample.track_state

        if sample.reject_reason:
            self._schedule_incident("JUMP_REJECTED", sample.reject_reason, sample.timestamp_ms, cooldown=3.0)
        if sample.cmd_jerk >= 0.45:
            self._schedule_incident("HIGH_JERK", f"Komut sicramasi: {sample.cmd_jerk:.3f}", sample.timestamp_ms, cooldown=3.0)
        if sample.frame_age_ms >= 350.0:
            self._schedule_incident("FRAME_FREEZE", f"Kare yasi: {sample.frame_age_ms:.0f} ms", sample.timestamp_ms, cooldown=5.0)
        if sample.saturated_axes:
            if self._saturation_start_mono is None:
                self._saturation_start_mono = now_mono
            elif (now_mono - self._saturation_start_mono) >= 1.0:
                self._schedule_incident("STICK_SATURATION", sample.saturated_axes, sample.timestamp_ms, cooldown=5.0)
        else:
            self._saturation_start_mono = None

        if self._check_oscillation(self._yaw_signs, sample.yaw_cmd, now_mono) or self._check_oscillation(
            self._pitch_signs, sample.pitch_cmd, now_mono
        ):
            self._schedule_incident("OSCILLATION_DETECTED", "1.5 sn icinde >=3 yon degisimi", sample.timestamp_ms, cooldown=5.0)

    @staticmethod
    def _check_oscillation(history: Deque[Tuple[float, int]], value: float, now_mono: float) -> bool:
        if abs(value) >= 0.04:
            sign = 1 if value > 0 else -1
            if not history or history[-1][1] != sign:
                history.append((now_mono, sign))
        while history and (now_mono - history[0][0]) > 3.0:
            history.popleft()
        return len(history) >= 4

    def _schedule_incident(self, event_type: str, reason: str, ts_ms: int, cooldown: float = 0.0) -> None:
        now_mono = time.monotonic()
        if cooldown > 0.0 and (now_mono - self._incident_cooldowns.get(event_type, 0.0)) < cooldown:
            return
        self._incident_cooldowns[event_type] = now_mono
        pending = _PendingIncident(
            event_type=event_type,
            reason=reason,
            trigger_ts_ms=ts_ms,
            post_deadline_mono=now_mono + self.config.ring_post_sec,
            pre_frames=list(self._ring_buffer),
        )
        self._pending_incidents.append(pending)
        self._incident_log.append({
            "event_type": event_type,
            "reason": reason,
            "timestamp_ms": ts_ms,
            "pre_frames": len(pending.pre_frames),
        })

    def _finalize_ready_incidents(self, now_mono: float) -> None:
        still = []
        for p in self._pending_incidents:
            if now_mono >= p.post_deadline_mono:
                self._write_incident_to_disk(p)
            else:
                still.append(p)
        self._pending_incidents = still

    def _write_incident_to_disk(self, pending: _PendingIncident) -> None:
        if self._incidents_dir is None:
            return
        # Cap total JPEG incident exports per session to protect SD card longevity
        if self._exported_incidents_count >= int(self.config.max_incident_exports):
            return
        self._exported_incidents_count += 1
        dt_str = datetime.fromtimestamp(pending.trigger_ts_ms / 1000.0).strftime("%H%M%S_%f")[:-3]
        folder = self._incidents_dir / f"{dt_str}_{pending.event_type}"
        folder.mkdir(parents=True, exist_ok=True)
        all_frames = pending.pre_frames + pending.post_frames
        for idx, (_fts, jb) in enumerate(all_frames):
            (folder / f"frame_{idx:04d}.jpg").write_bytes(jb)
        (folder / "incident.json").write_text(
            json.dumps({"event_type": pending.event_type, "reason": pending.reason, "total_frames": len(all_frames)}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _flush_csv_batch(self) -> None:
        if self._csv_writer is None or self._csv_file is None or not self._csv_batch:
            return
        self._csv_writer.writerows(self._csv_batch)
        self._csv_file.flush()
        self._csv_batch.clear()

    def _write_html_report(self) -> Optional[Path]:
        if self._session_dir is None:
            return None
        html_str = render_flight_report_html(
            session_name=self._session_dir.name,
            started_at=self._session_start_iso,
            duration_sec=max(0.0, time.monotonic() - self._session_start_mono),
            sample_count=self._sample_count,
            profile=str(self._session_meta.get("profile", "BALANCED")),
            err_x_samples=self._err_x_samples,
            e2e_latency_ms=self._e2e_lat_samples,
            jerk_samples=self._jerk_samples,
            target_loss_count=self._target_loss_count,
            saturation_frames=self._saturation_frames,
            thermal_history=self._thermal_history,
            throttle_events=self._throttle_events,
            incidents=self._incident_log,
            dropped_samples=self._dropped_blackbox_samples,
        )
        out_path = self._session_dir / "flight_report.html"
        out_path.write_text(html_str, encoding="utf-8")
        return out_path
