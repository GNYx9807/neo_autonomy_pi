"""4-process orchestrator (capture, vision, control, service) and in-process runtime."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import multiprocessing as mp
from multiprocessing import shared_memory
import os
import platform
import signal
import struct
import threading
import time
from typing import Any, Dict, Optional

import cv2
import numpy as np

from neo.actuator import (
    AxisCommand,
    CalibrationProfile,
    RecordingActuator,
    ScrcpyTouchActuator,
    TouchActuator,
    load_calibration_profile,
    save_calibration_profile_atomic,
)
from neo.blackbox import BlackBoxRecorder, BlackBoxSample
from neo.capture import FrameData, FrameSource, VideoFileSource
from neo.capture.scrcpy_session import ScrcpySession, ScrcpyStreamSource
from neo.config import NeoConfig, load_config
from neo.control import AutonomyState, ControlStateMachine, FlightMode, PDController
from neo.input import EvdevGamepad, GpioEstopButton
from neo.safety import Alert, HealthGuard, SafetyGuard
from neo.vision import FakeDetector, TargetTracker, TrackResult

# Shared memory header: seq (Q), t_arrival (d), t_decoded (d), height (I), width (I), stale (I)
_SHM_HDR_FMT = "<QddIII"
_SHM_HDR_SIZE = struct.calcsize(_SHM_HDR_FMT)


class SharedFrameBuffer:
    """Latest-frame-wins shared memory ring (single slot) with mmap fallback."""

    def __init__(self, max_w: int = 1280, max_h: int = 720, name: Optional[str] = None, create: bool = True) -> None:
        import mmap
        import tempfile

        self.max_bytes = _SHM_HDR_SIZE + (max_w * max_h * 3)
        self.shm = None
        self._mmap_file = None
        self._buf: Any = None
        try:
            if create:
                self.shm = shared_memory.SharedMemory(create=True, size=self.max_bytes, name=name)
            else:
                self.shm = shared_memory.SharedMemory(create=False, name=name)
            self._buf = self.shm.buf
        except PermissionError:
            self._mmap_file = tempfile.NamedTemporaryFile(prefix="neo_shm_", suffix=".bin")
            self._mmap_file.truncate(self.max_bytes)
            self._buf = mmap.mmap(self._mmap_file.fileno(), self.max_bytes)

        if create:
            struct.pack_into(_SHM_HDR_FMT, self._buf, 0, 0, 0.0, 0.0, 0, 0, 0)

    def write(self, fd: FrameData) -> None:
        h, w = fd.frame.shape[:2]
        nbytes = h * w * 3
        if (_SHM_HDR_SIZE + nbytes) > self.max_bytes:
            return
        self._buf[_SHM_HDR_SIZE : _SHM_HDR_SIZE + nbytes] = fd.frame.tobytes()
        struct.pack_into(
            _SHM_HDR_FMT,
            self._buf,
            0,
            int(fd.seq),
            float(fd.t_arrival),
            float(fd.t_decoded),
            int(h),
            int(w),
            1 if fd.is_stale else 0,
        )

    def read(self) -> Optional[FrameData]:
        seq, t_arr, t_dec, h, w, stale = struct.unpack_from(_SHM_HDR_FMT, self._buf, 0)
        if seq == 0 or h <= 0 or w <= 0:
            return None
        nbytes = h * w * 3
        arr = np.frombuffer(self._buf[_SHM_HDR_SIZE : _SHM_HDR_SIZE + nbytes], dtype=np.uint8).copy()
        return FrameData(
            frame=arr.reshape((h, w, 3)),
            seq=seq,
            t_arrival=t_arr,
            t_decoded=t_dec,
            is_stale=bool(stale),
        )

    def close(self, unlink: bool = False) -> None:
        if self.shm is not None:
            try:
                self.shm.close()
            except Exception:
                pass
            if unlink:
                try:
                    self.shm.unlink()
                except Exception:
                    pass
        if self._buf is not None and self.shm is None:
            try:
                self._buf.close()
            except Exception:
                pass
        if self._mmap_file is not None:
            try:
                self._mmap_file.close()
            except Exception:
                pass


def pin_control_core(core_id: int = 3) -> None:
    """Pin control process to a dedicated CPU core on Linux (skipped on macOS)."""
    if platform.system() != "Linux":
        return
    try:
        os.sched_setaffinity(0, {core_id})
    except Exception:
        pass


class NeoRuntime:
    """Coordinates capture, vision, 60 Hz control, gamepad, blackbox, and web state."""

    def __init__(
        self,
        config: Optional[NeoConfig] = None,
        *,
        demo_file: Optional[str] = None,
        sim_mode: bool = False,
    ) -> None:
        self.config = config or load_config()
        self.demo_mode = bool(demo_file) or sim_mode
        self.profile = load_calibration_profile(
            self.config.calibration.profile_path, self.config.calibration
        )

        # Actuator
        if self.demo_mode:
            self.actuator: TouchActuator = RecordingActuator()
            self.session: Optional[ScrcpySession] = None
        else:
            self.session = ScrcpySession(self.config.scrcpy)
            self.actuator = ScrcpyTouchActuator(profile=self.profile)

        # Frame source
        if sim_mode:
            from neo.capture.simulator_source import SlidingCropSimulatorSource
            self.frame_source: FrameSource = SlidingCropSimulatorSource(demo_file)
        elif demo_file:
            self.frame_source = VideoFileSource(demo_file, max_width=self.config.scrcpy.max_size)
        elif self.session is not None:
            self.frame_source = ScrcpyStreamSource(self.session)
        else:
            self.frame_source = VideoFileSource(None)

        # Detector
        if self.demo_mode or self.config.vision.engine == "fake":
            self.detector = FakeDetector(detect_bright_blobs=True)
        elif self.config.vision.engine == "ncnn":
            from neo.vision.detector_ncnn import NcnnDetector
            self.detector = NcnnDetector(self.config.vision.model_path, self.config.vision.input_size)
        else:
            from neo.vision.detector_onnx import OnnxDetector
            self.detector = OnnxDetector(self.config.vision.onnx_model_path, self.config.vision.input_size)

        self.tracker = TargetTracker(self.config.vision, self.detector)
        self.pd = PDController(self.config.control)
        self.guard = SafetyGuard(self.config)
        self.health = HealthGuard(self.config)
        self.fsm = ControlStateMachine(self.config, self.pd, self.tracker, self.actuator, self.guard)
        self.blackbox = BlackBoxRecorder(self.config.blackbox)
        self.gamepad = EvdevGamepad(self.config.input)
        self.gpio_estop = GpioEstopButton(self.config.input, on_estop=self._on_external_estop)

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_frame_data: Optional[FrameData] = None
        self._last_det_seq: int = 0
        self._last_det_ts: float = 0.0
        self._latest_track: Optional[TrackResult] = None
        self._latest_axes: AxisCommand = AxisCommand()
        self._latest_alert: Alert = Alert("ok", "Sistem Hazır", "Bekleniyor.")
        self._calibrating_side: Optional[str] = None
        self._follow_distance_offset: int = 0
        self._live_frame_source: FrameSource = self.frame_source
        self._fps = 0.0
        self._latency_ms = 0.0

    def _on_external_estop(self) -> None:
        self._latest_alert = self.fsm.emergency_stop("GPIO_ESTOP")

    def start(self) -> None:
        self.detector.load()
        started = self.frame_source.start()
        if started and self.session is not None and isinstance(self.actuator, ScrcpyTouchActuator):
            self.actuator.set_socket(self.session.control_socket)
            pl, ps = self.session.device_dimensions
            self.actuator.update_geometry(
                self.config.scrcpy.max_size,
                int(round(self.config.scrcpy.max_size * (ps / max(1, pl)))),
                phys_long=pl,
                phys_short=ps,
                screen_rotation=self.session.screen_rotation,
            )
        elif not started and not self.demo_mode:
            self._latest_alert = Alert(
                "warning", "Görüntü Bekleniyor", "scrcpy oturumu başlatılamadı; USB/ADB bağlantısını kontrol edin."
            )
        self.fsm.set_ready()
        self.gamepad.start()
        self.gpio_estop.start()
        threading.Thread(target=self._vision_loop, name="VisionThread", daemon=True).start()
        threading.Thread(target=self._control_loop, name="ControlThread", daemon=True).start()

    def stop(self) -> None:
        self._stop_event.set()
        self.fsm.emergency_stop("SHUTDOWN")
        self.blackbox.stop_session()
        self.gamepad.stop()
        self.gpio_estop.stop()
        self.frame_source.stop()
        self.actuator.close()

    def _vision_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._lock:
                fd = self._latest_frame_data
            if fd is None:
                ok, fetched = self.frame_source.get_latest_frame()
                if ok and fetched is not None:
                    fd = fetched
                    with self._lock:
                        self._latest_frame = fd.frame
                        self._latest_frame_data = fd

            if fd is not None and fd.seq != self._last_det_seq:
                now = time.monotonic()
                if (now - self._last_det_ts) >= 0.08 or self._last_det_seq == 0:
                    self._last_det_seq = fd.seq
                    self._last_det_ts = now
                    tr = self.tracker.update(fd.frame, frame_ts=fd.t_arrival)
                    with self._lock:
                        self._latest_track = tr
                        self._latency_ms = tr.inference_ms
                else:
                    self._last_det_seq = fd.seq
                    tr_fast = self.tracker.update_interframe(fd.frame, fd.t_arrival)
                    if tr_fast is not None:
                        with self._lock:
                            self._latest_track = tr_fast
            else:
                time.sleep(0.005)

    def _control_loop(self) -> None:
        pin_control_core(3)
        period = 1.0 / max(30, int(self.config.control.target_hz))
        last_t = time.perf_counter()
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            dt = max(1e-3, t0 - last_t)
            last_t = t0

            # Always pull latest frame immediately at 60 Hz for zero-lag Web MJPEG & control
            ok_f, fd_new = self.frame_source.get_latest_frame()
            if ok_f and fd_new is not None:
                with self._lock:
                    self._latest_frame = fd_new.frame
                    self._latest_frame_data = fd_new
                if isinstance(self.actuator, ScrcpyTouchActuator):
                    fh, fw = fd_new.frame.shape[:2]
                    self.actuator.update_geometry(fw, fh)

            lx, ly, _rx, _ry, _ = self.gamepad.poll()
            if self.gamepad.consume_estop_event():
                self._latest_alert = self.fsm.emergency_stop("GAMEPAD_ESTOP")
            if self.gamepad.consume_disconnect_event() and self.fsm.is_flying_autonomous:
                self._latest_alert = self.fsm.emergency_stop("GAMEPAD_DISCONNECT")
            if self.gamepad.consume_override_event() and self.fsm.is_flying_autonomous:
                self.fsm.stop_tracking(emergency=False)
                self.fsm.set_flight_mode(FlightMode.MANUAL)
                self._latest_alert = Alert("info", "MANUAL", "Kumanda müdahalesi algılandı.")
            if self.gamepad.consume_bookmark_event():
                self.blackbox.trigger_incident("MANUAL_BOOKMARK", "Gamepad")
            if self.gamepad.consume_next_target_event():
                self.tracker.select_next()

            with self._lock:
                frame = self._latest_frame
                tr = self._latest_track
            fw = frame.shape[1] if frame is not None else 640
            fh = frame.shape[0] if frame is not None else 360

            self.guard.heartbeat(time.monotonic())
            res = self.fsm.step(
                dt=dt,
                now=time.monotonic(),
                frame_w=fw,
                frame_h=fh,
                track_res=tr,
                last_fresh_frame_ts=self.frame_source.last_fresh_frame_ts,
                user_lx=lx,
                user_ly=ly,
                check_ui_heartbeat=False,
            )
            if res.axes_sent is not None:
                with self._lock:
                    self._latest_axes = res.axes_sent
            if res.alert is not None:
                with self._lock:
                    self._latest_alert = res.alert

            if self.blackbox.is_active:
                with self._lock:
                    fd_cur = self._latest_frame_data
                    axes_now = self._latest_axes
                now_mono = time.monotonic()
                t_arr_ms = (fd_cur.t_arrival * 1000.0) if fd_cur is not None else 0.0
                t_dec_ms = (fd_cur.t_decoded * 1000.0) if fd_cur is not None else 0.0
                frame_age_ms = max(0.0, (now_mono - fd_cur.t_arrival) * 1000.0) if fd_cur is not None else 0.0
                sat = ",".join(
                    k for k, v in (
                        ("roll", axes_now.roll),
                        ("pitch", axes_now.pitch),
                        ("yaw", axes_now.yaw),
                        ("throttle", axes_now.throttle),
                    )
                    if abs(v) >= 0.98
                )
                small_frame = (
                    cv2.resize(frame, (240, 135), interpolation=cv2.INTER_AREA)
                    if frame is not None
                    else None
                )
                self.blackbox.submit_sample(
                    BlackBoxSample(
                        timestamp_ms=int(time.time() * 1000),
                        t_arrival_ms=t_arr_ms,
                        t_decoded_ms=t_dec_ms,
                        t_inference_ms=tr.inference_ms if tr is not None else 0.0,
                        t_control_send_ms=now_mono * 1000.0,
                        dt_ms=dt * 1000.0,
                        frame_age_ms=frame_age_ms,
                        vision_inf_ms=tr.inference_ms if tr is not None else 0.0,
                        dropped_frames=self.frame_source.dropped_frames,
                        track_state=tr.track_state if tr is not None else "LOST",
                        target_class=tr.locked_target.label if (tr is not None and tr.locked_target is not None) else "",
                        conf=tr.yolo_conf if tr is not None else 0.0,
                        raw_bbox=tr.raw_bbox if tr is not None else None,
                        ema_bbox=tr.ema_bbox if tr is not None else None,
                        reject_reason=tr.reject_reason if tr is not None else "",
                        flight_mode=self.fsm.flight_mode.value,
                        orbit_dir=self.pd.orbit_direction,
                        orbit_speed=self.pd.orbit_speed_pct,
                        roll_cmd=axes_now.roll,
                        pitch_cmd=axes_now.pitch,
                        yaw_cmd=axes_now.yaw,
                        throttle_cmd=axes_now.throttle,
                        saturated_axes=sat,
                        frame_w=fw,
                        frame_h=fh,
                        frame_luma=tr.frame_luma if tr is not None else 0.0,
                        blur_score=tr.blur_score if tr is not None else 0.0,
                    ),
                    small_frame=small_frame,
                )

            self._fps = 1.0 / dt if self._fps == 0.0 else (0.9 * self._fps + 0.1 * (1.0 / dt))
            remain = period - (time.perf_counter() - t0)
            if remain > 0:
                time.sleep(remain)

    def get_latest_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return self._latest_frame

    def get_latest_frame_with_seq(self) -> tuple[Optional[np.ndarray], int]:
        with self._lock:
            seq = self._latest_frame_data.seq if self._latest_frame_data is not None else 0
            return (self._latest_frame, seq)

    def get_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            frame = self._latest_frame
            tr = self._latest_track
            axes = self._latest_axes
            alert = self._latest_alert
        fw = frame.shape[1] if frame is not None else 640
        fh = frame.shape[0] if frame is not None else 360
        (lcx, lcy), (rcx, rcy) = self.profile.get_frame_centers(fw, fh)
        lr, rr = self.profile.get_frame_radii(fh)
        dets = []
        if tr is not None:
            for d in tr.detections:
                dets.append({
                    "track_id": d.track_id,
                    "label": d.label,
                    "conf": round(d.conf, 2),
                    "bbox": [int(d.x1), int(d.y1), int(d.x2), int(d.y2)],
                })
        return {
            "state": self.fsm.state.value,
            "flight_mode": self.fsm.flight_mode.value,
            "flight_profile": self.fsm.flight_profile,
            "fps": round(self._fps, 1),
            "latency_ms": round(self._latency_ms, 1),
            "frame_w": fw,
            "frame_h": fh,
            "detections": dets,
            "locked_target_id": self.tracker.locked_track_id,
            "axes": {"roll": axes.roll, "pitch": axes.pitch, "yaw": axes.yaw, "throttle": axes.throttle},
            "joystick": {
                "left_center": [lcx, lcy],
                "right_center": [rcx, rcy],
                "left_radius": lr,
                "right_radius": rr,
            },
            "orbit": {"direction": self.pd.orbit_direction, "speed_pct": self.pd.orbit_speed_pct},
            "follow_distance": self._follow_distance_offset,
            "max_speed": self.fsm.max_speed_pct,
            "alert": {"severity": alert.severity, "title": alert.title, "instruction": alert.instruction},
            "keys": {
                "toggle_tracking": self.config.web.key_toggle_tracking,
                "emergency_stop": self.config.web.key_emergency_stop,
                "blackbox_bookmark": self.config.web.key_blackbox_bookmark,
            },
        }

    def submit_command(self, name: str, args: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        args = args or {}
        if name == "emergency_stop":
            self._latest_alert = self.fsm.emergency_stop("WEB_ESTOP")
            self.blackbox.stop_session()
            return {"ok": True, "reason": "ok"}
        if name == "toggle_tracking":
            if self.fsm.is_flying_autonomous:
                self.fsm.stop_tracking(emergency=False)
                self.blackbox.stop_session()
                return {"ok": True, "tracking": False}
            if self.tracker.locked_track_id is None and self._latest_frame is not None:
                self.tracker.select_auto_target(self._latest_frame.shape[1], self._latest_frame.shape[0])
            ok = self.fsm.start_tracking()
            if ok:
                self.blackbox.start_session({"profile": self.fsm.flight_profile, "mode": self.fsm.flight_mode.value})
            return {"ok": ok, "reason": "ok" if ok else "precondition_failed"}
        if name == "set_flight_mode":
            m = str(args.get("mode", "FOLLOW")).upper()
            if m in ("FOLLOW", "CIRCLE", "MANUAL"):
                self.fsm.set_flight_mode(FlightMode(m))
                return {"ok": True}
            return {"ok": False, "reason": "invalid_mode"}
        if name == "set_flight_profile":
            self.fsm.apply_profile(str(args.get("profile", "BALANCED")))
            return {"ok": True}
        if name == "set_follow_distance":
            offset = int(args.get("offset", 0))
            self._follow_distance_offset = max(-50, min(50, offset))
            self.tracker.set_relative_distance_offset(self._follow_distance_offset)
            return {"ok": True}
        if name == "set_max_speed":
            pct = self.fsm.set_max_speed_pct(int(args.get("pct", 50)))
            return {"ok": True, "pct": pct}
        if name == "set_orbit_params":
            self.pd.set_orbit_direction(int(args.get("direction", 1)))
            self.pd.set_orbit_speed(float(args.get("speed_pct", 0.25)))
            return {"ok": True}
        if name == "calibrate_side":
            self._calibrating_side = str(args.get("side", "")).upper() or None
            return {"ok": True}
        if name == "set_joystick_radius":
            r = max(10, min(500, int(args.get("radius_px", 140))))
            self.profile.left_radius_px = r
            self.profile.right_radius_px = r
            save_calibration_profile_atomic(self.config.calibration.profile_path, self.profile)
            return {"ok": True}
        if name == "canvas_click":
            fx, fy = float(args.get("fx", 0)), float(args.get("fy", 0))
            fw, fh = int(args.get("fw", 640)), int(args.get("fh", 360))
            if self._calibrating_side == "LEFT":
                al = self.health.validate_left_joystick_click(fx, fy, fw, fh)
                if al:
                    self._latest_alert = al
                    return {"ok": False, "reason": "invalid_zone"}
                self.profile.left_center_ratio = (fx / fw, fy / fh)
                self._calibrating_side = None
                save_calibration_profile_atomic(self.config.calibration.profile_path, self.profile)
                return {"ok": True}
            if self._calibrating_side == "RIGHT":
                al = self.health.validate_right_joystick_click(fx, fy, fw, fh)
                if al:
                    self._latest_alert = al
                    return {"ok": False, "reason": "invalid_zone"}
                self.profile.right_center_ratio = (fx / fw, fy / fh)
                self._calibrating_side = None
                save_calibration_profile_atomic(self.config.calibration.profile_path, self.profile)
                return {"ok": True}
            chosen = self.tracker.select_target_at(fx, fy)
            return {"ok": chosen is not None}
        if name == "blackbox_bookmark":
            self.blackbox.trigger_incident("MANUAL_BOOKMARK", "Web Arayüz (G)")
            return {"ok": True}
        if name == "demo_start":
            file_path = str(args.get("file_path", "")).strip()
            if not file_path or not os.path.isfile(file_path):
                return {"ok": False, "reason": "file_not_found"}
            self.frame_source.stop()
            src = VideoFileSource(file_path, max_width=self.config.scrcpy.max_size)
            if not src.start():
                return {"ok": False, "reason": "demo_start_failed"}
            with self._lock:
                self.frame_source = src
                self._last_det_seq = 0
                self._latest_frame = None
                self._latest_frame_data = None
            return {"ok": True}
        if name == "demo_stop":
            self.frame_source.stop()
            if self._live_frame_source is not None and self._live_frame_source is not self.frame_source:
                self._live_frame_source.start()
                with self._lock:
                    self.frame_source = self._live_frame_source
                    self._last_det_seq = 0
                    self._latest_frame = None
                    self._latest_frame_data = None
            return {"ok": True}
        return {"ok": False, "reason": "unknown_command"}

    def on_controller_connected(self) -> None:
        self._latest_alert = Alert("ok", "Kontrolcü Bağlı", "Web kontrol arayüzü aktif.")

    def on_controller_disconnected(self) -> None:
        if self.fsm.is_flying_autonomous:
            self._latest_alert = self.fsm.emergency_stop("WEB_DISCONNECT")


def main() -> None:
    parser = argparse.ArgumentParser(description="Neo Autonomy Pi Başsız Uçuş Sistemi")
    parser.add_argument("--config", default=None, help="YAML yapılandırma dosyası")
    parser.add_argument("--demo", default=None, help="Demo video/resim dosyası")
    parser.add_argument("--sim", action="store_true", help="Faz 5 kayan pencere simülatörü")
    args = parser.parse_args()

    cfg = load_config(args.config)
    runtime = NeoRuntime(cfg, demo_file=args.demo, sim_mode=args.sim)

    def _sig_handler(_signum, _frame):
        runtime.stop()
        raise SystemExit(0)

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    runtime.start()
    try:
        import uvicorn
        from neo.web.server import create_app

        app = create_app(runtime, cfg)
        uvicorn.run(app, host=cfg.web.host, port=int(cfg.web.port), log_level="warning")
    finally:
        runtime.stop()


if __name__ == "__main__":
    main()
