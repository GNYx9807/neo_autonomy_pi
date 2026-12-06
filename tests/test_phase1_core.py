"""Phase 1 unit, golden, and Mac end-to-end demo tests."""

from __future__ import annotations

import json
from pathlib import Path
import time

import cv2
import numpy as np
import pytest

from neo.actuator import (
    AxisCommand,
    CalibrationProfile,
    RecordingActuator,
    axes_to_frame_pixels,
)
from neo.capture import VideoFileSource
from neo.config import ControlConfig, load_config
from neo.control import AutonomyState, ControlStateMachine, FlightMode, PDController
from neo.safety import HealthGuard, SafetyGuard
from neo.vision import Detection, FakeDetector, TargetTracker


def test_config_loads_and_has_no_rth():
    cfg = load_config()
    d = cfg.to_dict()
    assert cfg.scrcpy.max_size == 640
    assert cfg.vision.input_size == 320
    assert cfg.control.target_hz == 60
    assert "rth" not in json.dumps(d).lower()


def test_pd_golden_vectors():
    golden_path = Path(__file__).resolve().parent / "golden" / "pd_golden.json"
    data = json.loads(golden_path.read_text(encoding="utf-8"))

    for sc in data["scenarios"]:
        cfg = ControlConfig()
        init = sc.get("init", {})
        if "min_effective_stick" in init:
            cfg.min_effective_stick = init["min_effective_stick"]
        if "circle_ff" in init:
            cfg.circle_feedforward_yaw_gain = init["circle_ff"]
        cfg.latency_comp_enabled = False

        pd = PDController(cfg)
        pd.set_mode(sc["mode"])
        if "speed_limit" in init:
            pd.set_speed_limit(init["speed_limit"])
        if "orbit_dir" in init:
            pd.set_orbit_direction(init["orbit_dir"])
        if "orbit_speed" in init:
            pd.set_orbit_speed(init["orbit_speed"])

        fw = sc["frame_w"]
        fh = sc["frame_h"]

        for idx, step in enumerate(sc["steps"]):
            if sc["name"] == "reacquire_and_slew" and idx == 20:
                pd.sync_slew_to_zero()
                pd.begin_reacquire_ramp(0.45)
            st = step["input"]
            action = st.get("action", "compute")
            if action == "step_slew_only":
                res = pd.step_slew_only(
                    dt=st["dt"],
                    user_lx=st.get("user_lx", 0.0),
                    user_ly=st.get("user_ly", 0.0),
                    speed_scale=st.get("speed_scale", 1.0),
                )
            else:
                res = pd.compute(
                    target_cx=st["target_cx"],
                    current_area=st["current_area"],
                    target_area=st["target_area"],
                    frame_width=fw,
                    dt=st["dt"],
                    user_lx=st.get("user_lx", 0.0),
                    user_ly=st.get("user_ly", 0.0),
                    current_height=st.get("current_height"),
                    target_height=st.get("target_height"),
                    speed_scale=st.get("speed_scale", 1.0),
                    target_cy=st.get("target_cy"),
                    frame_height=fh,
                )

            assert res.post_slew_roll == pytest.approx(step["norm_roll"], abs=2e-3), f"{sc['name']}[{idx}] roll"
            assert res.post_slew_pitch == pytest.approx(step["norm_pitch"], abs=2e-3), f"{sc['name']}[{idx}] pitch"
            assert res.post_slew_yaw == pytest.approx(step["norm_yaw"], abs=2e-3), f"{sc['name']}[{idx}] yaw"
            assert res.err_x == pytest.approx(step["err_x"], abs=1e-4)
            assert res.norm_area_err == pytest.approx(step["norm_area_err"], abs=1e-4)


def test_pd_resolution_invariance_640_vs_1280():
    cfg = ControlConfig()
    cfg.latency_comp_enabled = False
    pd_1280 = PDController(cfg)
    pd_640 = PDController(cfg)

    for _ in range(15):
        r1 = pd_1280.compute(
            target_cx=820.0, current_area=18000.0, target_area=24000.0,
            frame_width=1280, dt=0.033, target_cy=420.0, frame_height=720,
        )
        r2 = pd_640.compute(
            target_cx=410.0, current_area=4500.0, target_area=6000.0,
            frame_width=640, dt=0.033, target_cy=210.0, frame_height=360,
        )
        assert r1.axes.roll == pytest.approx(r2.axes.roll, abs=1e-5)
        assert r1.axes.pitch == pytest.approx(r2.axes.pitch, abs=1e-5)
        assert r1.axes.yaw == pytest.approx(r2.axes.yaw, abs=1e-5)
        assert r1.axes.throttle == pytest.approx(r2.axes.throttle, abs=1e-5)


def test_sign_conventions_and_pixel_mapping():
    cfg = ControlConfig()
    cfg.latency_comp_enabled = False
    cfg.min_effective_stick = 0.0
    pd = PDController(cfg)

    # Target in lower-right & far away -> roll > 0, yaw > 0, pitch > 0, throttle < 0
    for _ in range(10):
        out = pd.compute(
            target_cx=500.0,
            current_area=4000.0,
            target_area=8000.0,
            frame_width=640,
            dt=0.033,
            target_cy=300.0,  # below center (180)
            frame_height=360,
        )
    assert out.axes.roll > 0.0
    assert out.axes.yaw > 0.0
    assert out.axes.pitch > 0.0
    assert out.axes.throttle < 0.0

    # Pixel mapping: positive pitch -> smaller ry (up); negative throttle -> larger ly (down)
    prof = CalibrationProfile()
    l_xy, r_xy = axes_to_frame_pixels(out.axes, prof, 640, 360)
    (lcx, lcy), (rcx, rcy) = prof.get_frame_centers(640, 360)
    assert r_xy[0] > rcx  # +roll = right
    assert r_xy[1] < rcy  # +pitch = up (smaller Y)
    assert l_xy[0] > lcx  # +yaw = right
    assert l_xy[1] > lcy  # -throttle = down (larger Y)


def test_latency_compensation_leads_moving_target():
    cfg = ControlConfig()
    cfg.latency_comp_enabled = True
    cfg.latency_comp_max_sec = 0.20
    cfg.min_effective_stick = 0.0
    pd = PDController(cfg)

    # Target currently at center (320), but moving right at 400 px/s with 0.15s frame delay
    out = pd.compute(
        target_cx=320.0,
        current_area=8000.0,
        target_area=8000.0,
        frame_width=640,
        dt=0.016,
        vel_x=400.0,
        frame_ts=10.0,
        now_ts=10.15,
    )
    assert out.latency_comp_dt_sec == pytest.approx(0.15, abs=1e-6)
    assert out.err_x > 0.0
    assert out.axes.roll > 0.0


def test_estop_latch_blocks_autonomous_until_cleared():
    act = RecordingActuator()
    assert act.send_axes(AxisCommand(roll=0.2), autonomous=True) is True
    assert act.is_touch_active is True

    act.release_all(emergency=True)
    assert act.is_estop_latched is True
    assert act.is_touch_active is False
    # Autonomous commands are rejected while latched
    assert act.send_axes(AxisCommand(roll=0.3), autonomous=True) is False
    # Manual passthrough is still allowed
    assert act.send_axes(AxisCommand(roll=0.1), autonomous=False) is True

    act.clear_estop_latch()
    assert act.is_estop_latched is False
    assert act.send_axes(AxisCommand(roll=0.2), autonomous=True) is True


def test_watchdogs_trigger_hover_and_release():
    cfg = load_config()
    det = FakeDetector(detect_bright_blobs=False)
    det.load()
    tracker = TargetTracker(cfg.vision, det)
    pd = PDController(cfg.control)
    act = RecordingActuator()
    guard = SafetyGuard(cfg)
    fsm = ControlStateMachine(cfg, pd, tracker, act, guard)

    d = Detection(track_id=1, cls_id=2, label="Arac", conf=0.9, x1=280, y1=140, x2=360, y2=220)
    tracker.select_target_at(320, 180, [d])
    tr = tracker.evaluate_detections([d], now=100.0, frame_ts=100.0)
    assert fsm.start_tracking() is True
    assert fsm.state == AutonomyState.FOLLOW

    # Normal tick
    guard.heartbeat(100.05)
    res = fsm.step(dt=0.016, now=100.05, frame_w=640, frame_h=360, track_res=tr, last_fresh_frame_ts=100.04)
    assert res.state == AutonomyState.FOLLOW
    assert res.axes_sent is not None

    # Frame freeze >= 0.50s
    guard.heartbeat(100.60)
    res2 = fsm.step(dt=0.016, now=100.60, frame_w=640, frame_h=360, track_res=tr, last_fresh_frame_ts=100.00)
    assert res2.state == AutonomyState.HOVER
    assert res2.alert is not None and res2.alert.severity == "critical"
    assert act.is_estop_latched is True
    assert act.release_calls[-1] is True


def test_health_click_validation():
    hg = HealthGuard()
    assert hg.validate_right_joystick_click(500, 270, 640, 360) is None
    assert hg.validate_right_joystick_click(100, 270, 640, 360) is not None
    assert hg.validate_left_joystick_click(160, 270, 640, 360) is None
    assert hg.validate_left_joystick_click(500, 270, 640, 360) is not None


def test_demo_video_end_to_end(tmp_path: Path):
    video_path = tmp_path / "demo.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 30.0, (640, 360))
    for i in range(20):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        cx = 280 + i * 6
        cv2.rectangle(frame, (cx - 30, 150), (cx + 30, 210), (0, 220, 255), -1)
        writer.write(frame)
    writer.release()

    src = VideoFileSource(video_path, target_fps=30.0, max_width=640)
    assert src.start() is True
    try:
        # Wait briefly for first frame
        fd = None
        for _ in range(30):
            ok, fd = src.get_latest_frame()
            if ok and fd is not None:
                break
            time.sleep(0.02)
        assert fd is not None

        cfg = load_config()
        det = FakeDetector(detect_bright_blobs=True)
        det.load()
        tracker = TargetTracker(cfg.vision, det)
        pd = PDController(cfg.control)
        act = RecordingActuator()
        guard = SafetyGuard(cfg)
        fsm = ControlStateMachine(cfg, pd, tracker, act, guard)

        tr = tracker.update(fd.frame, frame_ts=fd.t_arrival)
        assert len(tr.detections) >= 1
        chosen = tracker.select_auto_target(640, 360)
        assert chosen is not None
        assert fsm.start_tracking() is True

        for _ in range(5):
            ok, fd2 = src.get_latest_frame()
            assert ok and fd2 is not None
            now = time.monotonic()
            guard.heartbeat(now)
            tr2 = tracker.update(fd2.frame, frame_ts=fd2.t_arrival, now=now)
            step_res = fsm.step(
                dt=0.033,
                now=now,
                frame_w=640,
                frame_h=360,
                track_res=tr2,
                last_fresh_frame_ts=src.last_fresh_frame_ts,
            )
            assert step_res.state in (AutonomyState.FOLLOW, AutonomyState.COAST)
            time.sleep(0.03)

        assert len(act.sent_commands) >= 1
        fsm.stop_tracking(emergency=False)
        assert act.is_touch_active is False
    finally:
        src.stop()
