"""Phase 3, 4, 5 tests: Web UI/WS conflict lock, evdev gamepad, BlackBox+SVG report, SharedMem, Simulator."""

from __future__ import annotations

from pathlib import Path
import time

from fastapi.testclient import TestClient
import numpy as np
import pytest

from neo.actuator import AxisCommand
from neo.app import NeoRuntime, SharedFrameBuffer
from neo.blackbox import BlackBoxRecorder, BlackBoxSample
from neo.capture import FrameData
from neo.capture.simulator_source import SlidingCropSimulatorSource
from neo.config import BlackBoxConfig, load_config
from neo.input import EvdevGamepad
from neo.web import create_app


def test_web_ui_no_cdn_and_ws_conflict_lock(tmp_path: Path):
    cfg = load_config()
    cfg.web.pin_code = "1234"
    cfg.blackbox.logs_dir = str(tmp_path / "logs")
    runtime = NeoRuntime(cfg, sim_mode=True)
    runtime.start()
    try:
        app = create_app(runtime, cfg)
        client = TestClient(app)

        # 1. Index HTML has zero CDN/external links
        r = client.get("/")
        assert r.status_code == 200
        assert "cdn" not in r.text.lower()
        assert "https://" not in r.text.lower()
        assert "http://" not in r.text.lower()

        # 2. Wrong PIN rejected
        with client.websocket_connect("/ws?pin=9999") as ws_bad:
            msg = ws_bad.receive_json()
            assert msg["type"] == "auth_error"

        # 3. Conflict lock: 1st = controller, 2nd = viewer
        with client.websocket_connect("/ws?pin=1234") as ws1:
            w1 = ws1.receive_json()
            assert w1["type"] == "welcome"
            assert w1["role"] == "controller"

            with client.websocket_connect("/ws?pin=1234") as ws2:
                w2 = ws2.receive_json()
                assert w2["type"] == "welcome"
                assert w2["role"] == "viewer"

                ws2.send_json({"cmd": "set_flight_mode", "args": {"mode": "CIRCLE"}})
                ack2 = ws2.receive_json()
                while ack2["type"] == "state":
                    ack2 = ws2.receive_json()
                assert ack2["ok"] is False
                assert ack2["reason"] == "viewer_only"
    finally:
        runtime.stop()


def test_evdev_gamepad_override_estop_and_bookmark():
    gp = EvdevGamepad()
    gp.set_autonomous_active(True)
    gp.inject_state(0.0, 0.0, 0.05, 0.0, connected=True)  # inside deadzone (0.12)
    assert gp.consume_override_event() is False

    gp.inject_state(0.0, 0.0, 0.45, 0.0, connected=True)  # > deadzone -> override
    assert gp.consume_override_event() is True

    gp.inject_button(gp.config.gamepad_estop_button)
    assert gp.consume_estop_event() is True

    gp.inject_button(gp.config.gamepad_bookmark_button)
    assert gp.consume_bookmark_event() is True
    gp.inject_button(gp.config.gamepad_bookmark_button)  # debounced within 0.5s
    assert gp.consume_bookmark_event() is False

    gp.inject_state(0.0, 0.0, 0.0, 0.0, connected=False)
    assert gp.consume_disconnect_event() is True


def test_blackbox_csv_and_inline_svg_html_report(tmp_path: Path):
    bb_cfg = BlackBoxConfig(logs_dir=str(tmp_path / "logs"), ring_post_sec=0.05)
    bb = BlackBoxRecorder(bb_cfg, base_dir=tmp_path)
    sdir = bb.start_session({"profile": "CINEMATIC", "mode": "FOLLOW"})
    assert sdir is not None

    frame = np.zeros((270, 480, 3), dtype=np.uint8)
    for i in range(5):
        bb.submit_sample(
            BlackBoxSample(
                timestamp_ms=1000 + i * 33,
                t_arrival_ms=100.0 + i * 33,
                t_control_send_ms=112.0 + i * 33,
                dt_ms=33.0,
                track_state="LOCKED",
                err_x=0.05 * (i - 2),
                cmd_jerk=0.02,
            ),
            small_frame=frame,
        )
    bb.trigger_incident("MANUAL_BOOKMARK", "Test")
    time.sleep(0.15)
    report_path = bb.stop_session()

    assert report_path is not None and report_path.is_file()
    assert (sdir / "telemetry.csv").is_file()
    assert (sdir / "session_meta.json").is_file()
    html = report_path.read_text(encoding="utf-8")
    assert "<svg" in html
    assert "cdn" not in html.lower()


def test_shared_frame_buffer_roundtrip():
    shm = SharedFrameBuffer(max_w=160, max_h=90, create=True)
    try:
        arr = np.full((90, 160, 3), 77, dtype=np.uint8)
        fd = FrameData(frame=arr, seq=42, t_arrival=1.5, t_decoded=1.51, is_stale=False)
        shm.write(fd)
        out = shm.read()
        assert out is not None
        assert out.seq == 42
        assert out.frame.shape == (90, 160, 3)
        assert int(out.frame[0, 0, 0]) == 77
    finally:
        shm.close(unlink=True)


def test_simulator_sliding_crop_with_latency():
    sim = SlidingCropSimulatorSource(media_path=None, out_w=320, out_h=180, latency_ms=30.0)
    assert sim.start() is True
    try:
        sim.apply_command(AxisCommand(roll=0.5, pitch=0.2))
        fd = None
        for _ in range(30):
            ok, fd = sim.get_latest_frame()
            if ok and fd is not None:
                break
            time.sleep(0.02)
        assert fd is not None
        assert fd.frame.shape == (180, 320, 3)
    finally:
        sim.stop()
