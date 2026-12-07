"""End-to-end polish tests: OnnxDetector pipeline, WebSocket flight flow, /report, and calibration persistence."""

from __future__ import annotations

from pathlib import Path
import time

import cv2
from fastapi.testclient import TestClient
import numpy as np

from neo.actuator import CalibrationProfile, load_calibration_profile, save_calibration_profile_atomic
from neo.app import NeoRuntime
from neo.config import load_config
from neo.vision.detector_onnx import OnnxDetector
from neo.web import create_app


def test_onnx_detector_pipeline_with_mock_session(tmp_path: Path):
    dummy_onnx = tmp_path / "dummy.onnx"
    dummy_onnx.write_bytes(b"ONNX")

    class _FakeInput:
        name = "images"

    class _FakeSession:
        def get_inputs(self):
            return [_FakeInput()]

        def run(self, _out, feed):
            arr = feed["images"]
            assert arr.shape == (1, 3, 320, 320)
            out = np.zeros((1, 84, 2100), dtype=np.float32)
            out[0, 0:4, 0] = [160.0, 160.0, 60.0, 30.0]
            out[0, 4 + 2, 0] = 0.88
            return [out]

    det = OnnxDetector(dummy_onnx, input_size=320)
    det._session = _FakeSession()
    det._input_name = "images"
    det._ready = True

    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    dets = det.detect(frame, conf_threshold=0.25, classes=(0, 2, 3, 5, 7))
    assert len(dets) == 1
    assert dets[0].cls_id == 2
    assert dets[0].conf > 0.85


def test_calibration_profile_atomic_roundtrip(tmp_path: Path):
    p = tmp_path / "calibration_profile.json"
    prof = CalibrationProfile(
        left_center_ratio=(0.25, 0.75),
        right_center_ratio=(0.80, 0.74),
        left_radius_px=120,
        right_radius_px=130,
        flight_profile="CINEMATIC",
        max_speed_pct=45,
    )
    save_calibration_profile_atomic(p, prof)
    loaded = load_calibration_profile(p)
    assert loaded.left_center_ratio == (0.25, 0.75)
    assert loaded.right_center_ratio == (0.80, 0.74)
    assert loaded.left_radius_px == 120
    assert loaded.right_radius_px == 130
    assert loaded.flight_profile == "CINEMATIC"
    assert loaded.max_speed_pct == 45


def test_full_ws_flight_flow_and_html_report(tmp_path: Path):
    video_path = tmp_path / "demo.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 360))
    for i in range(15):
        f = np.zeros((360, 640, 3), dtype=np.uint8)
        cx = 300 + i * 3
        cv2.rectangle(f, (cx - 35, 145), (cx + 35, 215), (0, 220, 255), -1)
        writer.write(f)
    writer.release()

    cfg = load_config()
    cfg.web.pin_code = "1234"
    cfg.blackbox.logs_dir = str(tmp_path / "logs")
    cfg.blackbox.ring_post_sec = 0.05
    cfg.calibration.profile_path = str(tmp_path / "cal.json")

    runtime = NeoRuntime(cfg, demo_file=str(video_path))
    runtime.start()
    try:
        # Wait for first frame & detection
        for _ in range(30):
            if runtime.get_latest_frame() is not None and runtime.get_snapshot()["detections"]:
                break
            time.sleep(0.03)

        app = create_app(runtime, cfg)
        client = TestClient(app)

        with client.websocket_connect("/ws?pin=1234") as ws:
            assert ws.receive_json()["type"] == "welcome"

            def _send(cmd, args=None):
                ws.send_json({"cmd": cmd, "args": args or {}})
                msg = ws.receive_json()
                while msg["type"] == "state":
                    msg = ws.receive_json()
                return msg

            assert _send("calibrate_side", {"side": "LEFT"})["ok"] is True
            assert _send("canvas_click", {"fx": 160, "fy": 270, "fw": 640, "fh": 360})["ok"] is True
            assert _send("calibrate_side", {"side": "RIGHT"})["ok"] is True
            assert _send("canvas_click", {"fx": 500, "fy": 270, "fw": 640, "fh": 360})["ok"] is True
            assert _send("set_flight_profile", {"profile": "CINEMATIC"})["ok"] is True
            assert _send("set_flight_mode", {"mode": "CIRCLE"})["ok"] is True
            assert _send("set_orbit_params", {"direction": -1, "speed_pct": 0.22})["ok"] is True
            assert _send("set_follow_distance", {"offset": 15})["ok"] is True
            assert _send("toggle_tracking")["ok"] is True
            time.sleep(0.15)
            assert _send("blackbox_bookmark")["ok"] is True
            assert _send("emergency_stop")["ok"] is True
            assert _send("demo_start", {"file_path": str(video_path)})["ok"] is True
            assert _send("demo_stop")["ok"] is True

        snap = runtime.get_snapshot()
        assert snap["orbit"]["direction"] == -1
        assert snap["follow_distance"] == 15
        assert "max_speed" in snap
        frame, seq = runtime.get_latest_frame_with_seq()
        assert frame is not None and seq >= 1

        time.sleep(0.15)
        rep = client.get("/report")
        assert rep.status_code == 200
        assert "<svg" in rep.text
        assert "Uçuş Raporu" in rep.text

        csv_files = list((tmp_path / "logs").glob("flight_*/telemetry.csv"))
        assert len(csv_files) == 1
        csv_lines = csv_files[0].read_text(encoding="utf-8").strip().splitlines()
        assert len(csv_lines) > 1  # header + at least 1 BlackBoxSample
    finally:
        runtime.stop()


def test_byte_tracker_time_expiry_and_video_dropped_frames(tmp_path: Path):
    from neo.capture.demo_source import VideoFileSource
    from neo.vision.detector_base import Detection
    from neo.vision.tracker import SimpleByteTracker

    bt = SimpleByteTracker(max_lost_sec=1.0)
    d = Detection(track_id=-1, cls_id=2, label="car", conf=0.9, x1=10, y1=10, x2=50, y2=50)
    out1 = bt.update([d], now=10.0)
    assert len(out1) == 1 and out1[0].track_id == 1

    # Within 1.0s, track stays alive even with empty detections
    bt.update([], now=10.5)
    out2 = bt.update([d], now=10.8)
    assert out2[0].track_id == 1

    # After >1.0s without detections, track expires and gets a new ID
    bt.update([], now=12.0)
    out3 = bt.update([d], now=12.1)
    assert out3[0].track_id == 2

    img_path = tmp_path / "static.png"
    cv2.imwrite(str(img_path), np.zeros((64, 64, 3), dtype=np.uint8))
    src = VideoFileSource(img_path, target_fps=60.0)
    assert src.start()
    try:
        time.sleep(0.12)
        assert src.dropped_frames >= 1
        ok, fd = src.get_latest_frame()
        assert ok and fd is not None
    finally:
        src.stop()
