"""Focused regression tests for audit fixes across core, engine, and server."""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import types
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
import pytest
from starlette.websockets import WebSocketDisconnect

# Ensure torch/ultralytics stubs exist when this file is collected standalone.
if "ultralytics" not in sys.modules:
    fake_ultra = types.ModuleType("ultralytics")
    fake_ultra.YOLO = object  # type: ignore[attr-defined]
    sys.modules["ultralytics"] = fake_ultra

if "torch" not in sys.modules:
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    fake_torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))  # type: ignore[attr-defined]
    sys.modules["torch"] = fake_torch

from config import AppConfig
from core.adb_bridge import ADBBridge
from core.pd_controller import PDController
from engine.commands import Command, CommandQueue
from engine.process_lock import acquire_process_lock, release_process_lock
from engine.profile_store import AsyncProfileSaver
from server.app import create_app
from server.security import SESSION_COOKIE_NAME, is_allowed_host, is_same_origin_request
from server.video import PreviewEncoder


@pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf])
def test_pd_compute_handles_non_finite_inputs(bad_val: float) -> None:
    pd = PDController(AppConfig(min_effective_stick=0.0))
    out = pd.compute(
        target_cx=640,
        target_cy=360,
        frame_height=720,
        current_area=10000,
        target_area=10000,
        frame_width=1280,
        joy_cx=1000,
        joy_cy=400,
        left_joy_cx=bad_val,
        left_joy_cy=bad_val,
        user_lx=bad_val,
        user_ly=bad_val,
        speed_scale=bad_val,
        dt=0.033,
    )
    assert math.isfinite(out.roll_offset)
    assert math.isfinite(out.pitch_offset)
    assert math.isfinite(out.yaw_offset)
    assert isinstance(out.touch_x, int) and isinstance(out.touch_y, int)
    assert out.left_touch_x is None and out.left_touch_y is None


def test_adb_release_touch_retains_flags_when_up_write_fails() -> None:
    adb = ADBBridge()
    adb._touch_active = True
    adb._scrcpy_single_active = True
    adb._scrcpy_dual_active = True
    orig_write = adb._write_cmd_locked
    adb._write_cmd_locked = lambda _cmd, reset_touch_flags=True: False  # type: ignore[method-assign]
    try:
        ok = adb.release_touch()
    finally:
        adb._write_cmd_locked = orig_write  # type: ignore[method-assign]
    assert ok is False
    assert adb._touch_active is True
    assert adb._scrcpy_single_active is True
    assert adb._scrcpy_dual_active is True


def test_watchdog_survives_release_touch_exception_and_queues_alert() -> None:
    from test_engine import _make_engine

    with tempfile.TemporaryDirectory() as tmp:
        engine, adb, *_ = _make_engine(tmp)
        try:
            engine._is_tracking = True
            engine._heartbeat_ts = time.monotonic() - 10.0
            adb.release_touch = MagicMock(side_effect=RuntimeError("adb boom"))  # type: ignore[method-assign]
            engine._watchdog_stop_event = MagicMock()
            engine._watchdog_stop_event.wait.side_effect = [False, True]
            with patch.object(engine.dualsense, "set_autonomous_active") as set_auto, \
                 patch.object(engine, "_stop_blackbox_async") as stop_bb:
                engine._ui_watchdog_loop()
            assert engine._is_tracking is False
            set_auto.assert_called_once_with(False)
            stop_bb.assert_called_once_with()
            with engine._cross_thread_lock:
                pending = engine._watchdog_alert_pending
            assert pending is not None
            instr, alert = pending
            assert alert.severity == "critical"
            assert "başarısız" in instr
        finally:
            engine.shutdown()


def test_apply_settings_dict_does_not_jump_speed_when_safe_mode_already_off() -> None:
    from test_engine import _make_engine

    with tempfile.TemporaryDirectory() as tmp:
        engine, *_ = _make_engine(tmp)
        try:
            engine._safe_mode_enabled = False
            engine._max_speed_pct = 35
            engine._apply_settings_dict({"deadzone_x_px": 10.0}, save=False)
            assert engine._max_speed_pct == 35
            # Turning safe mode ON clamps to safe_mode_speed_limit, turning it OFF lifts to >=80
            engine._apply_settings_dict({"safe_mode_enabled": True}, save=False)
            assert engine._max_speed_pct <= int(round(engine.config.safe_mode_speed_limit * 100))
            engine._apply_settings_dict({"safe_mode_enabled": False}, save=False)
            assert engine._max_speed_pct == 80
        finally:
            engine.shutdown()


def test_server_host_origin_and_ws_checks(tmp_path: Path) -> None:
    assert not is_allowed_host("user@192.168.1.5:8000", 8000, allow_lan=True)
    assert not is_allowed_host("192.168.1.5:8000?q=1", 8000, allow_lan=True)
    assert not is_allowed_host("192.168.1.5:8000#frag", 8000, allow_lan=True)
    assert not is_same_origin_request("http://evil.com:8000", "192.168.1.5:8000", 8000, allow_lan=True)

    engine = MagicMock()
    engine.get_latest_raw_frame.return_value = (None, 0, 0)
    token = "audit-test-secret"
    app = create_app(engine, port=8000, session_token=token, allow_lan=True, upload_dir=tmp_path)
    with TestClient(app) as client:
        client.cookies.set(SESSION_COOKIE_NAME, token)
        # POST without Origin and invalid Host must be rejected
        resp = client.post("/api/shutdown", headers={"host": "user@192.168.1.5:8000"})
        assert resp.status_code == 403
        resp_q = client.post("/api/shutdown", headers={"host": "192.168.1.5:8000?q=1"})
        assert resp_q.status_code == 403

        # /ws rejects mismatched Origin/Host and malformed Host
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(
                "/ws",
                headers={"host": "192.168.1.5:8000", "origin": "http://evil.com:8000"},
            ):
                pass
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(
                "/ws",
                headers={"host": "user@192.168.1.5:8000", "origin": "http://192.168.1.5:8000"},
            ):
                pass


def test_preview_encoder_atomic_client_cap() -> None:
    enc = PreviewEncoder(lambda: (None, 0, 0.0), target_fps=10.0)
    results: list[bool] = []
    lock = threading.Lock()
    barrier = threading.Barrier(8)

    def worker() -> None:
        barrier.wait()
        ok = enc.try_add_client(3)
        with lock:
            results.append(ok)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(2.0)

    assert results.count(True) == 3
    assert results.count(False) == 5
    assert enc.get_stats()["clients"] == 3


def test_command_queue_full_does_not_pollute_recent_and_zero_recent_ids() -> None:
    q = CommandQueue(max_recent_ids=10, max_queue_size=1)
    assert q.enqueue(Command(1, "a")) is None
    rej = q.enqueue(Command(2, "b"))
    assert rej is not None and rej.reason == "queue_full"
    assert 2 not in q._recent_set
    # After draining, cmd_id=2 can be enqueued cleanly
    assert len(q.drain_all()) == 1
    assert q.enqueue(Command(2, "b")) is None

    q0 = CommandQueue(max_recent_ids=0, max_queue_size=4)
    assert q0.enqueue(Command(42, "x")) is None
    assert q0.enqueue(Command(42, "x")) is None
    assert len(q0._recent_set) == 0


def test_async_profile_saver_flush_is_fast(tmp_path: Path) -> None:
    saver = AsyncProfileSaver(debounce_sec=5.0)
    target = tmp_path / "calibration_profile.json"
    try:
        saver.schedule(target, {"ok": True, "speed": 42})
        t0 = time.monotonic()
        saver.flush(timeout=0.5)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.5
        assert target.exists()
    finally:
        saver.close(timeout=0.5)


@pytest.mark.skipif(os.name != "posix", reason="POSIX flock test")
def test_process_lock_single_close_on_contention(tmp_path: Path) -> None:
    lock_path = acquire_process_lock(tmp_path)
    try:
        closed_fds: list[int] = []
        real_close = os.close

        def spy_close(fd: int) -> None:
            closed_fds.append(fd)
            real_close(fd)

        with patch("engine.process_lock.os.close", side_effect=spy_close):
            with pytest.raises(RuntimeError):
                acquire_process_lock(tmp_path)
        assert len(closed_fds) == 1
    finally:
        release_process_lock(lock_path)
