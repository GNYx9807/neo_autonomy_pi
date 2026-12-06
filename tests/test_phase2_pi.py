"""Phase 2 tests: ScrcpyTouchActuator, NumPy YOLO decode/NMS, and PyAV H.264 stream decode."""

from __future__ import annotations

import socket
import struct
import time

import av
import numpy as np
import pytest

from neo.actuator.base import AxisCommand
from neo.actuator.scrcpy_touch import (
    ACTION_DOWN,
    ACTION_MOVE,
    ACTION_UP,
    INJECT_TOUCH_EVENT,
    ScrcpyTouchActuator,
    build_scrcpy_touch_packet,
)
from neo.capture.scrcpy_session import ScrcpySession, ScrcpyStreamSource
from neo.vision.detector_base import decode_yolo_output, letterbox


def test_scrcpy_touch_packet_format_and_lifecycle():
    s_client, s_server = socket.socketpair()
    try:
        act = ScrcpyTouchActuator(sock=s_client, frame_size=(640, 360), device_size=(2800, 1260))

        # 1. First send -> ACTION_DOWN (0) for pointer 0 & pointer 1
        assert act.send_axes(AxisCommand(roll=0.5, pitch=0.5, yaw=-0.2, throttle=0.0)) is True
        raw1 = s_server.recv(128)
        assert len(raw1) == 64  # 2 * 32 bytes
        t0, a0, pid0, _x0, _y0, w0, h0, p0, _, _ = struct.unpack(">BBqiiHHHii", raw1[:32])
        t1, a1, pid1, _x1, _y1, w1, h1, p1, _, _ = struct.unpack(">BBqiiHHHii", raw1[32:64])
        assert (t0, a0, pid0, w0, h0, p0) == (INJECT_TOUCH_EVENT, ACTION_DOWN, 0, 2800, 1260, 0xFFFF)
        assert (t1, a1, pid1, w1, h1, p1) == (INJECT_TOUCH_EVENT, ACTION_DOWN, 1, 2800, 1260, 0xFFFF)

        # 2. Second send -> ACTION_MOVE (2)
        assert act.send_axes(AxisCommand(roll=0.8, pitch=0.2, yaw=0.1, throttle=0.3)) is True
        raw2 = s_server.recv(128)
        assert len(raw2) == 64
        assert struct.unpack(">BBqiiHHHii", raw2[:32])[1] == ACTION_MOVE
        assert struct.unpack(">BBqiiHHHii", raw2[32:64])[1] == ACTION_MOVE

        # 3. Release with emergency -> ACTION_UP (1), pressure 0, e-stop latched
        assert act.release_all(emergency=True) is True
        raw_up = s_server.recv(128)
        assert len(raw_up) == 64
        u0 = struct.unpack(">BBqiiHHHii", raw_up[:32])
        u1 = struct.unpack(">BBqiiHHHii", raw_up[32:64])
        assert (u0[1], u0[2], u0[7]) == (ACTION_UP, 0, 0)
        assert (u1[1], u1[2], u1[7]) == (ACTION_UP, 1, 0)
        assert act.is_estop_latched is True
        assert act.send_axes(AxisCommand(roll=0.1), autonomous=True) is False
    finally:
        s_client.close()
        s_server.close()


def test_scrcpy_release_retries_4_times_on_transient_error():
    class FlakySocket:
        def __init__(self) -> None:
            self.calls = 0
            self.sent = []

        def setsockopt(self, *args):
            pass

        def settimeout(self, *args):
            pass

        def sendall(self, data: bytes):
            self.calls += 1
            if self.calls == 1:
                self.sent.append(data)
                return
            # Fail first 2 UP attempts, succeed on 3rd
            if self.calls in (2, 3):
                raise OSError("transient")
            self.sent.append(data)

        def close(self):
            pass

    sock = FlakySocket()
    act = ScrcpyTouchActuator(sock=sock)  # type: ignore[arg-type]
    assert act.send_axes(AxisCommand(roll=0.4)) is True
    assert act.release_all(emergency=True) is True
    assert sock.calls == 4  # 1 send + 2 failed UP + 1 succeeded UP


def test_numpy_letterbox_and_yolo_decode():
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    padded, ratio, (px, py) = letterbox(img, 320)
    assert padded.shape == (320, 320, 3)
    assert ratio == pytest.approx(0.5, abs=1e-6)
    assert px == pytest.approx(0.0, abs=1e-6)
    assert py == pytest.approx(70.0, abs=1e-6)

    # Build synthetic [1, 84, 120] YOLOv8 output (cx, cy, w, h, 80 class scores)
    raw = np.zeros((1, 84, 120), dtype=np.float32)
    # Box 0: car (cls 2) at center (160, 160), size 80x40 in 320x320 letterbox
    raw[0, 0:4, 0] = [160.0, 160.0, 80.0, 40.0]
    raw[0, 4 + 2, 0] = 0.90
    # Box 1: overlapping duplicate car with lower score (should be suppressed by NMS)
    raw[0, 0:4, 1] = [162.0, 161.0, 80.0, 40.0]
    raw[0, 4 + 2, 1] = 0.60
    # Box 2: low conf person (below 0.25)
    raw[0, 0:4, 2] = [50.0, 50.0, 20.0, 40.0]
    raw[0, 4 + 0, 2] = 0.15

    dets = decode_yolo_output(raw, (360, 640), ratio, (px, py), conf_threshold=0.25, classes=(0, 2, 3, 5, 7))
    assert len(dets) == 1
    assert dets[0].cls_id == 2
    assert dets[0].conf == pytest.approx(0.90, abs=1e-4)
    assert dets[0].cx == pytest.approx(320.0, abs=1.0)
    assert dets[0].cy == pytest.approx(180.0, abs=1.0)


def test_scrcpy_stream_source_pyav_h264_decode():
    s_recv, s_send = socket.socketpair()
    session = ScrcpySession()
    session._video_sock = s_recv
    session.start = lambda: True  # type: ignore[method-assign]
    session.stop = lambda: None   # type: ignore[method-assign]

    src = ScrcpyStreamSource(session)
    assert src.start() is True
    try:
        # Encode 3 synthetic BGR frames as H.264 Annex-B packets via PyAV
        from fractions import Fraction
        enc = av.CodecContext.create("libx264", "w")
        enc.width = 160
        enc.height = 90
        enc.pix_fmt = "yuv420p"
        enc.time_base = Fraction(1, 30)
        enc.options = {"tune": "zerolatency", "preset": "ultrafast"}

        for i in range(4):
            bgr = np.zeros((90, 160, 3), dtype=np.uint8)
            bgr[:, :, 1] = 40 + i * 50
            av_f = av.VideoFrame.from_ndarray(bgr, format="bgr24")
            for pkt in enc.encode(av_f):
                data = bytes(pkt)
                s_send.sendall(struct.pack(">QI", i, len(data)) + data)
        for pkt in enc.encode(None):
            data = bytes(pkt)
            s_send.sendall(struct.pack(">QI", 99, len(data)) + data)

        fd = None
        for _ in range(40):
            ok, fd = src.get_latest_frame()
            if ok and fd is not None:
                break
            time.sleep(0.02)
        assert fd is not None
        assert fd.frame.shape == (90, 160, 3)
        assert fd.t_decoded >= fd.t_arrival
    finally:
        s_send.close()
        src.stop()
        s_recv.close()
