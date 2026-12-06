"""scrcpy control-socket two-pointer touch actuator (no root sendevent or shell motionevent)."""

from __future__ import annotations

import atexit
import socket
import struct
import threading
import time
from typing import Optional, Tuple

from neo.actuator.base import AxisCommand, TouchActuator
from neo.actuator.calibration import (
    CalibrationProfile,
    axes_to_frame_pixels,
    frame_to_device_pixels,
)

ACTION_DOWN = 0
ACTION_UP = 1
ACTION_MOVE = 2
INJECT_TOUCH_EVENT = 2


def build_scrcpy_touch_packet(
    action: int,
    pointer_id: int,
    x: int,
    y: int,
    screen_w: int,
    screen_h: int,
    pressure: int,
) -> bytes:
    """Pack 32-byte scrcpy INJECT_TOUCH_EVENT (type=2) binary message (>BBqiiHHHii)."""
    return struct.pack(
        ">BBqiiHHHii",
        INJECT_TOUCH_EVENT,
        action & 0xFF,
        int(pointer_id),
        int(x),
        int(y),
        max(1, min(0xFFFF, int(screen_w))),
        max(1, min(0xFFFF, int(screen_h))),
        max(0, min(0xFFFF, int(pressure))),
        0,
        0,
    )


class ScrcpyTouchActuator(TouchActuator):
    """Two-finger virtual joystick actuator over scrcpy control TCP socket."""

    def __init__(
        self,
        profile: Optional[CalibrationProfile] = None,
        sock: Optional[socket.socket] = None,
        frame_size: Tuple[int, int] = (640, 360),
        device_size: Tuple[int, int] = (2800, 1260),
        screen_rotation: int = 1,
    ) -> None:
        self._lock = threading.RLock()
        self.profile = profile or CalibrationProfile()
        self._sock: Optional[socket.socket] = sock
        self._frame_w, self._frame_h = frame_size
        self._phys_long = max(device_size)
        self._phys_short = min(device_size)
        self._screen_rotation = screen_rotation

        self._touch_active: bool = False
        self._estop_latched: bool = False
        self._last_left: Tuple[int, int] = (0, 0)
        self._last_right: Tuple[int, int] = (0, 0)
        self._last_dims: Tuple[int, int] = (self._phys_long, self._phys_short)

        atexit.register(self.close)

    def set_socket(self, sock: Optional[socket.socket]) -> None:
        with self._lock:
            self._sock = sock
            if sock is not None:
                try:
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    sock.settimeout(0.4)
                except OSError:
                    pass

    def update_geometry(
        self,
        frame_w: int,
        frame_h: int,
        phys_long: Optional[int] = None,
        phys_short: Optional[int] = None,
        screen_rotation: Optional[int] = None,
    ) -> None:
        with self._lock:
            if frame_w > 0 and frame_h > 0:
                self._frame_w, self._frame_h = frame_w, frame_h
            if phys_long and phys_short:
                self._phys_long = max(phys_long, phys_short)
                self._phys_short = min(phys_long, phys_short)
            if screen_rotation is not None:
                self._screen_rotation = 3 if screen_rotation in (3, 270) else 1

    def send_axes(self, cmd: AxisCommand, autonomous: bool = True) -> bool:
        with self._lock:
            if autonomous and self._estop_latched:
                return False
            if self._sock is None:
                return False

            l_frame, r_frame = axes_to_frame_pixels(cmd, self.profile, self._frame_w, self._frame_h)
            (lx, ly), (dev_w, dev_h) = frame_to_device_pixels(
                l_frame[0], l_frame[1], self._frame_w, self._frame_h,
                self._phys_long, self._phys_short, self._screen_rotation,
            )
            (rx, ry), _ = frame_to_device_pixels(
                r_frame[0], r_frame[1], self._frame_w, self._frame_h,
                self._phys_long, self._phys_short, self._screen_rotation,
            )

            if (
                self._touch_active
                and (lx, ly) == self._last_left
                and (rx, ry) == self._last_right
                and (dev_w, dev_h) == self._last_dims
            ):
                return True

            action = ACTION_MOVE if self._touch_active else ACTION_DOWN
            p0 = build_scrcpy_touch_packet(action, 0, lx, ly, dev_w, dev_h, 0xFFFF)
            p1 = build_scrcpy_touch_packet(action, 1, rx, ry, dev_w, dev_h, 0xFFFF)
            try:
                self._sock.sendall(p0 + p1)
                self._touch_active = True
                self._last_left = (lx, ly)
                self._last_right = (rx, ry)
                self._last_dims = (dev_w, dev_h)
                return True
            except OSError:
                self._touch_active = False
                return False

    def release_all(self, emergency: bool = False) -> bool:
        with self._lock:
            if emergency:
                self._estop_latched = True
            if not self._touch_active or self._sock is None:
                self._touch_active = False
                return True

            lx, ly = self._last_left
            rx, ry = self._last_right
            dw, dh = self._last_dims
            payload = (
                build_scrcpy_touch_packet(ACTION_UP, 0, lx, ly, dw, dh, 0)
                + build_scrcpy_touch_packet(ACTION_UP, 1, rx, ry, dw, dh, 0)
            )
            ok = False
            for attempt in range(4):
                try:
                    self._sock.sendall(payload)
                    ok = True
                    break
                except OSError:
                    if attempt < 3:
                        time.sleep(0.015)
            self._touch_active = False
            return ok

    @property
    def is_estop_latched(self) -> bool:
        with self._lock:
            return self._estop_latched

    def clear_estop_latch(self) -> None:
        with self._lock:
            self._estop_latched = False

    @property
    def is_touch_active(self) -> bool:
        with self._lock:
            return self._touch_active

    def close(self) -> None:
        self.release_all(emergency=False)
        with self._lock:
            if self._sock is not None:
                try:
                    self._sock.close()
                except OSError:
                    pass
                self._sock = None
