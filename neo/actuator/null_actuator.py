"""RecordingActuator / NullActuator for Mac demo mode and deterministic unit tests."""

from __future__ import annotations

import atexit
import threading
from typing import List, Tuple

from neo.actuator.base import AxisCommand, TouchActuator


class RecordingActuator(TouchActuator):
    """In-memory actuator that enforces e-stop latch and records all commands."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._touch_active: bool = False
        self._estop_latched: bool = False
        self.sent_commands: List[Tuple[AxisCommand, bool]] = []
        self.release_calls: List[bool] = []
        self.last_command: AxisCommand = AxisCommand()
        atexit.register(self.close)

    def send_axes(self, cmd: AxisCommand, autonomous: bool = True) -> bool:
        with self._lock:
            if autonomous and self._estop_latched:
                return False
            c = cmd.clamped()
            self._touch_active = True
            self.last_command = c
            self.sent_commands.append((c, autonomous))
            return True

    def release_all(self, emergency: bool = False) -> bool:
        with self._lock:
            if emergency:
                self._estop_latched = True
            self._touch_active = False
            self.last_command = AxisCommand()
            self.release_calls.append(emergency)
            return True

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


NullActuator = RecordingActuator
