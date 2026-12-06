"""TouchActuator interface and normalized [-1, 1] AxisCommand contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class AxisCommand:
    """Normalized flight stick commands in [-1.0, 1.0].

    Sign convention:
      - roll:     +1.0 = right, -1.0 = left
      - pitch:    +1.0 = forward, -1.0 = backward
      - yaw:      +1.0 = rotate right, -1.0 = rotate left
      - throttle: +1.0 = ascend (up), -1.0 = descend (down)
    """

    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    throttle: float = 0.0

    def clamped(self) -> "AxisCommand":
        return AxisCommand(
            roll=max(-1.0, min(1.0, float(self.roll))),
            pitch=max(-1.0, min(1.0, float(self.pitch))),
            yaw=max(-1.0, min(1.0, float(self.yaw))),
            throttle=max(-1.0, min(1.0, float(self.throttle))),
        )


class TouchActuator(ABC):
    """Abstract virtual-joystick actuator."""

    @abstractmethod
    def send_axes(self, cmd: AxisCommand, autonomous: bool = True) -> bool:
        """Send normalized [-1, 1] stick commands to left and right joysticks."""

    @abstractmethod
    def release_all(self, emergency: bool = False) -> bool:
        """Release all active touch pointers (UP). If emergency=True, engage e-stop latch."""

    @property
    @abstractmethod
    def is_estop_latched(self) -> bool:
        """Return True if emergency-stop latch is engaged."""

    @abstractmethod
    def clear_estop_latch(self) -> None:
        """Explicitly clear emergency-stop latch before intentionally starting flight."""

    @property
    @abstractmethod
    def is_touch_active(self) -> bool:
        """Return True if at least one touch pointer is currently pressed."""

    @property
    def supports_dual_touch(self) -> bool:
        return True

    @abstractmethod
    def close(self) -> None:
        """Release touches and clean up underlying resources."""
