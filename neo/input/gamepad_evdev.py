"""Linux evdev DualSense gamepad reader (replaces pygame; safe no-op on macOS)."""

from __future__ import annotations

from dataclasses import dataclass
import platform
import threading
import time
from typing import Callable, Optional, Tuple

from neo.config import InputConfig


@dataclass(frozen=True)
class GamepadState:
    lx: float = 0.0
    ly: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    active: bool = False
    connected: bool = False


class EvdevGamepad:
    """Reads DualSense axes & buttons via Linux `evdev` without pygame."""

    def __init__(self, config: Optional[InputConfig] = None) -> None:
        self.config = config or InputConfig()
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._lx = 0.0
        self._ly = 0.0
        self._rx = 0.0
        self._ry = 0.0
        self._connected = False
        self._autonomous_active = False

        self._estop_event = False
        self._override_event = False
        self._disconnect_event = False
        self._bookmark_event = False
        self._next_target_event = False
        self._last_bookmark_ts = 0.0

        self._manual_cb: Optional[Callable[[float, float, float, float, bool], None]] = None

    def set_manual_sticks_callback(
        self, cb: Optional[Callable[[float, float, float, float, bool], None]]
    ) -> None:
        with self._lock:
            self._manual_cb = cb

    def set_autonomous_active(self, active: bool) -> None:
        with self._lock:
            self._autonomous_active = bool(active)

    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    def _apply_deadzone(self, val: float) -> float:
        dz = float(self.config.gamepad_deadzone)
        if abs(val) < dz:
            return 0.0
        sign = 1.0 if val > 0 else -1.0
        return sign * min(1.0, (abs(val) - dz) / max(1e-6, 1.0 - dz))

    def inject_state(self, lx: float, ly: float, rx: float, ry: float, connected: bool = True) -> None:
        """Test/simulation helper to inject stick values directly."""
        with self._lock:
            was_connected = self._connected
            self._connected = connected
            self._lx = self._apply_deadzone(lx)
            self._ly = self._apply_deadzone(ly)
            self._rx = self._apply_deadzone(rx)
            self._ry = self._apply_deadzone(ry)
            if was_connected and not connected and self._autonomous_active:
                self._disconnect_event = True
            if self._autonomous_active and (abs(self._rx) > 0.0 or abs(self._ry) > 0.0):
                self._override_event = True

    def inject_button(self, button_code: int) -> None:
        """Process a button press event (used by evdev loop and unit tests)."""
        now = time.monotonic()
        with self._lock:
            if button_code == self.config.gamepad_estop_button:
                self._estop_event = True
            elif button_code == self.config.gamepad_bookmark_button:
                if (now - self._last_bookmark_ts) >= self.config.gamepad_bookmark_debounce_sec:
                    self._last_bookmark_ts = now
                    self._bookmark_event = True
            elif button_code == self.config.gamepad_next_target_button:
                self._next_target_event = True

    def poll(self) -> Tuple[float, float, float, float, bool]:
        with self._lock:
            active = (
                abs(self._lx) > 0.0
                or abs(self._ly) > 0.0
                or abs(self._rx) > 0.0
                or abs(self._ry) > 0.0
            )
            cb = self._manual_cb
            auto = self._autonomous_active
            res = (self._lx, self._ly, self._rx, self._ry, active)
        if cb is not None and not auto:
            cb(*res)
        return res

    def consume_estop_event(self) -> bool:
        with self._lock:
            v = self._estop_event
            self._estop_event = False
            return v

    def consume_override_event(self) -> bool:
        with self._lock:
            v = self._override_event
            self._override_event = False
            return v

    def consume_disconnect_event(self) -> bool:
        with self._lock:
            v = self._disconnect_event
            self._disconnect_event = False
            return v

    def consume_bookmark_event(self) -> bool:
        with self._lock:
            v = self._bookmark_event
            self._bookmark_event = False
            return v

    def consume_next_target_event(self) -> bool:
        with self._lock:
            v = self._next_target_event
            self._next_target_event = False
            return v

    def start(self) -> None:
        if not self.config.gamepad_enabled or platform.system() != "Linux":
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._evdev_loop, name="EvdevGamepadThread", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None

    def _evdev_loop(self) -> None:
        try:
            import evdev  # type: ignore
            from evdev import ecodes  # type: ignore
        except ImportError:
            return

        dev = None
        raw_axes = {0: 128.0, 1: 128.0, 3: 128.0, 4: 128.0}
        while not self._stop_event.is_set():
            if dev is None:
                for path in evdev.list_devices():
                    try:
                        cand = evdev.InputDevice(path)
                        name_l = (cand.name or "").lower()
                        if "dualsense" in name_l or "wireless controller" in name_l or "sony" in name_l:
                            dev = cand
                            with self._lock:
                                self._connected = True
                            break
                    except Exception:
                        continue
                if dev is None:
                    time.sleep(1.0)
                    continue

            try:
                for event in dev.read():
                    if event.type == ecodes.EV_ABS:
                        if event.code in (ecodes.ABS_X, ecodes.ABS_Y, ecodes.ABS_RX, ecodes.ABS_RY):
                            raw_axes[event.code] = float(event.value)
                            # Normalize 0..255 -> [-1, 1]; invert Y so UP is positive
                            lx = (raw_axes.get(ecodes.ABS_X, 128.0) - 128.0) / 128.0
                            ly = -(raw_axes.get(ecodes.ABS_Y, 128.0) - 128.0) / 128.0
                            rx = (raw_axes.get(ecodes.ABS_RX, 128.0) - 128.0) / 128.0
                            ry = -(raw_axes.get(ecodes.ABS_RY, 128.0) - 128.0) / 128.0
                            self.inject_state(lx, ly, rx, ry, connected=True)
                    elif event.type == ecodes.EV_KEY and event.value == 1:
                        self.inject_button(int(event.code))
            except BlockingIOError:
                pass
            except OSError:
                dev = None
                self.inject_state(0.0, 0.0, 0.0, 0.0, connected=False)
            time.sleep(1.0 / max(20, self.config.gamepad_poll_hz))
