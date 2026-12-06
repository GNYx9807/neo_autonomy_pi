"""Optional Raspberry Pi GPIO physical E-stop button (disabled by default)."""

from __future__ import annotations

import platform
import threading
from typing import Callable, Optional

from neo.config import InputConfig


class GpioEstopButton:
    """Monitors a physical normally-open GPIO button on Raspberry Pi when enabled."""

    def __init__(
        self,
        config: Optional[InputConfig] = None,
        on_estop: Optional[Callable[[], None]] = None,
    ) -> None:
        self.config = config or InputConfig()
        self._on_estop = on_estop
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if not self.config.gpio_estop_enabled or platform.system() != "Linux":
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="GpioEstopThread", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None

    def _loop(self) -> None:
        try:
            from gpiozero import Button  # type: ignore
        except ImportError:
            return
        btn = Button(int(self.config.gpio_estop_pin), pull_up=True, bounce_time=0.05)
        while not self._stop_event.wait(0.05):
            if btn.is_pressed and self._on_estop is not None:
                self._on_estop()
