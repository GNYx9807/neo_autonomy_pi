"""Watchdog & E-stop coordinator."""

from __future__ import annotations

import threading
import time
from typing import Optional

from neo.actuator.base import TouchActuator
from neo.config import NeoConfig
from neo.safety.health import Alert


class SafetyGuard:
    """Enforces watchdogs (frame freeze, inference stale, UI heartbeat) and unified E-stop."""

    def __init__(self, config: Optional[NeoConfig] = None) -> None:
        self.config = config or NeoConfig()
        self._lock = threading.Lock()
        self._last_ui_heartbeat_ts: float = time.monotonic()
        self._last_estop_reason: str = ""

    def heartbeat(self, now: Optional[float] = None) -> None:
        with self._lock:
            self._last_ui_heartbeat_ts = time.monotonic() if now is None else float(now)

    @property
    def last_estop_reason(self) -> str:
        with self._lock:
            return self._last_estop_reason

    def trigger_estop(self, reason: str, actuator: TouchActuator) -> bool:
        """Unified E-stop path: always calls release_all(emergency=True)."""
        with self._lock:
            self._last_estop_reason = str(reason)
        return actuator.release_all(emergency=True)

    def check_watchdogs(
        self,
        *,
        is_flying: bool,
        now: float,
        last_fresh_frame_ts: float,
        last_inference_ts: float,
        check_ui_heartbeat: bool = True,
    ) -> Optional[Alert]:
        if not is_flying:
            return None

        if last_fresh_frame_ts > 0.0 and (now - last_fresh_frame_ts) >= self.config.scrcpy.frame_freeze_timeout_sec:
            return Alert(
                severity="critical",
                title="Görüntü Dondu (Watchdog)",
                instruction="Görüntü akışı 0.50 sn boyunca yenilenmedi. Dron sabitlendi (HOVER).",
            )

        if last_inference_ts > 0.0 and (now - last_inference_ts) > self.config.vision.inference_stale_timeout_sec:
            return Alert(
                severity="critical",
                title="Çıkarım Bayat (Watchdog)",
                instruction="Hedef çıkarımı 0.65 sn boyunca güncellenmedi. Dron sabitlendi (HOVER).",
            )

        if check_ui_heartbeat:
            with self._lock:
                hb_age = now - self._last_ui_heartbeat_ts
            if hb_age > self.config.safety.ui_watchdog_timeout_sec:
                return Alert(
                    severity="critical",
                    title="Kontrol / Arayüz Zaman Aşımı (Watchdog)",
                    instruction=f"Arayüz/kontrol nabzı {hb_age:.2f} sn gecikti. Dron sabitlendi (HOVER).",
                )
        return None
