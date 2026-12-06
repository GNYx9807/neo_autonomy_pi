"""Live hardware, orientation, battery, and flight-safety health monitor (Pi/Linux)."""

from __future__ import annotations

from dataclasses import dataclass
import re
import shutil
import subprocess
import threading
import time
from typing import List, Optional

from neo.config import NeoConfig


@dataclass(frozen=True)
class Alert:
    """Structured diagnostic alert surfaced to the web UI status bar."""

    severity: str  # "critical" | "warning" | "info" | "ok"
    title: str
    instruction: str


class PersistentAdbShell:
    """Single persistent `adb shell` pipe for infrequent health `dumpsys` queries."""

    def __init__(self, device_serial: Optional[str] = None) -> None:
        self._serial = device_serial.strip() if device_serial else None
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[str]] = None

    def _cmd(self, *args: str) -> List[str]:
        if self._serial:
            return ["adb", "-s", self._serial, *args]
        return ["adb", *args]

    def run_dumpsys(self, service: str, timeout: float = 2.0) -> Optional[str]:
        """Run `dumpsys <service>` and return stdout, or None on error."""
        try:
            res = subprocess.run(
                self._cmd("shell", "dumpsys", service),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )
            if res.returncode != 0:
                return None
            return res.stdout or ""
        except (FileNotFoundError, subprocess.SubprocessError):
            return None


class HealthGuard:
    """Monitors phone orientation, ADB auth, screen lock, battery, and calibration clicks."""

    _BATTERY_LEVEL_RE = re.compile(r"level:\s*(\d+)")
    _SURFACE_ORIENT_RE = re.compile(r"SurfaceOrientation:\s*(\d+)")

    def __init__(
        self,
        config: Optional[NeoConfig] = None,
        adb_shell: Optional[PersistentAdbShell] = None,
    ) -> None:
        self.config = config or NeoConfig()
        serial = self.config.scrcpy.adb_device_serial
        self.device_serial: Optional[str] = serial.strip() if serial else None
        self._shell = adb_shell or PersistentAdbShell(self.device_serial)
        self._last_frame_ts: float = time.monotonic()
        self._screen_lock_fail_count: int = 0
        self._cached_battery: Optional[int] = None
        self._cached_battery_ts: float = 0.0

    def mark_frame_received(self, now: Optional[float] = None) -> None:
        self._last_frame_ts = time.monotonic() if now is None else float(now)

    def check_frame_freeze(self, is_flying: bool, now: Optional[float] = None) -> Optional[Alert]:
        if not is_flying:
            return None
        cur = time.monotonic() if now is None else float(now)
        if (cur - self._last_frame_ts) >= self.config.scrcpy.frame_freeze_timeout_sec:
            return Alert(
                severity="critical",
                title="Bağlantı / Görüntü Dondu!",
                instruction=(
                    "Görüntü akışı 0.5 saniyeden uzun süredir dondu. "
                    "Otonom takip durduruldu, lütfen kontrolü devralın!"
                ),
            )
        return None

    @staticmethod
    def check_orientation(frame_w: int, frame_h: int) -> Optional[Alert]:
        if frame_w > 0 and frame_h > 0 and frame_h >= frame_w:
            return Alert(
                severity="critical",
                title="Telefon Dikey Konumda!",
                instruction="Uyarı: Telefon dikey konumda, DJI Fly için yatay çevirin.",
            )
        return None

    def validate_right_joystick_click(
        self, x: float, y: float, frame_w: int, frame_h: int
    ) -> Optional[Alert]:
        if frame_w <= 0 or frame_h <= 0:
            return None
        margin = self.config.calibration.joystick_edge_margin_px
        on_left_half = x < (frame_w * self.config.calibration.joystick_min_x_ratio)
        near_edge = x < margin or x > (frame_w - margin) or y < margin or y > (frame_h - margin)
        if on_left_half or near_edge:
            return Alert(
                severity="warning",
                title="Yanlış Sağ Joystick Bölgesi!",
                instruction=(
                    "Yanlış bölge! Sağ joystick ekranın sağ alt tarafında "
                    "olmalıdır, lütfen tekrar tıklayın."
                ),
            )
        return None

    def validate_left_joystick_click(
        self, x: float, y: float, frame_w: int, frame_h: int
    ) -> Optional[Alert]:
        if frame_w <= 0 or frame_h <= 0:
            return None
        margin = self.config.calibration.joystick_edge_margin_px
        on_right_half = x >= (frame_w * self.config.calibration.joystick_min_x_ratio)
        near_edge = x < margin or x > (frame_w - margin) or y < margin or y > (frame_h - margin)
        if on_right_half or near_edge:
            return Alert(
                severity="warning",
                title="Yanlış Sol Joystick Bölgesi!",
                instruction=(
                    "Yanlış bölge! Sol joystick ekranın sol alt tarafında "
                    "olmalıdır, lütfen tekrar tıklayın."
                ),
            )
        return None

    @staticmethod
    def check_adb_auth(device_state: str) -> Optional[Alert]:
        if device_state == "unauthorized":
            return Alert(
                severity="critical",
                title="USB Hata Ayıklama Onayı Bekleniyor",
                instruction=(
                    "Telefon ekranınıza gelen 'USB Hata Ayıklamaya İzin Ver' "
                    "penceresinde İzin Ver'e dokunun."
                ),
            )
        return None

    @staticmethod
    def check_cli_tools() -> Optional[Alert]:
        if shutil.which("adb") is None:
            return Alert(
                severity="critical",
                title="Eksik Sistem Aracı (adb)",
                instruction="Lütfen Android platform araçlarını kurun: sudo apt install -y adb",
            )
        return None

    def is_screen_locked(self) -> Optional[bool]:
        out = self._shell.run_dumpsys("power")
        if out is None or not out.strip():
            return None
        if "mWakefulness=Asleep" in out or "mWakefulness=Dozing" in out:
            return True
        if "Display Power: state=OFF" in out or "isInteractive=false" in out:
            return True
        return False

    def get_adb_surface_orientation(self) -> Optional[int]:
        out = self._shell.run_dumpsys("input")
        if not out:
            return None
        m = self._SURFACE_ORIENT_RE.search(out)
        return int(m.group(1)) if m else None

    def get_battery_level(self) -> Optional[int]:
        now = time.monotonic()
        if self._cached_battery is not None and (now - self._cached_battery_ts) < 15.0:
            return self._cached_battery
        out = self._shell.run_dumpsys("battery")
        if not out:
            return self._cached_battery
        m = self._BATTERY_LEVEL_RE.search(out)
        if not m:
            return self._cached_battery
        self._cached_battery = int(m.group(1))
        self._cached_battery_ts = now
        return self._cached_battery

    def evaluate_device_health(
        self,
        device_state: str,
        is_demo_mode: bool,
        is_flying: bool,
        frame_w: int = 0,
        frame_h: int = 0,
        is_streaming: bool = True,
    ) -> Alert:
        if is_demo_mode:
            orient = self.check_orientation(frame_w, frame_h)
            if orient:
                return orient
            return Alert(
                severity="ok",
                title="Demo Modu Aktif",
                instruction="Sistem sağlıklı. Demo medya üzerinden test edebilirsiniz.",
            )

        tools_alert = self.check_cli_tools()
        if tools_alert:
            return tools_alert

        if device_state == "none":
            if is_flying:
                return Alert(
                    severity="critical",
                    title="USB Bağlantısı Koptu!",
                    instruction="Uçuş sırasında telefon bağlantısı kesildi! Kontrolü devralın.",
                )
            return Alert(
                severity="warning",
                title="Telefon Bağlı Değil",
                instruction="Telefonu USB kablosuyla Raspberry Pi'ye bağlayın.",
            )

        auth = self.check_adb_auth(device_state)
        if auth:
            return auth

        freeze = self.check_frame_freeze(is_flying=is_flying)
        if freeze:
            return freeze

        locked = self.is_screen_locked()
        if locked is None:
            self._screen_lock_fail_count += 1
            limit = max(1, int(self.config.safety.health_screen_lock_fail_limit))
            if self._screen_lock_fail_count >= limit:
                return Alert(
                    severity="critical",
                    title="Ekran Kilidi Doğrulanamadı!",
                    instruction=(
                        "ADB ekran kilidi sorgusu art arda başarısız oldu (belirsiz = kilitli sayılır). "
                        "USB bağlantısını ve telefon ekranını kontrol edin."
                    ),
                )
            return Alert(
                severity="warning",
                title="Ekran Kilidi Kontrolü Gecikti",
                instruction="ADB ekran kilidi sorgusu geçici olarak yanıt vermedi.",
            )
        self._screen_lock_fail_count = 0
        if locked:
            return Alert(
                severity="critical",
                title="Telefon Ekranı Kilitli!",
                instruction="Telefon ekranı kilitlendi! Lütfen ekran kilidini açın.",
            )

        orient = self.check_orientation(frame_w, frame_h)
        if orient:
            return orient

        if frame_w <= 0 or frame_h <= 0:
            surf = self.get_adb_surface_orientation()
            if surf in (0, 2):
                return Alert(
                    severity="critical",
                    title="Telefon Dikey Konumda!",
                    instruction="Uyarı: Telefon dikey konumda, DJI Fly için yatay çevirin.",
                )

        if not is_streaming:
            return Alert(
                severity="warning",
                title="Görüntü Bekleniyor",
                instruction="scrcpy akışı henüz başlamadı.",
            )

        battery = self.get_battery_level()
        if is_flying and battery is not None and battery <= self.config.safety.phone_battery_critical_pct:
            return Alert(
                severity="critical",
                title=f"Telefon Bataryası Kritik (%{battery})",
                instruction=f"Telefon bataryası %{battery} seviyesine düştü! Otonomi durduruldu, kontrolü devralın.",
            )
        if battery is not None and battery < self.config.safety.low_battery_pct:
            return Alert(
                severity="warning",
                title=f"Düşük Telefon Bataryası (%{battery})",
                instruction=f"Telefon şarjı %{battery} seviyesinde. Güvenli iniş planlayın.",
            )

        return Alert(
            severity="ok",
            title="Sistem Sağlıklı",
            instruction="Tüm donanım ve görüntü bağlantıları normal.",
        )
