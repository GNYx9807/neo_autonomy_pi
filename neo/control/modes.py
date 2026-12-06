"""Flight mode and state enums."""

from __future__ import annotations

from enum import Enum


class FlightMode(str, Enum):
    FOLLOW = "FOLLOW"
    CIRCLE = "CIRCLE"
    MANUAL = "MANUAL"


class AutonomyState(str, Enum):
    IDLE = "IDLE"
    READY = "READY"         # HAZIR (hover, kalibrasyon & hedef bekleniyor)
    FOLLOW = "FOLLOW"
    CIRCLE = "CIRCLE"
    COAST = "COAST"
    YAW_SEARCH = "YAW_SEARCH"
    HOVER = "HOVER"         # E-stop / kayıp / kopma sonrası havada sabit
