"""Flight character presets (Dengeli / Sinematek / Dinamik)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class FlightPreset:
    name: str
    label_tr: str
    description_tr: str
    kp_roll: float
    kp_yaw: float
    kp_pitch_norm: float
    kd_scale: float
    expo_factor: float
    alpha_pos: float
    alpha_area: float
    slew_rate: float
    jerk_scale: float


# TODO(field): Sinematek ve Dinamik profillerini Pi sahasında gerçek uçuşla ince ayarla.
FLIGHT_PRESETS: Dict[str, FlightPreset] = {
    "CINEMATIC": FlightPreset(
        name="CINEMATIC",
        label_tr="Sinematek",
        description_tr="Akıcı, sarsıntısız ve yumuşak kamera takibi.",
        kp_roll=0.95,
        kp_yaw=0.90,
        kp_pitch_norm=180.0 / 140.0,
        kd_scale=1.15,
        expo_factor=0.70,
        alpha_pos=0.20,
        alpha_area=0.10,
        slew_rate=0.65,
        jerk_scale=0.80,
    ),
    "BALANCED": FlightPreset(
        name="BALANCED",
        label_tr="Dengeli",
        description_tr="Günlük takip ve sabit hızlı hedefler için dengeli tepki.",
        kp_roll=1.40,
        kp_yaw=1.35,
        kp_pitch_norm=220.0 / 140.0,
        kd_scale=1.08,
        expo_factor=0.45,
        alpha_pos=0.30,
        alpha_area=0.14,
        slew_rate=1.10,
        jerk_scale=1.25,
    ),
    "DYNAMIC": FlightPreset(
        name="DYNAMIC",
        label_tr="Dinamik",
        description_tr="Keskin viraj ve ani manevralar için hızlı tepki.",
        kp_roll=1.65,
        kp_yaw=1.60,
        kp_pitch_norm=270.0 / 140.0,
        kd_scale=0.85,
        expo_factor=0.25,
        alpha_pos=0.45,
        alpha_area=0.25,
        slew_rate=1.45,
        jerk_scale=1.65,
    ),
}


def get_preset(name: str) -> FlightPreset:
    return FLIGHT_PRESETS.get(str(name).upper(), FLIGHT_PRESETS["BALANCED"])
