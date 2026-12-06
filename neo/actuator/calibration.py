"""Joystick calibration profile persistence and normalized-to-pixel mapping."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from neo.actuator.base import AxisCommand
from neo.config import CalibrationConfig


@dataclass
class CalibrationProfile:
    """Stores virtual joystick centers/radii ratios and flight preferences."""

    left_center_ratio: Tuple[float, float] = (0.264, 0.750)
    right_center_ratio: Tuple[float, float] = (0.786, 0.750)
    left_radius_px: int = 140
    right_radius_px: int = 140
    left_radius_ratio: Optional[float] = None
    right_radius_ratio: Optional[float] = None
    flight_profile: str = "BALANCED"
    follow_distance_pct: int = 14
    max_speed_pct: int = 50
    safe_mode_enabled: bool = True
    advanced_settings: Dict[str, Any] = field(default_factory=dict)

    def get_frame_centers(self, frame_w: int, frame_h: int) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        return (
            (self.left_center_ratio[0] * frame_w, self.left_center_ratio[1] * frame_h),
            (self.right_center_ratio[0] * frame_w, self.right_center_ratio[1] * frame_h),
        )

    def get_frame_radii(self, frame_h: int, min_r: int = 10, max_r: int = 500) -> Tuple[int, int]:
        lr = int(round(self.left_radius_ratio * frame_h)) if self.left_radius_ratio else self.left_radius_px
        rr = int(round(self.right_radius_ratio * frame_h)) if self.right_radius_ratio else self.right_radius_px
        return (max(min_r, min(max_r, lr)), max(min_r, min(max_r, rr)))


def load_calibration_profile(
    path: str | Path,
    defaults: Optional[CalibrationConfig] = None,
) -> CalibrationProfile:
    cfg = defaults or CalibrationConfig()
    prof = CalibrationProfile(
        left_center_ratio=cfg.ghost_left_center_ratio,
        right_center_ratio=cfg.ghost_right_center_ratio,
        left_radius_px=cfg.joystick_max_radius_px,
        right_radius_px=cfg.joystick_max_radius_px,
    )
    p = Path(path)
    if not p.is_file():
        return prof
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return prof
    if not isinstance(data, dict):
        return prof

    lcr = data.get("left_center_ratio")
    if isinstance(lcr, list) and len(lcr) == 2:
        prof.left_center_ratio = (float(lcr[0]), float(lcr[1]))
    rcr = data.get("right_center_ratio")
    if isinstance(rcr, list) and len(rcr) == 2:
        prof.right_center_ratio = (float(rcr[0]), float(rcr[1]))

    if isinstance(data.get("left_radius"), (int, float)):
        prof.left_radius_px = max(cfg.min_joystick_radius_px, min(cfg.max_joystick_radius_px_limit, int(data["left_radius"])))
    if isinstance(data.get("right_radius"), (int, float)):
        prof.right_radius_px = max(cfg.min_joystick_radius_px, min(cfg.max_joystick_radius_px_limit, int(data["right_radius"])))
    if isinstance(data.get("left_radius_ratio"), (int, float)) and float(data["left_radius_ratio"]) > 0:
        prof.left_radius_ratio = float(data["left_radius_ratio"])
    if isinstance(data.get("right_radius_ratio"), (int, float)) and float(data["right_radius_ratio"]) > 0:
        prof.right_radius_ratio = float(data["right_radius_ratio"])

    if isinstance(data.get("flight_profile"), str):
        prof.flight_profile = data["flight_profile"].upper()
    if isinstance(data.get("follow_distance_pct"), (int, float)):
        prof.follow_distance_pct = int(data["follow_distance_pct"])
    if isinstance(data.get("max_speed_pct"), (int, float)):
        prof.max_speed_pct = max(20, min(100, int(data["max_speed_pct"])))
    adv = data.get("advanced_settings")
    if isinstance(adv, dict):
        prof.advanced_settings = dict(adv)
        if "safe_mode_enabled" in adv:
            prof.safe_mode_enabled = bool(adv["safe_mode_enabled"])
    return prof


def save_calibration_profile_atomic(path: str | Path, prof: CalibrationProfile) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "left_center_ratio": list(prof.left_center_ratio),
        "right_center_ratio": list(prof.right_center_ratio),
        "left_radius": int(prof.left_radius_px),
        "right_radius": int(prof.right_radius_px),
        "left_radius_ratio": prof.left_radius_ratio,
        "right_radius_ratio": prof.right_radius_ratio,
        "flight_profile": prof.flight_profile,
        "follow_distance_pct": int(prof.follow_distance_pct),
        "max_speed_pct": int(prof.max_speed_pct),
        "advanced_settings": dict(prof.advanced_settings),
    }
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def axes_to_frame_pixels(
    cmd: AxisCommand,
    profile: CalibrationProfile,
    frame_w: int,
    frame_h: int,
    margin: int = 8,
) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """Map normalized AxisCommand [-1, 1] to (left_xy, right_xy) in frame pixel coordinates.

    Screen Y increases downward, so:
      - positive pitch    -> smaller right Y (stick pushed UP)
      - positive throttle -> smaller left Y  (stick pushed UP)
    """
    c = cmd.clamped()
    (lcx, lcy), (rcx, rcy) = profile.get_frame_centers(frame_w, frame_h)
    l_rad, r_rad = profile.get_frame_radii(frame_h)

    lx = lcx + c.yaw * l_rad
    ly = lcy - c.throttle * l_rad
    rx = rcx + c.roll * r_rad
    ry = rcy - c.pitch * r_rad

    def _clamp(x: float, y: float) -> Tuple[int, int]:
        return (
            max(margin, min(max(margin, frame_w - margin), int(round(x)))),
            max(margin, min(max(margin, frame_h - margin), int(round(y)))),
        )

    return (_clamp(lx, ly), _clamp(rx, ry))


def frame_to_device_pixels(
    frame_x: float,
    frame_y: float,
    frame_w: int,
    frame_h: int,
    phys_long: int,
    phys_short: int,
    screen_rotation: int = 1,
) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """Scale frame coordinates to physical Android display pixels and return (xy, (dev_w, dev_h))."""
    if frame_w <= 0 or frame_h <= 0:
        return ((int(round(frame_x)), int(round(frame_y))), (phys_long, phys_short))

    if frame_w >= frame_h:
        dev_w, dev_h = phys_long, phys_short
    else:
        dev_w, dev_h = phys_short, phys_long

    # Note: scrcpy server sends video already oriented to current display rotation,
    # and INJECT_TOUCH_EVENT expects coordinates in the rotated display space (dev_w, dev_h).
    _ = screen_rotation
    dev_x = int(round(frame_x * (dev_w / float(frame_w))))
    dev_y = int(round(frame_y * (dev_h / float(frame_h))))
    margin = 10 if (dev_w > 20 and dev_h > 20) else 0
    return (
        (
            max(margin, min(dev_w - 1 - margin, dev_x)),
            max(margin, min(dev_h - 1 - margin, dev_y)),
        ),
        (dev_w, dev_h),
    )
