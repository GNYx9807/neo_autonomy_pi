"""Typed configuration dataclasses and YAML loader for neo_autonomy_pi."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import yaml


@dataclass
class ScrcpyConfig:
    max_size: int = 640
    max_fps: int = 30
    bitrate: str = "2M"
    stay_awake: bool = True
    server_version: str = "3.1"
    server_jar_path: str = "assets/scrcpy-server"
    adb_device_serial: Optional[str] = None
    frame_freeze_timeout_sec: float = 0.50


@dataclass
class VisionConfig:
    engine: str = "ncnn"
    model_path: str = "models/yolov8n_ncnn_model"
    onnx_model_path: str = "models/yolov8n.onnx"
    input_size: int = 320
    classes: Tuple[int, ...] = (0, 2, 3, 5, 7)
    conf_threshold: float = 0.25
    min_conf_gated: float = 0.16
    luma_glare_threshold: float = 215.0
    luma_shadow_threshold: float = 40.0
    blur_low_threshold: float = 35.0
    target_lost_timeout_sec: float = 1.20
    coasting_velocity_decay: float = 2.0
    reid_min_distance_ratio: float = 140.0 / 1280.0
    inference_stale_timeout_sec: float = 0.65
    ema_alpha_pos: float = 0.25
    ema_alpha_area: float = 0.12
    roi_tracker_type: str = "template"
    roi: Optional[Tuple[float, float, float, float]] = None


@dataclass
class ControlConfig:
    target_hz: int = 60
    deadzone_x_ratio: float = 18.0 / 1280.0
    deadzone_y_ratio: float = 18.0 / 1280.0
    deadzone_area_ratio: float = 0.15
    kp_roll: float = 1.25
    kd_roll: float = 0.28
    kp_pitch_norm: float = 220.0 / 140.0
    kd_pitch_norm: float = 48.0 / 140.0
    kp_yaw: float = 1.20
    kd_yaw: float = 0.28
    backward_pitch_gain_scale: float = 0.65
    expo_factor: float = 0.55
    min_effective_stick: float = 0.15
    max_stick_speed_pct_per_sec: float = 0.80
    max_stick_jerk_pct_per_sec2: float = 2.50
    framing_offset_x_ratio: float = 0.0
    framing_offset_y_ratio: float = 0.0
    orbit_auto_lead_framing: bool = False
    follow_distance_pct_default: int = 14
    latency_comp_enabled: bool = True
    latency_comp_max_sec: float = 0.20
    ego_comp_enabled: bool = False
    ego_yaw_ratio_per_unit: float = 280.0 / 1280.0
    coast_soft_taper_enabled: bool = False
    yaw_search_enabled: bool = True
    yaw_search_duration_sec: float = 1.60
    yaw_search_speed_pct: float = 0.18
    orbit_speed_pct_default: float = 0.25
    orbit_min_speed_pct: float = 0.15
    orbit_max_speed_pct: float = 0.60
    circle_ramp_up_sec: float = 2.0
    circle_ramp_down_sec: float = 0.8
    circle_feedforward_yaw_gain: float = 0.22
    safe_mode_enabled_default: bool = True
    safe_mode_speed_limit: float = 0.50
    min_speed_limit: float = 0.20
    max_speed_limit: float = 1.00
    default_profile: str = "BALANCED"


@dataclass
class CalibrationConfig:
    profile_path: str = "calibration_profile.json"
    joystick_max_radius_px: int = 140
    min_joystick_radius_px: int = 10
    max_joystick_radius_px_limit: int = 500
    ghost_right_center_ratio: Tuple[float, float] = (0.786, 0.750)
    ghost_left_center_ratio: Tuple[float, float] = (0.264, 0.750)
    joystick_max_drag_height_ratio: float = 0.165
    joystick_min_x_ratio: float = 0.50
    joystick_edge_margin_px: int = 24


@dataclass
class SafetyConfig:
    ui_watchdog_timeout_sec: float = 0.30
    health_poll_interval_sec: float = 1.0
    health_screen_lock_fail_limit: int = 3
    phone_battery_critical_pct: int = 12
    low_battery_pct: int = 15


@dataclass
class InputConfig:
    gamepad_enabled: bool = True
    gamepad_deadzone: float = 0.12
    gamepad_poll_hz: int = 100
    gamepad_estop_button: int = 1
    gamepad_bookmark_button: int = 3
    gamepad_next_target_button: int = 0
    gamepad_bookmark_debounce_sec: float = 0.5
    gpio_estop_enabled: bool = False
    gpio_estop_pin: int = 17


@dataclass
class WebConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    pin_code: str = "1234"
    preview_fps: int = 8
    preview_jpeg_quality: int = 70
    key_toggle_tracking: str = "Space"
    key_emergency_stop: str = "Escape"
    key_blackbox_bookmark: str = "G"
    media_dir: str = "media"


@dataclass
class BlackBoxConfig:
    enabled: bool = True
    logs_dir: str = "logs"
    max_queue_size: int = 180
    flush_interval_sec: float = 2.0
    ring_pre_sec: float = 10.0
    ring_post_sec: float = 2.0
    frame_width: int = 480
    frame_height: int = 270
    jpeg_quality: int = 75
    max_incident_exports: int = 12


@dataclass
class NeoConfig:
    scrcpy: ScrcpyConfig = field(default_factory=ScrcpyConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    input: InputConfig = field(default_factory=InputConfig)
    web: WebConfig = field(default_factory=WebConfig)
    blackbox: BlackBoxConfig = field(default_factory=BlackBoxConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _apply_section(dc_obj: Any, values: Dict[str, Any]) -> None:
    for key, val in values.items():
        if not hasattr(dc_obj, key):
            continue
        cur = getattr(dc_obj, key)
        if isinstance(cur, tuple) and isinstance(val, list):
            if key in ("ghost_right_center_ratio", "ghost_left_center_ratio"):
                setattr(dc_obj, key, (float(val[0]), float(val[1])))
            elif key == "classes":
                setattr(dc_obj, key, tuple(int(v) for v in val))
            else:
                setattr(dc_obj, key, tuple(val))
        elif key == "roi" and isinstance(val, list) and len(val) == 4:
            setattr(dc_obj, key, tuple(float(v) for v in val))
        else:
            setattr(dc_obj, key, val)


def load_config(path: Optional[str | Path] = None) -> NeoConfig:
    """Load NeoConfig from YAML file (falls back to built-in defaults if path is None)."""
    cfg = NeoConfig()
    if path is None:
        default_path = Path(__file__).resolve().parent.parent / "config" / "default.yaml"
        if not default_path.is_file():
            return cfg
        path = default_path
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Yapılandırma dosyası bulunamadı: {p}")

    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        return cfg

    sections = {
        "scrcpy": cfg.scrcpy,
        "vision": cfg.vision,
        "control": cfg.control,
        "calibration": cfg.calibration,
        "safety": cfg.safety,
        "input": cfg.input,
        "web": cfg.web,
        "blackbox": cfg.blackbox,
    }
    for sec_name, sec_obj in sections.items():
        sec_val = raw.get(sec_name)
        if isinstance(sec_val, dict):
            _apply_section(sec_obj, sec_val)
    return cfg
