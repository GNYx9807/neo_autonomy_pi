"""Normalized [-1, 1] Cinematic PD controller with Cubic Expo, Slew/Jerk Limiter, and Latency Comp."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

from neo.actuator.base import AxisCommand
from neo.config import ControlConfig


@dataclass(frozen=True)
class PDOutput:
    """Computed normalized [-1, 1] stick commands and diagnostic control telemetry."""

    axes: AxisCommand
    err_x: float
    norm_area_err: float
    err_y: float = 0.0
    soft_deadzone_x: float = 0.0
    soft_deadzone_dist: float = 0.0
    p_roll: float = 0.0
    d_roll: float = 0.0
    p_pitch: float = 0.0
    d_pitch: float = 0.0
    p_yaw: float = 0.0
    d_yaw: float = 0.0
    yaw_pitch_suppress: float = 1.0
    pre_expo_roll: float = 0.0
    pre_expo_pitch: float = 0.0
    pre_expo_yaw: float = 0.0
    post_slew_roll: float = 0.0
    post_slew_pitch: float = 0.0
    post_slew_yaw: float = 0.0
    saturated_axes: str = ""
    latency_comp_dt_sec: float = 0.0


class PDController:
    """Smooth closed-loop controller outputting normalized [-1, 1] AxisCommand."""

    def __init__(self, config: Optional[ControlConfig] = None) -> None:
        self.config = config or ControlConfig()

        self.mode: str = "FOLLOW"
        self.orbit_direction: int = 1
        self.orbit_speed_pct: float = self.config.orbit_speed_pct_default

        self.kp_roll: float = self.config.kp_roll
        self.kd_roll: float = self.config.kd_roll
        self.kp_pitch_norm: float = self.config.kp_pitch_norm
        self.kd_pitch_norm: float = self.config.kd_pitch_norm
        self.kp_yaw: float = self.config.kp_yaw
        self.kd_yaw: float = self.config.kd_yaw

        self.deadzone_x_ratio: float = self.config.deadzone_x_ratio
        self.deadzone_y_ratio: float = self.config.deadzone_y_ratio
        self.deadzone_area_ratio: float = self.config.deadzone_area_ratio
        self.backward_pitch_gain_scale: float = self.config.backward_pitch_gain_scale
        self.expo_factor: float = self.config.expo_factor
        self.min_effective_stick: float = float(self.config.min_effective_stick)
        self.max_stick_speed_pct_per_sec: float = self.config.max_stick_speed_pct_per_sec
        self.max_stick_jerk_pct_per_sec2: float = self.config.max_stick_jerk_pct_per_sec2
        self._jerk_profile_scale: float = 1.0

        self.latency_comp_enabled: bool = bool(self.config.latency_comp_enabled)
        self.latency_comp_max_sec: float = float(self.config.latency_comp_max_sec)

        default_limit = (
            self.config.safe_mode_speed_limit
            if self.config.safe_mode_enabled_default
            else self.config.max_speed_limit
        )
        self.speed_limit_pct: float = default_limit

        self._prev_err_x: Optional[float] = None
        self._prev_err_y: Optional[float] = None
        self._prev_norm_area_err: Optional[float] = None

        self._prev_roll: float = 0.0
        self._prev_pitch: float = 0.0
        self._prev_yaw: float = 0.0
        self._vel_roll: float = 0.0
        self._vel_pitch: float = 0.0
        self._vel_yaw: float = 0.0
        self._filt_d_err_x: float = 0.0
        self._filt_d_err_y: float = 0.0
        self._filt_d_area_err: float = 0.0

        self._reacquire_ramp_elapsed_sec: float = 0.0
        self._reacquire_ramp_duration_sec: float = 0.0
        self._lead_offset_x: float = float(self.config.framing_offset_x_ratio)
        self._last_target_roll: float = 0.0
        self._last_target_pitch: float = 0.0
        self._last_target_yaw: float = 0.0
        self._last_pd_out: Optional[PDOutput] = None

        self._circle_elapsed_sec: float = 0.0
        self._ramping_down: bool = False
        self._ramp_down_elapsed_sec: float = 0.0

    def reset(self) -> None:
        self._prev_err_x = None
        self._prev_err_y = None
        self._prev_norm_area_err = None
        self._prev_roll = 0.0
        self._prev_pitch = 0.0
        self._prev_yaw = 0.0
        self._vel_roll = 0.0
        self._vel_pitch = 0.0
        self._vel_yaw = 0.0
        self._filt_d_err_x = 0.0
        self._filt_d_err_y = 0.0
        self._filt_d_area_err = 0.0
        self._reacquire_ramp_elapsed_sec = 0.0
        self._reacquire_ramp_duration_sec = 0.0
        self._lead_offset_x = float(self.config.framing_offset_x_ratio)
        self._last_target_roll = 0.0
        self._last_target_pitch = 0.0
        self._last_target_yaw = 0.0
        self._last_pd_out = None
        self._circle_elapsed_sec = 0.0
        self._ramping_down = False
        self._ramp_down_elapsed_sec = 0.0

    def sync_slew_to_zero(self) -> None:
        self._prev_err_x = None
        self._prev_err_y = None
        self._prev_norm_area_err = None
        self._prev_roll = 0.0
        self._prev_pitch = 0.0
        self._prev_yaw = 0.0
        self._vel_roll = 0.0
        self._vel_pitch = 0.0
        self._vel_yaw = 0.0
        self._filt_d_err_x = 0.0
        self._filt_d_area_err = 0.0
        self._last_target_roll = 0.0
        self._last_target_pitch = 0.0
        self._last_target_yaw = 0.0

    def begin_reacquire_ramp(self, duration_sec: float = 0.45) -> None:
        self._reacquire_ramp_elapsed_sec = 0.0
        self._reacquire_ramp_duration_sec = max(0.05, float(duration_sec))

    def set_jerk_scale(self, scale: float) -> None:
        self._jerk_profile_scale = max(0.2, min(3.0, float(scale)))

    def set_mode(self, mode: str) -> None:
        if mode in ("FOLLOW", "CIRCLE"):
            self.mode = mode
            self.reset()

    def set_orbit_direction(self, direction: int) -> None:
        self.orbit_direction = 1 if direction >= 0 else -1

    def set_orbit_speed(self, pct: float) -> None:
        self.orbit_speed_pct = max(
            self.config.orbit_min_speed_pct,
            min(self.config.orbit_max_speed_pct, float(pct)),
        )

    def set_speed_limit(self, pct: float) -> None:
        self.speed_limit_pct = max(
            self.config.min_speed_limit,
            min(self.config.max_speed_limit, float(pct)),
        )

    def set_expo_factor(self, expo: float) -> None:
        self.expo_factor = max(0.0, min(0.95, float(expo)))

    def set_min_effective_stick(self, pct: float) -> None:
        self.min_effective_stick = max(0.0, min(0.45, float(pct)))

    def set_slew_rate(self, pct_per_sec: float) -> None:
        self.max_stick_speed_pct_per_sec = max(0.10, min(3.0, float(pct_per_sec)))

    def begin_circle_soft_stop(self) -> None:
        if self.mode == "CIRCLE":
            self._ramping_down = True
            self._ramp_down_elapsed_sec = 0.0

    @staticmethod
    def _clamp(value: float, limit: float) -> float:
        return max(-limit, min(limit, value))

    @staticmethod
    def _soft_deadzone(value: float, deadzone: float) -> float:
        if abs(value) <= deadzone:
            return 0.0
        return math.copysign(abs(value) - deadzone, value)

    def _apply_expo(self, raw_norm: float, max_norm: float) -> float:
        if max_norm <= 0.0:
            return 0.0
        norm = max(-1.0, min(1.0, raw_norm / max_norm))
        e = self.expo_factor
        expo_norm = ((1.0 - e) * norm) + (e * (norm ** 3))
        return expo_norm * max_norm

    def _compensate_deadzone(self, norm_val: float, max_norm: float) -> float:
        if self.min_effective_stick <= 1e-6 or abs(norm_val) <= 1e-4 or max_norm <= 0.0:
            return norm_val
        mag = abs(norm_val)
        noise_band = 0.035
        if mag < noise_band:
            return 0.0
        m_norm = min(1.0, max_norm)
        if m_norm <= noise_band:
            return norm_val
        t = min(1.0, (mag - noise_band) / (m_norm - noise_band))
        min_eff = min(0.45, self.min_effective_stick)
        eff_norm = (min_eff * min(1.0, t / 0.12)) + (max(0.0, m_norm - min_eff) * t)
        eff_norm = min(m_norm, eff_norm)
        return math.copysign(eff_norm, norm_val)

    def _apply_slew_limit(self, target: float, prev: float, dt: float, axis: str) -> float:
        max_speed = self.max_stick_speed_pct_per_sec
        is_braking = (abs(target) < abs(prev)) or ((target * prev) < 0.0)
        if is_braking:
            max_speed *= 6.0

        vel_attr = f"_vel_{axis}"
        prev_vel = getattr(self, vel_attr, 0.0)
        desired_vel = max(-max_speed, min(max_speed, (target - prev) / max(1e-4, dt)))
        if is_braking and (prev_vel * desired_vel) < 0.0:
            prev_vel = 0.0
        max_dv = self.max_stick_jerk_pct_per_sec2 * self._jerk_profile_scale * dt
        if is_braking:
            max_dv *= 25.0
        dv = desired_vel - prev_vel
        new_vel = desired_vel if abs(dv) <= max_dv else prev_vel + math.copysign(max_dv, dv)
        new_val = prev + (new_vel * dt)
        lo, hi = (prev, target) if prev <= target else (target, prev)
        clamped = max(lo, min(hi, new_val))
        setattr(self, vel_attr, (clamped - prev) / max(1e-4, dt))
        return clamped

    def _circle_ramp_factor(self, dt: float) -> float:
        if self._ramping_down:
            self._ramp_down_elapsed_sec += dt
            dur = max(0.05, self.config.circle_ramp_down_sec)
            p = min(1.0, self._ramp_down_elapsed_sec / dur)
            return 0.5 * (1.0 + math.cos(math.pi * p))
        self._circle_elapsed_sec += dt
        dur = max(0.05, self.config.circle_ramp_up_sec)
        p = min(1.0, self._circle_elapsed_sec / dur)
        return 0.5 * (1.0 - math.cos(math.pi * p))

    def compute(
        self,
        target_cx: float,
        current_area: float,
        target_area: float,
        frame_width: int,
        dt: float,
        *,
        user_lx: float = 0.0,
        user_ly: float = 0.0,
        current_height: Optional[float] = None,
        target_height: Optional[float] = None,
        speed_scale: float = 1.0,
        target_cy: Optional[float] = None,
        frame_height: Optional[int] = None,
        dual_touch_enabled: bool = True,
        vel_x: float = 0.0,
        vel_y: float = 0.0,
        frame_ts: float = 0.0,
        now_ts: float = 0.0,
    ) -> PDOutput:
        """Compute normalized [-1, 1] Roll, Pitch, Yaw, and Throttle commands."""
        vals = [target_cx, current_area, target_area, dt]
        if current_height is not None:
            vals.append(current_height)
        if target_height is not None:
            vals.append(target_height)
        if target_cy is not None:
            vals.append(target_cy)
        if not all(math.isfinite(float(v)) for v in vals):
            self.reset()
            return PDOutput(axes=AxisCommand(), err_x=0.0, norm_area_err=0.0)

        safe_dt = max(1e-3, min(0.05, float(dt)))
        eff_scale = max(0.0, min(1.0, float(speed_scale)))
        if self._reacquire_ramp_duration_sec > 0.0:
            self._reacquire_ramp_elapsed_sec += safe_dt
            p = min(1.0, self._reacquire_ramp_elapsed_sec / self._reacquire_ramp_duration_sec)
            eff_scale *= 0.5 * (1.0 - math.cos(math.pi * p))
            if p >= 1.0:
                self._reacquire_ramp_duration_sec = 0.0

        # Latency compensation: predict target position forward using Kalman velocity
        comp_dt = 0.0
        eff_cx = float(target_cx)
        eff_cy = float(target_cy) if target_cy is not None else None
        if self.latency_comp_enabled and frame_ts > 0.0 and now_ts > frame_ts:
            comp_dt = min(self.latency_comp_max_sec, max(0.0, now_ts - frame_ts))
            eff_cx += float(vel_x) * comp_dt
            if eff_cy is not None:
                eff_cy += float(vel_y) * comp_dt

        max_norm = self.speed_limit_pct * eff_scale

        # Framing lead offset
        desired_lead_x = float(self.config.framing_offset_x_ratio)
        if self.mode == "CIRCLE" and self.config.orbit_auto_lead_framing:
            desired_lead_x = -0.16 * float(self.orbit_direction)
        self._lead_offset_x = (0.12 * desired_lead_x) + (0.88 * self._lead_offset_x)

        # Horizontal error normalized [-1, 1]
        half_w = max(1.0, float(frame_width) * 0.5)
        ref_cx = half_w * (1.0 + self._lead_offset_x)
        raw_err_x = max(-1.0, min(1.0, (eff_cx - ref_cx) / half_w))
        deadzone_x_norm = self.deadzone_x_ratio * 2.0
        err_x = self._soft_deadzone(raw_err_x, deadzone_x_norm)
        raw_d_err_x = 0.0 if self._prev_err_x is None else (err_x - self._prev_err_x) / safe_dt
        self._filt_d_err_x = (0.35 * raw_d_err_x) + (0.65 * self._filt_d_err_x)
        d_err_x = self._filt_d_err_x
        self._prev_err_x = err_x

        # Vertical error normalized [-1, 1]
        # Unified sign convention: throttle > 0 = UP, throttle < 0 = DOWN.
        # If target is below frame center (eff_cy > ref_cy -> err_y > 0), throttle is NEGATIVE.
        err_y = 0.0
        d_err_y = 0.0
        if eff_cy is not None and frame_height is not None and frame_height > 0:
            half_h = max(1.0, float(frame_height) * 0.5)
            ref_cy = half_h * (1.0 + float(self.config.framing_offset_y_ratio))
            raw_err_y = max(-1.0, min(1.0, (eff_cy - ref_cy) / half_h))
            deadzone_y_norm = self.deadzone_y_ratio * 2.0
            err_y = self._soft_deadzone(raw_err_y, deadzone_y_norm)
            raw_d_err_y = 0.0 if self._prev_err_y is None else (err_y - self._prev_err_y) / safe_dt
            self._filt_d_err_y = (0.35 * raw_d_err_y) + (0.65 * self._filt_d_err_y)
            d_err_y = self._filt_d_err_y
            self._prev_err_y = err_y
        else:
            self._prev_err_y = None
            self._filt_d_err_y = 0.0

        throttle_pd = 0.0
        if dual_touch_enabled and err_y != 0.0:
            throttle_pd = self._clamp(
                -((0.35 * err_y) + (0.08 * d_err_y)) * max_norm,
                0.30 * max_norm,
            )

        # Distance error
        raw_area_err = (target_area - current_area) / target_area if target_area > 0.0 else 0.0
        if current_height is not None and target_height is not None and target_height > 0.0:
            raw_h_err = (target_height - current_height) / target_height
            raw_dist_err = raw_h_err if self.mode == "CIRCLE" else (0.75 * raw_h_err + 0.25 * raw_area_err)
        else:
            raw_dist_err = 0.0 if self.mode == "CIRCLE" else raw_area_err

        eff_dist_dz = (
            max(self.deadzone_area_ratio, 0.08)
            if (self.mode == "CIRCLE" and self.min_effective_stick > 1e-6)
            else self.deadzone_area_ratio
        )
        norm_area_err = self._soft_deadzone(raw_dist_err, eff_dist_dz)
        raw_d_area = 0.0 if self._prev_norm_area_err is None else (norm_area_err - self._prev_norm_area_err) / safe_dt
        self._filt_d_area_err = (0.35 * raw_d_area) + (0.65 * self._filt_d_area_err)
        d_norm_area_err = self._filt_d_area_err
        self._prev_norm_area_err = norm_area_err

        yaw_activity = 0.0
        p_roll = d_roll = p_yaw = d_yaw = 0.0
        pre_expo_roll = pre_expo_yaw = 0.0
        yaw_ai = 0.0

        if self.mode == "CIRCLE" and dual_touch_enabled:
            ramp = self._circle_ramp_factor(safe_dt)
            roll_target = self.orbit_direction * self.orbit_speed_pct * ramp
            pre_expo_roll = roll_target
            roll_clamped = self._clamp(roll_target, max_norm)
            self._last_target_roll = roll_clamped
            roll_slew = self._apply_slew_limit(roll_clamped, self._prev_roll, safe_dt, axis="roll")
            self._prev_roll = roll_slew

            omega_scale = 1.0
            if target_height is not None and target_height > 0.0 and frame_width > 0:
                ref_h = max(40.0 * (frame_width / 1280.0), float(frame_width) * 0.18)
                omega_scale = max(0.65, min(1.50, float(target_height) / ref_h))
                if self.min_effective_stick > 1e-6:
                    omega_scale = min(1.15, omega_scale)
            ff_atten = max(0.0, 1.0 - max(0.0, abs(err_x) - 0.08) / 0.22)
            yaw_ff = -self.config.circle_feedforward_yaw_gain * omega_scale * ff_atten * roll_clamped
            if self.min_effective_stick > 1e-6:
                ff_cap = min(0.08, 0.55 * self.orbit_speed_pct)
                yaw_ff = self._clamp(yaw_ff, ff_cap)

            p_yaw = self.kp_yaw * err_x * max_norm
            d_yaw = self.kd_yaw * d_err_x * max_norm
            pre_expo_yaw = yaw_ff + p_yaw + d_yaw
            yaw_pd = self._apply_expo(p_yaw + d_yaw, max_norm)
            yaw_target = self._clamp(yaw_ff + yaw_pd, max_norm)
            self._last_target_yaw = yaw_target
            yaw_ai = self._apply_slew_limit(yaw_target, self._prev_yaw, safe_dt, axis="yaw")
            self._prev_yaw = yaw_ai
            yaw_activity = min(1.0, abs(yaw_ai) / max(1e-4, max_norm))
        else:
            p_roll = self.kp_roll * err_x * max_norm
            d_roll = self.kd_roll * d_err_x * max_norm
            pre_expo_roll = p_roll + d_roll
            roll_expo = self._apply_expo(pre_expo_roll, max_norm)
            self._last_target_roll = roll_expo
            roll_slew = self._apply_slew_limit(roll_expo, self._prev_roll, safe_dt, axis="roll")
            self._prev_roll = roll_slew

            if dual_touch_enabled:
                p_yaw = self.kp_yaw * err_x * max_norm
                d_yaw = self.kd_yaw * d_err_x * max_norm
                pre_expo_yaw = p_yaw + d_yaw
                yaw_expo = self._apply_expo(pre_expo_yaw, max_norm)
                self._last_target_yaw = yaw_expo
                yaw_ai = self._apply_slew_limit(yaw_expo, self._prev_yaw, safe_dt, axis="yaw")
                self._prev_yaw = yaw_ai
                yaw_activity = min(1.0, abs(yaw_ai) / max(1e-4, max_norm))
            else:
                self._prev_yaw = 0.0

        # Yaw-Pitch decoupling (65% suppression while actively yawing)
        pitch_decouple = 1.0 - (0.65 * yaw_activity)
        kp_p = self.kp_pitch_norm * self.backward_pitch_gain_scale if norm_area_err < 0.0 else self.kp_pitch_norm
        p_pitch = kp_p * norm_area_err * pitch_decouple
        d_pitch = self.kd_pitch_norm * d_norm_area_err * pitch_decouple
        pitch_raw = p_pitch + d_pitch
        pitch_expo = self._apply_expo(pitch_raw, max_norm)
        self._last_target_pitch = pitch_expo
        pitch_slew = self._apply_slew_limit(pitch_expo, self._prev_pitch, safe_dt, axis="pitch")
        self._prev_pitch = pitch_slew

        sat_axes: list[str] = []
        if max_norm > 0.0 and abs(roll_slew) >= (max_norm * 0.98):
            sat_axes.append("ROLL")
        if max_norm > 0.0 and abs(pitch_slew) >= (max_norm * 0.98):
            sat_axes.append("PITCH")
        if dual_touch_enabled and max_norm > 0.0 and abs(yaw_ai) >= (max_norm * 0.98):
            sat_axes.append("YAW")

        eff_roll = self._compensate_deadzone(roll_slew, max_norm)
        eff_pitch = self._compensate_deadzone(pitch_slew, max_norm)
        if dual_touch_enabled:
            yaw_coop = self._clamp(yaw_ai + float(user_lx), 1.0)
            thr_coop = self._clamp(throttle_pd + float(user_ly), 1.0)
            eff_yaw = self._compensate_deadzone(yaw_coop, 1.0 if abs(user_lx) > 1e-3 else max_norm)
            eff_thr = self._compensate_deadzone(thr_coop, 1.0)
        else:
            yaw_coop = 0.0
            eff_yaw = 0.0
            eff_thr = 0.0

        out = PDOutput(
            axes=AxisCommand(roll=eff_roll, pitch=eff_pitch, yaw=eff_yaw, throttle=eff_thr),
            err_x=err_x,
            norm_area_err=norm_area_err,
            err_y=err_y,
            soft_deadzone_x=err_x,
            soft_deadzone_dist=norm_area_err,
            p_roll=p_roll,
            d_roll=d_roll,
            p_pitch=p_pitch,
            d_pitch=d_pitch,
            p_yaw=p_yaw,
            d_yaw=d_yaw,
            yaw_pitch_suppress=pitch_decouple,
            pre_expo_roll=pre_expo_roll,
            pre_expo_pitch=pitch_raw,
            pre_expo_yaw=pre_expo_yaw,
            post_slew_roll=roll_slew,
            post_slew_pitch=pitch_slew,
            post_slew_yaw=yaw_ai,
            saturated_axes="|".join(sat_axes),
            latency_comp_dt_sec=comp_dt,
        )
        self._last_pd_out = out
        return out

    def step_slew_only(
        self,
        dt: float,
        *,
        user_lx: float = 0.0,
        user_ly: float = 0.0,
        speed_scale: float = 1.0,
        dual_touch_enabled: bool = True,
    ) -> PDOutput:
        """Advance slew/jerk limiter on intermediate 60 Hz ticks."""
        safe_dt = max(1e-3, min(0.05, float(dt)))
        max_norm = self.speed_limit_pct * max(0.0, min(1.0, float(speed_scale)))

        roll_slew = self._apply_slew_limit(self._clamp(self._last_target_roll, max_norm), self._prev_roll, safe_dt, axis="roll")
        self._prev_roll = roll_slew
        pitch_slew = self._apply_slew_limit(self._clamp(self._last_target_pitch, max_norm), self._prev_pitch, safe_dt, axis="pitch")
        self._prev_pitch = pitch_slew

        if dual_touch_enabled:
            yaw_ai = self._apply_slew_limit(self._clamp(self._last_target_yaw, max_norm), self._prev_yaw, safe_dt, axis="yaw")
            self._prev_yaw = yaw_ai
            yaw_coop = self._clamp(yaw_ai + float(user_lx), 1.0)
            thr_coop = self._clamp(float(user_ly), 1.0)
            eff_yaw = self._compensate_deadzone(yaw_coop, 1.0 if abs(user_lx) > 1e-3 else max_norm)
            eff_thr = self._compensate_deadzone(thr_coop, 1.0)
        else:
            yaw_ai = 0.0
            eff_yaw = 0.0
            eff_thr = 0.0

        eff_roll = self._compensate_deadzone(roll_slew, max_norm)
        eff_pitch = self._compensate_deadzone(pitch_slew, max_norm)
        base = self._last_pd_out
        out = PDOutput(
            axes=AxisCommand(roll=eff_roll, pitch=eff_pitch, yaw=eff_yaw, throttle=eff_thr),
            err_x=base.err_x if base else 0.0,
            norm_area_err=base.norm_area_err if base else 0.0,
            err_y=base.err_y if base else 0.0,
            soft_deadzone_x=base.soft_deadzone_x if base else 0.0,
            soft_deadzone_dist=base.soft_deadzone_dist if base else 0.0,
            p_roll=base.p_roll if base else 0.0,
            d_roll=base.d_roll if base else 0.0,
            p_pitch=base.p_pitch if base else 0.0,
            d_pitch=base.d_pitch if base else 0.0,
            p_yaw=base.p_yaw if base else 0.0,
            d_yaw=base.d_yaw if base else 0.0,
            yaw_pitch_suppress=base.yaw_pitch_suppress if base else 1.0,
            pre_expo_roll=base.pre_expo_roll if base else 0.0,
            pre_expo_pitch=base.pre_expo_pitch if base else 0.0,
            pre_expo_yaw=base.pre_expo_yaw if base else 0.0,
            post_slew_roll=roll_slew,
            post_slew_pitch=pitch_slew,
            post_slew_yaw=yaw_ai,
            saturated_axes=base.saturated_axes if base else "",
        )
        self._last_pd_out = out
        return out

    def compute_yaw_search(self, direction: int, speed_pct: float, dt: float) -> PDOutput:
        """Rotate camera in-place (roll=0, pitch=0) during YAW_SEARCH."""
        safe_dt = max(1e-3, min(0.05, float(dt)))
        dir_sign = 1.0 if direction >= 0 else -1.0
        yaw_target = dir_sign * max(0.0, min(self.speed_limit_pct, float(speed_pct)))
        roll_slew = self._apply_slew_limit(0.0, self._prev_roll, safe_dt, axis="roll")
        pitch_slew = self._apply_slew_limit(0.0, self._prev_pitch, safe_dt, axis="pitch")
        yaw_ai = self._apply_slew_limit(yaw_target, self._prev_yaw, safe_dt, axis="yaw")
        self._prev_roll = roll_slew
        self._prev_pitch = pitch_slew
        self._prev_yaw = yaw_ai
        return PDOutput(
            axes=AxisCommand(roll=0.0, pitch=0.0, yaw=yaw_ai, throttle=0.0),
            err_x=0.0,
            norm_area_err=0.0,
            post_slew_roll=0.0,
            post_slew_pitch=0.0,
            post_slew_yaw=yaw_ai,
        )
