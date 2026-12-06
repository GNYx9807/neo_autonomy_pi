"""Autonomy control state machine (IDLE -> READY -> FOLLOW/CIRCLE -> COAST -> YAW_SEARCH -> HOVER)."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Optional

from neo.actuator.base import AxisCommand, TouchActuator
from neo.config import NeoConfig
from neo.control.modes import AutonomyState, FlightMode
from neo.control.pd_controller import PDController, PDOutput
from neo.control.presets import get_preset
from neo.safety.guard import SafetyGuard
from neo.safety.health import Alert
from neo.vision.tracker import TargetTracker, TrackResult


@dataclass
class ControlStepResult:
    state: AutonomyState
    pd_output: Optional[PDOutput]
    axes_sent: Optional[AxisCommand]
    alert: Optional[Alert] = None


class ControlStateMachine:
    """Preserves original FOLLOW/CIRCLE/COAST/YAW_SEARCH/reacquire/E-stop behavior without RTH."""

    def __init__(
        self,
        config: NeoConfig,
        pd: PDController,
        tracker: TargetTracker,
        actuator: TouchActuator,
        guard: SafetyGuard,
    ) -> None:
        self.config = config
        self.pd = pd
        self.tracker = tracker
        self.actuator = actuator
        self.guard = guard

        self.state: AutonomyState = AutonomyState.IDLE
        self.flight_mode: FlightMode = FlightMode.FOLLOW
        self.flight_profile: str = config.control.default_profile
        self.safe_mode_enabled: bool = config.control.safe_mode_enabled_default
        self.max_speed_pct: int = int(round(config.control.safe_mode_speed_limit * 100))

        self._was_coasting: bool = False
        self._yaw_search_start_ts: float = 0.0
        self._yaw_search_dir: int = 1
        self._last_err_x_sign: int = 1
        self._last_track_seq: int = 0
        self._last_inf_frame_ts: float = 0.0
        self._ego_motion_ema_px: float = 0.0

        self.apply_profile(self.flight_profile)

    @property
    def is_flying_autonomous(self) -> bool:
        return self.state in (
            AutonomyState.FOLLOW,
            AutonomyState.CIRCLE,
            AutonomyState.COAST,
            AutonomyState.YAW_SEARCH,
        )

    def set_ready(self) -> None:
        if not self.is_flying_autonomous:
            self.state = AutonomyState.READY

    def apply_profile(self, profile_name: str) -> None:
        preset = get_preset(profile_name)
        self.flight_profile = preset.name
        self.pd.kp_roll = preset.kp_roll
        self.pd.kp_yaw = preset.kp_yaw
        self.pd.kp_pitch_norm = preset.kp_pitch_norm
        self.pd.kd_roll = self.config.control.kd_roll * preset.kd_scale
        self.pd.kd_yaw = self.config.control.kd_yaw * preset.kd_scale
        self.pd.kd_pitch_norm = self.config.control.kd_pitch_norm * preset.kd_scale
        self.pd.set_expo_factor(preset.expo_factor)
        self.pd.set_slew_rate(preset.slew_rate)
        self.pd.set_jerk_scale(preset.jerk_scale)
        self.tracker.set_ema_alphas(preset.alpha_pos, preset.alpha_area)

    def set_flight_mode(self, mode: FlightMode) -> None:
        if self.is_flying_autonomous:
            self.stop_tracking(emergency=False)
        self.flight_mode = mode
        if mode in (FlightMode.FOLLOW, FlightMode.CIRCLE):
            self.pd.set_mode(mode.value)

    def set_max_speed_pct(self, pct: int) -> int:
        clamped = max(20, min(100, int(pct)))
        if self.safe_mode_enabled:
            limit_pct = int(round(self.config.control.safe_mode_speed_limit * 100))
            clamped = min(clamped, limit_pct)
        self.max_speed_pct = clamped
        self.pd.set_speed_limit(clamped / 100.0)
        return clamped

    def start_tracking(self) -> bool:
        if self.flight_mode == FlightMode.MANUAL:
            return False
        if self.tracker.locked_track_id is None or self.tracker.target_area is None:
            return False
        self.actuator.clear_estop_latch()
        self.pd.reset()
        self.pd.set_mode(self.flight_mode.value)
        self._was_coasting = False
        self._last_track_seq = 0
        self._last_inf_frame_ts = 0.0
        self._ego_motion_ema_px = 0.0
        self.tracker.set_yaw_search_active(False)
        self.tracker.set_ego_motion_px(0.0)
        self.state = (
            AutonomyState.CIRCLE if self.flight_mode == FlightMode.CIRCLE else AutonomyState.FOLLOW
        )
        return True

    def stop_tracking(self, emergency: bool = False) -> bool:
        ok = self.actuator.release_all(emergency=emergency)
        self._was_coasting = False
        self.tracker.set_yaw_search_active(False)
        self.tracker.set_ego_motion_px(0.0)
        self.state = AutonomyState.HOVER if emergency else AutonomyState.READY
        return ok

    def emergency_stop(self, reason: str = "USER_ESTOP") -> Alert:
        ok = self.guard.trigger_estop(reason, self.actuator)
        self._was_coasting = False
        self.tracker.set_yaw_search_active(False)
        self.tracker.set_ego_motion_px(0.0)
        self.state = AutonomyState.HOVER
        if ok:
            return Alert("warning", "HOVER", "Acil durdurma aktif. Dron havada sabit.")
        return Alert(
            "critical",
            "Sanal Joystick Bırakılamadı! Kontrolü Devralın",
            "Sanal joystick bırakma komutu başarısız oldu! Kontrolü derhal devralın.",
        )

    def step(
        self,
        *,
        dt: float,
        now: float,
        frame_w: int,
        frame_h: int,
        track_res: Optional[TrackResult],
        last_fresh_frame_ts: float,
        user_lx: float = 0.0,
        user_ly: float = 0.0,
        check_ui_heartbeat: bool = True,
    ) -> ControlStepResult:
        if not self.is_flying_autonomous:
            return ControlStepResult(state=self.state, pd_output=None, axes_sent=None)

        if frame_h > frame_w and frame_w > 0:
            self.stop_tracking(emergency=True)
            return ControlStepResult(
                state=self.state,
                pd_output=None,
                axes_sent=None,
                alert=Alert("critical", "Telefon Dikey Konumda!", "Otonomi durduruldu."),
            )

        inf_ts = track_res.frame_ts if (track_res is not None and track_res.frame_ts > 0.0) else 0.0
        wd_alert = self.guard.check_watchdogs(
            is_flying=True,
            now=now,
            last_fresh_frame_ts=last_fresh_frame_ts,
            last_inference_ts=inf_ts,
            check_ui_heartbeat=check_ui_heartbeat,
        )
        if wd_alert is not None:
            self.stop_tracking(emergency=True)
            return ControlStepResult(state=self.state, pd_output=None, axes_sent=None, alert=wd_alert)

        if track_res is None or self.tracker.target_area is None:
            return ControlStepResult(state=self.state, pd_output=None, axes_sent=None)

        # Exit YAW_SEARCH on reacquisition
        if self.state == AutonomyState.YAW_SEARCH and (
            track_res.locked_target is not None or track_res.reacquired
        ):
            self.tracker.set_yaw_search_active(False)
            self.pd.begin_reacquire_ramp(0.45)
            self.state = (
                AutonomyState.CIRCLE if self.flight_mode == FlightMode.CIRCLE else AutonomyState.FOLLOW
            )

        # Target lost -> YAW_SEARCH or HOVER
        if track_res.target_lost:
            if self.state == AutonomyState.YAW_SEARCH:
                if (now - self._yaw_search_start_ts) >= self.config.control.yaw_search_duration_sec:
                    self.stop_tracking(emergency=False)
                    self.tracker.clear_target()
                    return ControlStepResult(
                        state=self.state,
                        pd_output=None,
                        axes_sent=None,
                        alert=Alert("warning", "Hedef Kayboldu", "Hedef bulunamadı. Dron sabitlendi."),
                    )
            else:
                safe_off = self.pd.speed_limit_pct > (self.config.control.safe_mode_speed_limit + 1e-6)
                if (
                    self.config.control.yaw_search_enabled
                    and safe_off
                    and self.actuator.supports_dual_touch
                ):
                    self.state = AutonomyState.YAW_SEARCH
                    self._yaw_search_start_ts = now
                    self._yaw_search_dir = (
                        (1 if track_res.target_vel_x >= 0.0 else -1)
                        if abs(track_res.target_vel_x) >= 10.0
                        else self._last_err_x_sign
                    )
                    self.tracker.set_yaw_search_active(True)
                else:
                    self.stop_tracking(emergency=False)
                    self.tracker.clear_target()
                    return ControlStepResult(
                        state=self.state,
                        pd_output=None,
                        axes_sent=None,
                        alert=Alert("warning", "Hedef Kayboldu", "Hedef 1.2 sn bulunamadı. Dron sabitlendi."),
                    )

        pd_out: Optional[PDOutput] = None
        if self.state == AutonomyState.YAW_SEARCH:
            pd_out = self.pd.compute_yaw_search(
                direction=self._yaw_search_dir,
                speed_pct=self.config.control.yaw_search_speed_pct,
                dt=dt,
            )
        elif track_res.is_coasting:
            self.state = AutonomyState.COAST
            if not self._was_coasting:
                self.pd.sync_slew_to_zero()
                self._was_coasting = True
            safe_off = self.pd.speed_limit_pct > (self.config.control.safe_mode_speed_limit + 1e-6)
            if (
                self.config.control.coast_soft_taper_enabled
                and safe_off
                and track_res.coast_taper > 0.0
                and track_res.smooth_cx is not None
            ):
                pd_out = self.pd.compute(
                    target_cx=track_res.smooth_cx,
                    current_area=self.tracker.target_area,
                    target_area=self.tracker.target_area,
                    frame_width=frame_w,
                    dt=dt,
                    user_lx=user_lx,
                    user_ly=user_ly,
                    speed_scale=min(0.5, track_res.coast_taper),
                    target_cy=track_res.smooth_cy,
                    frame_height=frame_h,
                    dual_touch_enabled=self.actuator.supports_dual_touch,
                )
            else:
                pd_out = PDOutput(axes=AxisCommand(), err_x=0.0, norm_area_err=0.0)
        else:
            if track_res.locked_target is None and track_res.smooth_cx is None:
                return ControlStepResult(state=self.state, pd_output=None, axes_sent=None)
            self.state = (
                AutonomyState.CIRCLE if self.flight_mode == FlightMode.CIRCLE else AutonomyState.FOLLOW
            )
            if self._was_coasting or track_res.reacquired:
                self._was_coasting = False
                self.pd.begin_reacquire_ramp(0.45)

            target_cx = track_res.smooth_cx if track_res.smooth_cx is not None else track_res.locked_target.cx  # type: ignore[union-attr]
            target_cy = track_res.smooth_cy if track_res.smooth_cy is not None else (track_res.locked_target.cy if track_res.locked_target else None)
            cur_area = track_res.smooth_area if track_res.smooth_area is not None else track_res.locked_target.area  # type: ignore[union-attr]
            cur_h = track_res.smooth_height if track_res.smooth_height is not None else (track_res.locked_target.height if track_res.locked_target else None)
            speed_scale = 0.5 if track_res.track_state == "VISUAL_FALLBACK" else 1.0

            if track_res.seq != self._last_track_seq:
                inf_dt = (
                    (track_res.frame_ts - self._last_inf_frame_ts)
                    if (self._last_inf_frame_ts > 0.0 and track_res.frame_ts > self._last_inf_frame_ts)
                    else dt
                )
                self._last_track_seq = track_res.seq
                self._last_inf_frame_ts = track_res.frame_ts
                pd_out = self.pd.compute(
                    target_cx=target_cx,
                    current_area=cur_area,
                    target_area=self.tracker.target_area,
                    frame_width=frame_w,
                    dt=inf_dt,
                    user_lx=user_lx,
                    user_ly=user_ly,
                    current_height=cur_h,
                    target_height=self.tracker.target_height,
                    speed_scale=speed_scale,
                    target_cy=target_cy,
                    frame_height=frame_h,
                    dual_touch_enabled=self.actuator.supports_dual_touch,
                    vel_x=track_res.target_vel_x,
                    vel_y=track_res.target_vel_y,
                    frame_ts=track_res.frame_ts,
                    now_ts=now,
                )
                if abs(pd_out.err_x) > 1e-4:
                    self._last_err_x_sign = 1 if pd_out.err_x >= 0.0 else -1
            else:
                pd_out = self.pd.step_slew_only(
                    dt=dt,
                    user_lx=user_lx,
                    user_ly=user_ly,
                    speed_scale=speed_scale,
                    dual_touch_enabled=self.actuator.supports_dual_touch,
                )

        if self.config.control.ego_comp_enabled and pd_out is not None:
            yaw_norm = pd_out.post_slew_yaw
            raw_ego = 0.0 if abs(yaw_norm) < 0.05 else (-yaw_norm * (self.config.control.ego_yaw_ratio_per_unit * frame_w) * dt)
            self._ego_motion_ema_px = (0.4 * raw_ego) + (0.6 * self._ego_motion_ema_px)
            self.tracker.set_ego_motion_px(self._ego_motion_ema_px)
        else:
            self._ego_motion_ema_px = 0.0
            self.tracker.set_ego_motion_px(0.0)

        axes_sent = pd_out.axes if pd_out is not None else None
        if axes_sent is not None:
            ok = self.actuator.send_axes(axes_sent, autonomous=True)
            if not ok and self.actuator.is_estop_latched:
                self.state = AutonomyState.HOVER
                return ControlStepResult(state=self.state, pd_output=pd_out, axes_sent=None)
        return ControlStepResult(state=self.state, pd_output=pd_out, axes_sent=axes_sent)
