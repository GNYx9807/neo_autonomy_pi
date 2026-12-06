"""Lightweight pure-Python 2D constant-velocity Kalman filter."""

from __future__ import annotations

from typing import Tuple


class Kalman2D:
    """4-state [cx, cy, vx, vy] constant-velocity 2D Kalman filter."""

    def __init__(self) -> None:
        self.cx: float = 0.0
        self.cy: float = 0.0
        self.vx: float = 0.0
        self.vy: float = 0.0
        self._px = [100.0, 0.0, 100.0]
        self._py = [100.0, 0.0, 100.0]
        self.initialized: bool = False

    def reset(self) -> None:
        self.cx = self.cy = self.vx = self.vy = 0.0
        self._px = [100.0, 0.0, 100.0]
        self._py = [100.0, 0.0, 100.0]
        self.initialized = False

    def init_state(self, cx: float, cy: float) -> None:
        self.cx = float(cx)
        self.cy = float(cy)
        self.vx = 0.0
        self.vy = 0.0
        self._px = [25.0, 0.0, 25.0]
        self._py = [25.0, 0.0, 25.0]
        self.initialized = True

    @staticmethod
    def _predict_1d(pos: float, vel: float, cov: list[float], dt: float) -> Tuple[float, float, list[float]]:
        d = 0.92
        new_pos = pos + vel * dt
        new_vel = vel * d
        p00, p01, p11 = cov
        q_pos = 4.0
        q_vel = 80.0 * dt
        np00 = p00 + 2.0 * dt * p01 + (dt * dt) * p11 + q_pos
        np01 = d * (p01 + dt * p11)
        np11 = (d * d) * p11 + q_vel
        return new_pos, new_vel, [np00, np01, np11]

    @staticmethod
    def _update_1d(pos: float, vel: float, cov: list[float], meas: float) -> Tuple[float, float, list[float]]:
        p00, p01, p11 = cov
        r_meas = 9.0
        s = p00 + r_meas
        k0 = p00 / s
        k1 = p01 / s
        innov = meas - pos
        new_pos = pos + k0 * innov
        new_vel = vel + k1 * innov
        np00 = (1.0 - k0) * p00
        np01 = (1.0 - k0) * p01
        np11 = p11 - k1 * p01
        return new_pos, new_vel, [np00, np01, np11]

    def predict(self, dt: float) -> Tuple[float, float]:
        if not self.initialized:
            return (0.0, 0.0)
        safe_dt = max(1e-3, min(0.5, float(dt)))
        self.cx, self.vx, self._px = self._predict_1d(self.cx, self.vx, self._px, safe_dt)
        self.cy, self.vy, self._py = self._predict_1d(self.cy, self.vy, self._py, safe_dt)
        return (self.cx, self.cy)

    def update(self, cx: float, cy: float, dt: float = 0.033) -> Tuple[float, float]:
        if not self.initialized:
            self.init_state(cx, cy)
            return (self.cx, self.cy)
        self.predict(dt)
        self.cx, self.vx, self._px = self._update_1d(self.cx, self.vx, self._px, float(cx))
        self.cy, self.vy, self._py = self._update_1d(self.cy, self.vy, self._py, float(cy))
        return (self.cx, self.cy)
