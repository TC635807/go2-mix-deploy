"""Goal / Waypoint Navigation Layer sitting strictly above (vx, vy, wz).

Converts a target world-frame goal (or sequence of waypoints) and the robot's
current pose ``(x, y, yaw)`` into smooth, body-frame velocity commands
``(vx, vy, wz)`` for any velocity-tracking locomotion controller
(``MixControllerV2``, ``PolicyController``, ``ParkourController``, etc.).

Design principles:
1. Zero SLAM / mapping dependency: only requires current ``(x, y, yaw)``
   (from MuJoCo ground-truth, ``/go2/odom``, or external localization) and
   a target ``(gx, gy[, gyaw])``.
2. Terrain-aware envelope: accepts an optional ``mode`` (``"rough"`` vs
   ``"stones"`` from ``TerrainSkillRouterV2``). On stepping stones, caps
   cruise speed to the policy's sweet spot (~0.42 m/s), preserves minimum
   forward momentum so the robot does not stall mid-stone, and uses gentle
   heading + lateral centering so it stays on the stone corridor.
3. Hysteretic alignment & arrival: avoids chatter when turning in place or
   settling at the goal, with per-axis slew-rate limiting on ``(vx, vy, wz)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np


def wrap_pi(angle: float) -> float:
    """Wrap angle in radians to ``[-pi, pi]``."""
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def yaw_from_quat_wxyz(quat_wxyz: Sequence[float]) -> float:
    """Extract world yaw (rad) from quaternion ``(w, x, y, z)``."""
    w, x, y, z = (float(quat_wxyz[0]), float(quat_wxyz[1]),
                  float(quat_wxyz[2]), float(quat_wxyz[3]))
    return float(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


@dataclass
class Waypoint:
    """World-frame navigation target."""

    x: float
    y: float
    yaw: Optional[float] = None  # Optional final heading (rad); None = ignore


@dataclass
class NavConfig:
    """Tuning parameters for ``GoalNavigator``."""

    # ---- General terrain ("rough") envelope ----
    max_vx: float = 0.70          # m/s
    min_vx: float = 0.0           # m/s (no backward backing by default)
    max_vy: float = 0.25          # m/s
    max_wz: float = 0.80          # rad/s
    k_pos: float = 0.85           # 1/s proportional gain on distance -> vx
    k_y: float = 0.60             # 1/s proportional gain on body-y error -> vy
    k_yaw: float = 1.40           # 1/s proportional gain on heading error -> wz
    vy_enable_dist: float = 1.0   # enable lateral trim within this distance (m)

    # ---- Pure Pursuit segment lookahead ----
    lookahead_dist: float = 1.5   # m lookahead along start->goal corridor (<=0 disables)

    # ---- Stepping-stones ("stones") envelope ----
    stones_max_vx: float = 0.42   # m/s sweet spot for 30x30cm stepping stones
    stones_min_vx: float = 0.35   # m/s keep forward momentum when > stones_slow_dist
    stones_slow_dist: float = 0.45  # m start ramping vx down near final goal
    stones_max_vy: float = 0.0    # m/s avoid lateral shuffling on narrow 30cm stones
    stones_max_wz: float = 0.35   # rad/s steering authority for v6_5700 heading-tuned expert
    stones_k_y: float = 0.0       # 1/s
    stones_k_yaw: float = 0.90    # 1/s
    pit_preview_thresh: float = 0.08  # early slowdown when forward scan sees deep pits + islands

    # ---- Turn-in-place hysteresis (general terrain) ----
    align_enter_rad: float = 0.85   # ~49 deg: pause vx and turn in place
    align_exit_rad: float = 0.35    # ~20 deg: resume forward approach
    stones_align_rad: float = 1.15  # ~66 deg: only turn in place on stones if very misaligned

    # ---- Arrival tolerances & hysteresis ----
    pos_tol: float = 0.20          # m final goal position tolerance
    waypoint_tol: float = 0.35     # m intermediate waypoint pass-through tolerance
    yaw_tol: float = 0.18          # rad (~10 deg) final yaw alignment tolerance
    reengage_margin: float = 0.15  # m drift beyond pos_tol before leaving REACHED

    # ---- Slew-rate limits (m/s^2 and rad/s^2) ----
    acc_vx: float = 1.2
    acc_vy: float = 0.8
    acc_wz: float = 2.0

    # ---- Stall-Break pulse (breaks deterministic fixed-point deadlocks on stones) ----
    stall_break_enabled: bool = True
    stall_dist_thresh: float = 0.04  # m displacement below which robot is considered stalled
    stall_trigger_s: float = 0.80    # s of zero-progress in APPROACH before pulsing
    stall_pulse_s: float = 0.45      # s duration of unstick pulse
    stall_dvx: float = 0.22          # m/s forward boost during pulse
    stall_dwz: float = 0.15          # rad/s alternating yaw perturbation during pulse


@dataclass
class NavStatus:
    """Per-step diagnostic output from ``GoalNavigator.compute``."""

    state: str                    # IDLE | ALIGN | APPROACH | FINAL_YAW | REACHED
    cmd: Tuple[float, float, float]
    dist: float
    heading_err: float
    goal_idx: int
    total_goals: int
    mode: str
    goal: Optional[Waypoint]


class GoalNavigator:
    """Closed-loop waypoint / goal navigator outputting ``(vx, vy, wz)``."""

    def __init__(self, config: Optional[NavConfig] = None):
        self.cfg = config or NavConfig()
        self._waypoints: List[Waypoint] = []
        self._idx: int = 0
        self._state: str = "IDLE"
        self._aligning: bool = False
        self._last_cmd: np.ndarray = np.zeros(3, dtype=np.float64)
        self._seg_start: Optional[Tuple[float, float]] = None
        self._stall_anchor: Optional[Tuple[float, float]] = None
        self._stall_t: float = 0.0
        self._pulse_rem: float = 0.0
        self._pulse_cnt: int = 0

    # ------------------------------------------------------------------ Goal API
    def set_goal(self, x: float, y: float, yaw: Optional[float] = None) -> None:
        """Replace current mission with a single world-frame goal."""
        self.set_waypoints([Waypoint(float(x), float(y), None if yaw is None else float(yaw))])

    def set_waypoints(self, waypoints: Iterable[Waypoint | Sequence[float]]) -> None:
        """Replace current mission with a sequence of waypoints."""
        parsed: List[Waypoint] = []
        for wp in waypoints:
            if isinstance(wp, Waypoint):
                parsed.append(wp)
            else:
                seq = list(wp)
                if len(seq) == 2:
                    parsed.append(Waypoint(float(seq[0]), float(seq[1]), None))
                elif len(seq) >= 3:
                    parsed.append(Waypoint(float(seq[0]), float(seq[1]), float(seq[2])))
                else:
                    raise ValueError(f"Waypoint requires 2 or 3 values, got {seq!r}")
        self._waypoints = parsed
        self._idx = 0
        self._aligning = False
        self._seg_start = None
        self._stall_anchor = None
        self._stall_t = 0.0
        self._pulse_rem = 0.0
        self._pulse_cnt = 0
        self._state = "APPROACH" if parsed else "IDLE"

    def clear_goals(self) -> None:
        """Clear mission and command zero velocity."""
        self._waypoints = []
        self._idx = 0
        self._aligning = False
        self._seg_start = None
        self._stall_anchor = None
        self._stall_t = 0.0
        self._pulse_rem = 0.0
        self._pulse_cnt = 0
        self._state = "IDLE"

    def reset(self) -> None:
        """Reset slew-rate filter and restart from the first waypoint."""
        self._idx = 0
        self._aligning = False
        self._seg_start = None
        self._stall_anchor = None
        self._stall_t = 0.0
        self._pulse_rem = 0.0
        self._pulse_cnt = 0
        self._last_cmd[:] = 0.0
        self._state = "APPROACH" if self._waypoints else "IDLE"

    @property
    def waypoints(self) -> List[Waypoint]:
        return list(self._waypoints)

    @property
    def current_goal(self) -> Optional[Waypoint]:
        if not self._waypoints or self._idx >= len(self._waypoints):
            return None
        return self._waypoints[self._idx]

    @property
    def reached(self) -> bool:
        return self._state == "REACHED"

    @property
    def state(self) -> str:
        return self._state

    @staticmethod
    def parse_waypoints_str(spec: str) -> List[Waypoint]:
        """Parse ``'x1,y1; x2,y2,yaw2; ...'`` into a list of ``Waypoint``."""
        out: List[Waypoint] = []
        for chunk in spec.split(";"):
            chunk = chunk.strip()
            if not chunk:
                continue
            parts = [float(p.strip()) for p in chunk.split(",")]
            if len(parts) == 2:
                out.append(Waypoint(parts[0], parts[1], None))
            elif len(parts) == 3:
                out.append(Waypoint(parts[0], parts[1], parts[2]))
            else:
                raise ValueError(f"Invalid waypoint chunk {chunk!r}; expected 'x,y' or 'x,y,yaw'")
        return out

    # -------------------------------------------------------------- Control Law
    def _slew_limit(self, raw_cmd: np.ndarray, dt: float) -> np.ndarray:
        if dt <= 0.0:
            self._last_cmd = raw_cmd.copy()
            return raw_cmd
        c = self.cfg
        max_delta = np.array([c.acc_vx * dt, c.acc_vy * dt, c.acc_wz * dt], dtype=np.float64)
        delta = np.clip(raw_cmd - self._last_cmd, -max_delta, max_delta)
        self._last_cmd = self._last_cmd + delta
        return self._last_cmd.copy()

    def compute(
        self,
        x: float,
        y: float,
        yaw: float,
        dt: float = 0.02,
        mode: str = "rough",
    ) -> NavStatus:
        """Compute body-frame ``(vx, vy, wz)`` given current pose ``(x, y, yaw)``."""
        c = self.cfg
        n_goals = len(self._waypoints)
        if n_goals == 0:
            self._state = "IDLE"
            cmd = self._slew_limit(np.zeros(3, dtype=np.float64), dt)
            return NavStatus("IDLE", (float(cmd[0]), float(cmd[1]), float(cmd[2])),
                             0.0, 0.0, 0, 0, mode, None)

        # Advance through intermediate waypoints smoothly without stopping
        while self._idx < n_goals - 1:
            g = self._waypoints[self._idx]
            if math.hypot(g.x - x, g.y - y) <= c.waypoint_tol:
                self._seg_start = (g.x, g.y)
                self._idx += 1
                self._aligning = False
            else:
                break

        goal = self._waypoints[self._idx]
        if self._seg_start is None:
            self._seg_start = (float(x), float(y))

        dx = goal.x - float(x)
        dy = goal.y - float(y)
        dist = math.hypot(dx, dy)

        # Pure Pursuit lookahead point along segment (_seg_start -> goal)
        # Prevents distant goals from diluting cross-track steering or amplifying ey_body.
        tx, ty = goal.x, goal.y
        if c.lookahead_dist > 0.0 and dist > c.lookahead_dist:
            sx, sy = self._seg_start
            vx_s, vy_s = goal.x - sx, goal.y - sy
            seg_len = math.hypot(vx_s, vy_s)
            if seg_len > 1e-4:
                ux, uy = vx_s / seg_len, vy_s / seg_len
                proj = (float(x) - sx) * ux + (float(y) - sy) * uy
                s_la = min(seg_len, max(0.0, proj) + c.lookahead_dist)
                tx = sx + s_la * ux
                ty = sy + s_la * uy

        tdx = tx - float(x)
        tdy = ty - float(y)
        bearing = math.atan2(tdy, tdx)
        heading_err = wrap_pi(bearing - float(yaw))

        cy = math.cos(float(yaw))
        sy = math.sin(float(yaw))
        ex_body = cy * tdx + sy * tdy
        ey_body = -sy * tdx + cy * tdy

        is_final = (self._idx == n_goals - 1)
        is_stones = (mode == "stones")

        # Check REACHED hysteresis on the final goal
        if self._state == "REACHED":
            if dist > c.pos_tol + c.reengage_margin:
                self._state = "APPROACH"
                self._aligning = False
            elif is_final and goal.yaw is not None and abs(wrap_pi(goal.yaw - float(yaw))) > c.yaw_tol * 1.5:
                self._state = "FINAL_YAW"
            else:
                cmd = self._slew_limit(np.zeros(3, dtype=np.float64), dt)
                return NavStatus("REACHED", (float(cmd[0]), float(cmd[1]), float(cmd[2])),
                                 dist, heading_err, self._idx, n_goals, mode, goal)

        # Check arrival at final goal position
        if is_final and dist <= c.pos_tol:
            if goal.yaw is not None:
                yaw_err = wrap_pi(goal.yaw - float(yaw))
                if abs(yaw_err) <= c.yaw_tol:
                    self._state = "REACHED"
                    raw = np.zeros(3, dtype=np.float64)
                else:
                    self._state = "FINAL_YAW"
                    max_wz = c.stones_max_wz if is_stones else c.max_wz
                    k_yaw = c.stones_k_yaw if is_stones else c.k_yaw
                    wz = float(np.clip(k_yaw * yaw_err, -max_wz, max_wz))
                    raw = np.array([0.0, 0.0, wz], dtype=np.float64)
                cmd = self._slew_limit(raw, dt)
                return NavStatus(self._state, (float(cmd[0]), float(cmd[1]), float(cmd[2])),
                                 dist, yaw_err, self._idx, n_goals, mode, goal)
            else:
                self._state = "REACHED"
                cmd = self._slew_limit(np.zeros(3, dtype=np.float64), dt)
                return NavStatus("REACHED", (float(cmd[0]), float(cmd[1]), float(cmd[2])),
                                 dist, heading_err, self._idx, n_goals, mode, goal)

        # Active navigation toward `goal`
        if is_stones:
            # On stepping stones: keep steady forward momentum along corridor,
            # use gentle yaw + lateral centering so feet stay on stone tops.
            if abs(heading_err) > c.stones_align_rad:
                self._aligning = True
            elif abs(heading_err) < c.align_exit_rad:
                self._aligning = False

            wz = float(np.clip(c.stones_k_yaw * heading_err, -c.stones_max_wz, c.stones_max_wz))
            if self._aligning:
                self._state = "ALIGN"
                vx = 0.0
                vy = 0.0
            else:
                self._state = "APPROACH"
                cos_scale = max(0.0, math.cos(heading_err))
                vx = min(c.stones_max_vx, c.k_pos * dist) * cos_scale
                if dist > c.stones_slow_dist and cos_scale > 0.5:
                    vx = max(vx, c.stones_min_vx)
                vy = float(np.clip(c.stones_k_y * ey_body, -c.stones_max_vy, c.stones_max_vy))
        else:
            # General terrain: turn-in-place hysteresis for large heading error,
            # smooth forward + near-goal lateral trim otherwise.
            if abs(heading_err) > c.align_enter_rad:
                self._aligning = True
            elif abs(heading_err) < c.align_exit_rad:
                self._aligning = False

            wz = float(np.clip(c.k_yaw * heading_err, -c.max_wz, c.max_wz))
            if self._aligning:
                self._state = "ALIGN"
                vx = 0.0
                vy = 0.0
            else:
                self._state = "APPROACH"
                cos_scale = max(0.0, math.cos(heading_err))
                # If approaching intermediate waypoint, keep cruise speed up
                eff_dist = dist if is_final else max(dist, c.max_vx / max(c.k_pos, 1e-3))
                vx = float(np.clip(min(c.max_vx, c.k_pos * eff_dist) * cos_scale, c.min_vx, c.max_vx))
                if dist <= c.vy_enable_dist and ex_body > -0.1:
                    vy = float(np.clip(c.k_y * ey_body, -c.max_vy, c.max_vy))
                else:
                    vy = 0.0

        raw = np.array([vx, vy, wz], dtype=np.float64)
        cmd = self._slew_limit(raw, dt)

        # Stall-Break pulse: if stuck in APPROACH (e.g. deterministic 3-leg fixed point on stones),
        # briefly perturb (vx, wz) to break o_{t+1} == o_t deadlock without altering normal cruise.
        if c.stall_break_enabled and self._state == "APPROACH" and dt > 0.0:
            if self._pulse_rem > 0.0:
                sgn = 1.0 if (self._pulse_cnt % 2 == 1) else -1.0
                cmd[0] = float(np.clip(cmd[0] + c.stall_dvx, 0.0, 0.85))
                cmd[2] = float(np.clip(cmd[2] + sgn * c.stall_dwz, -0.50, 0.50))
                self._pulse_rem -= dt
                if self._pulse_rem <= 0.0:
                    self._stall_anchor = (float(x), float(y))
                    self._stall_t = 0.0
            else:
                if self._stall_anchor is None:
                    self._stall_anchor = (float(x), float(y))
                if math.hypot(float(x) - self._stall_anchor[0], float(y) - self._stall_anchor[1]) >= c.stall_dist_thresh:
                    self._stall_anchor = (float(x), float(y))
                    self._stall_t = 0.0
                else:
                    self._stall_t += dt
                    if self._stall_t >= c.stall_trigger_s:
                        self._pulse_rem = c.stall_pulse_s
                        self._pulse_cnt += 1
                        self._stall_t = 0.0
        else:
            self._stall_anchor = None
            self._stall_t = 0.0
            self._pulse_rem = 0.0

        return NavStatus(self._state, (float(cmd[0]), float(cmd[1]), float(cmd[2])),
                         dist, heading_err, self._idx, n_goals, mode, goal)

    def compute_from_quat(
        self,
        pos_xyz: Sequence[float],
        quat_wxyz: Sequence[float],
        dt: float = 0.02,
        mode: str = "rough",
    ) -> NavStatus:
        """Convenience wrapper accepting 3D position and ``(w, x, y, z)`` quaternion."""
        return self.compute(float(pos_xyz[0]), float(pos_xyz[1]),
                            yaw_from_quat_wxyz(quat_wxyz), dt=dt, mode=mode)


class NavigatedController:
    """Thin wrapper placing ``GoalNavigator`` strictly above any velocity-commanded controller.

    On every 50 Hz ``update(state, t)`` call:
    1. Reads current pose ``(x, y, yaw)`` from ``pose_fn(state, t)``.
    2. Detects active terrain mode (``"stones"`` if inner policy is a
       ``TerrainSkillRouterV2`` currently on stones, else ``"rough"``).
    3. Computes ``(vx, vy, wz)`` via ``GoalNavigator`` and sets ``inner.command``.
    4. Delegates to ``inner.update(state, t)``.
    """

    def __init__(
        self,
        inner,
        navigator: GoalNavigator,
        pose_fn,
        dt: float = 0.02,
    ):
        self.inner = inner
        self.navigator = navigator
        self.pose_fn = pose_fn
        self.dt = float(dt)
        self.name = f"nav({getattr(inner, 'name', 'ctrl')})"
        self.last_status: Optional[NavStatus] = None
        self._last_t: Optional[float] = None

    @property
    def command(self):
        return self.inner.command

    @command.setter
    def command(self, val) -> None:
        self.inner.command = val

    def reset(self) -> None:
        self.navigator.reset()
        self.inner.reset()
        self.last_status = None
        self._last_t = None

    def _active_mode(self) -> str:
        pol = getattr(self.inner, "policy", None)
        if pol is None:
            return "rough"
        if str(getattr(pol, "active_expert", "rough")) == "stones":
            return "stones"
        # Early pit preview slowdown: switch nav envelope before slamming into stone edge at high vx
        # Require both pit_frac and stone_frac (island signature) so stairs never trigger slowdown.
        pit_frac = float(getattr(pol, "last_pit_frac", 0.0))
        stone_frac = float(getattr(pol, "last_stone_frac", 0.0))
        min_stone = float(getattr(pol, "min_stone_frac", 0.15))
        if pit_frac >= self.navigator.cfg.pit_preview_thresh and stone_frac >= min_stone:
            return "stones"
        return "rough"

    def update(self, state, t: float):
        if state is not None:
            pose = self.pose_fn(state, t)
            if pose is not None:
                x, y, yaw = pose
                dt = self.dt if self._last_t is None else max(0.0, min(0.2, float(t) - self._last_t))
                self._last_t = float(t)
                status = self.navigator.compute(x, y, yaw, dt=dt, mode=self._active_mode())
                self.last_status = status
                cmd_arr = np.asarray(status.cmd, dtype=np.float64)
                if hasattr(self.inner, "command"):
                    self.inner.command = cmd_arr
                elif hasattr(self.inner, "builder") and hasattr(self.inner.builder, "command"):
                    self.inner.builder.command = cmd_arr
        return self.inner.update(state, t)
