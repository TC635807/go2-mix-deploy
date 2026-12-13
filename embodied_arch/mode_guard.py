"""Bumpless Mode Guard & Unified Single-Track Control Executor.

Eliminates mode-transition discontinuities and dual-track control bugs:
  1. Single-track admittance & reference execution (no separate logic paths for
     StanceQPWBC vs RL+PD where compliance or clamping can diverge).
  2. Bumpless segment generators (every Cartesian or joint segment starts from
     actual measured FK/qpos rather than a stale theoretical setpoint).
  3. Mode-transition safety invariants: walking (RL_WALK) CANNOT be engaged
     while the Z1 arm is extended outside its safe carry/periscope envelope.
  4. Sustained force-collision filtering: rejects 1-frame torque-residual
     acceleration spikes while reliably catching real physical collisions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Literal, Optional, Tuple

import numpy as np

from locomanip.types import COMPLIANCE_PRESETS
from ros2_controller.z1_arm import AdmittanceParams


class ControlMode(str, Enum):
    RL_WALK = "RL_WALK"
    STANCE_WBC = "STANCE_WBC"


# Extended compliance presets including soft horizontal self-centering during gripper close
EXTENDED_COMPLIANCE_PRESETS: Dict[str, AdmittanceParams] = {
    **COMPLIANCE_PRESETS,
    "xy_center": AdmittanceParams(
        k=(95.0, 95.0, 320.0, 25.0, 25.0, 25.0),
        d=(24.0, 24.0, 45.0, 6.0, 6.0, 6.0),
        m=(2.0, 2.0, 2.0, 0.5, 0.5, 0.5),
        axes=(1, 1, 0, 0, 0, 0),
        max_delta_pos=0.06,
    ),
}


@dataclass
class UnifiedArmCommand:
    """Controller-agnostic arm command consumed identically by RL+PD and StanceQPWBC."""

    mode: Literal["joint", "cartesian"] = "joint"
    q_ref: Optional[np.ndarray] = None
    ee_pos_world: Optional[np.ndarray] = None
    ee_quat_wxyz: Optional[np.ndarray] = None
    gripper_des: float = 0.0
    compliance: Optional[str] = None
    freeze_arm: bool = False


class SustainedForceMonitor:
    """Filters single-frame torque-residual spikes while catching real sustained collisions."""

    def __init__(self, dt: float = 0.002, sustain_s: float = 0.04, hard_spike_mult: float = 1.85):
        self.dt = float(dt)
        self.sustain_s = float(sustain_s)
        self.hard_spike_mult = float(hard_spike_mult)
        self._over_time_s: float = 0.0
        self.peak_force_n: float = 0.0

    def reset(self) -> None:
        self._over_time_s = 0.0
        self.peak_force_n = 0.0

    def update(self, force_n: float, limit_n: float) -> Tuple[bool, float]:
        """Return ``(triggered, force_n)``."""
        fn = float(force_n)
        self.peak_force_n = max(self.peak_force_n, fn)
        if limit_n <= 0.0:
            self._over_time_s = 0.0
            return False, fn
        if fn >= limit_n * self.hard_spike_mult:
            return True, fn
        if fn >= limit_n:
            self._over_time_s += self.dt
            if self._over_time_s >= self.sustain_s:
                return True, fn
        else:
            self._over_time_s = max(0.0, self._over_time_s - 2.0 * self.dt)
        return False, fn


class BumplessCartesianSegment:
    """C1-smooth cosine-interpolated Cartesian segment anchored to actual measured FK."""

    def __init__(
        self,
        p_start_meas: np.ndarray,
        p_goal: np.ndarray,
        quat_wxyz: np.ndarray,
        duration_s: float,
        dt: float = 0.002,
    ):
        self.p_start = np.asarray(p_start_meas, dtype=np.float64).reshape(3).copy()
        self.p_goal = np.asarray(p_goal, dtype=np.float64).reshape(3).copy()
        self.quat_wxyz = np.asarray(quat_wxyz, dtype=np.float64).reshape(4).copy()
        self.n_total = max(1, int(round(duration_s / dt)))
        self.k = 0

    @property
    def done(self) -> bool:
        return self.k >= self.n_total

    @property
    def progress(self) -> float:
        return min(1.0, float(self.k) / float(self.n_total))

    def next_ref(self) -> np.ndarray:
        self.k = min(self.k + 1, self.n_total)
        a = 0.5 - 0.5 * math.cos(math.pi * self.k / self.n_total)
        return (1.0 - a) * self.p_start + a * self.p_goal


class BumplessJointSegment:
    """C1-smooth cosine-interpolated joint segment anchored to actual measured qpos."""

    def __init__(
        self,
        q_start_meas: np.ndarray,
        q_goal: np.ndarray,
        duration_s: float,
        dt: float = 0.002,
    ):
        self.q_start = np.asarray(q_start_meas, dtype=np.float64).copy()
        self.q_goal = np.asarray(q_goal, dtype=np.float64).copy()
        self.n_total = max(1, int(round(duration_s / dt)))
        self.k = 0

    @property
    def done(self) -> bool:
        return self.k >= self.n_total

    def next_ref(self) -> np.ndarray:
        self.k = min(self.k + 1, self.n_total)
        a = 0.5 - 0.5 * math.cos(math.pi * self.k / self.n_total)
        return (1.0 - a) * self.q_start + a * self.q_goal


class ModeGuard:
    """Enforces safe, bumpless transitions between RL_WALK and STANCE_WBC."""

    def __init__(
        self,
        q_safe_empty: np.ndarray,
        q_safe_carry: np.ndarray,
        safe_joint_tol_rad: float = 0.55,
    ):
        self.q_safe_empty = np.asarray(q_safe_empty, dtype=np.float64).copy()
        self.q_safe_carry = np.asarray(q_safe_carry, dtype=np.float64).copy()
        self.safe_joint_tol_rad = float(safe_joint_tol_rad)
        self.mode: ControlMode = ControlMode.RL_WALK
        self._active_compliance: Optional[str] = None

    def safe_pose_for(self, holding_object: bool) -> np.ndarray:
        return self.q_safe_carry.copy() if holding_object else self.q_safe_empty.copy()

    def is_arm_in_safe_envelope(self, q_arm_meas: np.ndarray, holding_object: bool) -> bool:
        """Check whether Z1 arm is tucked close enough to safe carry/periscope pose for RL walking."""
        q_ref = self.safe_pose_for(holding_object)
        # Check shoulder/elbow/wrist joints (indices 0..4; ignore wrist roll q5)
        diff = np.abs(np.asarray(q_arm_meas, dtype=np.float64)[:5] - q_ref[:5])
        return bool(float(np.max(diff)) <= self.safe_joint_tol_rad)

    def configure_admittance(self, arm_admittance, compliance: Optional[str]) -> bool:
        """Configure/reset 6D admittance filter cleanly only when compliance preset changes."""
        if compliance is None:
            self._active_compliance = None
            return False
        if compliance != self._active_compliance:
            preset = EXTENDED_COMPLIANCE_PRESETS.get(compliance, COMPLIANCE_PRESETS["normal"])
            arm_admittance.params = preset
            arm_admittance.reset()
            self._active_compliance = compliance
        return True

    def reset_admittance(self) -> None:
        self._active_compliance = None

    @staticmethod
    def apply_unified_admittance(
        p_ref: np.ndarray,
        arm_admittance,
        last_ee_force_local: np.ndarray,
        stance_active: bool,
        stance_yaw_delta: float,
    ) -> np.ndarray:
        """Single-track 6D admittance offset applied identically for StanceQPWBC and RL+PD."""
        f_w = np.zeros(6, dtype=np.float64)
        fl = np.asarray(last_ee_force_local, dtype=np.float64)
        if stance_active:
            c_d, s_d = math.cos(stance_yaw_delta), math.sin(stance_yaw_delta)
            f_w[0] = c_d * fl[0] + s_d * fl[1]
            f_w[1] = -s_d * fl[0] + c_d * fl[1]
            f_w[2] = fl[2]
        else:
            f_w[:3] = fl[:3]
        adm_delta = arm_admittance.step(f_w)
        return np.asarray(p_ref, dtype=np.float64) + adm_delta[:3]
