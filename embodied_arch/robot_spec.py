"""Physical robot specifications and onboard state estimation (zero scene priors).

Every constant in this file represents a physical property of the Unitree Go2 + Z1
hardware platform or its onboard sensors — NEVER a coordinate or dimension of a scene.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import mujoco
import numpy as np

from ros2_controller.mix_v2 import yaw_from_quat


@dataclass(frozen=True)
class Go2Z1Spec:
    """Physical geometry and kinematic limits of Unitree Go2 + Z1."""

    # Chassis rectangular footprint (m)
    chassis_length: float = 0.70
    chassis_width: float = 0.35
    # 3-circle inscribed decomposition along body +X axis for O(1) SE(2) ESDF collision checks
    footprint_circle_xs: Tuple[float, ...] = (-0.18, 0.0, 0.18)
    footprint_circle_radius: float = 0.195  # half-width (0.175) + 0.02 m hardware safety skin
    # Vertical body clearance envelope (m)
    nominal_base_z: float = 0.33
    body_height_above_ground: float = 0.52  # torso + stowed Z1 clearance
    max_step_height: float = 0.22           # Go2 stair-climbing physical capability
    max_traversable_slope_rad: float = 0.65 # ~37 deg ramp/stair average slope
    # Locomotion command limits (m/s, rad/s)
    max_vx: float = 0.50
    min_vx: float = -0.25
    max_vy: float = 0.20
    max_wz: float = 0.70
    # Z1 arm mounting & comfortable workspace in base_link frame (m)
    arm_base_in_torso: Tuple[float, float, float] = (0.15, 0.0, 0.12)
    arm_reach_min: float = 0.22
    arm_reach_max: float = 0.62
    arm_comfort_dist: float = 0.48
    # Z1 gripper physical joint limits (rad): 0.0 = closed, -1.5 = wide open
    gripper_open_q: float = -1.35
    gripper_closed_q: float = 0.0
    gripper_empty_closed_thresh: float = -0.06  # q > -0.06 means fingers closed with nothing between
    # Safety thresholds
    max_tilt_rad: float = math.radians(50.0)


@dataclass
class RobotPose:
    """Estimated robot 3D pose in odometry frame."""

    x: float
    y: float
    z: float
    roll: float
    pitch: float
    yaw: float

    @property
    def xy(self) -> Tuple[float, float]:
        return (self.x, self.y)

    @property
    def xyz(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=np.float64)


class OnboardOdometry:
    """Onboard pose estimator with optional realistic drift/noise injection for Sim2Real stress tests."""

    def __init__(
        self,
        model: mujoco.MjModel,
        pos_noise_std: float = 0.0,
        yaw_noise_std: float = 0.0,
        drift_rate_xy: float = 0.0,
        seed: int = 0,
    ):
        self.model = model
        self.base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self.pos_noise_std = float(pos_noise_std)
        self.yaw_noise_std = float(yaw_noise_std)
        self.drift_rate_xy = float(drift_rate_xy)
        self.rng = np.random.default_rng(seed)
        self._drift = np.zeros(2, dtype=np.float64)
        self._last_true_xy: np.ndarray | None = None

    def reset(self) -> None:
        self._drift[:] = 0.0
        self._last_true_xy = None

    def get_pose(self, data: mujoco.MjData) -> RobotPose:
        p = np.asarray(data.xpos[self.base_bid], dtype=np.float64)
        q = np.asarray(data.xquat[self.base_bid], dtype=np.float64)
        w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
        roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
        pitch = math.asin(float(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))
        yaw = yaw_from_quat(q)

        if self._last_true_xy is not None and self.drift_rate_xy > 0.0:
            step_dist = float(np.linalg.norm(p[:2] - self._last_true_xy))
            self._drift += self.rng.normal(0.0, self.drift_rate_xy * step_dist, size=2)
        self._last_true_xy = p[:2].copy()

        nx = float(self.rng.normal(0.0, self.pos_noise_std)) if self.pos_noise_std > 0.0 else 0.0
        ny = float(self.rng.normal(0.0, self.pos_noise_std)) if self.pos_noise_std > 0.0 else 0.0
        nyaw = float(self.rng.normal(0.0, self.yaw_noise_std)) if self.yaw_noise_std > 0.0 else 0.0

        return RobotPose(
            x=float(p[0] + self._drift[0] + nx),
            y=float(p[1] + self._drift[1] + ny),
            z=float(p[2]),
            roll=roll,
            pitch=pitch,
            yaw=float((yaw + nyaw + math.pi) % (2.0 * math.pi) - math.pi),
        )
