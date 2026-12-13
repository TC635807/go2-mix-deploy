"""
Training-free Sim2Real Whole-Body Stance Controller (QP-WBC) & Sim2Real Observers
for Unitree Go2 + Z1 arm manipulation.

Strict Sim2Real symmetry:
  - Uses ONLY hardware-available signals via ``RobotSensorFrame``:
      imu_quat, imu_gyro, imu_acc, q_leg, dq_leg, tau_leg_meas,
      q_arm, dq_arm, tau_arm_meas, q_grip, dq_grip, foot_force[4].
  - Never reads MuJoCo world position/velocity (``qpos[0:3]``, ``qvel[0:3]``) or
    ``mj_contactForce`` inside the estimator, wrench observer, or WBC solver.
  - ``extract_sensor_frame_from_mujoco()`` is solely the simulator hardware-abstraction
    driver (analogous to the real Unitree SDK2 / Z1 SDK driver).

Control Pipeline (500 Hz, zero external QP deps beyond MuJoCo + NumPy):
  1. ``StanceStateEstimator``: local 4-foot support-frame FK + IMU + weighted foot
     velocity kinematics.
  2. ``ArmWrenchObserver``: Z1 joint torque-residual external EE force estimator
     using exact MuJoCo RNEA (gravity + Coriolis projected by real IMU tilt).
  3. ``StanceQPWBC``:
       a) Coupled 24-DoF Whole-Body Differential IK (4-foot non-slip pin,
          whole-body CoM regulation strictly inside the support polygon,
          6-DoF EE tracking, base posture/height control, joint-limit safety).
       b) 16-variable Friction-Cone-Ray BoxQP GRF optimization solved in C via
          ``mujoco.mju_boxQP`` (pyramid rays ensure |fx|, |fy| <= mu * fz).
       c) Exact RNEA leg inverse dynamics feedforward + compliant stance PD,
          plus smooth RL <-> Stance-WBC transition blending.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple
import numpy as np
import mujoco


DEPLOY_LEG_NAMES: Tuple[str, ...] = (
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
)

FOOT_GEOM_NAMES: Tuple[str, ...] = ("FR", "FL", "RR", "RL")

ARM_JOINT_NAMES: Tuple[str, ...] = (
    "z1_joint1",
    "z1_joint2",
    "z1_joint3",
    "z1_joint4",
    "z1_joint5",
    "z1_joint6",
)

GRIPPER_JOINT_NAME: str = "z1_jointGripper"
TCP_SITE_NAME: str = "z1_tcp"

HOME_Q_DEPLOY = np.array(
    [-0.1, 0.8, -1.5, 0.1, 0.8, -1.5, -0.1, 1.0, -1.5, 0.1, 1.0, -1.5],
    dtype=np.float64,
)


def _quat_to_rot(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [w, x, y, z] to 3x3 rotation matrix."""
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _rot_to_rotvec(R: np.ndarray) -> np.ndarray:
    """Logarithm map SO(3) -> R^3 rotation vector."""
    tr = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    theta = float(np.arccos(tr))
    if theta < 1e-6:
        return 0.5 * np.array(
            [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
            dtype=np.float64,
        )
    if abs(np.pi - theta) < 1e-3:
        # Near 180 deg: extract dominant diagonal axis
        eigvals, eigvecs = np.linalg.eigh(R)
        axis = eigvecs[:, int(np.argmax(eigvals))]
        return theta * axis
    return (theta / (2.0 * np.sin(theta))) * np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
        dtype=np.float64,
    )


def _rpy_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert ZYX Euler angles (roll, pitch, yaw) to 3x3 rotation matrix."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def _yaw_from_rot(R: np.ndarray) -> float:
    return float(np.arctan2(R[1, 0], R[0, 0]))


def _wrap_angle(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


class RobotModelIndex:
    """Caches MuJoCo indices and robot-only body tree for any scene XML."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.base_jnt_id = self._find_freejoint()
        self.base_qpos_idx = int(model.jnt_qposadr[self.base_jnt_id])
        self.base_dof_idx = int(model.jnt_dofadr[self.base_jnt_id])
        self.base_body_id = int(model.jnt_bodyid[self.base_jnt_id])

        self.leg_jnt_ids = np.array(
            [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in DEPLOY_LEG_NAMES],
            dtype=np.int32,
        )
        if np.any(self.leg_jnt_ids < 0):
            missing = [n for n, i in zip(DEPLOY_LEG_NAMES, self.leg_jnt_ids) if i < 0]
            raise ValueError(f"Missing Go2 leg joints in model: {missing}")

        self.leg_qpos_idx = np.array([int(model.jnt_qposadr[j]) for j in self.leg_jnt_ids], dtype=np.int32)
        self.leg_dof_idx = np.array([int(model.jnt_dofadr[j]) for j in self.leg_jnt_ids], dtype=np.int32)
        self.leg_act_idx = np.array(
            [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n.replace("_joint", "")) for n in DEPLOY_LEG_NAMES],
            dtype=np.int32,
        )

        self.foot_geom_ids = np.array(
            [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, fn) for fn in FOOT_GEOM_NAMES],
            dtype=np.int32,
        )
        if np.any(self.foot_geom_ids < 0):
            raise ValueError(f"Missing foot geoms in model: {FOOT_GEOM_NAMES}")

        self.arm_jnt_ids = np.array(
            [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINT_NAMES],
            dtype=np.int32,
        )
        if np.any(self.arm_jnt_ids < 0):
            missing = [n for n, i in zip(ARM_JOINT_NAMES, self.arm_jnt_ids) if i < 0]
            raise ValueError(f"Missing Z1 arm joints in model: {missing}")

        self.arm_qpos_idx = np.array([int(model.jnt_qposadr[j]) for j in self.arm_jnt_ids], dtype=np.int32)
        self.arm_dof_idx = np.array([int(model.jnt_dofadr[j]) for j in self.arm_jnt_ids], dtype=np.int32)
        self.arm_act_idx = np.array(
            [self._find_actuator(n) for n in ARM_JOINT_NAMES],
            dtype=np.int32,
        )

        self.grip_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, GRIPPER_JOINT_NAME)
        self.grip_qpos_idx = int(model.jnt_qposadr[self.grip_jnt_id]) if self.grip_jnt_id >= 0 else -1
        self.grip_dof_idx = int(model.jnt_dofadr[self.grip_jnt_id]) if self.grip_jnt_id >= 0 else -1
        self.grip_act_id = self._find_actuator(GRIPPER_JOINT_NAME) if self.grip_jnt_id >= 0 else -1

        self.tcp_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TCP_SITE_NAME)
        if self.tcp_site_id < 0:
            raise ValueError(f"Missing site {TCP_SITE_NAME!r} in model")

        self.ee_body_id = int(model.site_bodyid[self.tcp_site_id])

        # 24 coupled robot DoFs: 6 base + 12 leg + 6 arm
        self.base_dofs = np.arange(self.base_dof_idx, self.base_dof_idx + 6, dtype=np.int32)
        self.robot_dofs = np.concatenate([self.base_dofs, self.leg_dof_idx, self.arm_dof_idx])
        self.leg_ctrl_range = model.actuator_ctrlrange[self.leg_act_idx].copy()
        self.arm_ctrl_range = model.actuator_ctrlrange[self.arm_act_idx].copy()
        self.leg_q_min = model.jnt_range[self.leg_jnt_ids, 0].copy()
        self.leg_q_max = model.jnt_range[self.leg_jnt_ids, 1].copy()
        self.arm_q_min = model.jnt_range[self.arm_jnt_ids, 0].copy()
        self.arm_q_max = model.jnt_range[self.arm_jnt_ids, 1].copy()

        # Precompute robot subtree bodies (excludes scene props like doors/cups/boxes)
        children: dict[int, list[int]] = {}
        for bid in range(1, model.nbody):
            pid = int(model.body_parentid[bid])
            children.setdefault(pid, []).append(bid)
        robot_bodies = []
        queue = [self.base_body_id]
        while queue:
            cur = queue.pop(0)
            robot_bodies.append(cur)
            queue.extend(children.get(cur, []))
        self.robot_body_ids = np.array(robot_bodies, dtype=np.int32)
        self.robot_body_masses = model.body_mass[self.robot_body_ids].copy()
        self.robot_total_mass = float(np.sum(self.robot_body_masses))

        # Optional IMU sensors
        self.imu_quat_adr, self.imu_quat_dim = self._find_sensor("imu_quat")
        self.imu_gyro_adr, self.imu_gyro_dim = self._find_sensor("imu_gyro")
        self.imu_acc_adr, self.imu_acc_dim = self._find_sensor("imu_acc")

    def _find_freejoint(self) -> int:
        for preferred in ("base_link", "trunk", "floating_base"):
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, preferred)
            if bid >= 0 and int(self.model.body_jntnum[bid]) > 0:
                jid = int(self.model.body_jntadr[bid])
                if int(self.model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_FREE):
                    return jid
        for jid in range(self.model.njnt):
            if int(self.model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_FREE):
                return jid
        raise ValueError("No freejoint found on robot base")

    def _find_actuator(self, jnt_name: str) -> int:
        for cand in (f"{jnt_name}_motor", jnt_name):
            aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, cand)
            if aid >= 0:
                return int(aid)
        return -1

    def _find_sensor(self, name: str) -> Tuple[int, int]:
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        if sid < 0:
            return -1, 0
        return int(self.model.sensor_adr[sid]), int(self.model.sensor_dim[sid])


@dataclass
class RobotSensorFrame:
    """Strictly hardware-observable robot telemetry (no world GPS / ground truth)."""

    imu_quat: np.ndarray        # [w, x, y, z]
    imu_gyro: np.ndarray        # body-frame [wx, wy, wz] rad/s
    imu_acc: np.ndarray         # body-frame [ax, ay, az] m/s^2
    q_leg: np.ndarray           # (12,) DEPLOY_LEG_NAMES rad
    dq_leg: np.ndarray          # (12,) rad/s
    tau_leg_meas: np.ndarray    # (12,) N*m
    q_arm: np.ndarray           # (6,) z1_joint1..6 rad
    dq_arm: np.ndarray          # (6,) rad/s
    tau_arm_meas: np.ndarray    # (6,) N*m
    q_grip: float = 0.0
    dq_grip: float = 0.0
    foot_force: np.ndarray = field(default_factory=lambda: np.full(4, 48.0, dtype=np.float64))
    timestamp_s: float = 0.0


def extract_sensor_frame_from_mujoco(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    idx: Optional[RobotModelIndex] = None,
    rng: Optional[np.random.Generator] = None,
    torque_noise_std: float = 0.0,
    imu_noise_std: float = 0.0,
) -> RobotSensorFrame:
    """
    Simulate the real hardware SDK driver from MuJoCo MjData.
    Note: ``foot_force`` aggregates contact normal force on each foot geom to
    emulate Unitree Go2's 4 foot force sensors. No controller reads ``mj_contactForce``.
    """
    if idx is None:
        idx = RobotModelIndex(model)

    if idx.imu_quat_adr >= 0 and idx.imu_quat_dim == 4:
        imu_quat = data.sensordata[idx.imu_quat_adr : idx.imu_quat_adr + 4].copy()
    else:
        imu_quat = data.qpos[idx.base_qpos_idx + 3 : idx.base_qpos_idx + 7].copy()

    if idx.imu_gyro_adr >= 0 and idx.imu_gyro_dim == 3:
        imu_gyro = data.sensordata[idx.imu_gyro_adr : idx.imu_gyro_adr + 3].copy()
    else:
        imu_gyro = data.qvel[idx.base_dof_idx + 3 : idx.base_dof_idx + 6].copy()

    if idx.imu_acc_adr >= 0 and idx.imu_acc_dim == 3:
        imu_acc = data.sensordata[idx.imu_acc_adr : idx.imu_acc_adr + 3].copy()
    else:
        imu_acc = np.array([0.0, 0.0, 9.81], dtype=np.float64)

    q_leg = data.qpos[idx.leg_qpos_idx].copy()
    dq_leg = data.qvel[idx.leg_dof_idx].copy()
    tau_leg_meas = data.actuator_force[idx.leg_act_idx].copy()

    q_arm = data.qpos[idx.arm_qpos_idx].copy()
    dq_arm = data.qvel[idx.arm_dof_idx].copy()
    tau_arm_meas = data.actuator_force[idx.arm_act_idx].copy()

    q_grip = float(data.qpos[idx.grip_qpos_idx]) if idx.grip_qpos_idx >= 0 else 0.0
    dq_grip = float(data.qvel[idx.grip_dof_idx]) if idx.grip_dof_idx >= 0 else 0.0

    # Foot contact pressure sensors (normal force magnitude per foot geom)
    foot_force = np.zeros(4, dtype=np.float64)
    c_wrench = np.zeros(6, dtype=np.float64)
    foot_map = {int(gid): i for i, gid in enumerate(idx.foot_geom_ids)}
    for ci in range(int(data.ncon)):
        con = data.contact[ci]
        fi = foot_map.get(int(con.geom1), -1)
        if fi < 0:
            fi = foot_map.get(int(con.geom2), -1)
        if fi >= 0:
            mujoco.mj_contactForce(model, data, ci, c_wrench)
            foot_force[fi] += abs(float(c_wrench[0]))

    if rng is not None:
        if torque_noise_std > 0.0:
            tau_arm_meas = tau_arm_meas + rng.normal(0.0, torque_noise_std, size=6)
            tau_leg_meas = tau_leg_meas + rng.normal(0.0, torque_noise_std, size=12)
        if imu_noise_std > 0.0:
            imu_gyro = imu_gyro + rng.normal(0.0, imu_noise_std, size=3)

    return RobotSensorFrame(
        imu_quat=imu_quat,
        imu_gyro=imu_gyro,
        imu_acc=imu_acc,
        q_leg=q_leg,
        dq_leg=dq_leg,
        tau_leg_meas=tau_leg_meas,
        q_arm=q_arm,
        dq_arm=dq_arm,
        tau_arm_meas=tau_arm_meas,
        q_grip=q_grip,
        dq_grip=dq_grip,
        foot_force=foot_force,
        timestamp_s=float(data.time),
    )


@dataclass
class StanceEstimate:
    """Estimated state in the stance-entry local support frame."""

    p_base: np.ndarray          # (3,) base position in local support frame
    v_base: np.ndarray          # (3,) base linear velocity in local frame
    R_base: np.ndarray          # (3, 3) base rotation (world yaw aligned to IMU)
    yaw: float
    pitch: float
    roll: float
    p_feet: np.ndarray          # (4, 3) current estimated foot positions in local frame
    p_foot_anchors: np.ndarray  # (4, 3) anchored foot targets in local frame
    grounded: np.ndarray        # (4,) bool
    com_robot: np.ndarray       # (3,) whole-body robot CoM in local frame


class StanceStateEstimator:
    """
    Local support-frame estimator driven strictly by IMU + leg/arm encoders + foot load.
    Anchors a local frame at stance entry where grounded feet define z=0 and base xy=(0, 0).
    """

    def __init__(self, model: mujoco.MjModel, idx: Optional[RobotModelIndex] = None, contact_thresh_n: float = 5.0):
        self.model = model
        self.idx = idx or RobotModelIndex(model)
        self.priv_data = mujoco.MjData(model)
        self.contact_thresh_n = float(contact_thresh_n)

        self.p_foot_anchors = np.zeros((4, 3), dtype=np.float64)
        self.p_base = np.array([0.0, 0.0, 0.28], dtype=np.float64)
        self.v_base = np.zeros(3, dtype=np.float64)
        self.yaw_init = 0.0
        self._initialized = False
        self._jac_tmp = np.zeros((3, model.nv), dtype=np.float64)

    def _populate_priv(self, sensor: RobotSensorFrame, base_pos: np.ndarray, base_vel: np.ndarray) -> None:
        mujoco.mj_resetData(self.model, self.priv_data)
        self.priv_data.qpos[self.idx.base_qpos_idx : self.idx.base_qpos_idx + 3] = base_pos
        self.priv_data.qpos[self.idx.base_qpos_idx + 3 : self.idx.base_qpos_idx + 7] = sensor.imu_quat
        self.priv_data.qpos[self.idx.leg_qpos_idx] = sensor.q_leg
        self.priv_data.qpos[self.idx.arm_qpos_idx] = sensor.q_arm
        if self.idx.grip_qpos_idx >= 0:
            self.priv_data.qpos[self.idx.grip_qpos_idx] = sensor.q_grip

        self.priv_data.qvel[self.idx.base_dof_idx : self.idx.base_dof_idx + 3] = base_vel
        self.priv_data.qvel[self.idx.base_dof_idx + 3 : self.idx.base_dof_idx + 6] = sensor.imu_gyro
        self.priv_data.qvel[self.idx.leg_dof_idx] = sensor.dq_leg
        self.priv_data.qvel[self.idx.arm_dof_idx] = sensor.dq_arm

    def reset(self, sensor: RobotSensorFrame) -> StanceEstimate:
        """Anchor local support frame using current stance posture."""
        self._populate_priv(sensor, np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64))
        mujoco.mj_kinematics(self.model, self.priv_data)

        foot_rel = np.array([self.priv_data.geom_xpos[g].copy() for g in self.idx.foot_geom_ids])
        grounded = sensor.foot_force > self.contact_thresh_n
        if np.any(grounded):
            mean_z = float(np.mean(foot_rel[grounded, 2]))
        else:
            mean_z = float(np.mean(foot_rel[:, 2]))

        z0 = -mean_z
        self.p_base = np.array([0.0, 0.0, max(0.15, z0)], dtype=np.float64)
        self.v_base = np.zeros(3, dtype=np.float64)
        self.p_foot_anchors = foot_rel + np.array([0.0, 0.0, self.p_base[2]], dtype=np.float64)
        R = _quat_to_rot(sensor.imu_quat)
        self.yaw_init = _yaw_from_rot(R)
        self._initialized = True
        return self.update(sensor, dt=0.002)

    def update(self, sensor: RobotSensorFrame, dt: float = 0.002) -> StanceEstimate:
        if not self._initialized:
            return self.reset(sensor)

        # 1) Relative foot FK with base_pos = 0
        self._populate_priv(sensor, np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64))
        mujoco.mj_kinematics(self.model, self.priv_data)

        foot_rel = np.array([self.priv_data.geom_xpos[g].copy() for g in self.idx.foot_geom_ids])
        grounded = sensor.foot_force > self.contact_thresh_n
        weights = np.where(
            grounded,
            np.clip(sensor.foot_force / 35.0, 0.25, 1.0),
            0.02,
        )
        if float(np.sum(weights)) < 1e-6:
            weights = np.ones(4, dtype=np.float64)
        weights = weights / float(np.sum(weights))

        # Keep anchored foot XY locked to avoid drifting, update base pose from leg FK
        p_candidates = self.p_foot_anchors - foot_rel
        p_raw = np.sum(weights[:, None] * p_candidates, axis=0)
        self.p_base = 0.7 * p_raw + 0.3 * self.p_base

        # 2) Compute full local kinematics + velocity from grounded foot Jacobians
        self._populate_priv(sensor, self.p_base, np.zeros(3, dtype=np.float64))
        mujoco.mj_kinematics(self.model, self.priv_data)
        mujoco.mj_comPos(self.model, self.priv_data)

        v_candidates = np.zeros((4, 3), dtype=np.float64)
        qvel_other = self.priv_data.qvel.copy()
        qvel_other[self.idx.base_dof_idx : self.idx.base_dof_idx + 3] = 0.0
        for i, gid in enumerate(self.idx.foot_geom_ids):
            self._jac_tmp.fill(0.0)
            mujoco.mj_jacGeom(self.model, self.priv_data, self._jac_tmp, None, int(gid))
            # v_foot = v_base + J_nonpos * dq_nonpos = 0  =>  v_base = -J_nonpos * dq_nonpos
            v_candidates[i] = -(self._jac_tmp @ qvel_other)
        v_raw = np.sum(weights[:, None] * v_candidates, axis=0)
        alpha_v = min(1.0, max(0.1, dt / 0.02))
        self.v_base = (1.0 - alpha_v) * self.v_base + alpha_v * v_raw

        p_feet = np.array([self.priv_data.geom_xpos[g].copy() for g in self.idx.foot_geom_ids])
        com_robot = np.sum(
            self.idx.robot_body_masses[:, None] * self.priv_data.xipos[self.idx.robot_body_ids],
            axis=0,
        ) / self.idx.robot_total_mass

        R = _quat_to_rot(sensor.imu_quat)
        yaw = _yaw_from_rot(R)
        pitch = float(np.arcsin(np.clip(-R[2, 0], -1.0, 1.0)))
        roll = float(np.arctan2(R[2, 1], R[2, 2]))

        return StanceEstimate(
            p_base=self.p_base.copy(),
            v_base=self.v_base.copy(),
            R_base=R,
            yaw=yaw,
            pitch=pitch,
            roll=roll,
            p_feet=p_feet,
            p_foot_anchors=self.p_foot_anchors.copy(),
            grounded=grounded,
            com_robot=com_robot,
        )


@dataclass
class ArmWrenchEstimate:
    """Estimated external force acting on Z1 end-effector."""

    force_world: np.ndarray     # (3,) N (filtered, acting on EE)
    force_raw_n: float
    force_filtered_n: float
    tau_residual: np.ndarray    # (6,) N*m


class ArmWrenchObserver:
    """
    Sim2Real Z1 joint-torque-residual external EE force observer.
    Uses ``mj_rne`` gravity/Coriolis with real IMU pitch/roll + joint damping,
    without any access to ``mj_contactForce``.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        idx: Optional[RobotModelIndex] = None,
        damping_lambda: float = 0.09,
        ema_alpha: float = 0.08,
    ):
        self.model = model
        self.idx = idx or RobotModelIndex(model)
        self.priv_data = mujoco.MjData(model)
        self.lam2 = float(damping_lambda) ** 2
        self.ema_alpha = float(ema_alpha)

        self.arm_damping = model.dof_damping[self.idx.arm_dof_idx].copy()
        self.arm_friction = model.dof_frictionloss[self.idx.arm_dof_idx].copy()
        self.tau_bias = np.zeros(6, dtype=np.float64)
        self.force_filtered = np.zeros(3, dtype=np.float64)
        self._prev_dq_arm = np.zeros(6, dtype=np.float64)
        self._ddq_arm_filt = np.zeros(6, dtype=np.float64)
        self._has_prev_dq = False
        self._rne_buf = np.zeros(model.nv, dtype=np.float64)
        self._jacp = np.zeros((3, model.nv), dtype=np.float64)

    def _compute_tau_model(
        self,
        sensor: RobotSensorFrame,
        v_base: Optional[np.ndarray] = None,
        ddq_arm: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.priv_data)
        self.priv_data.qpos[self.idx.base_qpos_idx : self.idx.base_qpos_idx + 3] = sensor.imu_quat[:3] * 0.0
        self.priv_data.qpos[self.idx.base_qpos_idx + 3 : self.idx.base_qpos_idx + 7] = sensor.imu_quat
        self.priv_data.qpos[self.idx.leg_qpos_idx] = sensor.q_leg
        self.priv_data.qpos[self.idx.arm_qpos_idx] = sensor.q_arm
        if self.idx.grip_qpos_idx >= 0:
            self.priv_data.qpos[self.idx.grip_qpos_idx] = sensor.q_grip

        if v_base is not None:
            self.priv_data.qvel[self.idx.base_dof_idx : self.idx.base_dof_idx + 3] = v_base
        self.priv_data.qvel[self.idx.base_dof_idx + 3 : self.idx.base_dof_idx + 6] = sensor.imu_gyro
        self.priv_data.qvel[self.idx.leg_dof_idx] = sensor.dq_leg
        self.priv_data.qvel[self.idx.arm_dof_idx] = sensor.dq_arm
        if ddq_arm is not None:
            self.priv_data.qacc[self.idx.arm_dof_idx] = ddq_arm

        mujoco.mj_kinematics(self.model, self.priv_data)
        mujoco.mj_comPos(self.model, self.priv_data)
        self._rne_buf.fill(0.0)
        flg_acc = 1 if ddq_arm is not None else 0
        mujoco.mj_rne(self.model, self.priv_data, flg_acc, self._rne_buf)

        # Smooth Coulomb sign approximation prevents jump across zero velocity
        fric_est = self.arm_friction * np.tanh(sensor.dq_arm / 0.05)
        return self._rne_buf[self.idx.arm_dof_idx] + self.arm_damping * sensor.dq_arm + fric_est

    def calibrate_zero(self, sensor: RobotSensorFrame, v_base: Optional[np.ndarray] = None) -> np.ndarray:
        """Reset observer velocity state and record bounded sensor offset in free space."""
        self._prev_dq_arm = sensor.dq_arm.copy()
        self._ddq_arm_filt.fill(0.0)
        self._has_prev_dq = True
        tau_model = self._compute_tau_model(sensor, v_base=v_base)
        # Bound bias to prevent memorizing large static stiction torque into moving frames
        self.tau_bias = np.clip(tau_model - sensor.tau_arm_meas, -0.35, 0.35)
        self.force_filtered.fill(0.0)
        return self.tau_bias.copy()

    def update(self, sensor: RobotSensorFrame, v_base: Optional[np.ndarray] = None, dt: float = 0.002) -> ArmWrenchEstimate:
        if self._has_prev_dq and dt > 1e-5:
            raw_ddq = np.clip((sensor.dq_arm - self._prev_dq_arm) / dt, -25.0, 25.0)
            self._ddq_arm_filt = 0.75 * self._ddq_arm_filt + 0.25 * raw_ddq
        self._prev_dq_arm = sensor.dq_arm.copy()
        self._has_prev_dq = True

        tau_model = self._compute_tau_model(sensor, v_base=v_base, ddq_arm=self._ddq_arm_filt)
        tau_res = (tau_model - sensor.tau_arm_meas) - self.tau_bias
        # Deadband absorbs static Coulomb stiction & unmodeled rotor inertia spikes
        still_mask = np.abs(sensor.dq_arm) < 0.05
        deadband = np.where(still_mask, self.arm_friction * 1.25 + 0.3, self.arm_friction * 0.6 + 0.65)
        tau_clean = np.sign(tau_res) * np.maximum(0.0, np.abs(tau_res) - deadband)

        self._jacp.fill(0.0)
        mujoco.mj_jacSite(self.model, self.priv_data, self._jacp, None, self.idx.tcp_site_id)
        Jp = self._jacp[:, self.idx.arm_dof_idx]  # (3, 6)

        A = Jp @ Jp.T + self.lam2 * np.eye(3, dtype=np.float64)
        force_raw = np.linalg.solve(A, Jp @ tau_clean)
        self.force_filtered = (1.0 - self.ema_alpha) * self.force_filtered + self.ema_alpha * force_raw

        return ArmWrenchEstimate(
            force_world=self.force_filtered.copy(),
            force_raw_n=float(np.linalg.norm(force_raw)),
            force_filtered_n=float(np.linalg.norm(self.force_filtered)),
            tau_residual=tau_clean.copy(),
        )


@dataclass
class StanceWBCConfig:
    dt: float = 0.002
    mu_friction: float = 0.65
    fz_min_n: float = 8.0
    fz_max_n: float = 160.0
    com_margin_x: float = 0.065
    com_margin_y: float = 0.045

    # Whole-body coupled diff-IK weights
    w_foot: float = 2000.0
    w_com_xy: float = 260.0
    w_ee_pos: float = 340.0
    w_ee_rot: float = 75.0
    w_base_z: float = 140.0
    w_base_ori: float = 100.0
    w_posture_leg: float = 0.8
    w_posture_arm: float = 1.2
    ik_damping: float = 0.08

    # Diff-IK feedback gains
    kp_foot: float = 35.0
    kp_com: float = 10.0
    kp_ee_pos: float = 18.0
    ki_ee_pos: float = 2.0
    kp_ee_rot: float = 10.0
    kp_base_z: float = 10.0
    kp_base_ori: float = 9.0
    kp_posture: float = 2.0

    # Base GRF QP PD + weights
    base_kp_pos: Tuple[float, float, float] = (450.0, 450.0, 900.0)
    base_kd_pos: Tuple[float, float, float] = (55.0, 55.0, 80.0)
    base_kp_ori: Tuple[float, float, float] = (140.0, 140.0, 110.0)
    base_kd_ori: Tuple[float, float, float] = (16.0, 16.0, 14.0)
    grf_reg: float = 2e-4
    grf_weight_force: float = 1.0
    grf_weight_torque: float = 1.4

    # Actuator-level stance PD paired with exact RNEA GRF feedforward
    leg_kp: float = 65.0
    leg_kd: float = 3.5
    arm_kp: Tuple[float, ...] = (120.0, 130.0, 105.0, 65.0, 42.0, 28.0)
    arm_kd: Tuple[float, ...] = (8.5, 9.5, 7.0, 4.0, 2.5, 1.8)
    arm_ki: Tuple[float, ...] = (45.0, 55.0, 45.0, 25.0, 15.0, 10.0)
    blend_duration_s: float = 0.25


@dataclass
class StanceWBCOutput:
    tau_leg: np.ndarray         # (12,) commanded leg motor torques (blended if rl_tau given)
    tau_ff_leg: np.ndarray      # (12,) RNEA contact feedforward torques
    q_des_leg: np.ndarray       # (12,)
    dq_des_leg: np.ndarray      # (12,)
    tau_arm: np.ndarray         # (6,) commanded arm motor torques
    tau_ff_arm: np.ndarray      # (6,) arm gravity+Coriolis feedforward torques
    q_des_arm: np.ndarray       # (6,)
    dq_des_arm: np.ndarray      # (6,)
    grf_world: np.ndarray       # (4, 3) solved optimal foot forces
    estimate: StanceEstimate
    ee_pos_local: np.ndarray    # (3,) current TCP pos in local support frame
    ee_rot_local: np.ndarray    # (3, 3) current TCP rot in local support frame
    com_margin_m: float         # signed margin of robot CoM inside 4-foot XY hull (>0 safe)
    blend_alpha: float
    qp_rank: int


class StanceQPWBC:
    """
    500 Hz Training-Free Stance Whole-Body Controller for Go2 + Z1.

    Uses coupled 24-DoF differential IK + 16-variable friction-cone BoxQP GRF
    allocation + MuJoCo RNEA leg/arm torque feedforward.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        cfg: Optional[StanceWBCConfig] = None,
        idx: Optional[RobotModelIndex] = None,
    ):
        self.model = model
        self.cfg = cfg or StanceWBCConfig()
        self.idx = idx or RobotModelIndex(model)
        self.estimator = StanceStateEstimator(model, idx=self.idx)
        self.priv_data = mujoco.MjData(model)

        self.q_cmd_leg = HOME_Q_DEPLOY.copy()
        self.dq_cmd_leg = np.zeros(12, dtype=np.float64)
        self.q_cmd_arm = np.zeros(6, dtype=np.float64)
        self.dq_cmd_arm = np.zeros(6, dtype=np.float64)
        self.base_pos_des = np.array([0.0, 0.0, 0.28], dtype=np.float64)
        self.base_yaw_des = 0.0
        self.ee_pos_local_ref = np.array([0.32, 0.0, 0.35], dtype=np.float64)
        self.ee_rot_local_ref = np.eye(3, dtype=np.float64)

        # Optional payload compensation when gripper holds an object
        self.payload_mass_kg: float = 0.0

        # Friction-cone ray basis (4 rays per foot -> 16 box vars)
        mu = float(self.cfg.mu_friction)
        self._rays = np.array(
            [
                [+mu, +mu, 1.0],
                [-mu, +mu, 1.0],
                [-mu, -mu, 1.0],
                [+mu, -mu, 1.0],
            ],
            dtype=np.float64,
        )
        # Map 16 ray weights -> 12 world force components
        self._B_rays = np.zeros((12, 16), dtype=np.float64)
        for i in range(4):
            for k in range(4):
                self._B_rays[3 * i : 3 * (i + 1), 4 * i + k] = self._rays[k]

        self._qp_res = np.zeros((16, 1), dtype=np.float64)
        self._qp_R = np.zeros((16, 23), dtype=np.float64)
        self._qp_index = np.zeros((16, 1), dtype=np.int32)

        # Scratch buffers to avoid per-step heap churn
        self._jac_foot = np.zeros((4, 3, model.nv), dtype=np.float64)
        self._jac_ee_p = np.zeros((3, model.nv), dtype=np.float64)
        self._jac_ee_r = np.zeros((3, model.nv), dtype=np.float64)
        self._jac_body_p = np.zeros((3, model.nv), dtype=np.float64)
        self._rne_buf = np.zeros(model.nv, dtype=np.float64)

        self._blend_elapsed_s = 0.0
        self._arm_damping = model.dof_damping[self.idx.arm_dof_idx].copy()
        self._ee_int_err = np.zeros(3, dtype=np.float64)
        self._arm_tau_int = np.zeros(6, dtype=np.float64)

    def enter_stance(self, sensor: RobotSensorFrame) -> StanceEstimate:
        """Initialize anchors, integration targets, and RL->WBC blend ramp."""
        est = self.estimator.reset(sensor)
        self.q_cmd_leg = sensor.q_leg.copy()
        self.dq_cmd_leg = np.zeros(12, dtype=np.float64)
        self.q_cmd_arm = sensor.q_arm.copy()
        self.dq_cmd_arm = np.zeros(6, dtype=np.float64)
        self.base_pos_des = est.p_base.copy()
        self.base_pos_des[2] = float(np.clip(est.p_base[2], 0.24, 0.34))
        self.base_yaw_des = est.yaw
        self._blend_elapsed_s = 0.0
        self._ee_int_err.fill(0.0)
        self._arm_tau_int.fill(0.0)

        # Warm-start boxQP evenly across 4 legs
        nom_ray = (self.idx.robot_total_mass * 9.81) / 16.0
        self._qp_res.fill(nom_ray)

        # Populate current EE pose as initial reference
        ee_pos, ee_rot = self.forward_ee_local(est, sensor)
        self.ee_pos_local_ref = ee_pos
        self.ee_rot_local_ref = ee_rot
        return est

    def forward_ee_local(self, est: StanceEstimate, sensor: RobotSensorFrame) -> Tuple[np.ndarray, np.ndarray]:
        self._sync_priv(est, sensor)
        mujoco.mj_kinematics(self.model, self.priv_data)
        pos = self.priv_data.site_xpos[self.idx.tcp_site_id].copy()
        rot = self.priv_data.site_xmat[self.idx.tcp_site_id].reshape(3, 3).copy()
        return pos, rot

    def _sync_priv(self, est: StanceEstimate, sensor: RobotSensorFrame) -> None:
        mujoco.mj_resetData(self.model, self.priv_data)
        self.priv_data.qpos[self.idx.base_qpos_idx : self.idx.base_qpos_idx + 3] = est.p_base
        self.priv_data.qpos[self.idx.base_qpos_idx + 3 : self.idx.base_qpos_idx + 7] = sensor.imu_quat
        self.priv_data.qpos[self.idx.leg_qpos_idx] = sensor.q_leg
        self.priv_data.qpos[self.idx.arm_qpos_idx] = sensor.q_arm
        if self.idx.grip_qpos_idx >= 0:
            self.priv_data.qpos[self.idx.grip_qpos_idx] = sensor.q_grip

        self.priv_data.qvel[self.idx.base_dof_idx : self.idx.base_dof_idx + 3] = est.v_base
        self.priv_data.qvel[self.idx.base_dof_idx + 3 : self.idx.base_dof_idx + 6] = sensor.imu_gyro
        self.priv_data.qvel[self.idx.leg_dof_idx] = sensor.dq_leg
        self.priv_data.qvel[self.idx.arm_dof_idx] = sensor.dq_arm

    def _compute_robot_com_and_jac(self) -> Tuple[np.ndarray, np.ndarray]:
        """Compute robot-subtree CoM and CoM Jacobian (3 x nv) in local frame."""
        com_num = np.zeros(3, dtype=np.float64)
        J_num = np.zeros((3, self.model.nv), dtype=np.float64)
        total_m = float(self.idx.robot_total_mass)
        for bid, mass in zip(self.idx.robot_body_ids, self.idx.robot_body_masses):
            m_f = float(mass)
            if m_f <= 1e-8:
                continue
            com_num += m_f * self.priv_data.xipos[int(bid)]
            self._jac_body_p.fill(0.0)
            mujoco.mj_jacBodyCom(self.model, self.priv_data, self._jac_body_p, None, int(bid))
            J_num += m_f * self._jac_body_p

        if self.payload_mass_kg > 1e-4:
            self._jac_ee_p.fill(0.0)
            mujoco.mj_jacSite(self.model, self.priv_data, self._jac_ee_p, None, self.idx.tcp_site_id)
            com_num += self.payload_mass_kg * self.priv_data.site_xpos[self.idx.tcp_site_id]
            J_num += self.payload_mass_kg * self._jac_ee_p
            total_m += self.payload_mass_kg

        return com_num / total_m, J_num / total_m

    def _support_box_and_margin(self, est: StanceEstimate) -> Tuple[np.ndarray, np.ndarray, float]:
        """Return safe XY box center, foot centroid, and signed CoM safety margin."""
        feet_xy = est.p_foot_anchors[:, :2]
        xmin, ymin = np.min(feet_xy, axis=0)
        xmax, ymax = np.max(feet_xy, axis=0)
        cx, cy = float(est.com_robot[0]), float(est.com_robot[1])
        margin = min(cx - xmin, xmax - cx, cy - ymin, ymax - cy)

        safe_min = np.array([xmin + self.cfg.com_margin_x, ymin + self.cfg.com_margin_y], dtype=np.float64)
        safe_max = np.array([xmax - self.cfg.com_margin_x, ymax - self.cfg.com_margin_y], dtype=np.float64)
        if safe_min[0] > safe_max[0]:
            mid_x = 0.5 * (xmin + xmax)
            safe_min[0] = safe_max[0] = mid_x
        if safe_min[1] > safe_max[1]:
            mid_y = 0.5 * (ymin + ymax)
            safe_min[1] = safe_max[1] = mid_y

        foot_center = np.mean(feet_xy, axis=0)
        # Only pull CoM when it approaches the safe support-polygon margin;
        # avoid forcing unnecessary torso drift while margin is generous.
        com_clamped = np.clip(est.com_robot[:2], safe_min, safe_max)
        return com_clamped, foot_center, float(margin)

    def _solve_coupled_diff_ik(
        self,
        est: StanceEstimate,
        sensor: RobotSensorFrame,
        ee_pos_target: Optional[np.ndarray],
        ee_rot_target: Optional[np.ndarray],
        ee_vel_ff: np.ndarray,
        q_arm_ref: Optional[np.ndarray],
        base_z_des: float,
        base_pitch_des: float,
        base_roll_des: float,
        base_yaw_des: float,
        arm_weight_scale: float,
        freeze_arm: bool,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """
        Solve 24-DoF weighted least-squares coupled differential IK:
          dq = [v_base(3), w_base_body(3), dq_leg(12), dq_arm(6)].
        """
        cfg = self.cfg
        rdofs = self.idx.robot_dofs
        H = np.eye(24, dtype=np.float64) * (cfg.ik_damping ** 2)
        g = np.zeros(24, dtype=np.float64)

        def _add_task(J_sub: np.ndarray, err_vel: np.ndarray, w: float) -> None:
            nonlocal H, g
            Jw = J_sub * w
            H += Jw.T @ J_sub
            g += Jw.T @ err_vel

        # 1) 4-foot non-slip pinning
        for i in range(4):
            J_fi = self._jac_foot[i][:, rdofs]
            pos_err = est.p_foot_anchors[i] - est.p_feet[i]
            w_f = cfg.w_foot if est.grounded[i] else (0.15 * cfg.w_foot)
            _add_task(J_fi, cfg.kp_foot * pos_err, w_f)

        # 2) Whole-body CoM XY regulation inside support box (soft pull near margin)
        com_now, J_com_full = self._compute_robot_com_and_jac()
        com_target_xy, foot_center_xy, com_margin = self._support_box_and_margin(est)
        com_err_xy = com_target_xy - com_now[:2]
        w_com = cfg.w_com_xy if com_margin < 0.08 else (0.25 * cfg.w_com_xy)
        _add_task(J_com_full[:2, rdofs], np.clip(cfg.kp_com * com_err_xy, -0.15, 0.15), w_com)

        # 3) Base height and orientation stabilization
        J_bz = np.zeros((1, 24), dtype=np.float64)
        J_bz[0, 2] = 1.0
        _add_task(J_bz, np.array([cfg.kp_base_z * (base_z_des - est.p_base[2])]), cfg.w_base_z)

        R_des = _rpy_to_rot(base_roll_des, base_pitch_des, base_yaw_des)
        # Body-frame rotation error mapped directly to base angular velocity qvel[3:6]
        ori_err_body = _rot_to_rotvec(est.R_base.T @ R_des)
        J_bori = np.zeros((3, 24), dtype=np.float64)
        J_bori[:, 3:6] = np.eye(3, dtype=np.float64)
        _add_task(J_bori, cfg.kp_base_ori * ori_err_body, cfg.w_base_ori)

        # 4) End-effector 6D task OR joint-space Z1 tracking
        ee_pos_now = self.priv_data.site_xpos[self.idx.tcp_site_id].copy()
        ee_rot_now = self.priv_data.site_xmat[self.idx.tcp_site_id].reshape(3, 3).copy()
        if not freeze_arm and ee_pos_target is not None:
            e_pos = ee_pos_target - ee_pos_now
            self._ee_int_err = np.clip(self._ee_int_err + e_pos * cfg.dt, -0.05, 0.05)
            v_p_des = np.clip(cfg.kp_ee_pos * e_pos + cfg.ki_ee_pos * self._ee_int_err + ee_vel_ff[:3], -0.58, 0.58)
            _add_task(self._jac_ee_p[:, rdofs], v_p_des, cfg.w_ee_pos * arm_weight_scale)

            if ee_rot_target is not None:
                e_rot_world = _rot_to_rotvec(ee_rot_target @ ee_rot_now.T)
                v_r_des = np.clip(cfg.kp_ee_rot * e_rot_world + ee_vel_ff[3:6], -1.2, 1.2)
                _add_task(self._jac_ee_r[:, rdofs], v_r_des, cfg.w_ee_rot * arm_weight_scale)

        # 5) Posture regularization & nullspace tracking
        J_leg_reg = np.zeros((12, 24), dtype=np.float64)
        J_leg_reg[:, 6:18] = np.eye(12, dtype=np.float64)
        _add_task(J_leg_reg, cfg.kp_posture * (HOME_Q_DEPLOY - sensor.q_leg), cfg.w_posture_leg)

        J_arm_reg = np.zeros((6, 24), dtype=np.float64)
        J_arm_reg[:, 18:24] = np.eye(6, dtype=np.float64)
        if freeze_arm:
            arm_ref = sensor.q_arm if q_arm_ref is None else q_arm_ref
            _add_task(J_arm_reg, 12.0 * (arm_ref - sensor.q_arm), 400.0)
        elif q_arm_ref is not None:
            w_arm_trk = cfg.w_posture_arm if ee_pos_target is not None else 180.0
            gain_arm = 2.0 if ee_pos_target is not None else 12.0
            _add_task(J_arm_reg, np.clip(gain_arm * (q_arm_ref - sensor.q_arm), -1.2, 1.2), w_arm_trk)

        # Solve H dq = g
        dq = np.linalg.solve(H, g)
        dq_base = np.clip(dq[:6], -0.4, 0.4)
        dq_leg = np.clip(dq[6:18], -2.5, 2.5)
        dq_arm = np.zeros(6, dtype=np.float64) if freeze_arm else np.clip(dq[18:24], -2.2, 2.2)

        # Enforce joint limits on incremental integration
        dt = cfg.dt
        self.base_pos_des[:2] = np.clip(
            self.base_pos_des[:2] + dq_base[:2] * dt,
            foot_center_xy - 0.10,
            foot_center_xy + 0.10,
        )
        self.base_pos_des[2] = float(base_z_des)

        q_leg_next = np.clip(
            self.q_cmd_leg + dq_leg * dt,
            self.idx.leg_q_min + 0.03,
            self.idx.leg_q_max - 0.03,
        )
        # Anchor q_cmd slightly toward actual encoder to avoid integrator windup under external load
        q_leg_next = np.clip(q_leg_next, sensor.q_leg - 0.12, sensor.q_leg + 0.12)

        q_arm_next = np.clip(
            self.q_cmd_arm + dq_arm * dt,
            self.idx.arm_q_min + 0.02,
            self.idx.arm_q_max - 0.02,
        )
        q_arm_next = np.clip(q_arm_next, sensor.q_arm - 0.15, sensor.q_arm + 0.15)

        return dq_leg, q_leg_next, dq_arm, q_arm_next, self.base_pos_des.copy(), com_margin

    def _solve_grf_boxqp(self, est: StanceEstimate, desired_base_pos: np.ndarray, desired_R_base: np.ndarray) -> Tuple[np.ndarray, int]:
        """
        Solve 16-variable friction-cone-ray BoxQP via MuJoCo ``mju_boxQP``:
          sum_i J_foot_i[:, base_dof]^T f_i  ~=  qfrc_bias[base_dof] + w_pd_base
        subject to f_i = sum_k c_{i,k} r_k,  c_{i,k} in [c_lb, c_ub].
        """
        cfg = self.cfg
        # Map GRFs -> floating-base generalized force (6 x 12)
        G_f = np.zeros((6, 12), dtype=np.float64)
        for i in range(4):
            G_f[:, 3 * i : 3 * (i + 1)] = self._jac_foot[i][:, self.idx.base_dofs].T

        # Centroidal PD wrench on floating base (0:3 world linear, 3:6 body angular)
        kp_p = np.asarray(cfg.base_kp_pos, dtype=np.float64)
        kd_p = np.asarray(cfg.base_kd_pos, dtype=np.float64)
        kp_o = np.asarray(cfg.base_kp_ori, dtype=np.float64)
        kd_o = np.asarray(cfg.base_kd_ori, dtype=np.float64)

        e_p = desired_base_pos - est.p_base
        e_o = _rot_to_rotvec(est.R_base.T @ desired_R_base)
        w_pd = np.concatenate(
            [
                kp_p * e_p - kd_p * est.v_base,
                kp_o * e_o - kd_o * self.priv_data.qvel[self.idx.base_dof_idx + 3 : self.idx.base_dof_idx + 6],
            ]
        )

        # RNEA bias for floating base includes base+legs+Z1 gravity and Coriolis!
        w_des = self._rne_buf[self.idx.base_dofs] + w_pd

        W_base = np.array(
            [
                cfg.grf_weight_force,
                cfg.grf_weight_force,
                cfg.grf_weight_force * 1.3,
                cfg.grf_weight_torque,
                cfg.grf_weight_torque,
                cfg.grf_weight_torque,
            ],
            dtype=np.float64,
        )
        A = G_f @ self._B_rays  # (6, 16)
        AW = W_base[:, None] * A
        H = A.T @ AW + cfg.grf_reg * np.eye(16, dtype=np.float64)
        H = 0.5 * (H + H.T)
        g = -(AW.T @ w_des).reshape(16, 1)

        # Ray bounds: sum_{k=0..3} c_{i,k} = f_iz in [fz_min, fz_max]
        lb = np.zeros((16, 1), dtype=np.float64)
        ub = np.zeros((16, 1), dtype=np.float64)
        for i in range(4):
            if est.grounded[i]:
                lb[4 * i : 4 * (i + 1), 0] = max(0.0, cfg.fz_min_n * 0.25)
                ub[4 * i : 4 * (i + 1), 0] = cfg.fz_max_n * 0.5
            else:
                # Allow slight force even on lightly loaded leg to prevent jump
                lb[4 * i : 4 * (i + 1), 0] = 0.0
                ub[4 * i : 4 * (i + 1), 0] = 0.35 * cfg.fz_max_n

        self._qp_res = np.clip(self._qp_res, lb, ub)
        rank = int(
            mujoco.mju_boxQP(
                self._qp_res,
                self._qp_R,
                self._qp_index,
                H,
                g,
                lb,
                ub,
            )
        )
        f_world = (self._B_rays @ self._qp_res[:, 0]).reshape(4, 3)
        return f_world, rank

    def step(
        self,
        sensor: RobotSensorFrame,
        ee_pos_local: Optional[np.ndarray] = None,
        ee_rot_local: Optional[np.ndarray] = None,
        ee_vel_ff: Optional[np.ndarray] = None,
        q_arm_ref: Optional[np.ndarray] = None,
        base_z_des: Optional[float] = None,
        base_pitch_des: float = 0.0,
        base_roll_des: float = 0.0,
        base_yaw_des: Optional[float] = None,
        arm_weight_scale: float = 1.0,
        freeze_arm: bool = False,
        rl_tau_leg: Optional[np.ndarray] = None,
    ) -> StanceWBCOutput:
        """
        Compute one 500 Hz Sim2Real stance control step.

        Call ``enter_stance(sensor)`` once when transitioning from locomotion to stance.
        """
        cfg = self.cfg
        est = self.estimator.update(sensor, dt=cfg.dt)
        self._sync_priv(est, sensor)
        mujoco.mj_kinematics(self.model, self.priv_data)
        mujoco.mj_comPos(self.model, self.priv_data)

        self._rne_buf.fill(0.0)
        mujoco.mj_rne(self.model, self.priv_data, 0, self._rne_buf)

        for i, gid in enumerate(self.idx.foot_geom_ids):
            self._jac_foot[i].fill(0.0)
            mujoco.mj_jacGeom(self.model, self.priv_data, self._jac_foot[i], None, int(gid))

        self._jac_ee_p.fill(0.0)
        self._jac_ee_r.fill(0.0)
        mujoco.mj_jacSite(self.model, self.priv_data, self._jac_ee_p, self._jac_ee_r, self.idx.tcp_site_id)

        vel_ff = np.zeros(6, dtype=np.float64) if ee_vel_ff is None else np.asarray(ee_vel_ff, dtype=np.float64)
        z_des = self.base_pos_des[2] if base_z_des is None else float(np.clip(base_z_des, 0.21, 0.36))
        yaw_des = self.base_yaw_des if base_yaw_des is None else float(base_yaw_des)
        pitch_des = float(np.clip(base_pitch_des, -0.28, 0.28))
        roll_des = float(np.clip(base_roll_des, -0.22, 0.22))

        if ee_pos_local is not None:
            self.ee_pos_local_ref = np.asarray(ee_pos_local, dtype=np.float64).copy()
        if ee_rot_local is not None:
            self.ee_rot_local_ref = np.asarray(ee_rot_local, dtype=np.float64).copy()

        # 1) Coupled 24-DoF Diff-IK (adjusts base XY counter-balance automatically!)
        dq_leg, q_leg_next, dq_arm, q_arm_next, desired_base_pos, com_margin = self._solve_coupled_diff_ik(
            est=est,
            sensor=sensor,
            ee_pos_target=ee_pos_local,
            ee_rot_target=ee_rot_local,
            ee_vel_ff=vel_ff,
            q_arm_ref=q_arm_ref,
            base_z_des=z_des,
            base_pitch_des=pitch_des,
            base_roll_des=roll_des,
            base_yaw_des=yaw_des,
            arm_weight_scale=arm_weight_scale,
            freeze_arm=freeze_arm,
        )
        self.q_cmd_leg = q_leg_next
        self.dq_cmd_leg = dq_leg
        self.q_cmd_arm = q_arm_next
        self.dq_cmd_arm = dq_arm

        # 2) GRF BoxQP balances robot CoM smoothly along coupled Diff-IK base reference
        desired_R_base = _rpy_to_rot(roll_des, pitch_des, yaw_des)
        grf_world, qp_rank = self._solve_grf_boxqp(est, desired_base_pos, desired_R_base)

        # 3) RNEA Leg Inverse Dynamics Feedforward: tau_leg_ff = qfrc_bias_leg - sum_i J_i^T f_i
        tau_ff_leg = self._rne_buf[self.idx.leg_dof_idx].copy()
        for i in range(4):
            tau_ff_leg -= self._jac_foot[i][:, self.idx.leg_dof_idx].T @ grf_world[i]

        tau_wbc_leg = (
            tau_ff_leg
            + cfg.leg_kp * (q_leg_next - sensor.q_leg)
            + cfg.leg_kd * (dq_leg - sensor.dq_leg)
        )
        tau_wbc_leg = np.clip(tau_wbc_leg, self.idx.leg_ctrl_range[:, 0], self.idx.leg_ctrl_range[:, 1])

        # Smooth RL <-> WBC ramp on entry
        self._blend_elapsed_s += cfg.dt
        blend_alpha = (
            1.0
            if cfg.blend_duration_s <= 1e-6
            else float(np.clip(self._blend_elapsed_s / cfg.blend_duration_s, 0.0, 1.0))
        )
        if rl_tau_leg is not None and blend_alpha < 1.0:
            tau_leg = (1.0 - blend_alpha) * np.asarray(rl_tau_leg, dtype=np.float64) + blend_alpha * tau_wbc_leg
        else:
            tau_leg = tau_wbc_leg

        # 4) Z1 Arm gravity + Coriolis feedforward + per-joint PID (absorbs stiction & payload)
        tau_ff_arm = self._rne_buf[self.idx.arm_dof_idx] + self._arm_damping * dq_arm
        arm_kp = np.asarray(cfg.arm_kp, dtype=np.float64)
        arm_kd = np.asarray(cfg.arm_kd, dtype=np.float64)
        arm_ki = np.asarray(cfg.arm_ki, dtype=np.float64)
        q_arm_err = q_arm_next - sensor.q_arm
        if not freeze_arm:
            self._arm_tau_int = np.clip(self._arm_tau_int + arm_ki * q_arm_err * cfg.dt, -10.0, 10.0)
        tau_arm = (
            tau_ff_arm
            + arm_kp * q_arm_err
            + arm_kd * (dq_arm - sensor.dq_arm)
            + self._arm_tau_int
        )
        tau_arm = np.clip(tau_arm, self.idx.arm_ctrl_range[:, 0], self.idx.arm_ctrl_range[:, 1])

        ee_pos_now = self.priv_data.site_xpos[self.idx.tcp_site_id].copy()
        ee_rot_now = self.priv_data.site_xmat[self.idx.tcp_site_id].reshape(3, 3).copy()

        return StanceWBCOutput(
            tau_leg=tau_leg,
            tau_ff_leg=tau_ff_leg,
            q_des_leg=q_leg_next.copy(),
            dq_des_leg=dq_leg.copy(),
            tau_arm=tau_arm,
            tau_ff_arm=tau_ff_arm,
            q_des_arm=q_arm_next.copy(),
            dq_des_arm=dq_arm.copy(),
            grf_world=grf_world,
            estimate=est,
            ee_pos_local=ee_pos_now,
            ee_rot_local=ee_rot_now,
            com_margin_m=com_margin,
            blend_alpha=blend_alpha,
            qp_rank=qp_rank,
        )


__all__ = [
    "DEPLOY_LEG_NAMES",
    "FOOT_GEOM_NAMES",
    "ARM_JOINT_NAMES",
    "GRIPPER_JOINT_NAME",
    "TCP_SITE_NAME",
    "HOME_Q_DEPLOY",
    "RobotModelIndex",
    "RobotSensorFrame",
    "extract_sensor_frame_from_mujoco",
    "StanceEstimate",
    "StanceStateEstimator",
    "ArmWrenchEstimate",
    "ArmWrenchObserver",
    "StanceWBCConfig",
    "StanceWBCOutput",
    "StanceQPWBC",
]
