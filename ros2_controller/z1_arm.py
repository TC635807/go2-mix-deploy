"""Floating-base Unitree Z1 kinematics (DLS IK) and 6D Cartesian admittance controller.

Designed for Plan A (decoupled RL quadruped locomotion + model-based arm control)
on ``sim_env/models/go2_z1/scene_flat.xml``. Reuses the private-MjData DLS IK +
symplectic Euler 6D admittance architecture from ``vlm_admittance`` while accounting
for Go2's live floating-base pose at every 500 Hz step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import mujoco
import numpy as np

ARM_JOINT_NAMES = (
    "z1_joint1",
    "z1_joint2",
    "z1_joint3",
    "z1_joint4",
    "z1_joint5",
    "z1_joint6",
)
GRIPPER_JOINT_NAME = "z1_jointGripper"

Z1_Q_HOME = np.array([0.0, 0.785, -0.785, -0.523, 0.0, 0.0], dtype=np.float64)
Z1_ARM_KP = np.array([80.0, 120.0, 80.0, 50.0, 40.0, 30.0], dtype=np.float64)
Z1_ARM_KD = np.array([4.0, 6.0, 4.0, 2.5, 2.0, 1.5], dtype=np.float64)
Z1_GRIPPER_KP = 30.0
Z1_GRIPPER_KD = 1.5


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=np.float64,
    )


def rotvec_from_quat(q: np.ndarray) -> np.ndarray:
    """Convert unit wxyz quaternion to shortest-arc rotation vector (rad)."""
    w, x, y, z = q
    if w < 0.0:
        w, x, y, z = -w, -x, -y, -z
    v = np.array([x, y, z], dtype=np.float64)
    nv = float(np.linalg.norm(v))
    if nv < 1e-10:
        return 2.0 * v
    angle = 2.0 * math.atan2(nv, min(1.0, max(-1.0, w)))
    return (angle / nv) * v


def quat_from_rotvec(rv: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(rv))
    if angle < 1e-10:
        return np.array([1.0, 0.5 * rv[0], 0.5 * rv[1], 0.5 * rv[2]], dtype=np.float64)
    axis = rv / angle
    s = math.sin(0.5 * angle)
    return np.array([math.cos(0.5 * angle), axis[0] * s, axis[1] * s, axis[2] * s], dtype=np.float64)


class Z1FloatingKinematics:
    """Private-MjData FK and warm-started DLS IK for Z1 mounted on a floating Go2."""

    def __init__(self, model: mujoco.MjModel, tcp_site: str = "z1_tcp"):
        self.model = model
        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, tcp_site)
        if self.site_id < 0:
            raise ValueError(f"TCP site not found: {tcp_site}")

        self.arm_qpos_idx = np.array(
            [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ARM_JOINT_NAMES],
            dtype=int,
        )
        self.arm_dof_idx = np.array(
            [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ARM_JOINT_NAMES],
            dtype=int,
        )
        self.q_min = np.array(
            [model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n), 0] for n in ARM_JOINT_NAMES],
            dtype=np.float64,
        )
        self.q_max = np.array(
            [model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n), 1] for n in ARM_JOINT_NAMES],
            dtype=np.float64,
        )
        self.q_home = Z1_Q_HOME.copy()

        self._data = mujoco.MjData(model)
        self._jacp = np.zeros((3, model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, model.nv), dtype=np.float64)

    def fk(self, qpos_full: np.ndarray, q_arm: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        self._data.qpos[:] = qpos_full
        if q_arm is not None:
            self._data.qpos[self.arm_qpos_idx] = q_arm
        mujoco.mj_kinematics(self.model, self._data)
        pos = self._data.site_xpos[self.site_id].copy()
        quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, self._data.site_xmat[self.site_id])
        return pos, quat

    def ik(
        self,
        qpos_full: np.ndarray,
        target_pos_w: np.ndarray,
        target_quat_wxyz: Optional[np.ndarray] = None,
        q_init: Optional[np.ndarray] = None,
        n_iters: int = 8,
        damping: float = 0.03,
        max_step: float = 0.20,
        nullspace_gain: float = 0.04,
        pos_only: bool = False,
    ) -> Tuple[np.ndarray, float]:
        """Warm-started floating-base DLS IK (only moves the 6 Z1 arm joints)."""
        self._data.qpos[:] = qpos_full
        q = (qpos_full[self.arm_qpos_idx] if q_init is None else np.asarray(q_init, dtype=np.float64)).copy()
        target_pos_w = np.asarray(target_pos_w, dtype=np.float64).reshape(3)
        use_ori = (target_quat_wxyz is not None) and (not pos_only)
        if use_ori:
            tq = np.asarray(target_quat_wxyz, dtype=np.float64).reshape(4)
            tq = tq / max(1e-12, float(np.linalg.norm(tq)))

        err_norm = 0.0
        for _ in range(n_iters):
            self._data.qpos[self.arm_qpos_idx] = q
            mujoco.mj_kinematics(self.model, self._data)
            mujoco.mj_comPos(self.model, self._data)

            cur_pos = self._data.site_xpos[self.site_id]
            ep = target_pos_w - cur_pos
            if use_ori:
                cur_q = np.zeros(4, dtype=np.float64)
                mujoco.mju_mat2Quat(cur_q, self._data.site_xmat[self.site_id])
                eo = rotvec_from_quat(quat_mul(tq, quat_conj(cur_q)))
                err = np.concatenate((ep, eo))
            else:
                err = ep

            err_norm = float(np.linalg.norm(err))
            if err_norm < 1e-4:
                break

            mujoco.mj_jacSite(self.model, self._data, self._jacp, self._jacr, self.site_id)
            if use_ori:
                J = np.vstack((self._jacp[:, self.arm_dof_idx], self._jacr[:, self.arm_dof_idx]))
            else:
                J = self._jacp[:, self.arm_dof_idx]

            # Damped least squares: dq = J^T (J J^T + lam^2 I)^-1 err
            jjt = J @ J.T + (damping * damping) * np.eye(J.shape[0])
            j_pinv = J.T @ np.linalg.solve(jjt, np.eye(J.shape[0]))
            dq = j_pinv @ err

            # Nullspace regularization toward comfortable ready pose
            if nullspace_gain > 0.0:
                null_proj = np.eye(6) - j_pinv @ J
                dq = dq + nullspace_gain * (null_proj @ (self.q_home - q))

            step_norm = float(np.linalg.norm(dq))
            if step_norm > max_step:
                dq *= max_step / step_norm
            q = np.clip(q + dq, self.q_min, self.q_max)

        return q, err_norm


@dataclass
class AdmittanceParams:
    k: Tuple[float, ...] = (180.0, 180.0, 120.0, 20.0, 20.0, 20.0)
    d: Tuple[float, ...] = (35.0, 35.0, 28.0, 6.0, 6.0, 6.0)
    m: Tuple[float, ...] = (2.0, 2.0, 2.0, 0.5, 0.5, 0.5)
    axes: Tuple[int, ...] = (1, 1, 1, 0, 0, 0)
    force_deadband: float = 0.5
    max_delta_pos: float = 0.08
    max_delta_rot: float = 0.15


class Admittance6D:
    """Symplectic Euler 6D Cartesian admittance outer loop (500 Hz)."""

    def __init__(self, params: AdmittanceParams, dt: float = 0.002):
        self.params = params
        self.dt = float(dt)
        self.delta = np.zeros(6, dtype=np.float64)
        self.vel = np.zeros(6, dtype=np.float64)

    def reset(self) -> None:
        self.delta[:] = 0.0
        self.vel[:] = 0.0

    def step(self, f_ext_world: np.ndarray) -> np.ndarray:
        """Update compliance offset ``delta = x - x_ref`` given external wrench on EE."""
        f = np.asarray(f_ext_world, dtype=np.float64).reshape(6).copy()
        # Deadband to ignore numerical contact jitter
        fn = float(np.linalg.norm(f[:3]))
        if fn < self.params.force_deadband:
            f[:3] = 0.0
        k = np.asarray(self.params.k, dtype=np.float64)
        d = np.asarray(self.params.d, dtype=np.float64)
        m = np.asarray(self.params.m, dtype=np.float64)
        axes = np.asarray(self.params.axes, dtype=np.float64)

        # Yield WITH external force pushed onto EE: M*dd + D*d + K*delta = +f_ext
        acc = np.where(axes > 0.5, (f - d * self.vel - k * self.delta) / np.maximum(m, 1e-6), 0.0)
        self.vel = np.where(axes > 0.5, self.vel + self.dt * acc, 0.0)
        new_delta = np.where(axes > 0.5, self.delta + self.dt * self.vel, 0.0)

        p_norm = float(np.linalg.norm(new_delta[:3]))
        if p_norm > self.params.max_delta_pos:
            new_delta[:3] *= self.params.max_delta_pos / p_norm
            self.vel[:3] = (new_delta[:3] - self.delta[:3]) / self.dt
        r_norm = float(np.linalg.norm(new_delta[3:]))
        if r_norm > self.params.max_delta_rot:
            new_delta[3:] *= self.params.max_delta_rot / r_norm
            self.vel[3:] = (new_delta[3:] - self.delta[3:]) / self.dt

        self.delta = new_delta
        return self.delta.copy()


def contact_wrench_on_gripper(model: mujoco.MjModel, data: mujoco.MjData, ignore_bodies: Optional[set[int]] = None) -> np.ndarray:
    """Sum world-frame contact force [fx, fy, fz, 0, 0, 0] exerted BY environment ON Z1 gripper."""
    ee_bodies = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "z1_link06"),
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "z1_gripperMover"),
    }
    ignored = ignore_bodies or set()
    wrench = np.zeros(6, dtype=np.float64)
    c_force = np.zeros(6, dtype=np.float64)
    for i in range(data.ncon):
        c = data.contact[i]
        b1 = int(model.geom_bodyid[c.geom1])
        b2 = int(model.geom_bodyid[c.geom2])
        if b1 in ignored or b2 in ignored:
            continue
        in1, in2 = b1 in ee_bodies, b2 in ee_bodies
        if in1 == in2:
            continue
        mujoco.mj_contactForce(model, data, i, c_force)
        # c_force[:3] is force from geom1 on geom2 in contact frame; frame is 3x3 row-major
        R = c.frame.reshape(3, 3)
        f_world = R.T @ c_force[:3]
        # Force exerted ON the EE body
        wrench[:3] += f_world if in2 else -f_world
    return wrench


class Z1ArmController:
    """500 Hz Plan-A controller for Unitree Z1 on Go2 (PD + gravity comp + IK + admittance)."""

    def __init__(self, model: mujoco.MjModel, dt: float = 0.002, admittance_params: Optional[AdmittanceParams] = None):
        self.model = model
        self.kin = Z1FloatingKinematics(model)
        self.admittance = Admittance6D(admittance_params or AdmittanceParams(), dt=dt)

        self.arm_act_idx = np.array(
            [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{n}_motor") for n in ARM_JOINT_NAMES],
            dtype=int,
        )
        self.grip_act_idx = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{GRIPPER_JOINT_NAME}_motor")
        grip_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, GRIPPER_JOINT_NAME)
        self.grip_qpos_idx = int(model.jnt_qposadr[grip_jid])
        self.grip_dof_idx = int(model.jnt_dofadr[grip_jid])

        self.tau_lim = np.array([model.actuator_ctrlrange[a, 1] for a in self.arm_act_idx], dtype=np.float64)
        self.grip_tau_lim = float(model.actuator_ctrlrange[self.grip_act_idx, 1])

        self.q_des = Z1_Q_HOME.copy()
        self.gripper_des = 0.0
        self.last_ik_err = 0.0
        self.last_ee_force = np.zeros(3, dtype=np.float64)

    def reset(self) -> None:
        self.q_des = Z1_Q_HOME.copy()
        self.gripper_des = 0.0
        self.admittance.reset()

    def apply_joint_pd(
        self,
        data: mujoco.MjData,
        q_des: np.ndarray,
        gripper_des: float = 0.0,
        grav_comp: bool = True,
        payload_mass_kg: float = 0.0,
    ) -> None:
        q = data.qpos[self.kin.arm_qpos_idx]
        dq = data.qvel[self.kin.arm_dof_idx]
        tau = Z1_ARM_KP * (q_des - q) - Z1_ARM_KD * dq
        if grav_comp:
            tau = tau + data.qfrc_bias[self.kin.arm_dof_idx]
        if payload_mass_kg > 0.0:
            # Jacobian-transpose gravity feedforward for grasped payload: tau = J_p^T * [0, 0, +m*g]
            self.kin._data.qpos[:] = data.qpos
            mujoco.mj_kinematics(self.model, self.kin._data)
            mujoco.mj_comPos(self.model, self.kin._data)
            mujoco.mj_jacSite(self.model, self.kin._data, self.kin._jacp, self.kin._jacr, self.kin.site_id)
            J_p = self.kin._jacp[:, self.kin.arm_dof_idx]
            tau = tau + J_p.T @ np.array([0.0, 0.0, payload_mass_kg * 9.81], dtype=np.float64)
        data.ctrl[self.arm_act_idx] = np.clip(tau, -self.tau_lim, self.tau_lim)

        gq = data.qpos[self.grip_qpos_idx]
        gdq = data.qvel[self.grip_dof_idx]
        gtau = Z1_GRIPPER_KP * (gripper_des - gq) - Z1_GRIPPER_KD * gdq
        if grav_comp:
            gtau += data.qfrc_bias[self.grip_dof_idx]
        data.ctrl[self.grip_act_idx] = float(np.clip(gtau, -self.grip_tau_lim, self.grip_tau_lim))

    def step_world_target(
        self,
        data: mujoco.MjData,
        target_pos_w: np.ndarray,
        target_quat_wxyz: Optional[np.ndarray] = None,
        gripper_des: float = 0.0,
        use_admittance: bool = False,
        pos_only: bool = False,
        ignore_contact_bodies: Optional[set[int]] = None,
        payload_mass_kg: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute floating-base IK (+ optional 6D admittance) and write Z1 motor torques."""
        pos_cmd = np.asarray(target_pos_w, dtype=np.float64).copy()
        quat_cmd = None if target_quat_wxyz is None else np.asarray(target_quat_wxyz, dtype=np.float64).copy()

        if use_admittance:
            wrench = contact_wrench_on_gripper(self.model, data, ignore_bodies=ignore_contact_bodies)
            self.last_ee_force = wrench[:3].copy()
            delta = self.admittance.step(wrench)
            pos_cmd = pos_cmd + delta[:3]
            if quat_cmd is not None and np.any(delta[3:] != 0.0):
                quat_cmd = quat_mul(quat_from_rotvec(delta[3:]), quat_cmd)
        else:
            self.last_ee_force[:] = 0.0

        self.q_des, self.last_ik_err = self.kin.ik(
            data.qpos,
            pos_cmd,
            target_quat_wxyz=quat_cmd,
            q_init=self.q_des,
            pos_only=pos_only,
        )
        self.gripper_des = float(gripper_des)
        self.apply_joint_pd(data, self.q_des, self.gripper_des, grav_comp=True, payload_mass_kg=payload_mass_kg)
        return self.kin.fk(data.qpos)
