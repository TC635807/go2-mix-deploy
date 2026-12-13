"""L2 Loco-Manipulation Orchestrator: State machine + Reachability Arbitration + Skills.

Connects:
- L1 Slow-loop VLM Planner (SkillCall)
- L3 Go2 50 Hz RL Locomotion (MixPolicyV2)
- L4 Z1 500 Hz Floating-Base IK + 6D Admittance (Z1ArmController)
- L5 Safety & Force Watchdog
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np

from ros2_controller.mix_v2 import MixObsBuilderV2, MixPolicyV2
from ros2_controller.z1_arm import Z1ArmController, contact_wrench_on_gripper

from .types import COMPLIANCE_PRESETS, OrchestratorMetrics, SceneObject, SkillCall
from .vlm import MockVLMPlanner, OpenAIVLMPlanner

DEPLOY_LEG_NAMES = [
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
]
HOME_Q_DEPLOY = np.array([-0.1, 0.8, -1.5, 0.1, 0.8, -1.5, -0.1, 1.0, -1.5, 0.1, 1.0, -1.5], dtype=np.float64)

# Compact low-CoM carry pose (minimizes pitch moment when carrying heavy payloads!)
Q_STOW_CARRY = np.array([0.0, 0.45, -0.75, -0.35, 0.0, 0.0], dtype=np.float64)


def quat_to_rpy(q: np.ndarray) -> Tuple[float, float, float]:
    w, x, y, z = q
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(float(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


class Go2LegDriver:
    """50 Hz MixPolicyV2 RL leg controller + 500 Hz stand/walk PD driver."""

    def __init__(self, model: mujoco.MjModel, npz_path: Path, kp: float = 20.0, kd: float = 1.0, delay_steps: int = 1):
        self.model = model
        self.policy = MixPolicyV2.from_npz(str(npz_path))
        self.builder = MixObsBuilderV2(self.policy, HOME_Q_DEPLOY, command=(0.0, 0.0, 0.0))
        self.kp = kp
        self.kd = kd
        self.delay_steps = delay_steps

        self.qadr = np.array(
            [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in DEPLOY_LEG_NAMES],
            dtype=int,
        )
        self.dadr = np.array(
            [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in DEPLOY_LEG_NAMES],
            dtype=int,
        )
        self.act_idx = np.array(
            [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n.replace("_joint", "")) for n in DEPLOY_LEG_NAMES],
            dtype=int,
        )
        self.tau_lim = np.array([model.actuator_ctrlrange[a, 1] for a in self.act_idx], dtype=np.float64)
        jlo = np.array([model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n), 0] for n in DEPLOY_LEG_NAMES])
        jhi = np.array([model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n), 1] for n in DEPLOY_LEG_NAMES])
        margin = 0.5 * (1.0 - self.policy.soft_limit_factor) * (jhi - jlo)
        self.soft_lo = jlo + margin
        self.soft_hi = jhi - margin
        self.imu_gyro_adr = model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")]
        self.reset()

    def reset(self) -> None:
        self.builder.reset()
        self._delay_buf = [np.zeros(12, dtype=np.float64) for _ in range(self.delay_steps + 1)]
        self.q_des_deploy = HOME_Q_DEPLOY.copy()

    def step_50hz(self, data: mujoco.MjData, cmd: Tuple[float, float, float]) -> None:
        quat = data.qpos[3:7].copy()
        gyro = data.sensordata[self.imu_gyro_adr : self.imu_gyro_adr + 3].copy()
        scan_dist = np.full(self.builder.scan_n, float(data.qpos[2]), dtype=np.float64)
        scan_mask = np.ones(self.builder.scan_n, dtype=np.float64)
        obs = self.builder.build(
            ang_vel_b=gyro,
            quat_wxyz=quat,
            q_deploy=data.qpos[self.qadr],
            dq_deploy=data.qvel[self.dadr],
            scan_dist_m=scan_dist,
            scan_mask=scan_mask,
            command=cmd,
        )
        act_isaac = self.policy.act(obs)
        self.builder.commit_action(act_isaac)
        self._delay_buf.append(act_isaac.copy())
        exec_isaac = self._delay_buf.pop(0)
        exec_deploy = exec_isaac[self.policy.isaac_to_deploy]
        self.q_des_deploy = np.clip(HOME_Q_DEPLOY + self.policy.action_scale * exec_deploy, self.soft_lo, self.soft_hi)

    def apply_500hz_pd(self, data: mujoco.MjData, stand_firm: bool = False) -> None:
        q = data.qpos[self.qadr]
        dq = data.qvel[self.dadr]
        if stand_firm:
            # High-stiffness firm stand for heavy payload manipulation (kp=80, kd=6)
            tau = 80.0 * (HOME_Q_DEPLOY - q) - 6.0 * dq
        else:
            tau = self.kp * (self.q_des_deploy - q) - self.kd * dq
        data.ctrl[self.act_idx] = np.clip(tau, -self.tau_lim, self.tau_lim)


class LocoManipOrchestrator:
    """End-to-end Plan-A mobile manipulation controller."""

    def __init__(
        self,
        model: mujoco.MjModel,
        objects: Dict[str, SceneObject],
        npz_path: Path,
        vlm_mode: str = "mock",
        dt: float = 0.002,
    ):
        self.model = model
        self.data = mujoco.MjData(model)
        self.objects = objects
        self.dt = dt
        self.vlm_mode = vlm_mode
        self.planner = OpenAIVLMPlanner() if vlm_mode == "api" else MockVLMPlanner()
        self.leg = Go2LegDriver(model, npz_path)
        self.arm = Z1ArmController(model, dt=dt)

        self.weld_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "grasp_weld")
        self.box_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "box_red")
        box_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "box_red_free")
        self.box_qpos_adr = int(model.jnt_qposadr[box_jid])
        self.holding: Optional[str] = None
        self.step_count = 0
        self.metrics = OrchestratorMetrics(vlm_mode=vlm_mode, object_mass_kg=objects["box_red"].mass_kg)
        self.captured_frames: List[np.ndarray] = []

    def reset(self) -> None:
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.data.qpos[self.arm.kin.arm_qpos_idx] = Q_STOW_CARRY
        # Restore box_red initial pose on Table A (keyframe 0 only stores robot joints)
        box_init = self.objects["box_red"].pos_est
        self.data.qpos[self.box_qpos_adr : self.box_qpos_adr + 3] = box_init
        self.data.qpos[self.box_qpos_adr + 3 : self.box_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.eq_active[self.weld_id] = 0
        mujoco.mj_forward(self.model, self.data)
        self.leg.reset()
        self.arm.reset()
        self.arm.q_des = Q_STOW_CARRY.copy()
        self.holding = None
        self.step_count = 0

    def _check_safety(self, manipulating: bool) -> bool:
        r, p, _ = quat_to_rpy(self.data.qpos[3:7])
        tilt = max(abs(math.degrees(r)), abs(math.degrees(p)))
        self.metrics.min_base_z_m = min(self.metrics.min_base_z_m, float(self.data.qpos[2]))
        if manipulating:
            self.metrics.max_tilt_manip_deg = max(self.metrics.max_tilt_manip_deg, tilt)
        else:
            self.metrics.max_tilt_walk_deg = max(self.metrics.max_tilt_walk_deg, tilt)
        if self.data.qpos[2] < 0.15 or abs(r) > 1.05 or abs(p) > 1.05:
            self.metrics.fallen = True
            return False
        return True

    def _capture(self, renderer: Optional[mujoco.Renderer], cam: Optional[mujoco.MjvCamera]) -> None:
        if renderer is None or cam is None:
            return
        cam.lookat[:] = [float(self.data.qpos[0]) + 0.35, float(self.data.qpos[1]), 0.42]
        renderer.update_scene(self.data, camera=cam)
        self.captured_frames.append(renderer.render().copy())

    def _stand_pose_for_target(self, target_pos: np.ndarray) -> Tuple[float, float, float]:
        """Reachability arbitration: stand 0.48 m in front of target (Z1 comfortable workspace)."""
        return float(target_pos[0] - 0.48), float(target_pos[1]), 0.0

    def _step_physics(self, cmd: Optional[Tuple[float, float, float]], stand_firm: bool, arm_fn) -> bool:
        if (not stand_firm) and (self.step_count % 10 == 0):
            self.leg.step_50hz(self.data, cmd or (0.0, 0.0, 0.0))
        self.leg.apply_500hz_pd(self.data, stand_firm=stand_firm)
        arm_fn()
        mujoco.mj_step(self.model, self.data)
        self.step_count += 1
        return self._check_safety(manipulating=stand_firm)

    def _payload_mass(self) -> float:
        return self.objects[self.holding].mass_kg if self.holding else 0.0

    def _exec_navigate(self, target_id: str, timeout_s: float = 10.0) -> bool:
        tgt = self.objects[target_id].pos_est
        gx, gy, _ = self._stand_pose_for_target(tgt)
        q_hold = self.arm.q_des.copy()
        grip = self.arm.gripper_des
        pm = self._payload_mass()
        max_steps = int(timeout_s / self.dt)

        for _ in range(max_steps):
            dx = gx - float(self.data.qpos[0])
            dy = gy - float(self.data.qpos[1])
            _, _, yaw = quat_to_rpy(self.data.qpos[3:7])
            dist = math.hypot(dx, dy)
            if dist < 0.08 and abs(yaw) < 0.18:
                break
            # World-frame error -> body-frame velocity command
            cy, sy = math.cos(yaw), math.sin(yaw)
            ex_b = cy * dx + sy * dy
            ey_b = -sy * dx + cy * dy
            vx = float(np.clip(1.0 * ex_b, -0.35, 0.55))
            vy = float(np.clip(1.0 * ey_b, -0.38, 0.38))
            if dist >= 0.08 and math.hypot(vx, vy) < 0.25:
                scale = 0.25 / max(1e-6, math.hypot(vx, vy))
                vx *= scale
                vy *= scale
            wz = float(np.clip(-1.2 * yaw, -0.5, 0.5))
            ok = self._step_physics(
                (vx, vy, wz),
                stand_firm=False,
                arm_fn=lambda: self.arm.apply_joint_pd(self.data, q_hold, grip, grav_comp=True, payload_mass_kg=pm),
            )
            if not ok:
                return False

        # Decelerate & settle (0.5 s RL zero-cmd + 0.5 s firm stand)
        for _ in range(int(0.5 / self.dt)):
            if not self._step_physics((0.0, 0.0, 0.0), stand_firm=False, arm_fn=lambda: self.arm.apply_joint_pd(self.data, q_hold, grip, grav_comp=True, payload_mass_kg=pm)):
                return False
        for _ in range(int(0.5 / self.dt)):
            if not self._step_physics(None, stand_firm=True, arm_fn=lambda: self.arm.apply_joint_pd(self.data, q_hold, grip, grav_comp=True, payload_mass_kg=pm)):
                return False
        return True

    def _exec_move_tcp(
        self,
        p_start: np.ndarray,
        p_end: np.ndarray,
        duration_s: float,
        gripper: float,
        use_admittance: bool,
        force_limit_n: float,
    ) -> bool:
        steps = max(1, int(duration_s / self.dt))
        pm = self._payload_mass()
        for i in range(steps):
            s = (i + 1) / steps
            # Minimum-jerk scalar blend
            alpha = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
            tgt = p_start + alpha * (p_end - p_start)

            ignored = {self.box_bid} if self.holding else None

            def _arm():
                self.arm.step_world_target(
                    self.data,
                    tgt,
                    target_quat_wxyz=None,
                    gripper_des=gripper,
                    use_admittance=use_admittance,
                    pos_only=True,
                    ignore_contact_bodies=ignored,
                    payload_mass_kg=pm,
                )
                fn = float(np.linalg.norm(contact_wrench_on_gripper(self.model, self.data, ignore_bodies=ignored)[:3]))
                self.metrics.max_ee_force_n = max(self.metrics.max_ee_force_n, fn)

            if not self._step_physics(None, stand_firm=True, arm_fn=_arm):
                return False
            # Force watchdog during guarded admittance descent
            if use_admittance and float(np.linalg.norm(contact_wrench_on_gripper(self.model, self.data, ignore_bodies=ignored)[:3])) > force_limit_n:
                break
        return True

    def _exec_pick(self, call: SkillCall) -> bool:
        obj = self.objects[call.target_id]
        self.arm.admittance.params = COMPLIANCE_PRESETS[call.compliance]
        self.arm.admittance.reset()

        # Refresh object position (simulates RGB-D perception right in front of table)
        obj_pos = self.data.xpos[self.box_bid].copy()
        p_cur, _ = self.arm.kin.fk(self.data.qpos)
        p_above = obj_pos + np.array([0.0, 0.0, 0.14])
        p_grasp = obj_pos + np.array([0.0, 0.0, 0.005])
        p_lift = obj_pos + np.array([0.0, 0.0, 0.16])

        # 1. Move above object (gripper open = -1.1 rad)
        if not self._exec_move_tcp(p_cur, p_above, 1.2, gripper=-1.1, use_admittance=False, force_limit_n=call.force_limit_n):
            return False
        # 2. Admittance guarded descend onto object
        if not self._exec_move_tcp(p_above, p_grasp, 1.0, gripper=-1.1, use_admittance=True, force_limit_n=call.force_limit_n):
            return False
        # 3. Close gripper + engage grasp weld if TCP is within 7 cm of object
        tcp_now, _ = self.arm.kin.fk(self.data.qpos)
        if float(np.linalg.norm(tcp_now - self.data.xpos[self.box_bid])) < 0.07:
            self.data.eq_active[self.weld_id] = 1
            self.holding = call.target_id
            self.metrics.grasp_acquired = True
        for _ in range(int(0.35 / self.dt)):
            if not self._step_physics(None, stand_firm=True, arm_fn=lambda: self.arm.apply_joint_pd(self.data, self.arm.q_des, -0.15, grav_comp=True)):
                return False
        # 4. Lift vertically
        p_now, _ = self.arm.kin.fk(self.data.qpos)
        return self._exec_move_tcp(p_now, p_lift, 1.0, gripper=-0.15, use_admittance=False, force_limit_n=call.force_limit_n)

    def _exec_stow(self, duration_s: float = 1.0) -> bool:
        q_start = self.arm.q_des.copy()
        grip = -0.15 if self.holding else 0.0
        pm = self._payload_mass()
        steps = max(1, int(duration_s / self.dt))
        for i in range(steps):
            s = (i + 1) / steps
            alpha = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
            q_cmd = q_start + alpha * (Q_STOW_CARRY - q_start)
            self.arm.q_des = q_cmd.copy()
            if not self._step_physics(None, stand_firm=True, arm_fn=lambda qc=q_cmd: self.arm.apply_joint_pd(self.data, qc, grip, grav_comp=True, payload_mass_kg=pm)):
                return False
        return True

    def _exec_place(self, call: SkillCall) -> bool:
        dst = self.objects[call.target_id].pos_est.copy()
        self.arm.admittance.params = COMPLIANCE_PRESETS[call.compliance]
        self.arm.admittance.reset()

        p_cur, _ = self.arm.kin.fk(self.data.qpos)
        p_above = dst + np.array([0.0, 0.0, 0.16])
        p_place = dst + np.array([0.0, 0.0, 0.036])

        if not self._exec_move_tcp(p_cur, p_above, 1.2, gripper=-0.15, use_admittance=False, force_limit_n=call.force_limit_n):
            return False
        if not self._exec_move_tcp(p_above, p_place, 1.1, gripper=-0.15, use_admittance=True, force_limit_n=call.force_limit_n):
            return False
        # Release object
        self.data.eq_active[self.weld_id] = 0
        self.holding = None
        for _ in range(int(0.35 / self.dt)):
            if not self._step_physics(None, stand_firm=True, arm_fn=lambda: self.arm.apply_joint_pd(self.data, self.arm.q_des, -1.1, grav_comp=True)):
                return False
        # Retreat upward
        p_now, _ = self.arm.kin.fk(self.data.qpos)
        ok = self._exec_move_tcp(p_now, p_above, 0.8, gripper=-1.1, use_admittance=False, force_limit_n=call.force_limit_n)
        # Verify object landed on tray
        box_pos = self.data.xpos[self.box_bid]
        if math.hypot(box_pos[0] - dst[0], box_pos[1] - dst[1]) < 0.14 and box_pos[2] > 0.48:
            self.metrics.placed_in_tray = True
        return ok

    def run_task(self, instruction: str, render_storyboard: bool = True) -> OrchestratorMetrics:
        self.reset()
        self.metrics.task_text = instruction

        renderer = None
        cam = None
        if render_storyboard:
            try:
                renderer = mujoco.Renderer(self.model, height=360, width=480)
                cam = mujoco.MjvCamera()
                cam.distance = 1.85
                cam.azimuth = 128.0
                cam.elevation = -20.0
            except Exception:
                renderer = None

        # Initial settle (0.5 s firm stand)
        for _ in range(int(0.5 / self.dt)):
            self._step_physics(None, stand_firm=True, arm_fn=lambda: self.arm.apply_joint_pd(self.data, Q_STOW_CARRY, 0.0, grav_comp=True))
        self._capture(renderer, cam)

        plan = self.planner.plan(instruction, self.objects, self.holding)
        ok = True
        for call in plan:
            self.metrics.skill_log.append(f"{call.skill}({call.target_id}, {call.compliance})")
            if call.skill == "navigate_to":
                ok = self._exec_navigate(call.target_id)
                self._capture(renderer, cam)
            elif call.skill == "pick":
                ok = self._exec_pick(call)
                self._capture(renderer, cam)
            elif call.skill == "stow":
                ok = self._exec_stow()
                self._capture(renderer, cam)
            elif call.skill == "place":
                ok = self._exec_place(call)
                self._capture(renderer, cam)
            elif call.skill == "done":
                break
            if not ok:
                break

        if renderer is not None:
            renderer.close()

        self.metrics.total_time_s = self.step_count * self.dt
        self.metrics.success = bool(ok and (not self.metrics.fallen) and self.metrics.grasp_acquired and self.metrics.placed_in_tray)
        return self.metrics
