"""Layer 4b: Unified Embodied Runtime & Scene-Agnostic Skill Primitives for Go2 + Z1.

Connects all 4 layers cleanly:
- Layer 1: ElevationESDFMap + SemanticSceneGraph + OnboardOdometry
- Layer 2: SE2MotionPlanner (3-circle footprint A* + DWA local optimizer + approach pose sampler)
- Layer 3: ObjectGeometryEstimator + object-local-frame Pick / Place / PushDoor + closed-loop verification
- Layer 4: BehaviorTree skills with explicit failure reasons (zero magic workarounds!)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import mujoco
import numpy as np

from locomanip.lightnav_client import LightNavClient
from locomanip.perception import OnboardRGBDPerception
from locomanip.semantic_vlm import SemanticVLMPlanner
from locomanip.takeout_orchestrator import HOME_Q_DEPLOY, StairAwareLegDriver
from locomanip.types import COMPLIANCE_PRESETS
from ros2_controller.stance_wbc import (
    ArmWrenchObserver,
    StanceQPWBC,
    StanceWBCConfig,
    extract_sensor_frame_from_mujoco,
)
from ros2_controller.z1_arm import Z1ArmController, contact_wrench_on_gripper

from .behavior_tree import BTRunner, Blackboard, Status
from .belief_store import BeliefStore, ContactState
from .manipulation_skills import (
    Object3DEstimate,
    ObjectGeometryEstimator,
    build_approach_quat,
    check_arm_ik_reachable,
    check_arm_workspace,
    generate_grasp_candidates,
    rectify_rgb_for_vlm,
    select_kinematic_approach_quat,
    solve_look_at_arm_q,
    unrectify_bbox_1000,
    unrectify_uv_1000,
    verify_grasp_closed_loop,
)
from .mode_guard import (
    BumplessCartesianSegment,
    ModeGuard,
    SustainedForceMonitor,
    UnifiedArmCommand,
)
from .perception_map import ElevationESDFMap
from .reactive_skills import (
    ReactiveApproachNode,
    ReactiveNavigateNode,
    ReactivePickNode,
    ReactivePlaceNode,
    ReactivePushDoorNode,
)
from .robot_spec import Go2Z1Spec, OnboardOdometry, RobotPose
from .se2_planner import SE2MotionPlanner, wrap_pi
from .visual_map import VisualMemoryMap

# Hardware-only canonical Z1 joint configurations (not scene-specific):
# 1. Periscope forward view (~14 deg downward pitch so tabletops & objects 0.8..2.5m stay centered)
Q_ARM_PERISCOPE = np.array([0.0, 0.85, -0.85, 0.25, 0.0, 0.0], dtype=np.float64)
# 2. Overhead look-down inspection for tabletop close-up perception
Q_ARM_LOOK_DOWN = np.array([0.0, 0.70, -0.75, 0.90, 0.0, 0.0], dtype=np.float64)
# 3. Low-CoM tucked carry pose (wrist roll=0 places fixed stator jaw underneath payload to cradle gravity)
Q_ARM_CARRY = np.array([0.0, 1.05, -2.00, 0.95, 0.0, 0.0], dtype=np.float64)


@dataclass
class RuntimeDiagnostics:
    total_steps: int = 0
    sim_time_s: float = 0.0
    fallen: bool = False
    max_tilt_deg: float = 0.0
    min_esdf_clearance_m: float = 999.0
    max_ik_err_m: float = 0.0
    max_ee_force_n: float = 0.0
    vlm_calls: int = 0
    vlm_avg_latency_ms: float = 0.0
    replan_count: int = 0
    stall_events: int = 0
    workspace_repositions: int = 0
    coarse_to_fine_refinements: int = 0
    scan_match_updates: int = 0
    keyframes: int = 0
    loop_closures: int = 0
    pgo_updates: int = 0
    max_raw_odom_drift_m: float = 0.0
    max_slam_pose_err_m: float = 0.0
    grasp_verifications: List[Dict[str, float | bool]] = field(default_factory=list)
    perception_logs: List[Dict[str, object]] = field(default_factory=list)


class EmbodiedRobotRuntime:
    """Scene-agnostic runtime for Go2 + Z1 executing decoupled reactive Behavior Tree skills."""

    Q_ARM_PERISCOPE = Q_ARM_PERISCOPE
    Q_ARM_LOOK_DOWN = Q_ARM_LOOK_DOWN
    Q_ARM_CARRY = Q_ARM_CARRY

    def __init__(
        self,
        model: mujoco.MjModel,
        npz_path: Path,
        vlm_url: str = "http://127.0.0.1:8055",
        spec: Optional[Go2Z1Spec] = None,
        dt: float = 0.002,
        odom_noise_std: float = 0.0,
        odom_drift_rate: float = 0.0,
        use_stance_wbc: bool = True,
        enable_deepseek_grounding_fallback: bool = True,
    ):
        self.model = model
        self.data = mujoco.MjData(model)
        self.dt = float(dt)
        self.spec = spec or Go2Z1Spec()
        self.use_stance_wbc = bool(use_stance_wbc)
        self.enable_deepseek_grounding_fallback = bool(enable_deepseek_grounding_fallback)

        self.leg = StairAwareLegDriver(model, npz_path)
        self.arm = Z1ArmController(model, dt=dt)
        self.odom = OnboardOdometry(model, pos_noise_std=odom_noise_std, drift_rate_xy=odom_drift_rate)
        self.emap = ElevationESDFMap(model, spec=self.spec)
        self.planner = SE2MotionPlanner(spec=self.spec)
        self.perception = OnboardRGBDPerception(model, width=480, height=360)
        self.geom_est = ObjectGeometryEstimator(self.perception)
        self.vlm = LightNavClient(base_url=vlm_url)
        self.vlm_semantic = SemanticVLMPlanner()
        self._lightnav_available: bool = True

        # Sim2Real Stance QP-WBC & Torque-Residual Wrench Observer
        self.wbc = StanceQPWBC(model, cfg=StanceWBCConfig(dt=float(dt)))
        self.wrench_obs = ArmWrenchObserver(model, idx=self.wbc.idx)
        self._stance_active: bool = False
        self._stance_ee_local0 = np.zeros(3, dtype=np.float64)
        self._stance_ee_fk0 = np.zeros(3, dtype=np.float64)
        self._stance_yaw_delta: float = 0.0

        self.holding_object: bool = False
        self.carried_label: str = ""
        self.clamp_torque_nm: float = 0.0
        self.carried_est_mass_kg: float = 0.0
        self.carried_est_height_m: float = 0.10
        self._grip_q_ref: float = 0.0
        self._drop_sustain_s: float = 0.0
        self._slip_warning_active: bool = False
        self._had_slip_this_carry: bool = False
        self._slip_stable_s: float = 0.0
        self._slip_check_q: float = 0.0
        self._vlm_latencies: List[float] = []
        self.diag = RuntimeDiagnostics()

        # Decoupled world belief store, visual coverage map & bumpless mode guard (synced to SLAM PGO)
        self.beliefs = BeliefStore(scene_graph=self.emap.scene_graph)
        self.visual_map = VisualMemoryMap()
        self.emap.on_pgo_correction = self._on_pgo_correction
        self.mode_guard = ModeGuard(Q_ARM_PERISCOPE, Q_ARM_CARRY)

    def _on_pgo_correction(self, old_poses: List[np.ndarray], new_poses: List[np.ndarray]) -> None:
        self.beliefs.apply_pose_graph_correction(old_poses, new_poses)
        self.visual_map.apply_pose_graph_correction(old_poses, new_poses)

    @property
    def scene_graph(self):
        return self.emap.scene_graph

    def close(self) -> None:
        self.perception.close()

    @property
    def sim_time(self) -> float:
        return self.diag.total_steps * self.dt

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.leg.qadr] = HOME_Q_DEPLOY
        self.data.qpos[self.arm.kin.arm_qpos_idx] = Q_ARM_PERISCOPE
        self.data.qpos[self.arm.grip_qpos_idx] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self.leg.reset()
        self.arm.reset()
        self.arm.q_des = Q_ARM_PERISCOPE.copy()
        self.odom.reset()
        pose = self.odom.get_pose(self.data)
        self.emap.reset(pose)
        self.visual_map.reset(pose)
        self.emap.update_from_sensors(self.data, pose)
        self.planner.reset_watchdog(pose, 0.0)
        self._stance_active = False

        self.holding_object = False
        self.carried_label = ""
        self.clamp_torque_nm = 0.0
        self.carried_est_mass_kg = 0.0
        self._grip_q_ref = 0.0
        self._drop_sustain_s = 0.0
        self._slip_warning_active = False
        self._had_slip_this_carry = False
        self._slip_stable_s = 0.0
        self._slip_check_q = 0.0
        self._vlm_latencies.clear()
        self.diag = RuntimeDiagnostics()
        self.beliefs.clear()
        self.mode_guard.reset_admittance()

    def enter_stance_mode(self) -> None:
        """
        Ensure all 4 feet touch down cleanly under RL zero-cmd standing before
        latching 500 Hz Sim2Real Stance QP-WBC anchors.
        """
        if not self.use_stance_wbc or self._stance_active:
            return

        # Pre-touchdown phase: if coming out of a trot with any swing foot airborne,
        # step RL (0,0,0) briefly until all 4 feet bear load so Stance anchors sit on ground.
        q_hold = self.data.qpos[self.arm.kin.arm_qpos_idx].copy()
        grip = 0.0 if self.holding_object else self.arm.gripper_des
        for k in range(int(0.45 / self.dt)):
            sensor = extract_sensor_frame_from_mujoco(self.model, self.data, idx=self.wbc.idx)
            if k >= int(0.12 / self.dt) and bool(np.all(sensor.foot_force > 8.0)):
                break
            if k % 10 == 0:
                self.leg.step_50hz(self.data, (0.0, 0.0, 0.0))
            self.leg.apply_500hz_pd(self.data, stand_firm=False)
            self.arm.apply_joint_pd(
                self.data, q_hold, grip, grav_comp=True, payload_mass_kg=self.carried_est_mass_kg
            )
            mujoco.mj_step(self.model, self.data)
            self.diag.total_steps += 1
            self.diag.sim_time_s = self.sim_time

        sensor = extract_sensor_frame_from_mujoco(self.model, self.data, idx=self.wbc.idx)
        self.wbc.payload_mass_kg = float(self.carried_est_mass_kg)
        est0 = self.wbc.enter_stance(sensor)
        self.wrench_obs.calibrate_zero(sensor, v_base=est0.v_base)
        ee_local0, _ = self.wbc.forward_ee_local(est0, sensor)
        ee_fk0, _ = self.arm.kin.fk(self.data.qpos)
        odom_pose = self.odom.get_pose(self.data)
        self._stance_ee_local0 = ee_local0
        self._stance_ee_fk0 = ee_fk0
        self._stance_yaw_delta = wrap_pi(est0.yaw - odom_pose.yaw)
        self._stance_active = True

    def exit_stance_mode(self) -> None:
        """Bumplessly hand back leg control to RL policy for walking/stairs."""
        if not self._stance_active:
            return
        self._stance_active = False
        self.arm.q_des = self.data.qpos[self.arm.kin.arm_qpos_idx].copy()
        # Synchronize RL leg driver observation/action history smoothly with current stance posture
        self.leg.reset()
        q_hold = self.arm.q_des.copy()
        grip = 0.0 if self.holding_object else self.arm.gripper_des
        for k in range(int(0.18 / self.dt)):
            if k % 10 == 0:
                self.leg.step_50hz(self.data, (0.0, 0.0, 0.0))
            self.leg.apply_500hz_pd(self.data, stand_firm=False)
            self.arm.apply_joint_pd(
                self.data, q_hold, grip, grav_comp=True, payload_mass_kg=self.carried_est_mass_kg
            )
            mujoco.mj_step(self.model, self.data)
            self.diag.total_steps += 1
            self.diag.sim_time_s = self.sim_time

    def _fk_to_stance_local(
        self,
        p_world: Optional[np.ndarray],
        quat_wxyz: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if p_world is None:
            return None, None
        c, s = math.cos(self._stance_yaw_delta), math.sin(self._stance_yaw_delta)
        Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        p_loc = self._stance_ee_local0 + Rz @ (np.asarray(p_world, dtype=np.float64) - self._stance_ee_fk0)
        rot_loc = None
        if quat_wxyz is not None:
            mat = np.zeros(9, dtype=np.float64)
            mujoco.mju_quat2Mat(mat, np.asarray(quat_wxyz, dtype=np.float64))
            rot_loc = Rz @ mat.reshape(3, 3)
        return p_loc, rot_loc

    def get_map_pose(self) -> RobotPose:
        """Return SLAM-corrected robot pose in map frame."""
        return self.emap.apply_slam_correction(self.odom.get_pose(self.data))

    def _step_physics(
        self,
        cmd: Optional[Tuple[float, float, float]],
        stand_firm: bool,
        arm_fn: Optional[Callable[[], None]] = None,
        stance_ee_world: Optional[np.ndarray] = None,
        stance_quat_wxyz: Optional[np.ndarray] = None,
        stance_q_arm_ref: Optional[np.ndarray] = None,
        stance_freeze_arm: bool = False,
        stance_gripper_des: Optional[float] = None,
    ) -> bool:
        cmd_xy = cmd or (0.0, 0.0, 0.0)
        walking_cmd = max(abs(cmd_xy[0]), abs(cmd_xy[1]), abs(cmd_xy[2])) > 1e-3
        if walking_cmd:
            self.exit_stance_mode()

        if self._stance_active and not walking_cmd and not stand_firm:
            # Blend smoothly with RL PD during transition window
            self.leg.apply_500hz_pd(self.data, stand_firm=False)
            rl_tau = self.data.ctrl[self.wbc.idx.leg_act_idx].copy()
            sensor = extract_sensor_frame_from_mujoco(self.model, self.data, idx=self.wbc.idx)
            ee_loc, rot_loc = self._fk_to_stance_local(stance_ee_world, stance_quat_wxyz)
            self.wbc.payload_mass_kg = float(self.carried_est_mass_kg)
            out = self.wbc.step(
                sensor,
                ee_pos_local=ee_loc,
                ee_rot_local=rot_loc,
                q_arm_ref=stance_q_arm_ref,
                freeze_arm=stance_freeze_arm,
                rl_tau_leg=rl_tau,
            )
            self.data.ctrl[self.wbc.idx.leg_act_idx] = out.tau_leg
            self.data.ctrl[self.wbc.idx.arm_act_idx] = out.tau_arm
            self.arm.q_des = out.q_des_arm.copy()
            g_des = 0.0 if self.holding_object else (
                self.arm.gripper_des if stance_gripper_des is None else float(stance_gripper_des)
            )
            if self.wbc.idx.grip_act_id >= 0:
                if self.holding_object and self.clamp_torque_nm > 0.0:
                    self.data.ctrl[self.wbc.idx.grip_act_id] = float(
                        np.clip(self.clamp_torque_nm, -self.arm.grip_tau_lim, self.arm.grip_tau_lim)
                    )
                else:
                    self.data.ctrl[self.wbc.idx.grip_act_id] = float(
                        np.clip(
                            18.0 * (g_des - sensor.q_grip) - 1.5 * sensor.dq_grip,
                            -self.arm.grip_tau_lim,
                            self.arm.grip_tau_lim,
                        )
                    )
            if ee_loc is not None:
                self.arm.last_ik_err = float(np.linalg.norm(ee_loc - out.ee_pos_local))
            wrench = self.wrench_obs.update(sensor, v_base=out.estimate.v_base, dt=self.dt)
            self.arm.last_ee_force = wrench.force_world.copy()
            self.diag.max_ee_force_n = max(self.diag.max_ee_force_n, wrench.force_filtered_n)
        else:
            if not stand_firm and (self.diag.total_steps % 10 == 0):
                self.leg.step_50hz(self.data, cmd_xy)
            self.leg.apply_500hz_pd(self.data, stand_firm=stand_firm)
            if arm_fn is not None:
                arm_fn()
            if self.holding_object and self.clamp_torque_nm > 0.0:
                self.data.ctrl[self.arm.grip_act_idx] = float(
                    np.clip(self.clamp_torque_nm, -self.arm.grip_tau_lim, self.arm.grip_tau_lim)
                )

        mujoco.mj_step(self.model, self.data)
        self.diag.total_steps += 1
        self.diag.sim_time_s = self.sim_time

        odom_pose = self.odom.get_pose(self.data)
        tilt = max(abs(odom_pose.roll), abs(odom_pose.pitch))
        self.diag.max_tilt_deg = max(self.diag.max_tilt_deg, math.degrees(tilt))
        if tilt > self.spec.max_tilt_rad:
            self.diag.fallen = True
            print(
                f"[SAFETY-FALL t={self.sim_time:.2f}s] pose=({odom_pose.x:.2f},{odom_pose.y:.2f},{odom_pose.z:.2f}) "
                f"roll={math.degrees(odom_pose.roll):.1f} pitch={math.degrees(odom_pose.pitch):.1f} "
                f"stance={self._stance_active} cmd={cmd}",
                flush=True,
            )
            return False

        # Update 2.5D Elevation/ESDF map + Scan-Matching SLAM front-end & Graph SLAM back-end at 10 Hz
        if self.diag.total_steps % 50 == 0:
            map_pose = self.emap.update_from_sensors(self.data, odom_pose)
            self.diag.scan_match_updates = self.emap.scan_match_count
            self.diag.keyframes = self.emap.keyframe_count
            self.diag.loop_closures = self.emap.loop_closure_count
            self.diag.pgo_updates = self.emap.pgo_count
            clr = self.emap.footprint_clearance(map_pose.x, map_pose.y, map_pose.yaw)
            self.diag.min_esdf_clearance_m = min(self.diag.min_esdf_clearance_m, clr)
            # Post-hoc diagnostic ONLY (never fed to controller): compare raw odom vs SLAM map pose against GT
            gt_xy = self.data.xpos[self.emap.base_bid][:2]
            raw_err = float(math.hypot(odom_pose.x - gt_xy[0], odom_pose.y - gt_xy[1]))
            slam_err = float(math.hypot(map_pose.x - gt_xy[0], map_pose.y - gt_xy[1]))
            self.diag.max_raw_odom_drift_m = max(self.diag.max_raw_odom_drift_m, raw_err)
            self.diag.max_slam_pose_err_m = max(self.diag.max_slam_pose_err_m, slam_err)
        return True

    def settle(self, duration_s: float = 0.4) -> bool:
        self.enter_stance_mode()
        q_hold = self.arm.q_des.copy()
        grip = 0.0 if self.holding_object else self.arm.gripper_des
        for _ in range(int(duration_s / self.dt)):
            if not self._step_physics(
                (0.0, 0.0, 0.0),
                stand_firm=False,
                arm_fn=lambda: self.arm.apply_joint_pd(self.data, q_hold, grip, grav_comp=True, payload_mass_kg=self.carried_est_mass_kg),
                stance_q_arm_ref=q_hold,
                stance_freeze_arm=True,
                stance_gripper_des=grip,
            ):
                return False
        return True

    def move_arm_joints(self, q_target: np.ndarray, duration_s: float = 0.7, gripper_des: Optional[float] = None) -> bool:
        self.enter_stance_mode()
        q_start = self.data.qpos[self.arm.kin.arm_qpos_idx].copy()
        g_des = 0.0 if self.holding_object else (self.arm.gripper_des if gripper_des is None else float(gripper_des))
        n = max(1, int(duration_s / self.dt))
        for k in range(n):
            a = 0.5 - 0.5 * math.cos(math.pi * (k + 1) / n)
            q_ref = (1.0 - a) * q_start + a * q_target
            self.arm.q_des = q_ref
            if not self._step_physics(
                (0.0, 0.0, 0.0),
                stand_firm=False,
                arm_fn=lambda: self.arm.apply_joint_pd(self.data, q_ref, g_des, grav_comp=True, payload_mass_kg=self.carried_est_mass_kg),
                stance_q_arm_ref=q_ref,
                stance_gripper_des=g_des,
            ):
                return False
        return True

    def register_confirmed_grasp(self, q_grip: float, est_mass_kg: float, label: str = "") -> None:
        """Anchor proprioceptive grasp telemetry, scale clamp torque, & mark old table pose held."""
        mass = float(np.clip(est_mass_kg, 0.15, 1.80))
        self.holding_object = True
        self.carried_label = str(label)
        self.carried_est_mass_kg = mass
        # Strong baseline clamp (26 Nm) scaling smoothly to full hardware limit (30 Nm) for heavier loads
        self.clamp_torque_nm = float(
            np.clip(26.0 + 10.0 * max(0.0, mass - 0.30), 26.0, self.arm.grip_tau_lim)
        )
        self._grip_q_ref = float(q_grip)
        self._drop_sustain_s = 0.0
        self._slip_warning_active = False
        self._had_slip_this_carry = False
        self._slip_stable_s = 0.0
        self._slip_check_q = float(q_grip)
        self.beliefs.robot.holding_object = True
        self.beliefs.robot.q_grip_ref = self._grip_q_ref
        self.beliefs.robot.q_grip_now = float(q_grip)
        self.beliefs.robot.grip_slip_rad = 0.0
        self.beliefs.robot.slip_warning = False
        self.beliefs.robot.object_dropped = False
        self.beliefs.robot.estimated_payload_kg = mass
        if self.carried_label:
            self.beliefs.mark_held(self.carried_label)

    def reanchor_grip_reference(self) -> float:
        """Re-anchor baseline gripper angle after tuck-in/wrist-roll settling if object is still held."""
        q_now = float(self.data.qpos[self.arm.grip_qpos_idx])
        if self.holding_object and q_now < self.spec.gripper_empty_closed_thresh:
            self._grip_q_ref = q_now
            self._drop_sustain_s = 0.0
            self._slip_warning_active = False
            self.beliefs.robot.q_grip_ref = q_now
            self.beliefs.robot.q_grip_now = q_now
            self.beliefs.robot.grip_slip_rad = 0.0
            self.beliefs.robot.slip_warning = False
        return q_now

    def clear_grasp_state(self, dropped: bool = False) -> None:
        """Clear holding state on release, abort, or proprioceptively confirmed slip-drop."""
        dropped_lbl = self.carried_label
        self.holding_object = False
        self.carried_label = ""
        self.clamp_torque_nm = 0.0
        self.carried_est_mass_kg = 0.0
        self._grip_q_ref = 0.0
        self._drop_sustain_s = 0.0
        self._slip_warning_active = False
        self._had_slip_this_carry = False
        self.beliefs.robot.holding_object = False
        self.beliefs.robot.q_grip_ref = 0.0
        self.beliefs.robot.grip_slip_rad = 0.0
        self.beliefs.robot.slip_warning = False
        self.beliefs.robot.object_dropped = bool(dropped)
        self.beliefs.robot.estimated_payload_kg = 0.0
        if dropped:
            try:
                p_tcp_odom, _ = self.arm.kin.fk(self.data.qpos)
                drop_map = self.emap.odom_point_to_map(p_tcp_odom)
                drop_map[2] = 0.04
            except Exception:
                mp = self.get_map_pose()
                drop_map = np.array(
                    [mp.x + 0.30 * math.cos(mp.yaw), mp.y + 0.30 * math.sin(mp.yaw), 0.04],
                    dtype=np.float64,
                )
            self.beliefs.mark_dropped(dropped_lbl, drop_pos_map=drop_map)
            print(
                f"  [BELIEF-DROP t={self.sim_time:.2f}s] evicted stale '{dropped_lbl or 'object'}', "
                f"drop_hint_map={np.round(drop_map, 2).tolist()}",
                flush=True,
            )
        else:
            self.beliefs.robot.carried_label = ""

    def estimate_payload_mass_proprioceptive(self, sample_s: float = 0.16) -> Tuple[float, float]:
        """Online proprioceptive payload mass estimation via static joint-torque residual (zero vision/LLM).

        Holds the arm frozen in StanceQPWBC for ``sample_s`` and solves the static gravity balance
        ``tau_meas - tau_arm_model = J_p^T * [0, 0, +m*g]`` without deadband attenuation.
        Returns ``(est_mass_kg, q_grip_after)``.
        """
        q_hold = self.arm.q_des.copy()
        n_steps = max(10, int(round(sample_s / self.dt)))
        fz_samples: List[float] = []
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        for k in range(n_steps):
            arm_cmd = UnifiedArmCommand(mode="joint", q_ref=q_hold, gripper_des=0.0, freeze_arm=True)
            if not self.step_unified((0.0, 0.0, 0.0), arm_cmd):
                break
            # Skip initial transient (first 30%) so joint velocities settle near zero
            if k >= int(0.30 * n_steps) and self._stance_active:
                sensor = extract_sensor_frame_from_mujoco(self.model, self.data, idx=self.wbc.idx)
                tau_model = self.wrench_obs._compute_tau_model(sensor, v_base=np.zeros(3, dtype=np.float64))
                # Static equilibrium (without unrelated folded-pose tau_bias): tau_meas - tau_model_arm = +J_p^T * [0, 0, +m*g]
                tau_load = sensor.tau_arm_meas - tau_model
                jacp.fill(0.0)
                mujoco.mj_jacSite(self.model, self.wrench_obs.priv_data, jacp, None, self.wbc.idx.tcp_site_id)
                Jp = jacp[:, self.wbc.idx.arm_dof_idx]  # (3, 6)
                A = Jp @ Jp.T + 0.01 * np.eye(3, dtype=np.float64)
                f_load = np.linalg.solve(A, Jp @ tau_load)
                fz_samples.append(float(f_load[2]))

        q_after = float(self.data.qpos[self.arm.grip_qpos_idx])
        if not fz_samples:
            return 0.45, q_after
        fz_med = float(np.median(fz_samples))
        est_mass = float(np.clip(fz_med / 9.81, 0.15, 1.80))
        return est_mass, q_after

    def _scale_cmd_for_payload(
        self, base_cmd: Optional[Tuple[float, float, float]]
    ) -> Optional[Tuple[float, float, float]]:
        """Damp walking speed & yaw-turn rate dynamically according to carried payload mass & slip state."""
        if base_cmd is None or not self.holding_object or self._stance_active:
            return base_cmd
        vx, vy, wz = float(base_cmd[0]), float(base_cmd[1]), float(base_cmd[2])
        if self._slip_warning_active:
            vx *= 0.55
            vy *= 0.50
            wz = float(np.clip(wz * 0.50, -0.35, 0.35))
        elif self.carried_est_mass_kg >= 0.50 or self._had_slip_this_carry:
            vx *= 0.78
            vy *= 0.75
            wz = float(np.clip(wz * 0.68, -0.42, 0.42))
        else:
            wz = float(np.clip(wz, -0.50, 0.50))
        return (vx, vy, wz)

    def step_unified(
        self,
        base_cmd: Optional[Tuple[float, float, float]],
        arm_cmd: UnifiedArmCommand,
        stand_firm: bool = False,
    ) -> bool:
        """Single-track physics step consuming a unified arm command for both RL+PD and StanceQPWBC."""
        eff_base_cmd = self._scale_cmd_for_payload(base_cmd)
        if arm_cmd.mode == "cartesian" and arm_cmd.ee_pos_world is not None:
            use_adm = self.mode_guard.configure_admittance(self.arm.admittance, arm_cmd.compliance)
            p_cmd = (
                self.mode_guard.apply_unified_admittance(
                    arm_cmd.ee_pos_world,
                    self.arm.admittance,
                    self.arm.last_ee_force,
                    self._stance_active,
                    self._stance_yaw_delta,
                )
                if use_adm
                else np.asarray(arm_cmd.ee_pos_world, dtype=np.float64)
            )
            ok = self._step_physics(
                eff_base_cmd,
                stand_firm=stand_firm,
                arm_fn=lambda: self.arm.step_world_target(
                    self.data,
                    p_cmd,
                    target_quat_wxyz=arm_cmd.ee_quat_wxyz,
                    gripper_des=arm_cmd.gripper_des,
                    use_admittance=False,  # Already applied in unified track!
                    payload_mass_kg=self.carried_est_mass_kg,
                ),
                stance_ee_world=p_cmd,
                stance_quat_wxyz=arm_cmd.ee_quat_wxyz,
                stance_gripper_des=arm_cmd.gripper_des,
            )
        else:
            q_ref = arm_cmd.q_ref if arm_cmd.q_ref is not None else self.arm.q_des
            self.arm.q_des = np.asarray(q_ref, dtype=np.float64).copy()
            ok = self._step_physics(
                eff_base_cmd,
                stand_firm=stand_firm,
                arm_fn=lambda: self.arm.apply_joint_pd(
                    self.data,
                    q_ref,
                    arm_cmd.gripper_des,
                    grav_comp=True,
                    payload_mass_kg=self.carried_est_mass_kg,
                ),
                stance_q_arm_ref=q_ref,
                stance_freeze_arm=arm_cmd.freeze_arm,
                stance_gripper_des=arm_cmd.gripper_des,
            )

        # Keep RobotBeliefSnapshot continuously updated (500 Hz proprioceptive slip & drop monitor)
        fn = float(np.linalg.norm(self.arm.last_ee_force))
        q_arm_meas = self.data.qpos[self.arm.kin.arm_qpos_idx]
        q_grip_now = float(self.data.qpos[self.arm.grip_qpos_idx])

        if self.holding_object and self._grip_q_ref < self.spec.gripper_empty_closed_thresh:
            slip_rad = max(0.0, q_grip_now - self._grip_q_ref)
            if q_grip_now >= self.spec.gripper_empty_closed_thresh:
                self._drop_sustain_s += self.dt
                if self._drop_sustain_s >= 0.15:
                    print(
                        f"  [SLIP-DROP t={self.sim_time:.2f}s] proprioceptive drop confirmed "
                        f"(q_grip={q_grip_now:.3f} >= {self.spec.gripper_empty_closed_thresh:.2f}, ref={self._grip_q_ref:.3f})",
                        flush=True,
                    )
                    self.clear_grasp_state(dropped=True)
            else:
                self._drop_sustain_s = 0.0
                if slip_rad >= 0.08:
                    if not self._slip_warning_active:
                        print(
                            f"  [SLIP-WARN t={self.sim_time:.2f}s] gripper slip={slip_rad:.3f}rad "
                            f"(q_grip={q_grip_now:.3f}, ref={self._grip_q_ref:.3f}) -> boost clamp & damp speed",
                            flush=True,
                        )
                        self._slip_stable_s = 0.0
                        self._slip_check_q = q_grip_now
                    self._slip_warning_active = True
                    self._had_slip_this_carry = True
                    self.clamp_torque_nm = min(self.arm.grip_tau_lim, max(self.clamp_torque_nm, self.arm.grip_tau_lim))
                    # If gripper stops creeping for 1.2 s, object settled into a new stable equilibrium:
                    # keep max clamp torque, re-anchor ref, and release speed damping!
                    if abs(q_grip_now - self._slip_check_q) < 0.015:
                        self._slip_stable_s += self.dt
                        if self._slip_stable_s >= 1.2:
                            self._grip_q_ref = q_grip_now
                            self._slip_warning_active = False
                            self._slip_stable_s = 0.0
                            slip_rad = 0.0
                            print(
                                f"  [SLIP-SETTLED t={self.sim_time:.2f}s] grip stabilized at q={q_grip_now:.3f} -> resume cruise",
                                flush=True,
                            )
                    else:
                        self._slip_check_q = q_grip_now
                        self._slip_stable_s = 0.0
                elif slip_rad < 0.05:
                    self._slip_warning_active = False
                    self._slip_stable_s = 0.0
        else:
            slip_rad = 0.0
            self._drop_sustain_s = 0.0
            self._slip_warning_active = False

        self.beliefs.robot.sim_time = self.sim_time
        self.beliefs.robot.holding_object = self.holding_object
        self.beliefs.robot.ee_force_n = fn
        self.beliefs.robot.arm_in_safe_envelope = self.mode_guard.is_arm_in_safe_envelope(
            q_arm_meas, self.holding_object
        )
        self.beliefs.robot.fallen = self.diag.fallen
        self.beliefs.robot.q_grip_ref = self._grip_q_ref
        self.beliefs.robot.q_grip_now = q_grip_now
        self.beliefs.robot.grip_slip_rad = slip_rad if self.holding_object else 0.0
        self.beliefs.robot.slip_warning = self._slip_warning_active
        self.beliefs.robot.estimated_payload_kg = self.carried_est_mass_kg
        if self.holding_object:
            self.beliefs.robot.contact_state = ContactState.CLAMPED
        elif fn >= 25.0:
            self.beliefs.robot.contact_state = ContactState.COLLISION
        elif fn >= 1.5:
            self.beliefs.robot.contact_state = ContactState.LIGHT_TOUCH
        else:
            self.beliefs.robot.contact_state = ContactState.FREE
        return ok

    def ensure_safe_walk_mode(self) -> bool:
        """ModeGuard invariant: retract arm into safe envelope before releasing StanceQPWBC to RL walking."""
        q_meas = self.data.qpos[self.arm.kin.arm_qpos_idx].copy()
        if not self.mode_guard.is_arm_in_safe_envelope(q_meas, self.holding_object):
            q_safe = self.mode_guard.safe_pose_for(self.holding_object)
            g_des = 0.0 if self.holding_object else self.spec.gripper_open_q
            if not self.move_arm_joints(q_safe, duration_s=0.50, gripper_des=g_des):
                return False
        self.exit_stance_mode()
        return True

    def safe_abort_manip(self) -> None:
        """Retract arm cleanly out of workspace & exit StanceQPWBC before handing back to RL walking."""
        q_safe = self.mode_guard.safe_pose_for(self.holding_object)
        g_des = 0.0 if self.holding_object else self.spec.gripper_open_q
        self.mode_guard.reset_admittance()
        self.move_arm_joints(q_safe, duration_s=0.50, gripper_des=g_des)
        self.exit_stance_mode()

    def move_tcp_linear(
        self,
        p_start: np.ndarray,
        p_goal: np.ndarray,
        quat_wxyz: np.ndarray,
        duration_s: float,
        gripper_des: float,
        compliance: Optional[str] = None,
        force_stop_n: Optional[float] = None,
        safety_force_limit_n: float = 28.0,
    ) -> Tuple[bool, str]:
        self.enter_stance_mode()
        self.mode_guard.reset_admittance()
        seg = BumplessCartesianSegment(p_start, p_goal, quat_wxyz, duration_s=duration_s, dt=self.dt)
        fmon = SustainedForceMonitor(dt=self.dt, sustain_s=0.04)
        while not seg.done:
            p_ref = seg.next_ref()
            arm_cmd = UnifiedArmCommand(
                mode="cartesian",
                ee_pos_world=p_ref,
                ee_quat_wxyz=quat_wxyz,
                gripper_des=gripper_des,
                compliance=compliance,
            )
            if not self.step_unified((0.0, 0.0, 0.0), arm_cmd):
                return False, "robot_fallen"
            self.diag.max_ik_err_m = max(self.diag.max_ik_err_m, float(self.arm.last_ik_err))
            fn = float(np.linalg.norm(self.arm.last_ee_force))
            self.diag.max_ee_force_n = max(self.diag.max_ee_force_n, fn)
            if force_stop_n is not None and fn >= force_stop_n:
                return True, f"contact_stop({fn:.1f}N)"
            if force_stop_n is None:
                trig, fn_val = fmon.update(fn, safety_force_limit_n)
                if trig:
                    return False, f"force_collision({fn_val:.1f}N)"
        return True, f"reached(ik_err={self.arm.last_ik_err:.3f}m)"

    def _camera_hfov_rad(self, camera_name: str) -> float:
        """Compute camera horizontal field of view from MJCF cam_fovy & sensor aspect ratio."""
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        fovy_rad = math.radians(float(self.model.cam_fovy[cam_id])) if cam_id >= 0 else math.radians(60.0)
        aspect = float(self.perception.width) / max(float(self.perception.height), 1.0)
        return float(2.0 * math.atan(math.tan(0.5 * fovy_rad) * aspect))

    def _panoramic_wrist_angles(self, camera_name: str = "wrist_cam", overlap: float = 0.72) -> Tuple[float, ...]:
        """Generate overlapping wrist-pan sweep angles derived from camera HFOV & joint1 limits."""
        hfov = self._camera_hfov_rad(camera_name)
        step = max(0.35, overlap * hfov)
        q_lo = float(self.arm.kin.q_min[0])
        q_hi = float(self.arm.kin.q_max[0])
        max_abs = min(abs(q_lo), abs(q_hi)) * 0.90
        pans: List[float] = [0.0]
        k = 1
        while True:
            ang = k * step
            if ang > max_abs + 0.15:
                break
            c_pos = min(ang, max_abs)
            if c_pos - pans[-1] > 0.20 or len(pans) == 1:
                pans.append(round(c_pos, 3))
                pans.append(round(-c_pos, 3))
            if ang >= max_abs:
                break
            k += 1
        return tuple(pans)

    # ------------------------------------------------------------------
    # Skill 1: Visual Scan & Ground (wrist_cam / head_cam + VLM + 3D point cloud)
    # ------------------------------------------------------------------
    def skill_scan_and_ground(
        self,
        label: str,
        prompt: str,
        mode: str = "object",
        camera_name: str = "wrist_cam",
        arm_pose: Optional[np.ndarray] = None,
        pan_angles_rad: Optional[Tuple[float, ...]] = None,
        expected_near_3d: Optional[np.ndarray] = None,
        max_consistency_dist_m: float = 0.85,
        look_at_3d: Optional[np.ndarray] = None,
        prefer_head_only: bool = False,
    ) -> Tuple[Status, str, Optional[Object3DEstimate]]:
        base_q = (Q_ARM_LOOK_DOWN if arm_pose is None else arm_pose).copy()
        if self.holding_object:
            base_q[5] = float(Q_ARM_CARRY[5])
        if pan_angles_rad is None:
            pan_angles_rad = self._panoramic_wrist_angles(camera_name, overlap=0.72)[:3]

        has_head = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "head_cam") >= 0
        if (prefer_head_only or self.holding_object) and has_head:
            cam_candidates = [("head_cam", 0.0)]
        # Active Gaze (Look-At): when an approximate 3D prior exists (in map frame), aim wrist_cam directly at it!
        elif look_at_3d is not None:
            look_odom = self.emap.map_point_to_odom(look_at_3d)
            base_q = solve_look_at_arm_q(
                self.arm,
                self.data.qpos,
                look_odom,
                base_q,
                camera_name=camera_name,
                keep_wrist_roll=(float(Q_ARM_CARRY[5]) if self.holding_object else 0.0),
            )
            cam_candidates = [(camera_name, 0.0)]
            if has_head:
                cam_candidates.append(("head_cam", 0.0))
            cam_candidates.extend([(camera_name, pan) for pan in pan_angles_rad if abs(pan) > 1e-4])
        elif (arm_pose is None or np.allclose(arm_pose, Q_ARM_PERISCOPE, atol=0.1)) and has_head:
            # Wide room search: check wide-FOV head_cam immediately before wrist-panning
            base_q = Q_ARM_PERISCOPE.copy()
            if self.holding_object:
                base_q[5] = float(Q_ARM_CARRY[5])
            cam_candidates = [("head_cam", 0.0)] + [(camera_name, p) for p in pan_angles_rad]
        else:
            cam_candidates = [(camera_name, p) for p in pan_angles_rad] + ([("head_cam", 0.0)] if has_head else [])

        for active_cam, pan in cam_candidates:
            if active_cam == "head_cam":
                if not self.settle(0.08):
                    return Status.FAILURE, "fallen_during_scan", None
            else:
                q_view = base_q.copy()
                q_view[0] = float(np.clip(base_q[0] + pan, self.arm.kin.q_min[0], self.arm.kin.q_max[0]))
                if not self.move_arm_joints(q_view, duration_s=0.45):
                    return Status.FAILURE, "fallen_during_scan", None
            rgb, depth = self.perception.capture(self.data, active_cam)
            # Every RGB-D capture updates unified Z-stratified overhang/low-obstacle layer,
            # 2D visual coverage/keyframe map, AND zero-LLM semantic depth-frustum negative carving!
            self.emap.fuse_rgbd_depth(self.data, active_cam, depth, self.odom.get_pose(self.data))
            self.visual_map.update_from_camera(
                self.model, self.data, active_cam, depth, self.emap, self.sim_time
            )
            self.beliefs.carve_from_depth_frustum(
                self.model, self.data, active_cam, depth, self.emap, self.sim_time
            )
            rgb_vlm, rot_k = rectify_rgb_for_vlm(self.model, self.data, active_cam, rgb)
            uv_rot, raw_text, lat_ms = (None, "", 0.0)
            if getattr(self, "_lightnav_available", True):
                try:
                    uv_rot, raw_text, lat_ms = self.vlm.ground(rgb_vlm, prompt)
                except Exception as exc:
                    self._lightnav_available = False
                    raw_text = f"lightnav_unavailable:{exc}"
            bbox_raw = None
            if uv_rot is None and self.enable_deepseek_grounding_fallback and self.vlm_semantic.api_key:
                t_b0 = self.sim_time
                g_res = self.vlm_semantic.ground_bbox(rgb_vlm, prompt)
                if g_res is not None:
                    bbox_raw = unrectify_bbox_1000(g_res["bbox_1000"], rot_k)
                    uv = unrectify_uv_1000(g_res["uv_1000"], rot_k)
                    lat_ms = max(lat_ms, 350.0)
                    raw_text = g_res.get("reason", "deepseek_bbox")
                else:
                    uv = None
                    raw_text = raw_text or "deepseek_bbox_not_found"
            else:
                uv = unrectify_uv_1000(uv_rot, rot_k) if uv_rot is not None else None
            self.diag.vlm_calls += 1
            self._vlm_latencies.append(lat_ms)
            self.diag.vlm_avg_latency_ms = round(float(np.mean(self._vlm_latencies)), 1)

            if uv is None and bbox_raw is None:
                self.diag.perception_logs.append({"label": label, "pan": pan, "found": False, "raw": raw_text[:60]})
                continue
            # Reject extreme image-border hallucinations (common VLM failure when target is out of FOV)
            if uv is not None and (uv[0] < 20 or uv[0] > 980 or uv[1] < 20 or uv[1] > 980):
                self.diag.perception_logs.append({"label": label, "pan": pan, "found": False, "rejected": f"border_uv({uv})"})
                continue

            if bbox_raw is not None:
                est = self.geom_est.estimate_from_bbox(
                    self.data, active_cam, depth, bbox_raw, mode=mode, emap=self.emap, rgb=rgb
                )
            else:
                est = self.geom_est.estimate_from_seed(self.data, active_cam, depth, uv, mode=mode, rgb=rgb)
                if est.valid:
                    cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, active_cam)
                    cam_pos = np.asarray(self.data.cam_xpos[cam_id], dtype=np.float64)
                    vis_ok, vis_r = self.geom_est.validate_ray_against_map(cam_pos, est.centroid_3d, self.emap)
                    if not vis_ok:
                        est = Object3DEstimate(False, est.centroid_3d, est.surface_pt_3d, est.surface_normal, est.extents_3d, est.support_z, est.point_count, vis_r)
            est_map_pos = self.emap.odom_point_to_map(est.centroid_3d) if est.valid else est.centroid_3d
            est_map_norm = self.emap.odom_vec_to_map(est.surface_normal) if est.valid else est.surface_normal
            if est.valid and expected_near_3d is not None:
                d_cons = float(np.linalg.norm(est_map_pos[:2] - expected_near_3d[:2]))
                if d_cons > max_consistency_dist_m:
                    # Check if the old expected position was just carved empty (dynamic object moved!)
                    old_belief = self.beliefs.get_target(label)
                    old_odom = self.emap.map_point_to_odom(expected_near_3d)
                    old_present = self.beliefs.check_target_physically_present_in_depth(
                        self.model, self.data, active_cam, depth, old_odom
                    )
                    if old_belief is None or old_present is False:
                        print(
                            f"  [BELIEF-MOVED t={self.sim_time:.2f}s] {label} relocated by {d_cons:.2f}m "
                            f"(old spot verified empty) -> accepting new pos {np.round(est_map_pos, 2).tolist()}",
                            flush=True,
                        )
                    else:
                        self.diag.perception_logs.append(
                            {"label": label, "pan": pan, "found": False, "rejected": f"inconsistent_3d({d_cons:.2f}m)", "uv": uv}
                        )
                        continue
            self.diag.perception_logs.append(
                {
                    "label": label,
                    "pan": pan,
                    "found": est.valid,
                    "uv": uv,
                    "centroid": est.centroid_3d.round(3).tolist(),
                    "extents": est.extents_3d.round(3).tolist(),
                    "support_z": None if math.isnan(est.support_z) else round(est.support_z, 3),
                    "pts": est.point_count,
                }
            )
            if est.valid:
                cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, active_cam)
                cam_pos = np.asarray(self.data.cam_xpos[cam_id], dtype=np.float64) if cam_id >= 0 else self.odom.get_pose(self.data).xyz
                obs_dist = float(np.linalg.norm(est.centroid_3d - cam_pos))
                pos_std = 0.015 if obs_dist < 0.85 else (0.032 if obs_dist < 1.35 else 0.068)
                src = "vlm_closeup" if obs_dist < 0.85 else ("vlm_mid" if obs_dist < 1.35 else "vlm_far")
                print(
                    f"  [SCAN t={self.sim_time:.2f}s] {active_cam}(pan={pan:.2f}) FOUND {label} "
                    f"at {np.round(est_map_pos, 3).tolist()} pts={est.point_count} std={pos_std:.3f}m",
                    flush=True,
                )
                self.beliefs.update_target(
                    label=label,
                    pos_map=est_map_pos,
                    normal_map=est_map_norm,
                    extents=est.extents_3d,
                    support_z=est.support_z,
                    pos_std_m=pos_std,
                    confidence=0.85,
                    sim_time=self.sim_time,
                    source=src,
                    mode=mode,
                    color_rgb=est.color_rgb,
                )
                if self.visual_map.keyframes and label not in self.visual_map.keyframes[-1].seen_labels:
                    self.visual_map.keyframes[-1].seen_labels.append(label)
                return Status.SUCCESS, f"grounded_{label}_at_{est.centroid_3d.round(2).tolist()}", est

        return Status.FAILURE, f"vlm_not_found({label})", None

    # ------------------------------------------------------------------
    # Reactive Non-Blocking Controller Factories (used by compile_step_to_bt)
    # ------------------------------------------------------------------
    def create_reactive_approach_node(
        self,
        label: str,
        prompt: Optional[str] = None,
        mode: str = "object",
        timeout_s: float = 35.0,
    ) -> ReactiveApproachNode:
        return ReactiveApproachNode(self, label, prompt=prompt, mode=mode, timeout_s=timeout_s)

    def create_reactive_pick_node(self, label: str, prompt: str) -> ReactivePickNode:
        return ReactivePickNode(self, label, prompt)

    def create_reactive_place_node(self, label: str, prompt: str) -> ReactivePlaceNode:
        return ReactivePlaceNode(self, label, prompt)

    def create_reactive_push_door_node(self, label: str, prompt: str) -> ReactivePushDoorNode:
        return ReactivePushDoorNode(self, label, prompt)

    def _run_reactive_node(self, node, timeout_s: float = 40.0) -> Tuple[Status, str]:
        bb = Blackboard(sim_time_fn=lambda: self.sim_time)
        res = BTRunner(node, bb).run_until_done(max_ticks=max(200, int(timeout_s / 0.08) + 20), timeout_s=timeout_s)
        reason = getattr(node, "last_reason", "") or res.failure_reason
        return res.status, reason

    # ------------------------------------------------------------------
    # Skill 2: SE(2) Footprint-Aware Navigation (delegates to non-blocking ReactiveNavigateNode)
    # ------------------------------------------------------------------
    def skill_navigate_se2(
        self,
        goal_xy: Tuple[float, float],
        goal_yaw: Optional[float] = None,
        timeout_s: float = 35.0,
        replan_period_s: float = 1.0,
        stop_within_m: Optional[float] = None,
        stop_ref_xy: Optional[Tuple[float, float]] = None,
        stop_condition: Optional[Callable[[RobotPose], Tuple[bool, str]]] = None,
        align_turn_within_m: Optional[float] = None,
        docking_mode: bool = False,
    ) -> Tuple[Status, str]:
        node = ReactiveNavigateNode(
            self,
            goal_xy=goal_xy,
            goal_yaw=goal_yaw,
            timeout_s=timeout_s,
            replan_period_s=replan_period_s,
            stop_within_m=stop_within_m,
            stop_ref_xy=stop_ref_xy,
            stop_condition=stop_condition,
            align_turn_within_m=align_turn_within_m,
            docking_mode=docking_mode,
        )
        return self._run_reactive_node(node, timeout_s=timeout_s + 2.0)

    # ------------------------------------------------------------------
    # Skill 3: Frontier Exploration until semantic target is discovered
    # ------------------------------------------------------------------
    def _rotate_in_place_and_scan(
        self,
        label: str,
        prompt: str,
        mode: str,
        turn_rad: float,
    ) -> Tuple[Status, str]:
        """Turn body in-place under RL policy and scan with unobstructed head_cam."""
        self.exit_stance_mode()
        q_hold = Q_ARM_CARRY.copy() if self.holding_object else Q_ARM_PERISCOPE.copy()
        started_holding = bool(self.holding_object)
        pose0 = self.get_map_pose()
        target_yaw = wrap_pi(pose0.yaw + turn_rad)
        t0 = self.sim_time
        while (self.sim_time - t0) < 4.5:
            pose = self.get_map_pose()
            yerr = wrap_pi(target_yaw - pose.yaw)
            if abs(yerr) <= 0.16:
                break
            wz = float(np.clip(1.5 * yerr, -self.spec.max_wz, self.spec.max_wz))
            if abs(wz) < 0.45:
                wz = 0.45 if yerr > 0.0 else -0.45
            arm_cmd = UnifiedArmCommand(mode="joint", q_ref=q_hold, gripper_des=0.0)
            if not self.step_unified((0.0, 0.0, wz), arm_cmd):
                return Status.FAILURE, "fallen_during_turn_scan"
            if started_holding and self.beliefs.robot.object_dropped:
                self.settle(0.18)
                return Status.FAILURE, "object_dropped_during_turn_scan"
        self.settle(0.20)
        if started_holding and self.beliefs.robot.object_dropped:
            return Status.FAILURE, "object_dropped_during_turn_scan"
        st, r, _ = self.skill_scan_and_ground(
            label, prompt, mode=mode, arm_pose=self.mode_guard.safe_pose_for(self.holding_object), prefer_head_only=True
        )
        return st, r

    def _panoramic_head_scan(self, label: str, prompt: str, mode: str) -> Tuple[Status, str]:
        """Full 360-deg panoramic scan using unobstructed head_cam derived from camera HFOV."""
        started_holding = bool(self.holding_object)
        hfov = self._camera_hfov_rad("head_cam")
        n_sectors = max(4, int(math.ceil(2.0 * math.pi / (0.85 * hfov))))
        step_yaw = 2.0 * math.pi / float(n_sectors)
        st0, r0, _ = self.skill_scan_and_ground(
            label, prompt, mode=mode, arm_pose=self.mode_guard.safe_pose_for(self.holding_object), prefer_head_only=True
        )
        if st0 == Status.SUCCESS:
            return Status.SUCCESS, r0
        for sec_idx in range(1, n_sectors):
            if started_holding and self.beliefs.robot.object_dropped:
                return Status.FAILURE, "object_dropped_during_pano"
            st_t, r_t = self._rotate_in_place_and_scan(label, prompt, mode, step_yaw)
            if st_t == Status.SUCCESS:
                return Status.SUCCESS, f"pano_{sec_idx}:{r_t}"
            if started_holding and self.beliefs.robot.object_dropped:
                return Status.FAILURE, "object_dropped_during_pano"
        return Status.FAILURE, f"pano_not_found({label})"

    def _nbv_visual_scan(
        self,
        label: str,
        prompt: str,
        mode: str,
        stale_age_s: float = 35.0,
    ) -> Tuple[Status, str]:
        """Next-Best-View head scan: ONLY turns toward directions with unseen visual coverage!

        Eliminates blind 360-deg spinning when surrounding sectors were already visually inspected.
        """
        started_holding = bool(self.holding_object)
        st0, r0, _ = self.skill_scan_and_ground(
            label, prompt, mode=mode, arm_pose=self.mode_guard.safe_pose_for(self.holding_object), prefer_head_only=True
        )
        if st0 == Status.SUCCESS:
            return Status.SUCCESS, r0
        if started_holding and self.beliefs.robot.object_dropped:
            return Status.FAILURE, "object_dropped_during_nbv"

        hfov = self._camera_hfov_rad("head_cam")
        n_sectors = max(4, int(math.ceil(2.0 * math.pi / (0.85 * hfov))))
        pose = self.get_map_pose()
        ranked = self.visual_map.score_yaw_sectors(
            pose.x,
            pose.y,
            pose.yaw,
            self.emap,
            self.sim_time,
            n_sectors=n_sectors,
            hfov_deg=math.degrees(hfov),
            stale_age_s=stale_age_s,
            min_unseen_cells=6,
        )
        if not ranked:
            return Status.FAILURE, f"nbv_all_sectors_already_seen({label})"

        visited_yaws: List[float] = [pose.yaw]
        for idx, (cand_yaw, _score, _unseen) in enumerate(ranked):
            if started_holding and self.beliefs.robot.object_dropped:
                return Status.FAILURE, "object_dropped_during_nbv"
            if any(abs(wrap_pi(cand_yaw - vy)) < 0.45 for vy in visited_yaws):
                continue
            pose_now = self.get_map_pose()
            dyaw = wrap_pi(cand_yaw - pose_now.yaw)
            visited_yaws.append(cand_yaw)
            st_t, r_t = self._rotate_in_place_and_scan(label, prompt, mode, dyaw)
            if st_t == Status.SUCCESS:
                return Status.SUCCESS, f"nbv_{idx}:{r_t}"
            if started_holding and self.beliefs.robot.object_dropped:
                return Status.FAILURE, "object_dropped_during_nbv"
        return Status.FAILURE, f"nbv_not_found({label})"

    def skill_frontier_explore(
        self,
        label: str,
        prompt: str,
        mode: str = "object",
        max_frontiers: int = 3,
    ) -> Tuple[Status, str]:
        started_holding = bool(self.holding_object)

        # Priority 0: if this object was just dropped, inspect the drop zone locally FIRST!
        if not started_holding and mode == "object":
            drop_hint = self.beliefs.get_drop_hint(label)
            if drop_hint is not None:
                pose_now = self.get_map_pose()
                d_drop = math.hypot(float(drop_hint[0]) - pose_now.x, float(drop_hint[1]) - pose_now.y)
                if d_drop < 0.55:
                    self.skill_backup_escape(duration_s=0.70)
                    pose_now = self.get_map_pose()
                des_yaw = math.atan2(float(drop_hint[1]) - pose_now.y, float(drop_hint[0]) - pose_now.x)
                yerr = wrap_pi(des_yaw - pose_now.yaw)
                if abs(yerr) > 0.35:
                    self._rotate_in_place_and_scan(label, prompt, mode, yerr)
                    if self.beliefs.get_target(label) is not None:
                        return Status.SUCCESS, "found_at_drop_hint_turn"
                st_drop, r_drop, _ = self.skill_scan_and_ground(
                    label,
                    prompt,
                    mode=mode,
                    arm_pose=Q_ARM_LOOK_DOWN,
                    pan_angles_rad=(0.0, 0.45, -0.45, 0.85, -0.85),
                    look_at_3d=drop_hint,
                )
                if st_drop == Status.SUCCESS:
                    return Status.SUCCESS, f"found_at_drop_hint:{r_drop}"

        # Priority 0.5: if target has a preserved last_known_pos (e.g. NEEDS_REVERIFY after GRASP_MISSED),
        # look directly back at it instead of blindly spinning 360 degrees!
        last_known = self.beliefs.get_last_known_pos(label)
        if last_known is not None:
            pose_now = self.get_map_pose()
            d_last = math.hypot(float(last_known[0]) - pose_now.x, float(last_known[1]) - pose_now.y)
            if d_last < 0.50 and not started_holding:
                self.skill_backup_escape(duration_s=0.65)
                pose_now = self.get_map_pose()
            des_yaw = math.atan2(float(last_known[1]) - pose_now.y, float(last_known[0]) - pose_now.x)
            yerr = wrap_pi(des_yaw - pose_now.yaw)
            if abs(yerr) > 0.25:
                st_lk, r_lk = self._rotate_in_place_and_scan(label, prompt, mode, yerr)
                if st_lk == Status.SUCCESS:
                    return Status.SUCCESS, f"reverified_last_known_turn:{r_lk}"
                if started_holding and self.beliefs.robot.object_dropped:
                    return Status.FAILURE, "object_dropped_during_reverify"
            reverify_pose = (
                self.mode_guard.safe_pose_for(True)
                if started_holding
                else (Q_ARM_LOOK_DOWN if float(last_known[2]) < 0.14 else Q_ARM_PERISCOPE)
            )
            st_rv, r_rv, _ = self.skill_scan_and_ground(
                label,
                prompt,
                mode=mode,
                arm_pose=reverify_pose,
                pan_angles_rad=(0.0, 0.40, -0.40) if not started_holding else (0.0,),
                prefer_head_only=started_holding,
                look_at_3d=last_known,
            )
            if st_rv == Status.SUCCESS:
                return Status.SUCCESS, f"reverified_last_known:{r_rv}"

        # Priority 1: Next-Best-View visual scan (ONLY unseen directions — never spins blindly over covered space)
        has_head = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "head_cam") >= 0
        if has_head:
            st0, r0 = self._nbv_visual_scan(label, prompt, mode)
            if st0 == Status.SUCCESS:
                return Status.SUCCESS, f"found_nbv_head:{r0}"
            if started_holding and self.beliefs.robot.object_dropped:
                return Status.FAILURE, "object_dropped_during_explore"

        if not self.holding_object and last_known is None:
            wide_pans = self._panoramic_wrist_angles("wrist_cam", overlap=0.72)
            st_wide, r_wide, _ = self.skill_scan_and_ground(
                label, prompt, mode=mode, arm_pose=Q_ARM_PERISCOPE, pan_angles_rad=wide_pans
            )
            if st_wide == Status.SUCCESS:
                return Status.SUCCESS, f"found_by_wide_pan:{r_wide}"

        # Priority 2: Navigate to persistent Visual + LiDAR frontiers (skipping already-visited areas!)
        for attempt in range(max_frontiers):
            pose = self.get_map_pose()
            frontiers = self.visual_map.find_visual_frontiers(pose.xy, self.emap, self.sim_time)
            if not frontiers:
                return Status.FAILURE, "no_frontiers_remaining"

            def _frontier_cost(fxy: Tuple[float, float]) -> float:
                d = math.hypot(fxy[0] - pose.x, fxy[1] - pose.y)
                ang = abs(wrap_pi(math.atan2(fxy[1] - pose.y, fxy[0] - pose.x) - pose.yaw))
                dist_pen = 5.0 if d < 0.85 else d
                return dist_pen + 0.5 * ang

            chosen = min(frontiers, key=_frontier_cost)
            self.visual_map.mark_frontier_visited(chosen[0], chosen[1], self.sim_time)
            nav_st, nav_reason = self.skill_navigate_se2(chosen, goal_yaw=None, timeout_s=18.0)
            if started_holding and self.beliefs.robot.object_dropped:
                return Status.FAILURE, "object_dropped_during_explore"
            if nav_st != Status.SUCCESS:
                continue

            # Upon arriving at a new frontier, scan ONLY visually unseen sectors via NBV!
            if has_head:
                st, reason = self._nbv_visual_scan(label, prompt, mode)
                if started_holding and self.beliefs.robot.object_dropped:
                    return Status.FAILURE, "object_dropped_during_explore"
            else:
                st, reason, _ = self.skill_scan_and_ground(
                    label, prompt, mode=mode, arm_pose=self.mode_guard.safe_pose_for(self.holding_object), pan_angles_rad=(0.0, 0.75, -0.75)
                )[:2]
            if st == Status.SUCCESS:
                return Status.SUCCESS, f"found_after_{attempt + 1}_frontiers:{reason}"
        return Status.FAILURE, f"explore_exhausted({label})"

    # ------------------------------------------------------------------
    # Skill 4: Coarse-to-Fine Approach Semantic Target (delegates to ReactiveApproachNode)
    # ------------------------------------------------------------------
    def skill_approach_target(
        self,
        label: str,
        prompt: Optional[str] = None,
        mode: str = "object",
        timeout_s: float = 35.0,
    ) -> Tuple[Status, str]:
        node = self.create_reactive_approach_node(label, prompt=prompt, mode=mode, timeout_s=timeout_s)
        return self._run_reactive_node(node, timeout_s=timeout_s + 2.0)

    def _estimate_from_scene_node(self, label: str, max_dist_m: float = 1.10) -> Optional[Object3DEstimate]:
        """Convert a nearby non-stale SceneGraph node into an Object3DEstimate in odom coords."""
        pose_map_now = self.get_map_pose()
        mem_node = self.emap.scene_graph.query(label, ref_pos=pose_map_now.xyz)
        if mem_node is None or mem_node.stale:
            return None
        if float(np.linalg.norm(mem_node.pos_3d[:2] - pose_map_now.xy)) > max_dist_m:
            return None
        sup_z = float(mem_node.attributes.get("support_z", float("nan")))
        cy_n, sy_n = math.cos(-self.emap.corr_yaw), math.sin(-self.emap.corr_yaw)
        n_loc = np.array(
            [
                cy_n * float(mem_node.normal_3d[0]) - sy_n * float(mem_node.normal_3d[1]),
                sy_n * float(mem_node.normal_3d[0]) + cy_n * float(mem_node.normal_3d[1]),
                float(mem_node.normal_3d[2]),
            ],
            dtype=np.float64,
        )
        return Object3DEstimate(
            valid=True,
            centroid_3d=self.emap.map_point_to_odom(mem_node.pos_3d),
            surface_pt_3d=self.emap.map_point_to_odom(mem_node.pos_3d),
            surface_normal=n_loc,
            extents_3d=mem_node.extents_3d.copy(),
            support_z=sup_z,
            point_count=max(20, int(mem_node.hits * 20)),
        )

    def _ensure_target_in_workspace(
        self,
        label: str,
        prompt: str,
        mode: str,
        est: Object3DEstimate,
        prefer_head_only: bool = False,
    ) -> Tuple[Status, str, Optional[Object3DEstimate], RobotPose]:
        """Ensure target lies within Z1 reach & IK bounds, repositioning base if needed."""
        pose = self.odom.get_pose(self.data)
        in_ws, r_dist, bearing = check_arm_workspace(self.spec, pose, est.centroid_3d)
        if in_ws:
            return Status.SUCCESS, "in_workspace", est, pose

        self.diag.workspace_repositions += 1
        pose_map = self.get_map_pose()
        tgt_map = self.emap.odom_point_to_map(est.centroid_3d)
        norm_map = self.emap.odom_vec_to_map(est.surface_normal)
        ap = self.planner.generate_approach_pose(
            self.emap, tgt_map, norm_map, pose_map, object_radius_m=float(min(max(est.extents_3d[:2]), 0.10))
        )
        if ap is None:
            return Status.FAILURE, f"out_of_workspace(r={r_dist:.2f}m,b={bearing:.2f})_no_reposition", None, pose

        nav_st, nav_r = self.skill_navigate_se2(
            (ap[0], ap[1]),
            goal_yaw=ap[2],
            timeout_s=15.0,
            stop_condition=lambda p_m: (
                (lambda res: (res[0], f"reposition_ik_ok(r={res[1]:.2f}m)"))(
                    check_arm_ik_reachable(self.spec, self.arm, self.data.qpos, p_m, tgt_map, pose_odom=self.odom.get_pose(self.data))
                )
            ),
            stop_ref_xy=(float(tgt_map[0]), float(tgt_map[1])),
            align_turn_within_m=0.80,
        )
        if nav_st != Status.SUCCESS:
            return Status.FAILURE, f"workspace_reposition_failed:{nav_r}", None, self.odom.get_pose(self.data)

        node_after = self.emap.scene_graph.query(label, ref_pos=self.get_map_pose().xyz)
        st, reason, new_est = self.skill_scan_and_ground(
            label,
            prompt,
            mode=mode,
            arm_pose=(Q_ARM_CARRY if prefer_head_only else Q_ARM_LOOK_DOWN),
            pan_angles_rad=(0.0, 0.35, -0.35),
            expected_near_3d=node_after.pos_3d if node_after is not None else tgt_map,
            look_at_3d=node_after.pos_3d if node_after is not None else tgt_map,
            prefer_head_only=prefer_head_only,
        )
        if st != Status.SUCCESS or new_est is None:
            new_est = self._estimate_from_scene_node(label, max_dist_m=1.15)
            if new_est is None:
                return Status.FAILURE, f"reground_after_reposition_failed:{reason}", None, self.odom.get_pose(self.data)
        return Status.SUCCESS, "repositioned", new_est, self.odom.get_pose(self.data)

    def _safe_abort_manip(self) -> None:
        self.safe_abort_manip()

    # ------------------------------------------------------------------
    # Skill 5: Object-Local-Frame Pick (delegates to ReactivePickNode)
    # ------------------------------------------------------------------
    def skill_pick_object(self, label: str, prompt: str) -> Tuple[Status, str]:
        node = self.create_reactive_pick_node(label, prompt)
        return self._run_reactive_node(node, timeout_s=35.0)

    # ------------------------------------------------------------------
    # Skill 6: Object-Local-Frame Place (delegates to ReactivePlaceNode)
    # ------------------------------------------------------------------
    def skill_place_object(self, label: str, prompt: str) -> Tuple[Status, str]:
        node = self.create_reactive_place_node(label, prompt)
        return self._run_reactive_node(node, timeout_s=35.0)

    # ------------------------------------------------------------------
    # Skill 7: Non-Blocking Whole-Body Push Door (delegates to ReactivePushDoorNode)
    # ------------------------------------------------------------------
    def skill_push_door(self, label: str, prompt: str) -> Tuple[Status, str]:
        node = self.create_reactive_push_door_node(label, prompt)
        return self._run_reactive_node(node, timeout_s=38.0)

    # ------------------------------------------------------------------
    # Skill 8: Autonomous Backup & Open-Space Escape Recovery
    # ------------------------------------------------------------------
    def skill_backup_escape(self, duration_s: float = 0.9) -> bool:
        q_hold = self.mode_guard.safe_pose_for(self.holding_object)
        if not self.ensure_safe_walk_mode():
            return False
        n = max(1, int(duration_s / self.dt))
        for k in range(n):
            if k % 25 == 0:
                pose = self.get_map_pose()
                cmd = self.planner.compute_backup_recovery_cmd(self.emap, pose)
            if not self._step_physics(
                cmd,
                stand_firm=False,
                arm_fn=lambda: self.arm.apply_joint_pd(
                    self.data, q_hold, 0.0, grav_comp=True, payload_mass_kg=self.carried_est_mass_kg
                ),
            ):
                return False
        self.settle(0.20)
        return True

    # Compatibility helpers matching VLMTaskPlanner / compile_step_to_bt contracts
    def skill_approach(
        self,
        label: str,
        standoff_m: float = 0.42,
        prompt: Optional[str] = None,
        mode: str = "object",
    ) -> bool:
        st, reason = self.skill_approach_target(label, prompt=prompt, mode=mode)
        if st != Status.SUCCESS:
            print(f"  [skill_approach({label})] FAILED: {reason}", flush=True)
        return st == Status.SUCCESS

    def skill_pick(self, label: str, prompt: str) -> bool:
        st, reason = self.skill_pick_object(label, prompt)
        if st != Status.SUCCESS:
            print(f"  [skill_pick({label})] FAILED: {reason}", flush=True)
        return st == Status.SUCCESS

    def skill_place(self, label: str, prompt: str) -> bool:
        st, reason = self.skill_place_object(label, prompt)
        if st != Status.SUCCESS:
            print(f"  [skill_place({label})] FAILED: {reason}", flush=True)
        return st == Status.SUCCESS

    def execute_nl_task(
        self,
        instruction: str,
        planner: Optional[object] = None,
        max_replans: int = 3,
        timeout_s: float = 120.0,
        camera_name: str = "head_cam",
    ) -> Dict[str, object]:
        """
        End-to-end natural-language autonomous task execution with live RGB-D planning,
        reactive Behavior Tree compilation, Stance QP-WBC manipulation, and Inner-Monologue
        failure replanning.
        """
        from .vlm_planner import VLMTaskPlanner, compile_step_to_bt

        vlm_planner: VLMTaskPlanner = planner if isinstance(planner, VLMTaskPlanner) else VLMTaskPlanner()
        cams = {mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(self.model.ncam)}
        cam = camera_name if camera_name in cams else ("wrist_cam" if "wrist_cam" in cams else next(iter(cams), ""))

        rgb_init = self.perception.capture(self.data, cam)[0] if cam else None
        pose = self.get_map_pose()
        plan = vlm_planner.plan_from_instruction(
            instruction=instruction,
            rgb_image=rgb_init,
            scene_graph_json=self.emap.scene_graph.to_prompt_summary(pose.xyz),
            frontiers_xy=self.visual_map.find_visual_frontiers(pose.xy, self.emap, self.sim_time),
            robot_state={
                "pos_m": [round(pose.x, 2), round(pose.y, 2), round(pose.z, 2)],
                "carrying": self.holding_object,
                "visual_map": self.visual_map.to_prompt_summary(pose, self.emap, self.sim_time),
            },
        )

        remaining = list(plan.steps)
        replans_log: List[Dict[str, object]] = []
        bb = Blackboard(sim_time_fn=lambda: self.sim_time)
        t0 = self.sim_time
        step_idx = 0
        print(
            f"[NL-TASK] instruction={instruction!r} | plan={[s.op + ':' + s.label for s in remaining]}",
            flush=True,
        )

        while remaining and (self.sim_time - t0) < timeout_s:
            cur_step = remaining[0]
            print(f"[NL-STEP t={self.sim_time:.2f}s] running {cur_step.op}({cur_step.label})", flush=True)
            node = compile_step_to_bt(self, cur_step, step_idx=step_idx)
            res = BTRunner(node, bb).run_until_done(max_ticks=2500, timeout_s=max(10.0, timeout_s - (self.sim_time - t0)))
            print(
                f"[NL-STEP t={self.sim_time:.2f}s] result={res.status.value} code={res.failure_code} reason={res.failure_reason}",
                flush=True,
            )
            if res.status == Status.SUCCESS:
                remaining.pop(0)
                step_idx += 1
                continue

            eff_code = res.failure_code
            eff_reason = res.failure_reason
            if self.beliefs.robot.object_dropped:
                eff_code = "OBJECT_DROPPED"
                eff_reason = f"proprioceptive_transit_drop({res.failure_reason})"
                self.beliefs.robot.object_dropped = False

            if len(replans_log) >= max_replans or self.diag.fallen:
                return {
                    "success": False,
                    "instruction": instruction,
                    "plan_reasoning": plan.reasoning,
                    "failed_step": cur_step.op,
                    "failure_code": eff_code,
                    "failure_reason": eff_reason,
                    "replans": replans_log,
                    "diag": self.diag,
                }

            rgb_now = self.perception.capture(self.data, cam)[0] if cam else None
            pose_now = self.get_map_pose()
            r_state: Dict[str, Any] = {
                "pos_m": [round(pose_now.x, 2), round(pose_now.y, 2), round(pose_now.z, 2)],
                "carrying": self.holding_object,
                "visual_map": self.visual_map.to_prompt_summary(pose_now, self.emap, self.sim_time),
            }
            if self.beliefs.robot.last_drop_pos_map is not None:
                r_state["last_drop_pos_m"] = [round(float(v), 2) for v in self.beliefs.robot.last_drop_pos_map]
            dec = vlm_planner.replan_on_failure(
                instruction=instruction,
                remaining_steps=remaining,
                failed_step=cur_step,
                failure_code=eff_code,
                failure_reason=eff_reason,
                rgb_image=rgb_now,
                scene_graph_json=self.emap.scene_graph.to_prompt_summary(pose_now.xyz, include_stale=True),
                frontiers_xy=self.visual_map.find_visual_frontiers(pose_now.xy, self.emap, self.sim_time),
                robot_state=r_state,
                replan_history=replans_log,
            )
            replans_log.append(
                {
                    "strategy": dec.strategy,
                    "diagnosis": dec.diagnosis,
                    "invalidate": dec.invalidate_label,
                    "used_fallback": dec.used_fallback,
                }
            )
            if dec.invalidate_label:
                self.beliefs.mark_stale(dec.invalidate_label)
            if dec.strategy == "abort":
                return {
                    "success": False,
                    "instruction": instruction,
                    "plan_reasoning": plan.reasoning,
                    "replans": replans_log,
                    "diag": self.diag,
                }
            if dec.strategy == "backup_and_reapproach":
                self.skill_backup_escape(duration_s=0.9)
            elif dec.strategy == "invalidate_and_explore":
                self.beliefs.mark_stale(cur_step.label)
            remaining = list(dec.steps)
            step_idx += 1

        return {
            "success": (len(remaining) == 0 and not self.diag.fallen),
            "instruction": instruction,
            "plan_reasoning": plan.reasoning,
            "replans": replans_log,
            "diag": self.diag,
        }
