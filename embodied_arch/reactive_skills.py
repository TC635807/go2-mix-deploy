"""Non-Blocking, Tick-Based Reactive Skill Controllers for Go2 + Z1.

Replaces monolithic blocking ``while/for`` loops with fine-grained ``BTNode``
state machines that advance one short control quantum (``tick_dt = 0.10 s``) per
``tick()`` and return ``Status.RUNNING``. This enables:
  - True 10 Hz preemption by ``ReactiveSequence`` safety guards and ``Timeout`` nodes.
  - Decoupled information flow: controllers read & update ``rt.beliefs`` (``BeliefStore``)
    rather than passing one-shot perception snapshots down a brittle serial chain.
  - Bumpless transitions via ``rt.mode_guard`` (every segment starts from measured FK/qpos).
  - Pre-grasp eye-in-hand RGB-D refinement + XY self-centering gripper clamping.
"""

from __future__ import annotations

import math
from typing import Callable, Optional, Tuple

import mujoco
import numpy as np

from .behavior_tree import BTNode, Blackboard, Status
from .manipulation_skills import (
    Object3DEstimate,
    build_approach_quat,
    check_arm_ik_reachable,
    check_arm_workspace,
    generate_grasp_candidates,
    select_kinematic_approach_quat,
    verify_grasp_closed_loop,
)
from .mode_guard import (
    BumplessCartesianSegment,
    BumplessJointSegment,
    SustainedForceMonitor,
    UnifiedArmCommand,
)
from .robot_spec import RobotPose
from .se2_planner import wrap_pi

TICK_DT_S: float = 0.10


class ReactiveNavigateNode(BTNode):
    """Non-blocking SE(2) navigation controller supporting cruise & exact-OBB docking modes."""

    def __init__(
        self,
        rt,
        goal_xy: Tuple[float, float],
        goal_yaw: Optional[float] = None,
        timeout_s: float = 35.0,
        replan_period_s: float = 1.0,
        stop_within_m: Optional[float] = None,
        stop_ref_xy: Optional[Tuple[float, float]] = None,
        stop_condition: Optional[Callable[[RobotPose], Tuple[bool, str]]] = None,
        align_turn_within_m: Optional[float] = None,
        docking_mode: bool = False,
        name: str = "ReactiveNavigate",
    ):
        super().__init__(name)
        self.rt = rt
        self._init_goal_xy = (float(goal_xy[0]), float(goal_xy[1]))
        self._init_goal_yaw = goal_yaw
        self.timeout_s = float(timeout_s)
        self.replan_period_s = float(replan_period_s)
        self.stop_within_m = stop_within_m
        self.stop_ref_xy = stop_ref_xy
        self.stop_condition = stop_condition
        self.align_turn_within_m = align_turn_within_m
        self.docking_mode = bool(docking_mode)

        self.goal_xy = self._init_goal_xy
        self.goal_yaw = self._init_goal_yaw
        self.global_path = []
        self.last_replan_t = 0.0
        self.t_start = 0.0
        self.tighten_tries = 0
        self.cmd = (0.0, 0.0, 0.0)
        self.q_hold: Optional[np.ndarray] = None
        self.last_reason = ""
        self._prepared = False

    def initialise(self, bb: Blackboard) -> None:
        self.goal_xy = self._init_goal_xy
        self.goal_yaw = self._init_goal_yaw
        self.global_path = []
        self.t_start = self.rt.sim_time
        self.last_replan_t = self.rt.sim_time
        self.tighten_tries = 0
        self.cmd = (0.0, 0.0, 0.0)
        self.q_hold = self.rt.mode_guard.safe_pose_for(self.rt.holding_object)
        self.last_reason = ""
        self._prepared = False

    def _is_docking_now(self, pose: RobotPose) -> bool:
        if self.docking_mode:
            return True
        if self.stop_ref_xy is not None:
            return math.hypot(self.stop_ref_xy[0] - pose.x, self.stop_ref_xy[1] - pose.y) <= 1.05
        return False

    def update(self, bb: Blackboard) -> Status:
        if not self._prepared:
            if not self.rt.ensure_safe_walk_mode():
                self.last_reason = "fallen_before_nav"
                bb.log(self.name, Status.FAILURE, self.last_reason, "FALLEN")
                return Status.FAILURE
            pose0 = self.rt.get_map_pose()
            if self.stop_condition is not None:
                ok_now, reason_now = self.stop_condition(pose0)
                if ok_now:
                    self.rt.settle(0.20)
                    self.last_reason = reason_now
                    bb.log(self.name, Status.SUCCESS, reason_now)
                    return Status.SUCCESS
            self.rt.planner.reset_watchdog(pose0, self.rt.sim_time)
            self.global_path = self.rt.planner.plan_global_path(self.rt.emap, pose0.xy, self.goal_xy)
            self.rt.diag.replan_count += 1
            self.last_replan_t = self.rt.sim_time
            self.t_start = self.rt.sim_time
            self._prepared = True

        n_steps = max(1, int(round(TICK_DT_S / self.rt.dt)))
        for _ in range(n_steps):
            if (self.rt.sim_time - self.t_start) >= self.timeout_s:
                self.rt.settle(0.20)
                self.last_reason = f"timeout_{self.timeout_s:.0f}s"
                bb.log(self.name, Status.FAILURE, self.last_reason, "TIMEOUT")
                return Status.FAILURE

            if self.rt.diag.total_steps % 25 == 0:  # 20 Hz DWA update
                pose = self.rt.get_map_pose()
                dock_now = self._is_docking_now(pose)
                if self.stop_condition is not None:
                    ok_now, reason_now = self.stop_condition(pose)
                    if ok_now:
                        self.rt.settle(0.25)
                        self.last_reason = reason_now
                        bb.log(self.name, Status.SUCCESS, reason_now)
                        return Status.SUCCESS

                midrange_aligning = False
                if self.stop_within_m is not None and self.stop_ref_xy is not None:
                    d_ref = math.hypot(self.stop_ref_xy[0] - pose.x, self.stop_ref_xy[1] - pose.y)
                    if d_ref <= self.stop_within_m:
                        des_yaw = math.atan2(self.stop_ref_xy[1] - pose.y, self.stop_ref_xy[0] - pose.x)
                        yerr = wrap_pi(des_yaw - pose.yaw)
                        if abs(yerr) <= 0.22:
                            self.rt.settle(0.22)
                            self.last_reason = f"midrange_reached(d_ref={d_ref:.2f}m)"
                            bb.log(self.name, Status.SUCCESS, self.last_reason)
                            return Status.SUCCESS
                        self.cmd = (0.0, 0.0, float(np.clip(1.4 * yerr, -self.rt.spec.max_wz, self.rt.spec.max_wz)))
                        midrange_aligning = True

                if not midrange_aligning and self.align_turn_within_m is not None and self.stop_ref_xy is not None:
                    d_tgt = math.hypot(self.stop_ref_xy[0] - pose.x, self.stop_ref_xy[1] - pose.y)
                    clr_here = (
                        self.rt.emap.exact_docking_clearance(pose.x, pose.y, pose.yaw)
                        if dock_now
                        else self.rt.emap.footprint_clearance(pose.x, pose.y, pose.yaw)
                    )
                    if 0.40 <= d_tgt <= self.align_turn_within_m and clr_here >= 0.008:
                        des_yaw = math.atan2(self.stop_ref_xy[1] - pose.y, self.stop_ref_xy[0] - pose.x)
                        yerr = wrap_pi(des_yaw - pose.yaw)
                        if abs(yerr) > 0.22:
                            wz_mag = max(0.42, min(self.rt.spec.max_wz, 1.4 * abs(yerr)))
                            self.cmd = (0.0, 0.0, wz_mag if yerr > 0.0 else -wz_mag)
                            midrange_aligning = True

                if not midrange_aligning:
                    if (self.rt.sim_time - self.last_replan_t) >= self.replan_period_s or not self.global_path:
                        self.goal_xy = self.rt.planner.project_goal_to_free(
                            self.rt.emap, self.goal_xy, self.goal_yaw, pose, docking_mode=dock_now
                        )
                        self.global_path = self.rt.planner.plan_global_path(self.rt.emap, pose.xy, self.goal_xy)
                        self.rt.diag.replan_count += 1
                        self.last_replan_t = self.rt.sim_time

                    res = self.rt.planner.compute_local_cmd(
                        self.rt.emap,
                        pose,
                        self.goal_xy,
                        self.goal_yaw,
                        self.rt.sim_time,
                        global_path=self.global_path,
                        pos_tol_m=(0.09 if (dock_now and self.stop_condition is not None) else (0.12 if self.stop_condition is not None else 0.22)),
                        allow_boundary_stop=(self.stop_condition is None),
                        docking_mode=dock_now,
                    )
                    if res.status == "REACHED":
                        if self.stop_condition is None:
                            self.rt.settle(0.25)
                            self.last_reason = f"reached(dist={res.dist_to_goal_m:.2f}m)"
                            bb.log(self.name, Status.SUCCESS, self.last_reason)
                            return Status.SUCCESS
                        ok_stop, reason_stop = self.stop_condition(pose)
                        if ok_stop:
                            self.rt.settle(0.25)
                            self.last_reason = reason_stop
                            bb.log(self.name, Status.SUCCESS, reason_stop)
                            return Status.SUCCESS
                        if self.stop_ref_xy is not None:
                            dx_r = self.stop_ref_xy[0] - pose.x
                            dy_r = self.stop_ref_xy[1] - pose.y
                            d_r = math.hypot(dx_r, dy_r)
                            des_yaw = math.atan2(dy_r, dx_r)
                            yerr = wrap_pi(des_yaw - pose.yaw)
                            clr_exact = self.rt.emap.exact_docking_clearance(pose.x, pose.y, pose.yaw)
                            max_ws_base_r = self.rt.spec.arm_base_in_torso[0] + self.rt.spec.arm_reach_max + 0.035
                            if abs(yerr) > 0.16:
                                wz_mag = max(0.42, min(self.rt.spec.max_wz, 1.4 * abs(yerr)))
                                self.cmd = (0.0, 0.0, wz_mag if yerr > 0.0 else -wz_mag)
                            elif d_r > 0.45 and clr_exact >= 0.018 and self.tighten_tries < 6:
                                # Creep straight toward target while collision-free instead of burning tries on no-op projections
                                tight_r = max(0.44, d_r - 0.10)
                                ux, uy = dx_r / max(d_r, 1e-4), dy_r / max(d_r, 1e-4)
                                cand_xy = (self.stop_ref_xy[0] - ux * tight_r, self.stop_ref_xy[1] - uy * tight_r)
                                new_goal = self.rt.planner.project_goal_to_free(
                                    self.rt.emap, cand_xy, des_yaw, pose, docking_mode=True
                                )
                                if math.hypot(new_goal[0] - self.goal_xy[0], new_goal[1] - self.goal_xy[1]) >= 0.03:
                                    self.goal_xy = new_goal
                                    self.goal_yaw = des_yaw
                                    self.global_path = self.rt.planner.plan_global_path(self.rt.emap, pose.xy, self.goal_xy)
                                    self.rt.planner.reset_watchdog(pose, self.rt.sim_time)
                                    self.tighten_tries += 1
                                self.cmd = (0.14, 0.0, float(np.clip(1.2 * yerr, -0.35, 0.35)))
                            elif d_r <= max_ws_base_r:
                                self.rt.settle(0.22)
                                self.last_reason = f"reached_boundary_aligned(d={d_r:.2f}m)"
                                bb.log(self.name, Status.SUCCESS, self.last_reason)
                                return Status.SUCCESS
                            else:
                                self.rt.settle(0.22)
                                self.last_reason = f"stop_condition_unmet(d={d_r:.2f}m,clr={clr_exact:.3f}m)"
                                bb.log(self.name, Status.FAILURE, self.last_reason, "APPROACH_UNMET")
                                return Status.FAILURE
                        else:
                            self.rt.settle(0.22)
                            self.last_reason = "stop_condition_unmet"
                            bb.log(self.name, Status.FAILURE, self.last_reason, "APPROACH_UNMET")
                            return Status.FAILURE
                    elif res.status == "NO_PATH":
                        self.rt.settle(0.18)
                        self.last_reason = f"no_esdf_path_to_{tuple(round(v, 2) for v in self.goal_xy)}"
                        bb.log(self.name, Status.FAILURE, self.last_reason, "NO_PATH")
                        return Status.FAILURE
                    elif res.status == "STALLED":
                        self.rt.diag.stall_events += 1
                        self.rt.settle(0.18)
                        self.last_reason = (
                            f"stalled_at_{tuple(round(v, 2) for v in pose.xy)}"
                            f"_goal={tuple(round(v, 2) for v in self.goal_xy)}"
                            f"_dist={res.dist_to_goal_m:.2f}m_clr={res.min_clearance_m:.2f}m"
                        )
                        bb.log(self.name, Status.FAILURE, self.last_reason, "APPROACH_STALLED")
                        return Status.FAILURE
                    else:
                        self.cmd = res.cmd

            arm_cmd = UnifiedArmCommand(mode="joint", q_ref=self.q_hold, gripper_des=0.0)
            if not self.rt.step_unified(self.cmd, arm_cmd):
                self.last_reason = "fallen_during_nav"
                bb.log(self.name, Status.FAILURE, self.last_reason, "FALLEN")
                return Status.FAILURE

        return Status.RUNNING


class ReactiveApproachNode(BTNode):
    """Non-blocking Coarse-to-Fine Approach Controller backed by BeliefStore & exact docking clearance."""

    def __init__(
        self,
        rt,
        label: str,
        prompt: Optional[str] = None,
        mode: str = "object",
        timeout_s: float = 35.0,
        name: Optional[str] = None,
    ):
        super().__init__(name or f"ReactiveApproach_{label}")
        self.rt = rt
        self.label = label
        self.prompt = prompt
        self.mode = mode
        self.timeout_s = float(timeout_s)
        self._phase = "INIT"
        self._nav: Optional[ReactiveNavigateNode] = None
        self.last_reason = ""

    def initialise(self, bb: Blackboard) -> None:
        self._phase = "INIT"
        self._nav = None
        self.last_reason = ""

    def _build_stop_cond(self, target_3d: np.ndarray):
        if self.mode not in ("object", "surface"):
            return None

        def _arm_reachable(p_map: RobotPose) -> Tuple[bool, str]:
            clr = self.rt.emap.exact_docking_clearance(p_map.x, p_map.y, p_map.yaw)
            if clr < 0.008:
                return False, ""
            ok, r_d, brg, ik_e = check_arm_ik_reachable(
                self.rt.spec,
                self.rt.arm,
                self.rt.data.qpos,
                p_map,
                target_3d,
                pose_odom=self.rt.odom.get_pose(self.rt.data),
                max_pos_err_m=0.035,
            )
            if ok and abs(brg) <= 0.42 and r_d <= (self.rt.spec.arm_reach_max + 0.02):
                return True, f"arm_ik_reachable(r={r_d:.2f}m,brg={math.degrees(brg):.0f}deg,ik={ik_e:.3f}m)"
            return False, ""

        return _arm_reachable

    def _start_final_dock(self) -> Tuple[bool, str]:
        pose = self.rt.get_map_pose()
        belief = self.rt.beliefs.get_target(self.label)
        if belief is None:
            return False, f"unknown_target({self.label})"
        obj_r = float(min(max(belief.extents[0], belief.extents[1]), 0.08))
        ap = self.rt.planner.generate_approach_pose(
            self.rt.emap, belief.pos_map, belief.normal_map, pose, object_radius_m=obj_r, docking_mode=True
        )
        if ap is None:
            return False, f"no_collision_free_approach_pose({self.label})"
        max_align_r = self.rt.spec.arm_base_in_torso[0] + self.rt.spec.arm_reach_max
        self._nav = ReactiveNavigateNode(
            self.rt,
            (ap[0], ap[1]),
            goal_yaw=ap[2],
            timeout_s=self.timeout_s,
            stop_condition=self._build_stop_cond(belief.pos_map.copy()),
            stop_ref_xy=(float(belief.pos_map[0]), float(belief.pos_map[1])),
            align_turn_within_m=(max_align_r if self.mode in ("object", "surface") else None),
            docking_mode=True,
            name=f"DockNav_{self.label}",
        )
        self._phase = "DOCK_NAV"
        return True, ""

    def update(self, bb: Blackboard) -> Status:
        if self._phase == "INIT":
            pose = self.rt.get_map_pose()
            belief = self.rt.beliefs.get_target(self.label)
            if belief is None:
                self.last_reason = f"unknown_target({self.label})"
                bb.log(self.name, Status.FAILURE, self.last_reason, "TARGET_NOT_FOUND")
                return Status.FAILURE
            dist = math.hypot(float(belief.pos_map[0]) - pose.x, float(belief.pos_map[1]) - pose.y)
            if self.prompt is not None and dist > 1.35 and belief.pos_std_m > 0.025:
                obj_r = float(min(max(belief.extents[0], belief.extents[1]), 0.08))
                ap_c = self.rt.planner.generate_approach_pose(
                    self.rt.emap, belief.pos_map, belief.normal_map, pose, object_radius_m=obj_r, docking_mode=False
                )
                if ap_c is None:
                    self.last_reason = f"no_coarse_approach_pose({self.label})"
                    bb.log(self.name, Status.FAILURE, self.last_reason, "NO_PATH")
                    return Status.FAILURE
                self._nav = ReactiveNavigateNode(
                    self.rt,
                    (ap_c[0], ap_c[1]),
                    goal_yaw=ap_c[2],
                    timeout_s=self.timeout_s,
                    stop_within_m=1.15,
                    stop_ref_xy=(float(belief.pos_map[0]), float(belief.pos_map[1])),
                    docking_mode=False,
                    name=f"CoarseNav_{self.label}",
                )
                self._phase = "COARSE_NAV"
            else:
                ok, r = self._start_final_dock()
                if not ok:
                    self.last_reason = r
                    bb.log(self.name, Status.FAILURE, r, "NO_PATH")
                    return Status.FAILURE

        if self._phase == "COARSE_NAV":
            st = self._nav.tick(bb)
            if st == Status.RUNNING:
                return Status.RUNNING
            if st == Status.FAILURE:
                self.last_reason = f"coarse_phase_failed:{self._nav.last_reason}"
                bb.log(self.name, Status.FAILURE, self.last_reason, bb.last_failure_code or "APPROACH_STALLED")
                return Status.FAILURE
            # Mid-range visual refinement updates BeliefStore
            self.rt.diag.coarse_to_fine_refinements += 1
            belief = self.rt.beliefs.get_target(self.label)
            self.rt.skill_scan_and_ground(
                self.label,
                self.prompt,
                mode=self.mode,
                arm_pose=self.rt.mode_guard.safe_pose_for(self.rt.holding_object),
                pan_angles_rad=(0.0, 0.35, -0.35),
                expected_near_3d=belief.pos_map if belief is not None else None,
                look_at_3d=belief.pos_map if belief is not None else None,
                prefer_head_only=self.rt.holding_object,
            )
            ok, r = self._start_final_dock()
            if not ok:
                self.last_reason = r
                bb.log(self.name, Status.FAILURE, r, "NO_PATH")
                return Status.FAILURE
            return Status.RUNNING

        if self._phase == "DOCK_NAV":
            st = self._nav.tick(bb)
            if st == Status.RUNNING:
                return Status.RUNNING
            self.last_reason = self._nav.last_reason
            if st == Status.SUCCESS:
                bb.log(self.name, Status.SUCCESS, self.last_reason)
                return Status.SUCCESS
            bb.log(self.name, Status.FAILURE, self.last_reason, bb.last_failure_code or "APPROACH_STALLED")
            return Status.FAILURE

        return Status.FAILURE

    def terminate(self, bb: Blackboard, new_status: Status) -> None:
        if self._nav is not None:
            self._nav.halt(bb)


class ReactivePickNode(BTNode):
    """Non-blocking Pick Controller with Pre-Grasp Eye-in-Hand Refinement & XY Self-Centering Clamp."""

    def __init__(self, rt, label: str, prompt: str, name: Optional[str] = None):
        super().__init__(name or f"ReactivePick_{label}")
        self.rt = rt
        self.label = label
        self.prompt = prompt
        self._phase = "SCAN"
        self._est: Optional[Object3DEstimate] = None
        self._reposition_nav: Optional[ReactiveNavigateNode] = None
        self._seg: Optional[BumplessCartesianSegment] = None
        self._jseg: Optional[BumplessJointSegment] = None
        self._force_mon = SustainedForceMonitor(dt=rt.dt, sustain_s=0.04)
        self._q_grasp = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._p_pre = np.zeros(3, dtype=np.float64)
        self._p_grasp = np.zeros(3, dtype=np.float64)
        self._pocket_local = np.zeros(3, dtype=np.float64)
        self._clamp_steps_left = 0
        self.last_reason = ""

    def initialise(self, bb: Blackboard) -> None:
        self._phase = "SCAN"
        self._est = None
        self._reposition_nav = None
        self._seg = None
        self._jseg = None
        self._force_mon.reset()
        self.last_reason = ""

    def _fail(self, bb: Blackboard, reason: str, code: str) -> Status:
        self.last_reason = reason
        self.rt.holding_object = False
        self.rt.clamp_torque_nm = 0.0
        self.rt.carried_est_mass_kg = 0.0
        self.rt.safe_abort_manip()
        bb.log(self.name, Status.FAILURE, reason, code)
        return Status.FAILURE

    def _step_cartesian_tick(
        self,
        bb: Blackboard,
        gripper_des: float,
        compliance: Optional[str],
        safety_force_limit_n: float,
    ) -> Tuple[str, str]:
        """Advance current BumplessCartesianSegment by TICK_DT_S. Returns ('RUNNING'|'DONE'|'FAIL', reason)."""
        self.rt.enter_stance_mode()
        n_steps = max(1, int(round(TICK_DT_S / self.rt.dt)))
        for _ in range(n_steps):
            if self._seg.done:
                return "DONE", f"reached(ik_err={self.rt.arm.last_ik_err:.3f}m)"
            p_ref = self._seg.next_ref()
            arm_cmd = UnifiedArmCommand(
                mode="cartesian",
                ee_pos_world=p_ref,
                ee_quat_wxyz=self._seg.quat_wxyz,
                gripper_des=gripper_des,
                compliance=compliance,
            )
            if not self.rt.step_unified((0.0, 0.0, 0.0), arm_cmd):
                return "FAIL", "robot_fallen"
            self.rt.diag.max_ik_err_m = max(self.rt.diag.max_ik_err_m, float(self.rt.arm.last_ik_err))
            fn = float(np.linalg.norm(self.rt.arm.last_ee_force))
            self.rt.diag.max_ee_force_n = max(self.rt.diag.max_ee_force_n, fn)
            trig, fn_val = self._force_mon.update(fn, safety_force_limit_n)
            if trig:
                return "FAIL", f"force_collision({fn_val:.1f}N)"
            if self._seg.done:
                return "DONE", f"reached(ik_err={self.rt.arm.last_ik_err:.3f}m)"
        return "RUNNING", ""

    def _plan_grasp_targets(self) -> None:
        pose = self.rt.odom.get_pose(self.rt.data)
        pose_map = self.rt.get_map_pose()
        cands = generate_grasp_candidates(
            self._est,
            self.rt.spec,
            self.rt.arm,
            self.rt.data.qpos,
            pose_map=pose_map,
            pose_odom=pose,
            emap=self.rt.emap,
        )
        if cands:
            chosen = cands[0]
            self._q_grasp = chosen.quat_wxyz.copy()
            self._p_grasp = chosen.grasp_pos.copy()
            self._p_pre = chosen.pre_grasp_pos.copy()
            horiz_r = float(max(self._est.extents_3d[0], self._est.extents_3d[1]))
            if chosen.pitch_down_rad < 0.35:
                axy = self._p_grasp[:2] - np.array([pose.x, pose.y])
                axy /= max(float(np.linalg.norm(axy)), 1e-4)
                self._p_pre = self._p_grasp - np.array([axy[0], axy[1], 0.0]) * (horiz_r + 0.13)
        else:
            approach_xy = np.array([self._est.centroid_3d[0] - pose.x, self._est.centroid_3d[1] - pose.y], dtype=np.float64)
            an = float(np.linalg.norm(approach_xy))
            approach_xy = approach_xy / an if an > 1e-4 else np.array([math.cos(pose.yaw), math.sin(pose.yaw)])
            on_support = not math.isnan(self._est.support_z)
            is_tall = float(self._est.extents_3d[2]) >= 0.65 * float(max(self._est.extents_3d[0], self._est.extents_3d[1]))
            wrist_roll = math.pi * 0.5 if (on_support or is_tall) else 0.0
            self._q_grasp = build_approach_quat(approach_xy, wrist_roll_rad=wrist_roll)
            horiz_r = float(max(self._est.extents_3d[0], self._est.extents_3d[1]))
            self._p_grasp = self._est.centroid_3d.copy()
            if not math.isnan(self._est.support_z):
                self._p_grasp[2] = max(self._p_grasp[2], self._est.support_z + 0.035)
            self._p_pre = self._p_grasp - np.array([approach_xy[0], approach_xy[1], 0.0]) * (horiz_r + 0.13)

        if not math.isnan(self._est.support_z):
            self._p_pre[2] = max(float(self._p_pre[2]), float(self._est.support_z) + 0.14)

    def update(self, bb: Blackboard) -> Status:
        if self._phase == "SCAN":
            prior = self.rt.beliefs.get_target(self.label)
            st, reason, est = self.rt.skill_scan_and_ground(
                self.label,
                self.prompt,
                mode="object",
                arm_pose=self.rt.Q_ARM_LOOK_DOWN,
                pan_angles_rad=(0.0, 0.35, -0.35),
                expected_near_3d=prior.pos_map if prior is not None else None,
                look_at_3d=prior.pos_map if prior is not None else None,
            )
            if st != Status.SUCCESS or est is None:
                est = self.rt._estimate_from_scene_node(self.label, max_dist_m=1.10)
                if est is None:
                    self.last_reason = f"closeup_ground_failed:{reason}"
                    bb.log(self.name, Status.FAILURE, self.last_reason, "TARGET_NOT_FOUND")
                    return Status.FAILURE
            self._est = est
            pose = self.rt.odom.get_pose(self.rt.data)
            in_ws, r_dist, bearing = check_arm_workspace(self.rt.spec, pose, est.centroid_3d)
            if in_ws:
                self._phase = "PLAN"
            else:
                self.rt.diag.workspace_repositions += 1
                pose_map = self.rt.get_map_pose()
                tgt_map = self.rt.emap.odom_point_to_map(est.centroid_3d)
                norm_map = self.rt.emap.odom_vec_to_map(est.surface_normal)
                ap = self.rt.planner.generate_approach_pose(
                    self.rt.emap, tgt_map, norm_map, pose_map,
                    object_radius_m=float(min(max(est.extents_3d[:2]), 0.10)),
                    docking_mode=True,
                )
                if ap is None:
                    self.last_reason = f"out_of_workspace(r={r_dist:.2f}m,b={bearing:.2f})_no_reposition"
                    bb.log(self.name, Status.FAILURE, self.last_reason, "TARGET_UNREACHABLE")
                    return Status.FAILURE
                self._reposition_nav = ReactiveNavigateNode(
                    self.rt,
                    (ap[0], ap[1]),
                    goal_yaw=ap[2],
                    timeout_s=15.0,
                    stop_condition=lambda p_m: (
                        (lambda res: (res[0], f"reposition_ik_ok(r={res[1]:.2f}m)"))(
                            check_arm_ik_reachable(self.rt.spec, self.rt.arm, self.rt.data.qpos, p_m, tgt_map, pose_odom=self.rt.odom.get_pose(self.rt.data))
                        )
                    ),
                    stop_ref_xy=(float(tgt_map[0]), float(tgt_map[1])),
                    align_turn_within_m=self.rt.spec.arm_base_in_torso[0] + self.rt.spec.arm_reach_max,
                    docking_mode=True,
                    name=f"RepositionPick_{self.label}",
                )
                self._phase = "REPOSITION"
            return Status.RUNNING

        if self._phase == "REPOSITION":
            st = self._reposition_nav.tick(bb)
            if st == Status.RUNNING:
                return Status.RUNNING
            if st == Status.FAILURE:
                self.last_reason = f"workspace_reposition_failed:{self._reposition_nav.last_reason}"
                bb.log(self.name, Status.FAILURE, self.last_reason, "TARGET_UNREACHABLE")
                return Status.FAILURE
            prior = self.rt.beliefs.get_target(self.label)
            st2, reason2, new_est = self.rt.skill_scan_and_ground(
                self.label,
                self.prompt,
                mode="object",
                arm_pose=self.rt.Q_ARM_LOOK_DOWN,
                pan_angles_rad=(0.0, 0.35, -0.35),
                expected_near_3d=prior.pos_map if prior is not None else None,
                look_at_3d=prior.pos_map if prior is not None else None,
            )
            if st2 != Status.SUCCESS or new_est is None:
                new_est = self.rt._estimate_from_scene_node(self.label, max_dist_m=1.15)
                if new_est is None:
                    self.last_reason = f"reground_after_reposition_failed:{reason2}"
                    bb.log(self.name, Status.FAILURE, self.last_reason, "TARGET_NOT_FOUND")
                    return Status.FAILURE
            self._est = new_est
            self._phase = "PLAN"
            return Status.RUNNING

        if self._phase == "PLAN":
            self.rt.enter_stance_mode()
            self._plan_grasp_targets()
            p_cur, _ = self.rt.arm.kin.fk(self.rt.data.qpos)
            p_above = p_cur.copy()
            p_above[2] = max(float(p_cur[2]), float(self._p_pre[2]) + 0.05)
            self._force_mon.reset()
            self.rt.mode_guard.reset_admittance()
            if p_above[2] - float(p_cur[2]) > 0.03:
                self._seg = BumplessCartesianSegment(p_cur, p_above, self._q_grasp, duration_s=0.45, dt=self.rt.dt)
                self._phase = "PRE_LIFT"
            else:
                self._seg = BumplessCartesianSegment(p_cur, self._p_pre, self._q_grasp, duration_s=0.95, dt=self.rt.dt)
                self._phase = "MOVE_PRE"
            return Status.RUNNING

        if self._phase == "PRE_LIFT":
            res, reason = self._step_cartesian_tick(bb, self.rt.spec.gripper_open_q, None, 32.0)
            if res == "RUNNING":
                return Status.RUNNING
            if res == "FAIL":
                return self._fail(bb, f"pre_lift_failed:{reason}", "FORCE_COLLISION")
            p_cur, _ = self.rt.arm.kin.fk(self.rt.data.qpos)
            self._force_mon.reset()
            self._seg = BumplessCartesianSegment(p_cur, self._p_pre, self._q_grasp, duration_s=0.95, dt=self.rt.dt)
            self._phase = "MOVE_PRE"
            return Status.RUNNING

        if self._phase == "MOVE_PRE":
            res, reason = self._step_cartesian_tick(bb, self.rt.spec.gripper_open_q, None, 32.0)
            if res == "RUNNING":
                return Status.RUNNING
            if res == "FAIL":
                return self._fail(bb, f"pre_grasp_failed:{reason}", "FORCE_COLLISION")
            self._phase = "EYE_IN_HAND_REFINE"
            return Status.RUNNING

        if self._phase == "EYE_IN_HAND_REFINE":
            # Close-range zero-VLM eye-in-hand depth refinement right before insertion!
            if mujoco.mj_name2id(self.rt.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam") >= 0:
                _, depth = self.rt.perception.capture(self.rt.data, "wrist_cam")
                refined = self.rt.geom_est.refine_from_closeup_depth(
                    self.rt.data, "wrist_cam", depth, self._est.centroid_3d, self._est.support_z
                )
                if refined.valid:
                    delta = refined.centroid_3d - self._est.centroid_3d
                    delta_xy = float(math.hypot(delta[0], delta[1]))
                    if delta_xy <= 0.045 and abs(float(delta[2])) <= 0.035:
                        print(
                            f"  [REFINE t={self.rt.sim_time:.2f}s] eye-in-hand delta={np.round(delta, 4).tolist()} pts={refined.point_count}",
                            flush=True,
                        )
                        self._p_grasp = self._p_grasp + delta
                        self._est = refined
                        ref_map = self.rt.emap.odom_point_to_map(refined.centroid_3d)
                        ref_nrm = self.rt.emap.odom_vec_to_map(refined.surface_normal)
                        self.rt.beliefs.update_target(
                            label=self.label,
                            pos_map=ref_map,
                            normal_map=ref_nrm,
                            extents=refined.extents_3d,
                            support_z=refined.support_z,
                            pos_std_m=0.008,
                            confidence=0.95,
                            sim_time=self.rt.sim_time,
                            source="rgbd_closeup",
                            mode="object",
                        )
            p_cur, _ = self.rt.arm.kin.fk(self.rt.data.qpos)
            self._force_mon.reset()
            self.rt.mode_guard.reset_admittance()
            self._seg = BumplessCartesianSegment(p_cur, self._p_grasp, self._q_grasp, duration_s=0.90, dt=self.rt.dt)
            self._phase = "APPROACH_GRASP"
            return Status.RUNNING

        if self._phase == "APPROACH_GRASP":
            res, reason = self._step_cartesian_tick(bb, self.rt.spec.gripper_open_q, "soft", 38.0)
            if res == "RUNNING":
                return Status.RUNNING
            if res == "FAIL":
                print(f"  [skill_pick({self.label})] pre={np.round(self._p_pre,3)} grasp={np.round(self._p_grasp,3)} err={reason}", flush=True)
                return self._fail(bb, f"approach_grasp_failed:{reason}", "FORCE_COLLISION")
            # Transition to firm stance-frozen clamp (avoid admittance retreating away from jaw closing force!)
            self.rt.holding_object = True
            self.rt.clamp_torque_nm = 22.0
            self.rt.carried_est_mass_kg = 0.5
            self.rt.carried_est_height_m = float(2.0 * self._est.extents_3d[2])
            self._clamp_steps_left = int(round(0.48 / self.rt.dt))
            self.rt.mode_guard.reset_admittance()
            self._clamp_q_hold = self.rt.arm.q_des.copy()
            self._phase = "CLAMP"
            return Status.RUNNING

        if self._phase == "CLAMP":
            n_steps = min(self._clamp_steps_left, max(1, int(round(TICK_DT_S / self.rt.dt))))
            for _ in range(n_steps):
                arm_cmd = UnifiedArmCommand(
                    mode="joint",
                    q_ref=self._clamp_q_hold,
                    gripper_des=0.0,
                    freeze_arm=True,
                )
                if not self.rt.step_unified((0.0, 0.0, 0.0), arm_cmd):
                    return self._fail(bb, "fallen_during_clamp", "FALLEN")
                self._clamp_steps_left -= 1
            if self._clamp_steps_left > 0:
                return Status.RUNNING
            # Bumpless lift strictly from actual settled FK pose
            p_lift_start, _ = self.rt.arm.kin.fk(self.rt.data.qpos)
            p_lift = p_lift_start + np.array([0.0, 0.0, max(0.14, 2.0 * float(self._est.extents_3d[2]))])
            self._force_mon.reset()
            self.rt.mode_guard.reset_admittance()
            self._seg = BumplessCartesianSegment(p_lift_start, p_lift, self._q_grasp, duration_s=0.90, dt=self.rt.dt)
            self._phase = "LIFT"
            return Status.RUNNING

        if self._phase == "LIFT":
            res, reason = self._step_cartesian_tick(bb, 0.0, "normal", 55.0)
            if res == "RUNNING":
                return Status.RUNNING
            if res == "FAIL":
                return self._fail(bb, f"lift_failed:{reason}", "FORCE_COLLISION")
            w_fn = float(np.linalg.norm(self.rt.arm.last_ee_force)) if self.rt._stance_active else None
            grasped, q_grip, f_norm = verify_grasp_closed_loop(
                self.rt.model, self.rt.data, self.rt.arm, self.rt.spec, wrench_force_n=w_fn
            )
            self.rt.diag.grasp_verifications.append({"grasped": grasped, "q_grip": round(q_grip, 3), "force_n": round(f_norm, 2)})
            if not grasped:
                return self._fail(bb, f"grasp_verify_failed(q_grip={q_grip:.3f},f={f_norm:.2f}N)", "GRASP_MISSED")
            q_cur = self.rt.data.qpos[self.rt.arm.kin.arm_qpos_idx].copy()
            self._jseg = BumplessJointSegment(q_cur, self.rt.Q_ARM_CARRY, duration_s=0.75, dt=self.rt.dt)
            self._last_verify = (q_grip, f_norm)
            self._phase = "CARRY"
            return Status.RUNNING

        if self._phase == "CARRY":
            n_steps = max(1, int(round(TICK_DT_S / self.rt.dt)))
            for _ in range(n_steps):
                q_ref = self._jseg.next_ref()
                arm_cmd = UnifiedArmCommand(mode="joint", q_ref=q_ref, gripper_des=0.0)
                if not self.rt.step_unified((0.0, 0.0, 0.0), arm_cmd):
                    return self._fail(bb, "fallen_during_carry", "FALLEN")
                if self._jseg.done:
                    break
            if not self._jseg.done:
                return Status.RUNNING
            self.rt.exit_stance_mode()
            q_grip, f_norm = self._last_verify
            self.last_reason = f"picked(q_grip={q_grip:.3f},f={f_norm:.2f}N)"
            print(f"  [PICK t={self.rt.sim_time:.2f}s] SUCCESS q_grip={q_grip:.3f} f={f_norm:.2f}N", flush=True)
            bb.log(self.name, Status.SUCCESS, self.last_reason)
            return Status.SUCCESS

        return Status.FAILURE

    def terminate(self, bb: Blackboard, new_status: Status) -> None:
        if self._reposition_nav is not None:
            self._reposition_nav.halt(bb)
        if new_status != Status.SUCCESS and self._phase not in ("SCAN",):
            self.rt.safe_abort_manip()


class ReactivePlaceNode(BTNode):
    """Non-blocking Place Controller with Z-Admittance Contact Release & Bumpless Retract."""

    def __init__(self, rt, label: str, prompt: str, name: Optional[str] = None):
        super().__init__(name or f"ReactivePlace_{label}")
        self.rt = rt
        self.label = label
        self.prompt = prompt
        self._phase = "SCAN"
        self._est: Optional[Object3DEstimate] = None
        self._reposition_nav: Optional[ReactiveNavigateNode] = None
        self._seg: Optional[BumplessCartesianSegment] = None
        self._jseg: Optional[BumplessJointSegment] = None
        self._force_mon = SustainedForceMonitor(dt=rt.dt, sustain_s=0.04)
        self._q_place = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._p_above = np.zeros(3, dtype=np.float64)
        self._p_down = np.zeros(3, dtype=np.float64)
        self._release_steps_left = 0
        self._descend_reason = ""
        self.last_reason = ""

    def initialise(self, bb: Blackboard) -> None:
        self._phase = "SCAN"
        self._est = None
        self._reposition_nav = None
        self._seg = None
        self._jseg = None
        self._force_mon.reset()
        self.last_reason = ""

    def _fail(self, bb: Blackboard, reason: str, code: str) -> Status:
        self.last_reason = reason
        self.rt.safe_abort_manip()
        bb.log(self.name, Status.FAILURE, reason, code)
        return Status.FAILURE

    def _step_cartesian_tick(
        self,
        gripper_des: float,
        compliance: Optional[str],
        force_stop_n: Optional[float],
        safety_force_limit_n: float,
    ) -> Tuple[str, str]:
        self.rt.enter_stance_mode()
        n_steps = max(1, int(round(TICK_DT_S / self.rt.dt)))
        for _ in range(n_steps):
            if self._seg.done:
                return "DONE", f"reached(ik_err={self.rt.arm.last_ik_err:.3f}m)"
            p_ref = self._seg.next_ref()
            arm_cmd = UnifiedArmCommand(
                mode="cartesian",
                ee_pos_world=p_ref,
                ee_quat_wxyz=self._seg.quat_wxyz,
                gripper_des=gripper_des,
                compliance=compliance,
            )
            if not self.rt.step_unified((0.0, 0.0, 0.0), arm_cmd):
                return "FAIL", "robot_fallen"
            self.rt.diag.max_ik_err_m = max(self.rt.diag.max_ik_err_m, float(self.rt.arm.last_ik_err))
            fn = float(np.linalg.norm(self.rt.arm.last_ee_force))
            self.rt.diag.max_ee_force_n = max(self.rt.diag.max_ee_force_n, fn)
            if force_stop_n is not None and fn >= force_stop_n:
                return "DONE", f"contact_stop({fn:.1f}N)"
            if force_stop_n is None:
                trig, fn_val = self._force_mon.update(fn, safety_force_limit_n)
                if trig:
                    return "FAIL", f"force_collision({fn_val:.1f}N)"
            if self._seg.done:
                return "DONE", f"reached(ik_err={self.rt.arm.last_ik_err:.3f}m)"
        return "RUNNING", ""

    def update(self, bb: Blackboard) -> Status:
        if self._phase == "SCAN":
            if not self.rt.holding_object:
                self.last_reason = "not_holding_object"
                bb.log(self.name, Status.FAILURE, self.last_reason, "NOT_HOLDING")
                return Status.FAILURE
            q_grip_now = float(self.rt.data.qpos[self.rt.arm.grip_qpos_idx])
            if q_grip_now >= self.rt.spec.gripper_empty_closed_thresh:
                self.rt.holding_object = False
                self.rt.clamp_torque_nm = 0.0
                self.rt.carried_est_mass_kg = 0.0
                self.last_reason = f"object_dropped_before_place(q_grip={q_grip_now:.3f})"
                bb.log(self.name, Status.FAILURE, self.last_reason, "OBJECT_DROPPED")
                return Status.FAILURE

            prior = self.rt.beliefs.get_target(self.label)
            has_head = mujoco.mj_name2id(self.rt.model, mujoco.mjtObj.mjOBJ_CAMERA, "head_cam") >= 0
            st, reason, est = self.rt.skill_scan_and_ground(
                self.label,
                self.prompt,
                mode="surface",
                arm_pose=(self.rt.Q_ARM_CARRY if has_head else self.rt.Q_ARM_LOOK_DOWN),
                pan_angles_rad=(0.0, 0.35, -0.35),
                expected_near_3d=prior.pos_map if prior is not None else None,
                look_at_3d=prior.pos_map if prior is not None else None,
                prefer_head_only=has_head,
            )
            if st != Status.SUCCESS or est is None:
                est = self.rt._estimate_from_scene_node(self.label, max_dist_m=1.15)
                if est is None:
                    self.last_reason = f"place_surface_ground_failed:{reason}"
                    bb.log(self.name, Status.FAILURE, self.last_reason, "TARGET_NOT_FOUND")
                    return Status.FAILURE
            self._est = est
            pose = self.rt.odom.get_pose(self.rt.data)
            in_ws, r_dist, bearing = check_arm_workspace(self.rt.spec, pose, est.centroid_3d)
            if in_ws:
                self._phase = "PLAN"
            else:
                self.rt.diag.workspace_repositions += 1
                pose_map = self.rt.get_map_pose()
                tgt_map = self.rt.emap.odom_point_to_map(est.centroid_3d)
                norm_map = self.rt.emap.odom_vec_to_map(est.surface_normal)
                ap = self.rt.planner.generate_approach_pose(
                    self.rt.emap, tgt_map, norm_map, pose_map,
                    object_radius_m=float(min(max(est.extents_3d[:2]), 0.10)),
                    docking_mode=True,
                )
                if ap is None:
                    self.last_reason = f"out_of_workspace(r={r_dist:.2f}m,b={bearing:.2f})_no_reposition"
                    bb.log(self.name, Status.FAILURE, self.last_reason, "TARGET_UNREACHABLE")
                    return Status.FAILURE
                self._reposition_nav = ReactiveNavigateNode(
                    self.rt,
                    (ap[0], ap[1]),
                    goal_yaw=ap[2],
                    timeout_s=15.0,
                    stop_condition=lambda p_m: (
                        (lambda res: (res[0], f"reposition_ik_ok(r={res[1]:.2f}m)"))(
                            check_arm_ik_reachable(self.rt.spec, self.rt.arm, self.rt.data.qpos, p_m, tgt_map, pose_odom=self.rt.odom.get_pose(self.rt.data))
                        )
                    ),
                    stop_ref_xy=(float(tgt_map[0]), float(tgt_map[1])),
                    align_turn_within_m=self.rt.spec.arm_base_in_torso[0] + self.rt.spec.arm_reach_max,
                    docking_mode=True,
                    name=f"RepositionPlace_{self.label}",
                )
                self._phase = "REPOSITION"
            return Status.RUNNING

        if self._phase == "REPOSITION":
            st = self._reposition_nav.tick(bb)
            if st == Status.RUNNING:
                return Status.RUNNING
            if st == Status.FAILURE:
                self.last_reason = f"workspace_reposition_failed:{self._reposition_nav.last_reason}"
                bb.log(self.name, Status.FAILURE, self.last_reason, "TARGET_UNREACHABLE")
                return Status.FAILURE
            prior = self.rt.beliefs.get_target(self.label)
            has_head = mujoco.mj_name2id(self.rt.model, mujoco.mjtObj.mjOBJ_CAMERA, "head_cam") >= 0
            st2, reason2, new_est = self.rt.skill_scan_and_ground(
                self.label,
                self.prompt,
                mode="surface",
                arm_pose=(self.rt.Q_ARM_CARRY if has_head else self.rt.Q_ARM_LOOK_DOWN),
                pan_angles_rad=(0.0, 0.35, -0.35),
                expected_near_3d=prior.pos_map if prior is not None else None,
                look_at_3d=prior.pos_map if prior is not None else None,
                prefer_head_only=has_head,
            )
            if st2 != Status.SUCCESS or new_est is None:
                new_est = self.rt._estimate_from_scene_node(self.label, max_dist_m=1.15)
                if new_est is None:
                    self.last_reason = f"reground_after_reposition_failed:{reason2}"
                    bb.log(self.name, Status.FAILURE, self.last_reason, "TARGET_NOT_FOUND")
                    return Status.FAILURE
            self._est = new_est
            self._phase = "PLAN"
            return Status.RUNNING

        if self._phase == "PLAN":
            self.rt.enter_stance_mode()
            pose = self.rt.odom.get_pose(self.rt.data)
            z_surf = self._est.support_z if not math.isnan(self._est.support_z) else float(self._est.centroid_3d[2])
            self._p_above = np.array([self._est.centroid_3d[0], self._est.centroid_3d[1], z_surf + 0.5 * self.rt.carried_est_height_m + 0.12])
            self._p_down = np.array([self._est.centroid_3d[0], self._est.centroid_3d[1], z_surf + 0.5 * self.rt.carried_est_height_m + 0.01])
            q_place, _, ik_err_place, _ = select_kinematic_approach_quat(
                self.rt.spec, self.rt.arm, self.rt.data.qpos, pose, self._p_down, p_secondary_w=self._p_above, wrist_roll_rad=math.pi * 0.5
            )
            if ik_err_place > 0.08:
                return self._fail(bb, f"place_ik_unreachable(err={ik_err_place:.3f}m)", "TARGET_UNREACHABLE")
            self._q_place = q_place
            p_cur, _ = self.rt.arm.kin.fk(self.rt.data.qpos)
            self._force_mon.reset()
            self.rt.mode_guard.reset_admittance()
            self._seg = BumplessCartesianSegment(p_cur, self._p_above, self._q_place, duration_s=0.95, dt=self.rt.dt)
            self._phase = "MOVE_ABOVE"
            return Status.RUNNING

        if self._phase == "MOVE_ABOVE":
            res, reason = self._step_cartesian_tick(0.0, None, None, 35.0)
            if res == "RUNNING":
                return Status.RUNNING
            if res == "FAIL":
                return self._fail(bb, f"place_above_failed:{reason}", "FORCE_COLLISION")
            p_cur, _ = self.rt.arm.kin.fk(self.rt.data.qpos)
            self._force_mon.reset()
            self.rt.mode_guard.reset_admittance()
            self._seg = BumplessCartesianSegment(p_cur, self._p_down, self._q_place, duration_s=0.90, dt=self.rt.dt)
            self._phase = "DESCEND"
            return Status.RUNNING

        if self._phase == "DESCEND":
            res, reason = self._step_cartesian_tick(0.0, "z_only", 6.5, 35.0)
            if res == "RUNNING":
                return Status.RUNNING
            if res == "FAIL":
                return self._fail(bb, f"place_descend_failed:{reason}", "FORCE_COLLISION")
            self._descend_reason = reason
            self.rt.holding_object = False
            self.rt.clamp_torque_nm = 0.0
            self.rt.carried_est_mass_kg = 0.0
            self.rt.arm.gripper_des = self.rt.spec.gripper_open_q
            self._release_steps_left = int(round(0.45 / self.rt.dt))
            self._phase = "RELEASE"
            return Status.RUNNING

        if self._phase == "RELEASE":
            q_hold = self.rt.arm.q_des.copy()
            n_steps = min(self._release_steps_left, max(1, int(round(TICK_DT_S / self.rt.dt))))
            for _ in range(n_steps):
                arm_cmd = UnifiedArmCommand(mode="joint", q_ref=q_hold, gripper_des=self.rt.spec.gripper_open_q, freeze_arm=True)
                if not self.rt.step_unified((0.0, 0.0, 0.0), arm_cmd):
                    return self._fail(bb, "fallen_during_release", "FALLEN")
                self._release_steps_left -= 1
            if self._release_steps_left > 0:
                return Status.RUNNING
            p_now, _ = self.rt.arm.kin.fk(self.rt.data.qpos)
            self._force_mon.reset()
            self.rt.mode_guard.reset_admittance()
            self._seg = BumplessCartesianSegment(p_now, p_now + np.array([0.0, 0.0, 0.14]), self._q_place, duration_s=0.55, dt=self.rt.dt)
            self._phase = "RETRACT_UP"
            return Status.RUNNING

        if self._phase == "RETRACT_UP":
            res, reason = self._step_cartesian_tick(self.rt.spec.gripper_open_q, None, None, 40.0)
            if res == "RUNNING":
                return Status.RUNNING
            q_cur = self.rt.data.qpos[self.rt.arm.kin.arm_qpos_idx].copy()
            self._jseg = BumplessJointSegment(q_cur, self.rt.Q_ARM_PERISCOPE, duration_s=0.55, dt=self.rt.dt)
            self._phase = "STOW"
            return Status.RUNNING

        if self._phase == "STOW":
            n_steps = max(1, int(round(TICK_DT_S / self.rt.dt)))
            for _ in range(n_steps):
                q_ref = self._jseg.next_ref()
                arm_cmd = UnifiedArmCommand(mode="joint", q_ref=q_ref, gripper_des=0.0)
                if not self.rt.step_unified((0.0, 0.0, 0.0), arm_cmd):
                    return self._fail(bb, "fallen_during_stow", "FALLEN")
                if self._jseg.done:
                    break
            if not self._jseg.done:
                return Status.RUNNING
            self.rt.exit_stance_mode()
            self.last_reason = f"placed({self._descend_reason})"
            print(f"  [PLACE t={self.rt.sim_time:.2f}s] SUCCESS ({self._descend_reason})", flush=True)
            bb.log(self.name, Status.SUCCESS, self.last_reason)
            return Status.SUCCESS

        return Status.FAILURE

    def terminate(self, bb: Blackboard, new_status: Status) -> None:
        if self._reposition_nav is not None:
            self._reposition_nav.halt(bb)
        if new_status != Status.SUCCESS and self._phase not in ("SCAN",):
            self.rt.safe_abort_manip()
