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
        self._started_holding = False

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
        self._started_holding = bool(self.rt.holding_object)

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
            if self._started_holding and not self.rt.holding_object:
                self.rt.settle(0.18)
                self.last_reason = "object_dropped_during_nav"
                bb.log(self.name, Status.FAILURE, self.last_reason, "OBJECT_DROPPED")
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
            # Mid-range visual refinement updates BeliefStore (and runs depth-frustum carving!)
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
            # If mid-range depth carving proved the old object location is now empty, abort approach early!
            if self.rt.beliefs.get_target(self.label) is None:
                self.last_reason = f"target_carved_empty_during_approach({self.label})"
                bb.log(self.name, Status.FAILURE, self.last_reason, "TARGET_MOVED_OR_MISSING")
                return Status.FAILURE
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
        self.rt.clear_grasp_state(dropped=False)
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
                # NEVER blindly grasp empty air using stale memory!
                # First check if depth-frustum carving already invalidated the belief; if not,
                # verify physically in current depth image that solid geometry actually exists there.
                active_b = self.rt.beliefs.get_target(self.label)
                est_cand = self.rt._estimate_from_scene_node(self.label, max_dist_m=1.10) if active_b is not None else None
                if est_cand is not None:
                    cam_chk = "wrist_cam" if mujoco.mj_name2id(self.rt.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam") >= 0 else "head_cam"
                    _, d_chk = self.rt.perception.capture(self.rt.data, cam_chk)
                    present = self.rt.beliefs.check_target_physically_present_in_depth(
                        self.rt.model, self.rt.data, cam_chk, d_chk, est_cand.centroid_3d, est_cand.extents_3d
                    )
                    if present is False:
                        self.rt.beliefs.mark_stale(self.label)
                        est_cand = None
                est = est_cand
                if est is None:
                    self.last_reason = f"closeup_ground_failed_empty:{reason}"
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
                active_b2 = self.rt.beliefs.get_target(self.label)
                new_est = self.rt._estimate_from_scene_node(self.label, max_dist_m=1.15) if active_b2 is not None else None
                if new_est is not None:
                    cam_chk = "wrist_cam" if mujoco.mj_name2id(self.rt.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam") >= 0 else "head_cam"
                    _, d_chk = self.rt.perception.capture(self.rt.data, cam_chk)
                    if self.rt.beliefs.check_target_physically_present_in_depth(
                        self.rt.model, self.rt.data, cam_chk, d_chk, new_est.centroid_3d, new_est.extents_3d
                    ) is False:
                        self.rt.beliefs.mark_stale(self.label)
                        new_est = None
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
            pre_lift_z = max(float(p_cur[2]), float(self._p_pre[2]) + 0.05)
            # Also clear any tall thin-legged table overhang recorded by RGB-D depth fusion
            if hasattr(self.rt.emap, "query_overhang_z"):
                pre_map = self.rt.emap.odom_point_to_map(self._p_pre)
                ov_z = self.rt.emap.query_overhang_z(float(pre_map[0]), float(pre_map[1]), radius_m=0.16)
                if not math.isnan(ov_z):
                    pre_lift_z = max(pre_lift_z, float(ov_z) + 0.10)
            p_above[2] = pre_lift_z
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
            # Close-range zero-VLM eye-in-hand RGB-D refinement with multi-cluster color disambiguation!
            if mujoco.mj_name2id(self.rt.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam") >= 0:
                rgb_ref, depth = self.rt.perception.capture(self.rt.data, "wrist_cam")
                self.rt.emap.fuse_rgbd_depth(self.rt.data, "wrist_cam", depth, self.rt.odom.get_pose(self.rt.data))
                prior_b = self.rt.beliefs.get_target(self.label, allow_stale=True)
                exp_col = prior_b.color_rgb if (prior_b is not None and prior_b.color_rgb is not None) else self._est.color_rgb
                refined = self.rt.geom_est.refine_from_closeup_depth(
                    self.rt.data,
                    "wrist_cam",
                    depth,
                    self._est.centroid_3d,
                    self._est.support_z,
                    rgb=rgb_ref,
                    expected_color_rgb=exp_col,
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
                            color_rgb=refined.color_rgb,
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
            # Online proprioceptive payload estimation & post-lift slip stability check (zero vision/LLM)
            est_mass, q_grip_post = self.rt.estimate_payload_mass_proprioceptive(sample_s=0.16)
            post_slip = max(0.0, q_grip_post - q_grip)
            if (
                q_grip_post >= self.rt.spec.gripper_empty_closed_thresh
                or post_slip > 0.12
                or (q_grip_post > -0.45 and post_slip > 0.04)
            ):
                return self._fail(
                    bb,
                    f"grasp_unstable_slip(q0={q_grip:.3f},q1={q_grip_post:.3f},slip={post_slip:.3f}rad)",
                    "GRASP_MISSED",
                )
            self.rt.register_confirmed_grasp(q_grip_post, est_mass, label=self.label)
            q_cur = self.rt.data.qpos[self.rt.arm.kin.arm_qpos_idx].copy()
            self._jseg = BumplessJointSegment(q_cur, self.rt.Q_ARM_CARRY, duration_s=0.80, dt=self.rt.dt)
            self._last_verify = (q_grip_post, f_norm)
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
            q_carry = self.rt.reanchor_grip_reference()
            if (not self.rt.holding_object) or (q_carry >= self.rt.spec.gripper_empty_closed_thresh):
                return self._fail(bb, f"dropped_during_carry_tuck(q_grip={q_carry:.3f})", "GRASP_MISSED")
            self.rt.exit_stance_mode()
            _, f_norm = self._last_verify
            self.last_reason = (
                f"picked(q_grip={q_carry:.3f},f={f_norm:.2f}N,"
                f"m={self.rt.carried_est_mass_kg:.2f}kg,tau={self.rt.clamp_torque_nm:.1f}Nm)"
            )
            print(
                f"  [PICK t={self.rt.sim_time:.2f}s] SUCCESS q_grip={q_carry:.3f} f={f_norm:.2f}N "
                f"est_mass={self.rt.carried_est_mass_kg:.2f}kg clamp={self.rt.clamp_torque_nm:.1f}Nm",
                flush=True,
            )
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
                self.rt.clear_grasp_state(dropped=True)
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
                active_b2 = self.rt.beliefs.get_target(self.label)
                new_est = self.rt._estimate_from_scene_node(self.label, max_dist_m=1.15) if active_b2 is not None else None
                if new_est is not None:
                    cam_chk = "wrist_cam" if mujoco.mj_name2id(self.rt.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam") >= 0 else "head_cam"
                    _, d_chk = self.rt.perception.capture(self.rt.data, cam_chk)
                    if self.rt.beliefs.check_target_physically_present_in_depth(
                        self.rt.model, self.rt.data, cam_chk, d_chk, new_est.centroid_3d, new_est.extents_3d
                    ) is False:
                        self.rt.beliefs.mark_stale(self.label)
                        new_est = None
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
            above_z = z_surf + 0.5 * self.rt.carried_est_height_m + 0.12
            if hasattr(self.rt.emap, "query_overhang_z"):
                dst_map = self.rt.emap.odom_point_to_map(self._est.centroid_3d)
                ov_z = self.rt.emap.query_overhang_z(float(dst_map[0]), float(dst_map[1]), radius_m=0.20)
                if not math.isnan(ov_z):
                    above_z = max(above_z, float(ov_z) + 0.5 * self.rt.carried_est_height_m + 0.10)
            self._p_above = np.array([self._est.centroid_3d[0], self._est.centroid_3d[1], above_z])
            self._p_down = np.array([self._est.centroid_3d[0], self._est.centroid_3d[1], z_surf + 0.5 * self.rt.carried_est_height_m + 0.01])
            place_roll = float(self.rt.Q_ARM_CARRY[5])
            q_place, _, ik_err_place, _ = select_kinematic_approach_quat(
                self.rt.spec, self.rt.arm, self.rt.data.qpos, pose, self._p_down, p_secondary_w=self._p_above, wrist_roll_rad=place_roll
            )
            if ik_err_place > 0.08:
                return self._fail(bb, f"place_ik_unreachable(err={ik_err_place:.3f}m)", "TARGET_UNREACHABLE")
            self._q_place = q_place
            self._place_roll = place_roll
            ap_xy = np.array([self._p_down[0] - pose.x, self._p_down[1] - pose.y], dtype=np.float64)
            ap_n = float(np.linalg.norm(ap_xy))
            self._place_back_dir = (
                np.array([-ap_xy[0] / ap_n, -ap_xy[1] / ap_n, 0.0], dtype=np.float64)
                if ap_n > 1e-4
                else np.array([-math.cos(pose.yaw), -math.sin(pose.yaw), 0.0], dtype=np.float64)
            )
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
            self.rt.clear_grasp_state(dropped=False)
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
            # When placing with cradle roll (~0 rad, fixed jaw underneath), slide back horizontally
            # out from beneath the parcel instead of lifting straight up; otherwise lift straight up.
            if abs(getattr(self, "_place_roll", 0.0)) < 0.3:
                p_ret = p_now + getattr(self, "_place_back_dir", np.array([-1.0, 0.0, 0.0])) * 0.14 + np.array([0.0, 0.0, 0.03])
            else:
                p_ret = p_now + np.array([0.0, 0.0, 0.14])
            self._seg = BumplessCartesianSegment(p_now, p_ret, self._q_place, duration_s=0.55, dt=self.rt.dt)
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


class ReactivePushDoorNode(BTNode):
    """Non-blocking Whole-Body Loco-Manipulation Push-Door Controller (0.10 s/tick).

    Replaces the legacy blocking ``skill_push_door`` loop with a 5-phase reactive controller:
    INIT -> APPROACH (docking standoff facing door) -> ENGAGE_PREP -> ENGAGE_CONTACT
    (intentional force-stop touch at 6.5 N with 55 N safety ceiling) -> WHOLE_BODY_PUSH
    (coupled RL forward gait + compliant arm bumper with LiDAR/plane-crossing feedback and
    automatic hinge-side lateral shift on stall) -> TRAVERSE_RETRACT (bumpless arm stow).
    """

    def __init__(
        self,
        rt,
        label: str,
        prompt: str,
        name: Optional[str] = None,
    ):
        super().__init__(name or f"ReactivePushDoor_{label}")
        self.rt = rt
        self.label = label
        self.prompt = prompt
        self._phase = "INIT"
        self._nav: Optional[ReactiveNavigateNode] = None
        self._seg: Optional[BumplessCartesianSegment] = None
        self._jseg: Optional[BumplessJointSegment] = None
        self._force_mon = SustainedForceMonitor(dt=rt.dt, sustain_s=0.05)
        self._door_pos_map = np.zeros(3, dtype=np.float64)
        self._push_dir_map = np.array([1.0, 0.0], dtype=np.float64)
        self._push_dir_odom = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        self._goal_yaw = 0.0
        self._d_before = -1.0
        self._q_push_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._p_contact = np.zeros(3, dtype=np.float64)
        self._q_arm_push = np.zeros(6, dtype=np.float64)
        self._q_arm_push_ext = np.zeros(6, dtype=np.float64)
        self._push_t0 = 0.0
        self._crossed_start = -1.0
        self._push_progress_hist = []
        self._lateral_offsets = (0.0, -0.14, 0.14)
        self._lateral_idx = 0
        self._attempts_started = 0
        self.last_reason = ""

    def initialise(self, bb: Blackboard) -> None:
        self._phase = "INIT"
        self._nav = None
        self._seg = None
        self._jseg = None
        self._force_mon.reset()
        self._push_progress_hist = []
        # On BT RetryWithRecovery retry, rotate lateral offset instead of repeating the same hinge-side point
        self._lateral_idx = self._attempts_started % len(self._lateral_offsets)
        self._attempts_started += 1
        self.last_reason = ""

    def _fail(self, bb: Blackboard, reason: str, code: str) -> Status:
        self.last_reason = reason
        self.rt.safe_abort_manip()
        bb.log(self.name, Status.FAILURE, reason, code)
        return Status.FAILURE

    def _start_approach_for_offset(self, lat_offset_m: float) -> bool:
        pose_map = self.rt.get_map_pose()
        lat_vec = np.array([-self._push_dir_map[1], self._push_dir_map[0]], dtype=np.float64)
        push_xy = self._door_pos_map[:2] + lat_vec * float(lat_offset_m)
        standoff = 0.56
        goal_xy = (
            float(push_xy[0] - self._push_dir_map[0] * standoff),
            float(push_xy[1] - self._push_dir_map[1] * standoff),
        )
        goal_yaw = float(math.atan2(self._push_dir_map[1], self._push_dir_map[0]))
        self._goal_yaw = goal_yaw

        p_dir = self._push_dir_map.copy()

        def _door_ready(p: RobotPose) -> Tuple[bool, str]:
            rel = np.array([push_xy[0] - p.x, push_xy[1] - p.y], dtype=np.float64)
            d_plane = float(np.dot(rel, p_dir))
            lat_err = abs(float(np.dot(rel, lat_vec)))
            yerr = abs(wrap_pi(goal_yaw - p.yaw))
            clr = self.rt.emap.exact_docking_clearance(p.x, p.y, p.yaw)
            if 0.44 <= d_plane <= 0.66 and lat_err <= 0.24 and yerr <= 0.24 and clr >= 0.005:
                return True, f"door_aligned(d={d_plane:.2f}m,lat={lat_err:.2f}m)"
            return False, ""

        self._nav = ReactiveNavigateNode(
            self.rt,
            goal_xy,
            goal_yaw=goal_yaw,
            timeout_s=18.0,
            stop_condition=_door_ready,
            stop_ref_xy=(float(push_xy[0]), float(push_xy[1])),
            align_turn_within_m=0.85,
            docking_mode=True,
            name=f"DoorApproach_{self.label}",
        )
        self._phase = "APPROACH"
        return True

    def _step_cartesian_tick(
        self,
        gripper_des: float,
        compliance: Optional[str],
        force_stop_n: Optional[float],
        safety_force_limit_n: float,
    ) -> Tuple[str, str]:
        n_steps = max(1, int(round(TICK_DT_S / self.rt.dt)))
        for _ in range(n_steps):
            p_ref = self._seg.next_ref()
            arm_cmd = UnifiedArmCommand(
                mode="cartesian",
                ee_pos_world=p_ref,
                ee_quat_wxyz=self._seg.quat_wxyz,
                gripper_des=gripper_des,
                compliance=compliance,
            )
            if not self.rt.step_unified((0.0, 0.0, 0.0), arm_cmd):
                return "FAIL", "fallen"
            fn = float(np.linalg.norm(self.rt.arm.last_ee_force))
            if force_stop_n is not None and fn >= force_stop_n:
                return "DONE", f"contact_engaged({fn:.1f}N)"
            trig, fn_val = self._force_mon.update(fn, safety_force_limit_n)
            if trig:
                return "FAIL", f"force_collision({fn_val:.1f}N)"
            if self._seg.done:
                return "DONE", f"reached(ik_err={self.rt.arm.last_ik_err:.3f}m)"
        return "RUNNING", ""

    def update(self, bb: Blackboard) -> Status:
        if self._phase == "INIT":
            belief = self.rt.beliefs.get_target(self.label)
            if belief is None:
                q_mid = np.array([0.0, 0.80, -0.85, 0.35, 0.0, 0.0], dtype=np.float64)
                st, reason, est = self.rt.skill_scan_and_ground(
                    self.label, self.prompt, mode="door", arm_pose=q_mid, pan_angles_rad=(0.0, 0.35, -0.35)
                )
                if st != Status.SUCCESS or est is None:
                    return self._fail(bb, f"door_ground_failed:{reason}", "TARGET_NOT_FOUND")
                belief = self.rt.beliefs.get_target(self.label)
            if belief is None:
                return self._fail(bb, f"door_belief_missing({self.label})", "TARGET_NOT_FOUND")

            pose_map = self.rt.get_map_pose()
            self._door_pos_map = belief.pos_map.copy()
            to_door = self._door_pos_map[:2] - np.array([pose_map.x, pose_map.y], dtype=np.float64)
            nrm_xy = -np.array([belief.normal_map[0], belief.normal_map[1]], dtype=np.float64)
            nn = float(np.linalg.norm(nrm_xy))
            if nn > 0.25:
                push_xy = nrm_xy / nn
                if float(np.dot(push_xy, to_door)) < 0.0:
                    push_xy = -push_xy
            else:
                td_n = float(np.linalg.norm(to_door))
                push_xy = (to_door / td_n) if td_n > 1e-4 else np.array([math.cos(pose_map.yaw), math.sin(pose_map.yaw)])
            self._push_dir_map = push_xy
            self._start_approach_for_offset(self._lateral_offsets[self._lateral_idx])
            return Status.RUNNING

        if self._phase == "APPROACH":
            st = self._nav.tick(bb)
            if st == Status.RUNNING:
                return Status.RUNNING
            if st == Status.FAILURE:
                # Even if exact docking stalled slightly off-center, allow engage if facing door & close
                pose_map = self.rt.get_map_pose()
                d_plane = float(np.dot(self._door_pos_map[:2] - np.array([pose_map.x, pose_map.y]), self._push_dir_map))
                yerr = abs(wrap_pi(self._goal_yaw - pose_map.yaw))
                if not (0.36 <= d_plane <= 0.78 and yerr <= 0.38):
                    return self._fail(bb, f"door_approach_failed:{self._nav.last_reason}", "APPROACH_UNMET")

            # Transition to StanceQPWBC and measure live door panel distance directly ahead via onboard LiDAR
            self.rt.enter_stance_mode()
            pose_odom = self.rt.odom.get_pose(self.rt.data)
            push_odom_3 = self.rt.emap.map_vec_to_odom(np.array([self._push_dir_map[0], self._push_dir_map[1], 0.0]))
            push_odom_3[2] = 0.0
            pn = float(np.linalg.norm(push_odom_3))
            if pn < 1e-4:
                push_odom_3 = np.array([math.cos(pose_odom.yaw), math.sin(pose_odom.yaw), 0.0], dtype=np.float64)
            else:
                push_odom_3 /= pn
            self._push_dir_odom = push_odom_3

            ray_origin = np.array([pose_odom.x, pose_odom.y, pose_odom.z + 0.08], dtype=np.float64)
            self._d_before, _ = self.rt.emap._raycast_excluding_robot(
                self.rt.data, ray_origin, self._push_dir_odom, max_range=3.0
            )
            door_odom = self.rt.emap.map_point_to_odom(self._door_pos_map)
            z_push = float(np.clip(door_odom[2], pose_odom.z + 0.08, pose_odom.z + 0.22))

            # Shoulder position in odom frame for strict physical reach clamping (zero hardcoding)
            cy, sy = math.cos(pose_odom.yaw), math.sin(pose_odom.yaw)
            ax, ay, az = self.rt.spec.arm_base_in_torso
            sh_odom = np.array([pose_odom.x + cy * ax - sy * ay, pose_odom.y + sy * ax + cy * ay, pose_odom.z + az])

            if 0.34 <= self._d_before <= 0.92:
                p_surf = np.array(
                    [pose_odom.x + self._push_dir_odom[0] * self._d_before, pose_odom.y + self._push_dir_odom[1] * self._d_before, z_push],
                    dtype=np.float64,
                )
            else:
                p_surf = np.array([door_odom[0], door_odom[1], z_push], dtype=np.float64)

            def _clamp_to_reach(p_w: np.ndarray, max_r: float) -> np.ndarray:
                v = p_w - sh_odom
                n = float(np.linalg.norm(v))
                if n > max_r and n > 1e-6:
                    return sh_odom + v * (max_r / n)
                return p_w

            max_reach = self.rt.spec.arm_reach_max - 0.03
            p_pre = _clamp_to_reach(p_surf - self._push_dir_odom * 0.14, max_reach - 0.06)
            self._p_contact = _clamp_to_reach(p_surf + self._push_dir_odom * 0.14, max_reach)
            self._q_push_quat = build_approach_quat(self._push_dir_odom[:2], wrist_roll_rad=0.0, pitch_down_rad=0.0)

            p_cur, _ = self.rt.arm.kin.fk(self.rt.data.qpos)
            self._force_mon.reset()
            self.rt.mode_guard.reset_admittance()
            self._seg = BumplessCartesianSegment(p_cur, p_pre, self._q_push_quat, duration_s=0.65, dt=self.rt.dt)
            self._phase = "ENGAGE_PREP"
            return Status.RUNNING

        if self._phase == "ENGAGE_PREP":
            res, reason = self._step_cartesian_tick(-0.1, None, None, 45.0)
            if res == "RUNNING":
                return Status.RUNNING
            if res == "FAIL":
                return self._fail(bb, f"door_pre_failed:{reason}", "FORCE_COLLISION")
            p_cur, _ = self.rt.arm.kin.fk(self.rt.data.qpos)
            self._force_mon.reset()
            self.rt.mode_guard.reset_admittance()
            self._seg = BumplessCartesianSegment(p_cur, self._p_contact, self._q_push_quat, duration_s=0.75, dt=self.rt.dt)
            self._phase = "ENGAGE_CONTACT"
            return Status.RUNNING

        if self._phase == "ENGAGE_CONTACT":
            # Intentional contact engage: stop cleanly at 6.5 N touch, allow up to 55 N spring-door preload
            res, reason = self._step_cartesian_tick(-0.1, "normal", 6.5, 55.0)
            if res == "RUNNING":
                return Status.RUNNING
            if res == "FAIL":
                return self._fail(bb, f"door_contact_failed:{reason}", "FORCE_COLLISION")

            # Latch contact posture AND solve extended forward push target (~0.68 m ahead of base_link,
            # well ahead of the Go2 nose so the arm swings the door leaf past 60 deg before the torso enters!)
            self._q_arm_push = self.rt.data.qpos[self.rt.arm.kin.arm_qpos_idx].copy()
            pose_odom = self.rt.odom.get_pose(self.rt.data)
            p_ee_now, _ = self.rt.arm.kin.fk(self.rt.data.qpos)
            p_ext_w = np.array(
                [
                    pose_odom.x + self._push_dir_odom[0] * (self.rt.spec.arm_base_in_torso[0] + self.rt.spec.arm_reach_max - 0.06),
                    pose_odom.y + self._push_dir_odom[1] * (self.rt.spec.arm_base_in_torso[0] + self.rt.spec.arm_reach_max - 0.06),
                    float(np.clip(p_ee_now[2], pose_odom.z + 0.10, pose_odom.z + 0.22)),
                ],
                dtype=np.float64,
            )
            q_ext, _ = self.rt.arm.kin.ik(
                self.rt.data.qpos, p_ext_w, target_quat_wxyz=self._q_push_quat, q_init=self._q_arm_push, n_iters=25
            )
            self._q_arm_push_ext = q_ext.copy()
            self.rt.exit_stance_mode()
            self._push_t0 = self.rt.sim_time
            pose_map = self.rt.get_map_pose()
            self._crossed_start = float(
                np.dot(np.array([pose_map.x, pose_map.y]) - self._door_pos_map[:2], self._push_dir_map)
            )
            self._push_progress_hist = [(self._push_t0, self._crossed_start)]
            print(
                f"  [DOOR t={self.rt.sim_time:.2f}s] engaged ({reason}), starting whole-body push "
                f"(d_before={self._d_before:.2f}m, lat_off={self._lateral_offsets[self._lateral_idx]:+.2f}m)",
                flush=True,
            )
            self._phase = "WHOLE_BODY_PUSH"
            return Status.RUNNING

        if self._phase == "WHOLE_BODY_PUSH":
            n_steps = max(1, int(round(TICK_DT_S / self.rt.dt)))
            pose_map = self.rt.get_map_pose()
            yerr = wrap_pi(self._goal_yaw - pose_map.yaw)
            cmd = (0.42, 0.0, float(np.clip(1.3 * yerr, -0.35, 0.35)))
            elapsed = self.rt.sim_time - self._push_t0
            # Concurrently extend arm forward over first 1.5 s while base walks forward (coupled stroke!)
            a_ext = min(1.0, max(0.0, elapsed / 1.5))
            a_smooth = 0.5 - 0.5 * math.cos(math.pi * a_ext)
            q_arm_ref = (1.0 - a_smooth) * self._q_arm_push + a_smooth * self._q_arm_push_ext
            arm_cmd = UnifiedArmCommand(mode="joint", q_ref=q_arm_ref, gripper_des=-0.1)
            for _ in range(n_steps):
                if not self.rt.step_unified(cmd, arm_cmd):
                    return self._fail(bb, "fallen_during_door_push", "FALLEN")

            elapsed = self.rt.sim_time - self._push_t0
            pose_map = self.rt.get_map_pose()
            pose_odom = self.rt.odom.get_pose(self.rt.data)
            crossed_m = float(
                np.dot(np.array([pose_map.x, pose_map.y]) - self._door_pos_map[:2], self._push_dir_map)
            )
            self._push_progress_hist.append((self.rt.sim_time, crossed_m))
            d_front, _ = self.rt.emap._raycast_excluding_robot(
                self.rt.data,
                np.array([pose_odom.x, pose_odom.y, pose_odom.z + 0.08], dtype=np.float64),
                self._push_dir_odom,
                max_range=3.0,
            )
            door_opened_ahead = (d_front < 0.0) or (d_front > 1.30) or (self._d_before > 0.0 and (d_front - self._d_before) > 0.40)
            door_opening_actively = (self._d_before > 0.0 and d_front > self._d_before + 0.14)

            # Done pushing once chassis is past the doorway plane or clear opening achieved
            if crossed_m > 0.25 or (elapsed >= 2.0 and crossed_m > 0.0 and door_opened_ahead) or elapsed >= 5.2:
                q_cur = self.rt.data.qpos[self.rt.arm.kin.arm_qpos_idx].copy()
                self._jseg = BumplessJointSegment(q_cur, self.rt.Q_ARM_PERISCOPE, duration_s=0.80, dt=self.rt.dt)
                self._phase = "TRAVERSE_RETRACT"
                return Status.RUNNING

            # Windowed stall / hinge-side jam detection: if forward progress over the last 1.2 s < 0.05 m
            # while still behind the closed doorway plane and door isn't actively opening, shift laterally!
            recent_prog = 999.0
            for t_prev, c_prev in self._push_progress_hist:
                if (self.rt.sim_time - t_prev) <= 1.25:
                    recent_prog = crossed_m - c_prev
                    break
            if elapsed >= 2.1 and recent_prog < 0.05 and crossed_m < -0.10 and not door_opened_ahead and not door_opening_actively:
                self.rt.safe_abort_manip()
                self._lateral_idx += 1
                if self._lateral_idx < len(self._lateral_offsets):
                    print(
                        f"  [DOOR t={self.rt.sim_time:.2f}s] push stalled (crossed={crossed_m:.2f}m, 1s_prog={recent_prog:.2f}m), "
                        f"re-approaching with lateral offset {self._lateral_offsets[self._lateral_idx]:+.2f}m",
                        flush=True,
                    )
                    self.rt.skill_backup_escape(duration_s=0.7)
                    self._start_approach_for_offset(self._lateral_offsets[self._lateral_idx])
                    return Status.RUNNING
                return self._fail(
                    bb,
                    f"door_push_stalled(crossed={crossed_m:.2f}m,d_front={d_front:.2f}m)",
                    "APPROACH_STALLED",
                )
            return Status.RUNNING

        if self._phase == "TRAVERSE_RETRACT":
            n_steps = max(1, int(round(TICK_DT_S / self.rt.dt)))
            pose_map = self.rt.get_map_pose()
            yerr = wrap_pi(self._goal_yaw - pose_map.yaw)
            cmd = (0.24, 0.0, float(np.clip(1.2 * yerr, -0.30, 0.30)))
            for _ in range(n_steps):
                q_ref = self._jseg.next_ref()
                arm_cmd = UnifiedArmCommand(mode="joint", q_ref=q_ref, gripper_des=0.0)
                if not self.rt.step_unified(cmd, arm_cmd):
                    return self._fail(bb, "fallen_during_door_retract", "FALLEN")
                if self._jseg.done:
                    break
            if not self._jseg.done:
                return Status.RUNNING

            self.rt.settle(0.25)
            pose_after = self.rt.odom.get_pose(self.rt.data)
            pose_after_map = self.rt.emap.update_from_sensors(self.rt.data, pose_after)
            d_after, _ = self.rt.emap._raycast_excluding_robot(
                self.rt.data,
                np.array([pose_after.x, pose_after.y, pose_after.z + 0.08], dtype=np.float64),
                self._push_dir_odom,
                max_range=3.0,
            )
            crossed_m = float(
                np.dot(np.array([pose_after_map.x, pose_after_map.y]) - self._door_pos_map[:2], self._push_dir_map)
            )
            cleared = (
                (crossed_m > 0.05)
                or (d_after < 0.0)
                or (self._d_before > 0.0 and (d_after - self._d_before) > 0.35)
                or (d_after > 1.2)
            )
            if not cleared:
                return self._fail(
                    bb,
                    f"door_still_blocked(d_before={self._d_before:.2f},d_after={d_after:.2f},crossed={crossed_m:.2f}m)",
                    "DOOR_BLOCKED",
                )
            self.last_reason = f"door_opened(d_before={self._d_before:.2f},d_after={d_after:.2f},crossed={crossed_m:.2f}m)"
            print(f"  [DOOR t={self.rt.sim_time:.2f}s] SUCCESS {self.last_reason}", flush=True)
            bb.log(self.name, Status.SUCCESS, self.last_reason)
            return Status.SUCCESS

        return Status.FAILURE

    def terminate(self, bb: Blackboard, new_status: Status) -> None:
        if self._nav is not None:
            self._nav.halt(bb)
        if new_status != Status.SUCCESS and self._phase not in ("INIT", "APPROACH"):
            self.rt.safe_abort_manip()
