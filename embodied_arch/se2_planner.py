"""Layer 2: Footprint-Aware SE(2) Global + Local Motion Planner & Approach Pose Generator.

Zero magic inflation tuning and zero scene priors:
- Uses exact 3-circle oriented rectangular footprint of Go2 evaluated on the continuous ESDF.
- Global A* uses only the robot's physical half-width (r_c = 0.195 m) + smooth clearance potential,
  so narrow doorways are never falsely sealed by isotropic circular inflation.
- Local DWA rollout optimizer evaluates SE(2) trajectories (x, y, yaw) over (vx, vy, wz), aligning
  Go2's long axis with tight corridors and detecting physical stalls cleanly for BT recovery.
- Approach poses around objects/doors are sampled geometrically from ESDF + Z1 reach envelope.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .perception_map import ElevationESDFMap
from .robot_spec import Go2Z1Spec, RobotPose


def wrap_pi(a: float) -> float:
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


@dataclass
class LocalPlanResult:
    status: str  # "OK" | "REACHED" | "STALLED" | "NO_PATH"
    cmd: Tuple[float, float, float]
    min_clearance_m: float
    dist_to_goal_m: float
    global_path: List[Tuple[float, float]]


class SE2MotionPlanner:
    """Footprint-aware SE(2) planner (ESDF A* corridor + 3-circle DWA local controller)."""

    def __init__(self, spec: Optional[Go2Z1Spec] = None):
        self.spec = spec or Go2Z1Spec()
        self._last_cmd: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._progress_anchor: Optional[Tuple[float, float]] = None
        self._progress_yaw: Optional[float] = None
        self._progress_time: float = 0.0
        self._best_dist_goal: float = float("inf")
        self._best_dist_time: float = 0.0

    def reset_watchdog(self, pose: RobotPose, sim_time: float) -> None:
        self._last_cmd = (0.0, 0.0, 0.0)
        self._progress_anchor = (pose.x, pose.y)
        self._progress_yaw = pose.yaw
        self._progress_time = float(sim_time)
        self._best_dist_goal = float("inf")
        self._best_dist_time = float(sim_time)

    def compute_backup_recovery_cmd(
        self,
        emap: ElevationESDFMap,
        pose: RobotPose,
    ) -> Tuple[float, float, float]:
        """Short Sim2Real obstacle-escape velocity backing away & turning toward open ESDF."""
        gx, gy = emap.esdf_gradient(pose.x, pose.y)
        wz = 0.0
        if (gx * gx + gy * gy) > 0.04:
            open_yaw = math.atan2(gy, gx)
            yaw_err = wrap_pi(open_yaw - pose.yaw)
            # Keep yaw rate mild while reversing so RL quadruped locomotion stays laterally stable
            wz = float(np.clip(0.8 * yaw_err, -0.22, 0.22))
        return (-0.16, 0.0, wz)

    def _nearest_passable(
        self,
        esdf: np.ndarray,
        ix: int,
        iy: int,
        min_r: float,
        max_cells: int = 12,
    ) -> Tuple[int, int]:
        nx, ny = esdf.shape
        if esdf[ix, iy] >= min_r:
            return ix, iy
        best = (ix, iy)
        best_val = float(esdf[ix, iy])
        for r in range(1, max_cells + 1):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    if abs(dx) != r and abs(dy) != r:
                        continue
                    x, y = ix + dx, iy + dy
                    if 0 <= x < nx and 0 <= y < ny:
                        v = float(esdf[x, y])
                        if v >= min_r:
                            return (x, y)
                        if v > best_val:
                            best_val = v
                            best = (x, y)
        return best

    def plan_global_path(
        self,
        emap: ElevationESDFMap,
        start_xy: Tuple[float, float],
        goal_xy: Tuple[float, float],
    ) -> List[Tuple[float, float]]:
        """8-connected A* on exact ESDF using only physical robot half-width + soft clearance cost."""
        emap._ensure_covers(goal_xy[0], goal_xy[1], margin_m=0.8)
        esdf = emap.get_esdf()
        r_min = self.spec.footprint_circle_radius
        nx, ny = esdf.shape

        sx, sy = emap.world_to_grid(start_xy[0], start_xy[1])
        gx, gy = emap.world_to_grid(goal_xy[0], goal_xy[1])
        s = self._nearest_passable(esdf, sx, sy, r_min)
        g = self._nearest_passable(esdf, gx, gy, r_min)

        if s == g:
            return [goal_xy]

        open_heap: List[Tuple[float, float, Tuple[int, int]]] = []
        heapq.heappush(open_heap, (math.hypot(g[0] - s[0], g[1] - s[1]), 0.0, s))
        g_cost = {s: 0.0}
        came_from = {}
        neighbors = (
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142),
        )

        found = False
        while open_heap:
            _, cg, cur = heapq.heappop(open_heap)
            if cur == g:
                found = True
                break
            if cg > g_cost.get(cur, 1e18):
                continue
            cx, cy = cur
            for dx, dy, step_len in neighbors:
                nx_i, ny_i = cx + dx, cy + dy
                if not (0 <= nx_i < nx and 0 <= ny_i < ny):
                    continue
                clr = float(esdf[nx_i, ny_i])
                if clr < r_min and (nx_i, ny_i) != g:
                    continue
                # Smooth clearance cost keeps path naturally centered in corridors/doorways
                margin = max(clr - r_min, 0.02)
                pen = 0.35 / margin if margin < 0.35 else 0.0
                ng = cg + step_len + pen * 0.12
                nxt = (nx_i, ny_i)
                if ng < g_cost.get(nxt, 1e18):
                    g_cost[nxt] = ng
                    came_from[nxt] = cur
                    h = math.hypot(g[0] - nx_i, g[1] - ny_i)
                    heapq.heappush(open_heap, (ng + h, ng, nxt))

        if not found:
            return []

        cells = []
        cur = g
        while cur != s:
            cells.append(cur)
            cur = came_from[cur]
        cells.append(s)
        cells.reverse()

        # Subsample every ~0.24 m (3 cells) so local planner has dense corridor guidance without jaggedness
        pts = [emap.grid_to_world(ix, iy) for ix, iy in cells[1::3]]
        pts.append(goal_xy)
        return pts

    def _eval_clearance(self, emap: ElevationESDFMap, x: float, y: float, yaw: float, docking_mode: bool) -> float:
        if docking_mode and hasattr(emap, "exact_docking_clearance"):
            return float(emap.exact_docking_clearance(x, y, yaw))
        return float(emap.footprint_clearance(x, y, yaw))

    def generate_approach_pose(
        self,
        emap: ElevationESDFMap,
        target_pos_3d: np.ndarray,
        target_normal_3d: Optional[np.ndarray],
        robot_pose: RobotPose,
        object_radius_m: float = 0.05,
        docking_mode: bool = True,
    ) -> Optional[Tuple[float, float, float]]:
        """Sample collision-free, known-free SE(2) approach poses around a 3D target using exact docking clearance."""
        tx, ty = float(target_pos_3d[0]), float(target_pos_3d[1])
        # Comfortable base-to-target distance derived strictly within Go2Z1Spec reach envelope
        r_ideal = self.spec.arm_base_in_torso[0] + self.spec.arm_comfort_dist + (0.02 if docking_mode else float(object_radius_m))
        r_max = self.spec.arm_base_in_torso[0] + self.spec.arm_reach_max + 0.02
        radii = (
            min(r_max, r_ideal),
            max(0.50, r_ideal - 0.05),
            min(r_max, r_ideal + 0.05),
            min(r_max, r_ideal + 0.10),
            max(0.45, r_ideal - 0.10),
        )

        n_xy = None
        if target_normal_3d is not None:
            nh = np.array([float(target_normal_3d[0]), float(target_normal_3d[1])], dtype=np.float64)
            nn = float(np.linalg.norm(nh))
            if nn > 0.25:
                n_xy = nh / nn

        # Direction from target toward current robot pose (prefer approaching from robot's current side)
        to_rob_x = robot_pose.x - tx
        to_rob_y = robot_pose.y - ty
        to_rob_n = math.hypot(to_rob_x, to_rob_y)
        to_rob = (to_rob_x / to_rob_n, to_rob_y / to_rob_n) if to_rob_n > 0.15 else None

        min_clr_req = 0.015 if docking_mode else 0.03
        best_pose: Optional[Tuple[float, float, float]] = None
        best_score = 1e18

        for r in radii:
            for k in range(24):
                ang = 2.0 * math.pi * k / 24.0
                ux, uy = math.cos(ang), math.sin(ang)
                cx = tx + r * ux
                cy = ty + r * uy
                cyaw = math.atan2(ty - cy, tx - cx)  # face target directly
                clr = self._eval_clearance(emap, cx, cy, cyaw, docking_mode=docking_mode)
                if clr < min_clr_req:
                    continue
                dist_robot = math.hypot(cx - robot_pose.x, cy - robot_pose.y)
                # Strongly penalize unobserved blind-spot cells so the robot never gets lured
                # behind an unmapped table/counter when a known-free front pose exists.
                unknown_pen = 0.0 if emap.is_observed(cx, cy) else 3.0
                # Prefer standing on the robot's current side of the target
                side_pen = 0.0
                if to_rob is not None:
                    cos_side = ux * to_rob[0] + uy * to_rob[1]
                    side_pen = 0.8 * (1.0 - cos_side)
                # Prefer standing on the object's front/normal side if normal is known
                normal_pen = 0.0
                if n_xy is not None:
                    cos_align = ux * n_xy[0] + uy * n_xy[1]
                    normal_pen = 1.2 * (1.0 - cos_align)
                # In docking mode, do NOT artificially repel away from the table as long as collision-free!
                clr_pen = 0.0 if docking_mode else (0.25 / max(clr, 0.04))
                r_pen = 2.0 * abs(r - r_ideal)
                score = dist_robot + unknown_pen + side_pen + normal_pen + clr_pen + r_pen
                if score < best_score:
                    best_score = score
                    best_pose = (cx, cy, cyaw)

        return best_pose

    def project_goal_to_free(
        self,
        emap: ElevationESDFMap,
        goal_xy: Tuple[float, float],
        goal_yaw: Optional[float],
        robot_pose: RobotPose,
        min_clearance_m: float = 0.015,
        docking_mode: bool = False,
    ) -> Tuple[float, float]:
        """If map refinement / SLAM correction placed goal_xy inside an obstacle margin,
        project it to the nearest footprint-safe point toward the robot."""
        eval_yaw = goal_yaw if goal_yaw is not None else robot_pose.yaw
        if self._eval_clearance(emap, goal_xy[0], goal_xy[1], eval_yaw, docking_mode=docking_mode) >= min_clearance_m:
            return goal_xy
        best_xy = goal_xy
        best_score = 1e18
        for r in (0.08, 0.16, 0.26, 0.38, 0.52):
            for k in range(16):
                ang = 2.0 * math.pi * k / 16.0
                cx = goal_xy[0] + r * math.cos(ang)
                cy = goal_xy[1] + r * math.sin(ang)
                clr = self._eval_clearance(emap, cx, cy, eval_yaw, docking_mode=docking_mode)
                if clr < min_clearance_m:
                    continue
                d_robot = math.hypot(cx - robot_pose.x, cy - robot_pose.y)
                score = 2.5 * r + 0.35 * d_robot
                if score < best_score:
                    best_score = score
                    best_xy = (cx, cy)
            if best_score < 1e17:
                break
        return best_xy

    def compute_local_cmd(
        self,
        emap: ElevationESDFMap,
        pose: RobotPose,
        goal_xy: Tuple[float, float],
        goal_yaw: Optional[float],
        sim_time: float,
        global_path: Optional[List[Tuple[float, float]]] = None,
        pos_tol_m: float = 0.22,
        yaw_tol_rad: float = 0.18,
        stall_timeout_s: float = 4.5,
        allow_boundary_stop: bool = True,
        docking_mode: bool = False,
    ) -> LocalPlanResult:
        """Compute footprint-safe SE(2) velocity command (vx, vy, wz) via DWA rollout optimization."""
        dist_goal = math.hypot(goal_xy[0] - pose.x, goal_xy[1] - pose.y)
        clr_now = self._eval_clearance(emap, pose.x, pose.y, pose.yaw, docking_mode=docking_mode)

        # Arrival check (includes soft boundary arrival when flush against a target counter/table)
        near_boundary_arrived = allow_boundary_stop and (dist_goal <= pos_tol_m + 0.10) and (clr_now <= 0.03)
        if dist_goal <= pos_tol_m or near_boundary_arrived:
            if goal_yaw is None:
                return LocalPlanResult("REACHED", (0.0, 0.0, 0.0), clr_now, dist_goal, global_path or [])
            yaw_err = wrap_pi(goal_yaw - pose.yaw)
            if abs(yaw_err) <= yaw_tol_rad:
                return LocalPlanResult("REACHED", (0.0, 0.0, 0.0), clr_now, dist_goal, global_path or [])
            # Enforce minimum effective yaw rate above quadruped RL static-friction deadzone
            wz_mag = max(0.40, min(self.spec.max_wz, 1.4 * abs(yaw_err)))
            wz = wz_mag if yaw_err > 0.0 else -wz_mag
            return LocalPlanResult("OK", (0.0, 0.0, float(wz)), clr_now, dist_goal, global_path or [])

        # Anti-oscillation SE(2) progress watchdog: requires net goal-distance reduction
        # (oscillating in place without closing distance no longer resets the timer!)
        if self._progress_anchor is None or self._progress_yaw is None:
            self._progress_anchor = (pose.x, pose.y)
            self._progress_yaw = pose.yaw
            self._progress_time = float(sim_time)
            self._best_dist_goal = dist_goal
            self._best_dist_time = float(sim_time)
        else:
            dist_prog_thresh = 0.04 if dist_goal < 0.32 else 0.08
            if dist_goal < self._best_dist_goal - dist_prog_thresh:
                self._best_dist_goal = dist_goal
                self._best_dist_time = float(sim_time)
                if dist_goal < 0.32:
                    self._progress_time = float(sim_time)
            moved_xy = math.hypot(pose.x - self._progress_anchor[0], pose.y - self._progress_anchor[1])
            moved_yaw = abs(wrap_pi(pose.yaw - self._progress_yaw))
            if moved_xy > 0.14:
                self._progress_anchor = (pose.x, pose.y)
                self._progress_yaw = pose.yaw
                self._progress_time = float(sim_time)
            elif moved_yaw > 0.35 and abs(wrap_pi(math.atan2(goal_xy[1] - pose.y, goal_xy[0] - pose.x) - pose.yaw)) > 0.4:
                # Only allow large yaw rotation reset while turning toward an unaligned goal
                self._progress_yaw = pose.yaw
                self._progress_time = float(sim_time)
            elif (
                dist_goal <= pos_tol_m + 0.14
                and goal_yaw is not None
                and abs(wrap_pi(goal_yaw - pose.yaw)) < abs(wrap_pi(goal_yaw - self._progress_yaw)) - 0.12
            ):
                # Turning cleanly to align heading near the goal counts as net progress
                self._progress_yaw = pose.yaw
                self._progress_time = float(sim_time)
            elif (sim_time - self._progress_time) > stall_timeout_s or (sim_time - self._best_dist_time) > (stall_timeout_s * 1.8):
                return LocalPlanResult("STALLED", (0.0, 0.0, 0.0), clr_now, dist_goal, global_path or [])

        path = global_path if global_path else self.plan_global_path(emap, pose.xy, goal_xy)
        if not path:
            return LocalPlanResult("NO_PATH", (0.0, 0.0, 0.0), clr_now, dist_goal, [])

        # Choose local lookahead point along global path (~0.55 m ahead)
        target_pt = path[-1]
        for pt in path:
            if math.hypot(pt[0] - pose.x, pt[1] - pose.y) >= 0.55:
                target_pt = pt
                break

        des_heading = math.atan2(target_pt[1] - pose.y, target_pt[0] - pose.x)
        heading_err = wrap_pi(des_heading - pose.yaw)

        # Forward-first + in-place yaw candidates (in docking mode allow fine slow creep)
        vx_cands = (0.0, 0.10, 0.22, 0.34) if docking_mode else (0.0, 0.14, 0.28, 0.44)
        vy_cands = (0.0,)
        wz_cands = (-0.65, -0.40, -0.18, 0.0, 0.18, 0.40, 0.65)

        best_cmd = (0.0, 0.0, float(np.clip(1.2 * heading_err, -self.spec.max_wz, self.spec.max_wz)))
        best_cost = 1e18
        best_clr = clr_now
        found_safe = False
        escape_thresh = 0.005 if docking_mode else 0.02
        escape_mode = clr_now <= escape_thresh
        # Evaluate ESDF escape gradient at the most-constrained footprint circle (front/mid/rear)
        gx, gy = (0.0, 0.0)
        if escape_mode:
            c0, s0 = math.cos(pose.yaw), math.sin(pose.yaw)
            worst_xy = (pose.x, pose.y)
            worst_e = 1e9
            for bx in self.spec.footprint_circle_xs:
                wx = pose.x + c0 * bx
                wy = pose.y + s0 * bx
                e_val = emap.query_esdf(wx, wy)
                if e_val < worst_e:
                    worst_e = e_val
                    worst_xy = (wx, wy)
            gx, gy = emap.esdf_gradient(worst_xy[0], worst_xy[1])
        has_grad = (gx * gx + gy * gy) > 0.25
        open_yaw = math.atan2(gy, gx) if has_grad else des_heading

        horizon_s = 0.30 if docking_mode else 0.75
        n_steps = 4
        dt_sim = horizon_s / n_steps

        for vx in vx_cands:
            for vy in vy_cands:
                for wz in wz_cands:
                    if abs(vx) < 0.01 and abs(vy) < 0.01 and abs(wz) < 0.35:
                        # Skip tiny in-place yaw commands below quadruped static-friction deadzone
                        continue
                    x, y, yaw = pose.x, pose.y, pose.yaw
                    min_clr = 1e9
                    end_clr = clr_now
                    collided = False
                    for _ in range(n_steps):
                        c, s = math.cos(yaw), math.sin(yaw)
                        x += (c * vx - s * vy) * dt_sim
                        y += (s * vx + c * vy) * dt_sim
                        yaw = wrap_pi(yaw + wz * dt_sim)
                        clr = self._eval_clearance(emap, x, y, yaw, docking_mode=docking_mode)
                        end_clr = clr
                        if clr < min_clr:
                            min_clr = clr
                        hard_clr_floor = 0.008 if docking_mode else 0.0
                        if (not escape_mode) and clr < hard_clr_floor:
                            collided = True
                            break
                        if escape_mode and clr < clr_now - 0.025:
                            collided = True
                            break
                    if collided:
                        continue
                    if escape_mode:
                        # In escape mode, accept motions that either increase clearance OR
                        # rotate in place toward the open ESDF gradient so the robot can walk forward out.
                        turning_to_open = (
                            abs(vx) < 0.01
                            and abs(wrap_pi(open_yaw - yaw)) < abs(wrap_pi(open_yaw - pose.yaw)) - 0.05
                        )
                        if (end_clr <= clr_now + 0.004) and (not turning_to_open):
                            continue

                    found_safe = True
                    dist_to_target = math.hypot(target_pt[0] - x, target_pt[1] - y)
                    # Avoid atan2 +-pi singularity when rollout endpoint gets close to target_pt
                    ref_yaw = des_heading if dist_to_target < 0.25 else math.atan2(target_pt[1] - y, target_pt[0] - x)
                    h_err_end = abs(wrap_pi(ref_yaw - yaw))
                    open_err_end = abs(wrap_pi(open_yaw - yaw)) if escape_mode else 0.0
                    align_w = 1.1 if abs(heading_err) > 0.75 else 0.45
                    # Smooth, bounded clearance preference attenuated near the goal (prevents GNRON
                    # repulsive-wall deadlock when approaching a table/counter; hard clr < 0 still enforced).
                    goal_scale = 0.0 if docking_mode else min(1.0, dist_goal / 0.65)
                    clr_cost = (
                        (-6.0 * (end_clr - clr_now) + 1.4 * open_err_end)
                        if escape_mode
                        else (0.35 * goal_scale * max(0.0, 0.25 - min_clr) / 0.25)
                    )
                    smooth_pen = 0.12 * (
                        abs(vx - self._last_cmd[0]) + 0.5 * abs(wz - self._last_cmd[2])
                    )
                    cost = 2.6 * dist_to_target + align_w * h_err_end + clr_cost + smooth_pen
                    if cost < best_cost:
                        best_cost = cost
                        best_cmd = (vx, vy, wz)
                        best_clr = min_clr

        if not found_safe:
            # Emergency safe recovery (no strafe/reverse):
            # If already facing roughly toward open ESDF gradient and front is clear, walk slowly forward out;
            # otherwise rotate in place toward open_yaw.
            err_yaw = wrap_pi(open_yaw - pose.yaw)
            c0, s0 = math.cos(pose.yaw), math.sin(pose.yaw)
            front_clr = emap.query_esdf(pose.x + c0 * 0.28, pose.y + s0 * 0.28) - self.spec.footprint_circle_radius
            if abs(err_yaw) < 0.65 and front_clr > 0.0:
                best_cmd = (0.20, 0.0, float(np.clip(1.0 * err_yaw, -0.45, 0.45)))
            else:
                best_wz = float(np.clip(1.0 * err_yaw, -0.50, 0.50))
                if abs(best_wz) < 0.18:
                    best_wz = 0.30 if err_yaw >= 0.0 else -0.30
                best_cmd = (0.0, 0.0, best_wz)
            best_clr = clr_now

        self._last_cmd = best_cmd
        return LocalPlanResult("OK", best_cmd, float(best_clr), dist_goal, path)
