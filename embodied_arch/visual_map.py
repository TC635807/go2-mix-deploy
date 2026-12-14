"""Layer 2 & 3 of the 3-Layer Unified World Map: Visual Visibility Coverage & Keyframe Memory.

Anchored to the exact same SLAM map coordinate frame as ``ElevationESDFMap`` and
``BeliefStore`` (zero competing SLAM systems). Provides:
  1. **2D Visual Visibility / Coverage Grid** (``vis_seen_time``, ``vis_hits``):
     Projects real camera RGB-D depth rays into map coordinates so occluded regions
     behind walls/tables are NEVER falsely marked as visually inspected.
  2. **Next-Best-View (NBV) Sector Scoring**:
     Computes unseen visual area gain for candidate body yaws so the robot ONLY
     turns toward directions it has not yet visually inspected — eliminating
     robotic 360-degree spinning.
  3. **Persistent Visual + LiDAR Frontier Selection**:
     Tracks ``visited_frontiers`` across the entire mission (not local per-call
     lists) and surfaces visually unseen frontiers even inside LiDAR-known rooms.
  4. **Lightweight Visual Keyframe Memory**:
     Stores sparse spatial-semantic camera snapshots (pose, seen labels, range)
     synced with SLAM PGO loop closures, serialized into unified Agent context.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from .slam_backend import wrap_angle
from .robot_spec import RobotPose

if TYPE_CHECKING:
    from .perception_map import ElevationESDFMap


@dataclass
class VisualKeyframe:
    """Lightweight camera observation snapshot anchored in SLAM map coordinates."""

    kf_id: int
    sim_time: float
    pose_map: np.ndarray  # (3,) [x, y, yaw]
    camera_name: str
    seen_labels: List[str] = field(default_factory=list)
    mean_depth_m: float = 0.0
    unseen_cells_added: int = 0


class VisualMemoryMap:
    """Unified visual coverage grid + persistent frontier memory + sparse keyframe log."""

    def __init__(
        self,
        res: float = 0.16,
        init_half_extent_m: float = 4.8,
    ):
        self.res = float(res)
        self.init_half_extent_m = float(init_half_extent_m)
        self.origin_x: float = 0.0
        self.origin_y: float = 0.0
        self.nx: int = 0
        self.ny: int = 0
        self.vis_seen_time: np.ndarray = np.full((1, 1), -1.0, dtype=np.float32)
        self.vis_hits: np.ndarray = np.zeros((1, 1), dtype=np.uint16)
        self._initialized: bool = False

        self.visited_frontiers: List[Tuple[float, float, float]] = []
        self.keyframes: List[VisualKeyframe] = []
        self._next_kf_id: int = 1

    def reset(self, init_pose: RobotPose) -> None:
        n = int(math.ceil(2.0 * self.init_half_extent_m / self.res))
        self.nx = n
        self.ny = n
        self.origin_x = float(init_pose.x) - 0.5 * n * self.res
        self.origin_y = float(init_pose.y) - 0.5 * n * self.res
        self.vis_seen_time = np.full((self.nx, self.ny), -1.0, dtype=np.float32)
        self.vis_hits = np.zeros((self.nx, self.ny), dtype=np.uint16)
        self._initialized = True
        self.visited_frontiers.clear()
        self.keyframes.clear()
        self._next_kf_id = 1

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        ix = int(math.floor((x - self.origin_x) / self.res))
        iy = int(math.floor((y - self.origin_y) / self.res))
        return max(0, min(self.nx - 1, ix)), max(0, min(self.ny - 1, iy))

    def grid_to_world(self, ix: int, iy: int) -> Tuple[float, float]:
        return self.origin_x + (ix + 0.5) * self.res, self.origin_y + (iy + 0.5) * self.res

    def _ensure_covers(self, x: float, y: float, margin_m: float = 1.6) -> None:
        if not self._initialized:
            self.reset(RobotPose(x=x, y=y, z=0.30, roll=0.0, pitch=0.0, yaw=0.0))
            return
        pad_cells = int(math.ceil(3.2 / self.res))
        add_x_neg = pad_cells if (x - margin_m < self.origin_x) else 0
        add_x_pos = pad_cells if (x + margin_m > self.origin_x + self.nx * self.res) else 0
        add_y_neg = pad_cells if (y - margin_m < self.origin_y) else 0
        add_y_pos = pad_cells if (y + margin_m > self.origin_y + self.ny * self.res) else 0
        if not (add_x_neg or add_x_pos or add_y_neg or add_y_pos):
            return

        new_nx = self.nx + add_x_neg + add_x_pos
        new_ny = self.ny + add_y_neg + add_y_pos
        new_t = np.full((new_nx, new_ny), -1.0, dtype=np.float32)
        new_h = np.zeros((new_nx, new_ny), dtype=np.uint16)
        new_t[add_x_neg : add_x_neg + self.nx, add_y_neg : add_y_neg + self.ny] = self.vis_seen_time
        new_h[add_x_neg : add_x_neg + self.nx, add_y_neg : add_y_neg + self.ny] = self.vis_hits
        self.vis_seen_time = new_t
        self.vis_hits = new_h
        self.origin_x -= add_x_neg * self.res
        self.origin_y -= add_y_neg * self.res
        self.nx = new_nx
        self.ny = new_ny

    def is_visually_seen(self, x: float, y: float, sim_time: float, stale_age_s: float = 55.0) -> bool:
        if not self._initialized:
            return False
        ix = int(math.floor((x - self.origin_x) / self.res))
        iy = int(math.floor((y - self.origin_y) / self.res))
        if not (0 <= ix < self.nx and 0 <= iy < self.ny):
            return False
        t_seen = float(self.vis_seen_time[ix, iy])
        return t_seen >= 0.0 and (float(sim_time) - t_seen) <= float(stale_age_s)

    def update_from_camera(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        camera_name: str,
        depth: np.ndarray,
        emap: "ElevationESDFMap",
        sim_time: float,
        seen_labels: Optional[Sequence[str]] = None,
        stride: int = 14,
        max_range_m: float = 3.6,
    ) -> int:
        """Project valid RGB-D camera frustum rays into the 2D visual coverage grid.

        Stops each ray at its measured depth so occluded space behind obstacles stays unseen.
        Returns the number of newly visually-covered cells added by this frame.
        """
        if depth is None or depth.ndim != 2:
            return 0
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if cam_id < 0:
            return 0

        cam_pos_odom = np.asarray(data.cam_xpos[cam_id], dtype=np.float64)
        cam_rot_odom = np.asarray(data.cam_xmat[cam_id], dtype=np.float64).reshape(3, 3)
        cam_pos_map = emap.odom_point_to_map(cam_pos_odom)
        self._ensure_covers(float(cam_pos_map[0]), float(cam_pos_map[1]), margin_m=max_range_m + 0.5)

        H, W = depth.shape
        fovy_rad = math.radians(float(model.cam_fovy[cam_id]))
        fy = 0.5 * H / math.tan(0.5 * fovy_rad)
        fx = fy
        cx = 0.5 * (W - 1.0)
        cy = 0.5 * (H - 1.0)

        s = max(4, int(stride))
        # Focus on the central/lower 75% of the image (floor, tables, shelves — ignore empty ceiling)
        v_start = int(0.18 * H)
        sub = depth[v_start:H:s, ::s]
        vs, us = np.mgrid[v_start:H:s, 0:W:s]
        valid = np.isfinite(sub) & (sub > 0.25) & (sub < float(max_range_m) + 1.5)
        if not np.any(valid):
            return 0

        d = np.minimum(sub[valid].astype(np.float64), float(max_range_m))
        x_cam = (us[valid] - cx) * d / fx
        y_cam = -(vs[valid] - cy) * d / fy
        z_cam = -d
        pts_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)
        pts_odom = cam_pos_odom[None, :] + pts_cam @ cam_rot_odom.T

        # Filter out ceiling hits (> 1.4 m above floor)
        keep = pts_odom[:, 2] <= 1.45
        pts_odom = pts_odom[keep]
        if len(pts_odom) == 0:
            return 0

        cy_c, sy_c = math.cos(emap.corr_yaw), math.sin(emap.corr_yaw)
        mx = cy_c * pts_odom[:, 0] - sy_c * pts_odom[:, 1] + emap.corr_x
        my = sy_c * pts_odom[:, 0] + cy_c * pts_odom[:, 1] + emap.corr_y

        # Vectorized ray marching from camera origin to each endpoint (stops at occlusion!)
        cx_m, cy_m = float(cam_pos_map[0]), float(cam_pos_map[1])
        dx = mx - cx_m
        dy = my - cy_m
        dist_xy = np.hypot(dx, dy)
        # Keep rays with meaningful ground projection
        ray_ok = dist_xy > 0.20
        if not np.any(ray_ok):
            return 0
        mx, my, dist_xy = mx[ray_ok], my[ray_ok], dist_xy[ray_ok]

        # Sample along rays at ~1.0 cell spacing using vectorized alpha fractions
        alphas = np.linspace(0.15, 1.0, 12, dtype=np.float64)[None, :]  # (1, 12)
        sx = cx_m + (mx - cx_m)[:, None] * alphas
        sy = cy_m + (my - cy_m)[:, None] * alphas
        ix = np.floor((sx.ravel() - self.origin_x) / self.res).astype(int)
        iy = np.floor((sy.ravel() - self.origin_y) / self.res).astype(int)
        in_b = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        if not np.any(in_b):
            return 0
        ix, iy = ix[in_b], iy[in_b]

        prev_unseen = self.vis_seen_time[ix, iy] < 0.0
        newly_seen = int(np.count_nonzero(prev_unseen))
        self.vis_seen_time[ix, iy] = float(sim_time)
        # Avoid uint16 overflow
        self.vis_hits[ix, iy] = np.minimum(60000, self.vis_hits[ix, iy].astype(np.int32) + 1).astype(np.uint16)

        # Record sparse VisualKeyframe if moved >= 0.75 m, rotated >= 40 deg, or saw new labels
        cam_fwd_odom = -cam_rot_odom[:, 2]
        cam_fwd_map = emap.odom_vec_to_map(cam_fwd_odom)
        cam_yaw = math.atan2(float(cam_fwd_map[1]), float(cam_fwd_map[0]))
        labels_list = list(seen_labels) if seen_labels else []

        should_add_kf = False
        if not self.keyframes:
            should_add_kf = True
        else:
            last = self.keyframes[-1]
            dp = math.hypot(cx_m - float(last.pose_map[0]), cy_m - float(last.pose_map[1]))
            dyaw = abs(wrap_angle(cam_yaw - float(last.pose_map[2])))
            if dp >= 0.75 or dyaw >= math.radians(40.0) or (labels_list and not set(labels_list).issubset(set(last.seen_labels))):
                should_add_kf = True

        if should_add_kf:
            self.keyframes.append(
                VisualKeyframe(
                    kf_id=self._next_kf_id,
                    sim_time=float(sim_time),
                    pose_map=np.array([cx_m, cy_m, cam_yaw], dtype=np.float64),
                    camera_name=camera_name,
                    seen_labels=labels_list,
                    mean_depth_m=round(float(np.mean(dist_xy)), 2),
                    unseen_cells_added=newly_seen,
                )
            )
            self._next_kf_id += 1
            if len(self.keyframes) > 80:
                self.keyframes = self.keyframes[-80:]

        return newly_seen

    def score_yaw_sectors(
        self,
        robot_x: float,
        robot_y: float,
        current_yaw: float,
        emap: "ElevationESDFMap",
        sim_time: float,
        n_sectors: int = 6,
        hfov_deg: float = 68.0,
        max_range_m: float = 3.2,
        stale_age_s: float = 45.0,
        min_unseen_cells: int = 6,
    ) -> List[Tuple[float, float, int]]:
        """Rank candidate body yaws by unseen visual area gain (Next-Best-View).

        Returns list of ``(target_yaw, score, unseen_count)`` sorted by descending score,
        omitting sectors whose unoccluded frustum is already visually covered!
        """
        if not self._initialized:
            return [(wrap_angle(current_yaw + 2.0 * math.pi * i / n_sectors), 100.0 - i, 50) for i in range(n_sectors)]

        half_fov = 0.5 * math.radians(float(hfov_deg))
        ray_offsets = np.linspace(-half_fov * 0.85, half_fov * 0.85, 7)
        step_m = max(self.res, 0.16)
        radii = np.arange(0.45, float(max_range_m) + 1e-6, step_m)
        occ = emap.obstacle_mask() if emap._initialized else None

        ranked: List[Tuple[float, float, int]] = []
        for i in range(n_sectors):
            dyaw_rel = wrap_angle(2.0 * math.pi * i / n_sectors)
            cand_yaw = wrap_angle(current_yaw + dyaw_rel)
            seen_keys = set()
            unseen_count = 0
            for roff in ray_offsets:
                ang = cand_yaw + float(roff)
                ca, sa = math.cos(ang), math.sin(ang)
                for r in radii:
                    wx = robot_x + float(r) * ca
                    wy = robot_y + float(r) * sa
                    # Stop virtual ray at known walls/obstacles in ESDF map
                    if occ is not None:
                        ex = int(math.floor((wx - emap.origin_x) / emap.res))
                        ey = int(math.floor((wy - emap.origin_y) / emap.res))
                        if 0 <= ex < emap.nx and 0 <= ey < emap.ny and occ[ex, ey]:
                            break
                    vx = int(math.floor((wx - self.origin_x) / self.res))
                    vy = int(math.floor((wy - self.origin_y) / self.res))
                    key = (vx, vy)
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    if not (0 <= vx < self.nx and 0 <= vy < self.ny):
                        unseen_count += 1
                    else:
                        t_s = float(self.vis_seen_time[vx, vy])
                        if t_s < 0.0 or (float(sim_time) - t_s) > float(stale_age_s):
                            unseen_count += 1
            if unseen_count >= int(min_unseen_cells):
                # Prefer high unseen information gain while penalizing huge unnecessary turns
                turn_pen = 2.5 * abs(dyaw_rel)
                ranked.append((cand_yaw, float(unseen_count) - turn_pen, unseen_count))

        ranked.sort(key=lambda item: -item[1])
        return ranked

    def mark_frontier_visited(self, x: float, y: float, sim_time: float) -> None:
        self.visited_frontiers.append((float(x), float(y), float(sim_time)))
        if len(self.visited_frontiers) > 40:
            self.visited_frontiers = self.visited_frontiers[-40:]

    def find_visual_frontiers(
        self,
        robot_xy: Tuple[float, float],
        emap: "ElevationESDFMap",
        sim_time: float,
        stale_age_s: float = 65.0,
        min_robot_dist_m: float = 0.85,
        visited_radius_m: float = 1.05,
    ) -> List[Tuple[float, float]]:
        """Combine LiDAR unknown frontiers AND visually-unseen traversable frontiers.

        Filters out frontiers too close to the robot or already visited recently,
        preventing the robot from oscillating around the same 0.4 m patch.
        """
        candidates: List[Tuple[float, float]] = []

        # 1. Include standard LiDAR unknown frontiers from ElevationESDFMap
        lidar_fronts = emap.find_frontiers(robot_xy)
        candidates.extend(lidar_fronts)

        # 2. Add visually-unseen frontiers inside LiDAR-known traversable free space!
        if self._initialized and emap._initialized:
            esdf = emap.get_esdf()
            free = emap.observed & (~emap.obstacle_mask()) & (esdf > emap.spec.footprint_circle_radius + 0.08)
            fx_all, fy_all = np.where(free)
            if len(fx_all) > 0:
                # Subsample every 2nd cell for speed
                fx_sub = fx_all[::2]
                fy_sub = fy_all[::2]
                wx = emap.origin_x + (fx_sub + 0.5) * emap.res
                wy = emap.origin_y + (fy_sub + 0.5) * emap.res
                vx = np.floor((wx - self.origin_x) / self.res).astype(int)
                vy = np.floor((wy - self.origin_y) / self.res).astype(int)
                in_v = (vx >= 0) & (vx < self.nx) & (vy >= 0) & (vy < self.ny)
                unseen = np.ones(len(wx), dtype=bool)
                if np.any(in_v):
                    t_vals = self.vis_seen_time[vx[in_v], vy[in_v]]
                    unseen[in_v] = (t_vals < 0.0) | ((float(sim_time) - t_vals) > float(stale_age_s))
                ux, uy = wx[unseen], wy[unseen]
                # Spatial bin-cluster unseen traversable cells into 0.8 m grid buckets
                buckets: Dict[Tuple[int, int], List[Tuple[float, float]]] = {}
                for px, py in zip(ux.tolist(), uy.tolist()):
                    if math.hypot(px - robot_xy[0], py - robot_xy[1]) < float(min_robot_dist_m):
                        continue
                    bk = (int(math.floor(px / 0.8)), int(math.floor(py / 0.8)))
                    buckets.setdefault(bk, []).append((px, py))
                for pts in buckets.values():
                    if len(pts) >= 4:
                        cx = sum(p[0] for p in pts) / len(pts)
                        cy = sum(p[1] for p in pts) / len(pts)
                        if emap.query_esdf(cx, cy) > emap.spec.footprint_circle_radius + 0.06:
                            candidates.append((cx, cy))

        # 3. Deduplicate & filter out recently visited or too-close frontiers
        filtered: List[Tuple[float, float]] = []
        for cx, cy in candidates:
            if math.hypot(cx - robot_xy[0], cy - robot_xy[1]) < float(min_robot_dist_m):
                continue
            recently_visited = any(
                math.hypot(cx - vx, cy - vy) < float(visited_radius_m) and (float(sim_time) - vt) < 75.0
                for vx, vy, vt in self.visited_frontiers
            )
            if recently_visited:
                continue
            if any(math.hypot(cx - fx, cy - fy) < 0.65 for fx, fy in filtered):
                continue
            filtered.append((cx, cy))

        # If everything was filtered out by visited radius, relax visited check as last resort
        if not filtered and candidates:
            for cx, cy in candidates:
                if math.hypot(cx - robot_xy[0], cy - robot_xy[1]) >= 0.65:
                    if not any(math.hypot(cx - fx, cy - fy) < 0.65 for fx, fy in filtered):
                        filtered.append((cx, cy))

        return filtered

    def apply_pose_graph_correction(
        self,
        old_poses: List[np.ndarray],
        new_poses: List[np.ndarray],
    ) -> None:
        """Transform stored visual keyframes & visited frontiers on SLAM PGO loop closure."""
        if not old_poses or len(old_poses) != len(new_poses):
            return
        old_xy = np.asarray([[p[0], p[1]] for p in old_poses], dtype=np.float64)

        def _xform(x: float, y: float, yaw: Optional[float] = None) -> Tuple[float, float, Optional[float]]:
            dists = np.hypot(old_xy[:, 0] - x, old_xy[:, 1] - y)
            k = int(np.argmin(dists))
            p_old, p_new = old_poses[k], new_poses[k]
            dyaw = wrap_angle(float(p_new[2] - p_old[2]))
            c, s = math.cos(dyaw), math.sin(dyaw)
            rx, ry = x - float(p_old[0]), y - float(p_old[1])
            nx = float(p_new[0]) + c * rx - s * ry
            ny = float(p_new[1]) + s * rx + c * ry
            nyaw = wrap_angle(yaw + dyaw) if yaw is not None else None
            return nx, ny, nyaw

        for kf in self.keyframes:
            nx, ny, nyaw = _xform(float(kf.pose_map[0]), float(kf.pose_map[1]), float(kf.pose_map[2]))
            kf.pose_map[0] = nx
            kf.pose_map[1] = ny
            kf.pose_map[2] = float(nyaw)

        new_vf: List[Tuple[float, float, float]] = []
        for vx, vy, vt in self.visited_frontiers:
            nx, ny, _ = _xform(vx, vy)
            new_vf.append((nx, ny, vt))
        self.visited_frontiers = new_vf

    def to_prompt_summary(
        self,
        robot_pose: RobotPose,
        emap: "ElevationESDFMap",
        sim_time: float,
    ) -> Dict[str, Any]:
        """Compact unified visual-memory summary for Agent / VLM context."""
        sectors = self.score_yaw_sectors(robot_pose.x, robot_pose.y, robot_pose.yaw, emap, sim_time)
        unseen_bearings_deg = [
            round(math.degrees(wrap_angle(y - robot_pose.yaw)), 0)
            for y, _, _ in sectors[:4]
        ]
        seen_cells = int(np.count_nonzero(self.vis_seen_time >= 0.0)) if self._initialized else 0
        recent_labels: List[str] = []
        for kf in self.keyframes[-8:]:
            for lbl in kf.seen_labels:
                if lbl not in recent_labels:
                    recent_labels.append(lbl)
        return {
            "visual_cells_seen": seen_cells,
            "visual_keyframes": len(self.keyframes),
            "visited_frontiers": len(self.visited_frontiers),
            "unseen_rel_bearings_deg": unseen_bearings_deg,
            "recently_seen_labels": recent_labels,
        }
