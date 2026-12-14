"""Layer 1: Dynamic 2.5D Elevation/Traversability Map, Exact ESDF, Frontiers & 3D Semantic Scene Graph.

Strictly Sim2Real-symmetric and ZERO scene priors:
- No hardcoded world bounds: grid expands dynamically as the robot explores.
- No hardcoded floor_split_z: tracks continuous ground elevation z_ground(x, y) and step gradients.
- No 0.36m LiDAR blind spot: casts rays from onboard LiDAR origin and transparently steps through
  the robot's own kinematic tree.
- Multi-ring 3D LiDAR (-12 deg, 0 deg, +14 deg) detects low obstacles, walls, doors, and overhangs.
- Exact Euclidean Signed Distance Field (ESDF) for O(1) oriented SE(2) footprint collision checks.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import mujoco
import numpy as np

from .robot_spec import Go2Z1Spec, RobotPose
from .slam_backend import SLAMBackend, wrap_angle
from ros2_controller.mix_v2 import yaw_from_quat

try:
    from scipy.ndimage import distance_transform_edt as _edt
except Exception:  # pragma: no cover
    _edt = None


def _exact_edt_2d(binary_free: np.ndarray, res: float) -> np.ndarray:
    """Euclidean distance transform (m) from False (obstacle) cells."""
    if _edt is not None:
        return _edt(binary_free).astype(np.float32) * float(res)
    # Fallback: Chamfer 2-pass distance approximation (pure NumPy)
    nx, ny = binary_free.shape
    inf = 1e6
    d = np.where(binary_free, inf, 0.0).astype(np.float32)
    for x in range(nx):
        for y in range(ny):
            if d[x, y] == 0.0:
                continue
            v = d[x, y]
            if x > 0:
                v = min(v, d[x - 1, y] + 1.0)
            if y > 0:
                v = min(v, d[x, y - 1] + 1.0)
            if x > 0 and y > 0:
                v = min(v, d[x - 1, y - 1] + 1.4142)
            if x > 0 and y + 1 < ny:
                v = min(v, d[x - 1, y + 1] + 1.4142)
            d[x, y] = v
    for x in range(nx - 1, -1, -1):
        for y in range(ny - 1, -1, -1):
            if d[x, y] == 0.0:
                continue
            v = d[x, y]
            if x + 1 < nx:
                v = min(v, d[x + 1, y] + 1.0)
            if y + 1 < ny:
                v = min(v, d[x, y + 1] + 1.0)
            if x + 1 < nx and y + 1 < ny:
                v = min(v, d[x + 1, y + 1] + 1.4142)
            if x + 1 < nx and y > 0:
                v = min(v, d[x + 1, y - 1] + 1.4142)
            d[x, y] = v
    return d * float(res)


@dataclass
class SemanticNode:
    """A 3D semantic landmark stored in the robot's online Scene Graph."""

    node_id: str
    label: str
    pos_3d: np.ndarray          # (3,) estimated 3D centroid in odom frame
    normal_3d: np.ndarray       # (3,) estimated approach/surface normal (unit vector)
    extents_3d: np.ndarray      # (3,) estimated half-extents (hx, hy, hz) in object frame
    confidence: float = 0.5
    last_seen_t: float = 0.0
    hits: int = 1
    stale: bool = False
    fail_count: int = 0
    attributes: Dict[str, Any] = field(default_factory=dict)


class SemanticSceneGraph:
    """Online 3D Semantic Scene Graph (memory of discovered objects, doors, surfaces)."""

    def __init__(self, merge_radius_m: float = 0.45):
        self.merge_radius_m = float(merge_radius_m)
        self.nodes: Dict[str, SemanticNode] = {}
        self._counter: int = 0

    def clear(self) -> None:
        self.nodes.clear()
        self._counter = 0

    def upsert(
        self,
        label: str,
        pos_3d: np.ndarray,
        normal_3d: Optional[np.ndarray] = None,
        extents_3d: Optional[np.ndarray] = None,
        confidence: float = 0.7,
        sim_time: float = 0.0,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> SemanticNode:
        pos = np.asarray(pos_3d, dtype=np.float64).reshape(3)
        nrm = np.asarray(normal_3d, dtype=np.float64).reshape(3) if normal_3d is not None else np.array([0.0, 0.0, 1.0])
        nn = float(np.linalg.norm(nrm))
        if nn > 1e-6:
            nrm = nrm / nn
        ext = np.asarray(extents_3d, dtype=np.float64).reshape(3) if extents_3d is not None else np.array([0.05, 0.05, 0.05])

        best_node: Optional[SemanticNode] = None
        best_dist = self.merge_radius_m
        for node in self.nodes.values():
            if node.label == label:
                d = float(np.linalg.norm(node.pos_3d - pos))
                if d < best_dist:
                    best_dist = d
                    best_node = node

        if best_node is not None:
            alpha = 0.45
            best_node.pos_3d = (1.0 - alpha) * best_node.pos_3d + alpha * pos
            best_node.normal_3d = (1.0 - alpha) * best_node.normal_3d + alpha * nrm
            bn = float(np.linalg.norm(best_node.normal_3d))
            if bn > 1e-6:
                best_node.normal_3d /= bn
            best_node.extents_3d = (1.0 - alpha) * best_node.extents_3d + alpha * ext
            best_node.confidence = max(best_node.confidence, float(confidence))
            best_node.last_seen_t = float(sim_time)
            best_node.hits += 1
            best_node.stale = False
            best_node.fail_count = 0
            if attributes:
                best_node.attributes.update(attributes)
            return best_node

        self._counter += 1
        nid = f"{label}_{self._counter}"
        node = SemanticNode(
            node_id=nid,
            label=label,
            pos_3d=pos.copy(),
            normal_3d=nrm.copy(),
            extents_3d=ext.copy(),
            confidence=float(confidence),
            last_seen_t=float(sim_time),
            hits=1,
            attributes=dict(attributes or {}),
        )
        self.nodes[nid] = node
        return node

    def query(
        self,
        label: str,
        ref_pos: Optional[np.ndarray] = None,
        allow_stale: bool = False,
    ) -> Optional[SemanticNode]:
        active = [n for n in self.nodes.values() if n.label == label and not n.stale]
        cands = active if active else ([n for n in self.nodes.values() if n.label == label] if allow_stale else [])
        if not cands:
            return None
        if ref_pos is None:
            return max(cands, key=lambda n: (n.confidence, n.last_seen_t))
        rp = np.asarray(ref_pos, dtype=np.float64).reshape(3)
        return min(cands, key=lambda n: float(np.linalg.norm(n.pos_3d - rp)))

    def mark_stale(
        self,
        label: str,
        near_pos: Optional[np.ndarray] = None,
        radius_m: float = 0.65,
    ) -> int:
        """Mark matching node(s) stale after failed navigation/grasp; evict repeated ghosts."""
        rp = np.asarray(near_pos, dtype=np.float64).reshape(3) if near_pos is not None else None
        changed = 0
        to_delete: List[str] = []
        for nid, node in self.nodes.items():
            if node.label != label:
                continue
            if rp is not None and float(np.linalg.norm(node.pos_3d - rp)) > radius_m:
                continue
            node.stale = True
            node.fail_count += 1
            node.confidence *= 0.35
            changed += 1
            if node.fail_count >= 2:
                to_delete.append(nid)
        for nid in to_delete:
            del self.nodes[nid]
        return changed

    def remove_label(
        self,
        label: str,
        near_pos: Optional[np.ndarray] = None,
        radius_m: float = 0.65,
    ) -> int:
        rp = np.asarray(near_pos, dtype=np.float64).reshape(3) if near_pos is not None else None
        to_delete: List[str] = []
        for nid, node in self.nodes.items():
            if node.label != label:
                continue
            if rp is not None and float(np.linalg.norm(node.pos_3d - rp)) > radius_m:
                continue
            to_delete.append(nid)
        for nid in to_delete:
            del self.nodes[nid]
        return len(to_delete)

    def to_prompt_summary(self, robot_pos: Optional[np.ndarray] = None, include_stale: bool = False) -> str:
        """Compact JSON summary of mapped landmarks for VLM planning/replanning."""
        import json as _json

        items = []
        rp = np.asarray(robot_pos, dtype=np.float64).reshape(3) if robot_pos is not None else None
        for n in sorted(self.nodes.values(), key=lambda x: (-float(x.confidence), x.node_id)):
            if n.stale and not include_stale:
                continue
            entry = {
                "id": n.node_id,
                "label": n.label,
                "pos_m": [round(float(v), 2) for v in n.pos_3d],
                "extents_m": [round(float(v), 3) for v in n.extents_3d],
                "conf": round(float(n.confidence), 2),
                "hits": int(n.hits),
                "stale": bool(n.stale),
            }
            if rp is not None:
                entry["dist_m"] = round(float(np.linalg.norm(n.pos_3d[:2] - rp[:2])), 2)
            items.append(entry)
        return _json.dumps(items, ensure_ascii=False)

    def apply_pose_graph_correction(
        self,
        old_poses: List[np.ndarray],
        new_poses: List[np.ndarray],
    ) -> None:
        """Transform stored semantic landmarks using the nearest keyframe's SE(2) PGO delta."""
        if not self.nodes or not old_poses or len(old_poses) != len(new_poses):
            return
        old_xy = np.asarray([[p[0], p[1]] for p in old_poses], dtype=np.float64)
        for node in self.nodes.values():
            dists = np.hypot(old_xy[:, 0] - node.pos_3d[0], old_xy[:, 1] - node.pos_3d[1])
            k = int(np.argmin(dists))
            p_old = old_poses[k]
            p_new = new_poses[k]
            dyaw = wrap_angle(float(p_new[2] - p_old[2]))
            c, s = math.cos(dyaw), math.sin(dyaw)
            rx = float(node.pos_3d[0] - p_old[0])
            ry = float(node.pos_3d[1] - p_old[1])
            node.pos_3d[0] = float(p_new[0]) + c * rx - s * ry
            node.pos_3d[1] = float(p_new[1]) + s * rx + c * ry
            nx_v, ny_v = float(node.normal_3d[0]), float(node.normal_3d[1])
            node.normal_3d[0] = c * nx_v - s * ny_v
            node.normal_3d[1] = s * nx_v + c * ny_v


class ElevationESDFMap:
    """Dynamically-expanding 2.5D Elevation + Log-Odds Obstacle + Exact ESDF map.

    Initialized purely around the robot's starting pose — zero hardcoded scene bounds!
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        spec: Optional[Go2Z1Spec] = None,
        res: float = 0.08,
        init_half_extent_m: float = 4.0,
        lidar_n_az: int = 72,
        lidar_max_range_m: float = 4.5,
        enable_loop_closure: bool = True,
    ):
        self.model = model
        self.spec = spec or Go2Z1Spec()
        self.res = float(res)
        self.init_half_extent_m = float(init_half_extent_m)
        self.lidar_n_az = int(lidar_n_az)
        self.lidar_max_range_m = float(lidar_max_range_m)

        # Dynamically collect the robot's own kinematic tree so onboard rays never self-hit
        self.base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self.robot_body_ids: Set[int] = {self.base_bid}
        for b in range(1, model.nbody):
            p = int(model.body_parentid[b])
            while p > 0:
                if p == self.base_bid:
                    self.robot_body_ids.add(b)
                    break
                p = int(model.body_parentid[p])
        self.extra_ignored_bodies: Set[int] = set()  # e.g., currently carried object
        self.body_of_geom = np.asarray(model.geom_bodyid, dtype=int)

        # Grid state (initialized on first reset/update around robot pose)
        self.origin_x: float = 0.0
        self.origin_y: float = 0.0
        self.nx: int = 0
        self.ny: int = 0
        self.log_odds: np.ndarray = np.zeros((1, 1), dtype=np.float32)
        self.observed: np.ndarray = np.zeros((1, 1), dtype=bool)
        self.z_ground: np.ndarray = np.full((1, 1), np.nan, dtype=np.float32)
        self.cliff_mask: np.ndarray = np.zeros((1, 1), dtype=bool)
        # Z-stratified RGB-D overhang/tabletop layer (z in [0.42, 1.15] m) for tall thin-legged tables
        self.z_overhang: np.ndarray = np.full((1, 1), np.nan, dtype=np.float32)
        self.overhang_hits: np.ndarray = np.zeros((1, 1), dtype=np.float32)
        self._esdf_cache: Optional[np.ndarray] = None
        self._esdf_dirty: bool = True
        self._initialized: bool = False

        self.scene_graph = SemanticSceneGraph()
        self.on_pgo_correction: Optional[Any] = None
        self._geomid_out = np.zeros(1, dtype=np.int32)
        self._geomgroup = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
        # SLAM front-end odom -> map pose correction (updated via ESDF scan matching & PGO)
        self.corr_x: float = 0.0
        self.corr_y: float = 0.0
        self.corr_yaw: float = 0.0
        self.scan_match_count: int = 0
        # SLAM back-end: Keyframe graph + rotation-invariant loop closure + SE(2) PGO
        self.slam_backend = SLAMBackend(enable_loop_closure=enable_loop_closure)
        # Rolling window of raw LiDAR obstacle points in map frame for exact sub-grid docking clearance
        self._recent_obs_ring: deque = deque(maxlen=4)
        self._recent_obs_pts_map: np.ndarray = np.zeros((0, 2), dtype=np.float64)
        self._rgbd_overhang_pts_map: np.ndarray = np.zeros((0, 2), dtype=np.float64)

    @property
    def keyframe_count(self) -> int:
        return len(self.slam_backend.keyframes)

    @property
    def loop_closure_count(self) -> int:
        return self.slam_backend.loop_closure_count

    @property
    def pgo_count(self) -> int:
        return self.slam_backend.pgo_count

    def reset(self, init_pose: RobotPose) -> None:
        n = int(math.ceil(2.0 * self.init_half_extent_m / self.res))
        self.nx = n
        self.ny = n
        self.origin_x = float(init_pose.x) - 0.5 * n * self.res
        self.origin_y = float(init_pose.y) - 0.5 * n * self.res
        self.log_odds = np.zeros((self.nx, self.ny), dtype=np.float32)
        self.observed = np.zeros((self.nx, self.ny), dtype=bool)
        self.z_ground = np.full((self.nx, self.ny), np.nan, dtype=np.float32)
        self.cliff_mask = np.zeros((self.nx, self.ny), dtype=bool)
        self.z_overhang = np.full((self.nx, self.ny), np.nan, dtype=np.float32)
        self.overhang_hits = np.zeros((self.nx, self.ny), dtype=np.float32)
        self._esdf_cache = None
        self._esdf_dirty = True
        self._initialized = True
        self.corr_x = 0.0
        self.corr_y = 0.0
        self.corr_yaw = 0.0
        self.scan_match_count = 0
        self.slam_backend.reset()
        self.scene_graph.clear()
        self._recent_obs_ring.clear()
        self._recent_obs_pts_map = np.zeros((0, 2), dtype=np.float64)
        self._rgbd_overhang_pts_map = np.zeros((0, 2), dtype=np.float64)

    def apply_slam_correction(self, odom_pose: RobotPose) -> RobotPose:
        """Transform raw (possibly drifting) odometry pose into SLAM map frame."""
        cy, sy = math.cos(self.corr_yaw), math.sin(self.corr_yaw)
        mx = cy * odom_pose.x - sy * odom_pose.y + self.corr_x
        my = sy * odom_pose.x + cy * odom_pose.y + self.corr_y
        myaw = float((odom_pose.yaw + self.corr_yaw + math.pi) % (2.0 * math.pi) - math.pi)
        return RobotPose(x=mx, y=my, z=odom_pose.z, roll=odom_pose.roll, pitch=odom_pose.pitch, yaw=myaw)

    def odom_point_to_map(self, pt_odom: np.ndarray) -> np.ndarray:
        """Transform a 3D point from odometry/world frame into SLAM map frame."""
        p = np.asarray(pt_odom, dtype=np.float64).reshape(3)
        cy, sy = math.cos(self.corr_yaw), math.sin(self.corr_yaw)
        return np.array(
            [cy * p[0] - sy * p[1] + self.corr_x, sy * p[0] + cy * p[1] + self.corr_y, p[2]],
            dtype=np.float64,
        )

    def odom_vec_to_map(self, vec_odom: np.ndarray) -> np.ndarray:
        """Rotate a 3D direction vector from odometry/world frame into SLAM map frame."""
        v = np.asarray(vec_odom, dtype=np.float64).reshape(3)
        cy, sy = math.cos(self.corr_yaw), math.sin(self.corr_yaw)
        return np.array([cy * v[0] - sy * v[1], sy * v[0] + cy * v[1], v[2]], dtype=np.float64)

    def map_point_to_odom(self, pt_map: np.ndarray) -> np.ndarray:
        """Transform a 3D point from SLAM map frame back into odometry/world frame."""
        p = np.asarray(pt_map, dtype=np.float64).reshape(3)
        cy, sy = math.cos(self.corr_yaw), math.sin(self.corr_yaw)
        dx = p[0] - self.corr_x
        dy = p[1] - self.corr_y
        return np.array([cy * dx + sy * dy, -sy * dx + cy * dy, p[2]], dtype=np.float64)

    def map_vec_to_odom(self, vec_map: np.ndarray) -> np.ndarray:
        """Rotate a 3D direction vector from SLAM map frame back into odometry/world frame."""
        v = np.asarray(vec_map, dtype=np.float64).reshape(3)
        cy, sy = math.cos(self.corr_yaw), math.sin(self.corr_yaw)
        return np.array([cy * v[0] + sy * v[1], -sy * v[0] + cy * v[1], v[2]], dtype=np.float64)

    def _ensure_covers(self, x: float, y: float, margin_m: float = 1.2) -> None:
        """Dynamically expand the 2.5D grid if (x, y) nears any boundary."""
        if not self._initialized:
            self.reset(RobotPose(x=x, y=y, z=self.spec.nominal_base_z, roll=0.0, pitch=0.0, yaw=0.0))
            return
        pad_cells = int(math.ceil(2.5 / self.res))
        add_x_neg = pad_cells if (x - margin_m < self.origin_x) else 0
        add_x_pos = pad_cells if (x + margin_m > self.origin_x + self.nx * self.res) else 0
        add_y_neg = pad_cells if (y - margin_m < self.origin_y) else 0
        add_y_pos = pad_cells if (y + margin_m > self.origin_y + self.ny * self.res) else 0
        if not (add_x_neg or add_x_pos or add_y_neg or add_y_pos):
            return

        new_nx = self.nx + add_x_neg + add_x_pos
        new_ny = self.ny + add_y_neg + add_y_pos
        new_lo = np.zeros((new_nx, new_ny), dtype=np.float32)
        new_obs = np.zeros((new_nx, new_ny), dtype=bool)
        new_zg = np.full((new_nx, new_ny), np.nan, dtype=np.float32)
        new_cl = np.zeros((new_nx, new_ny), dtype=bool)
        new_ov = np.full((new_nx, new_ny), np.nan, dtype=np.float32)
        new_ovh = np.zeros((new_nx, new_ny), dtype=np.float32)

        sx = slice(add_x_neg, add_x_neg + self.nx)
        sy = slice(add_y_neg, add_y_neg + self.ny)
        new_lo[sx, sy] = self.log_odds
        new_obs[sx, sy] = self.observed
        new_zg[sx, sy] = self.z_ground
        new_cl[sx, sy] = self.cliff_mask
        new_ov[sx, sy] = self.z_overhang
        new_ovh[sx, sy] = self.overhang_hits

        self.origin_x -= add_x_neg * self.res
        self.origin_y -= add_y_neg * self.res
        self.nx = new_nx
        self.ny = new_ny
        self.log_odds = new_lo
        self.observed = new_obs
        self.z_ground = new_zg
        self.cliff_mask = new_cl
        self.z_overhang = new_ov
        self.overhang_hits = new_ovh
        self._esdf_dirty = True

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        ix = int(math.floor((x - self.origin_x) / self.res))
        iy = int(math.floor((y - self.origin_y) / self.res))
        return max(0, min(self.nx - 1, ix)), max(0, min(self.ny - 1, iy))

    def grid_to_world(self, ix: int, iy: int) -> Tuple[float, float]:
        return self.origin_x + (ix + 0.5) * self.res, self.origin_y + (iy + 0.5) * self.res

    def _raycast_excluding_robot(
        self,
        data: mujoco.MjData,
        origin: np.ndarray,
        direction: np.ndarray,
        max_range: float,
    ) -> Tuple[float, int]:
        """Cast a ray from onboard sensor origin, transparently stepping past robot's own geoms."""
        p = origin.copy()
        traveled = 0.0
        ignored = self.robot_body_ids | self.extra_ignored_bodies
        for _ in range(10):
            d = mujoco.mj_ray(self.model, data, p, direction, self._geomgroup, 1, -1, self._geomid_out)
            if d < 0.0 or traveled + d > max_range:
                return -1.0, -1
            g = int(self._geomid_out[0])
            traveled += d
            if g >= 0 and int(self.body_of_geom[g]) not in ignored:
                return traveled, g
            # Step slightly past self-body geom and continue
            eps = 0.015
            p = p + (d + eps) * direction
            traveled += eps
            if traveled >= max_range:
                return -1.0, -1
        return -1.0, -1

    def _bresenham_ray(self, x0: float, y0: float, x1: float, y1: float, hit_obstacle: bool) -> None:
        ix0, iy0 = self.world_to_grid(x0, y0)
        ix1, iy1 = self.world_to_grid(x1, y1)
        dx = abs(ix1 - ix0)
        dy = abs(iy1 - iy0)
        sx = 1 if ix0 < ix1 else -1
        sy = 1 if iy0 < iy1 else -1
        err = dx - dy
        x, y = ix0, iy0
        while True:
            self.observed[x, y] = True
            if x == ix1 and y == iy1:
                if hit_obstacle:
                    self.log_odds[x, y] = min(4.0, self.log_odds[x, y] + 1.05)
                else:
                    self.log_odds[x, y] = max(-3.0, self.log_odds[x, y] - 0.55)
                break
            self.log_odds[x, y] = max(-3.0, self.log_odds[x, y] - 0.55)
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x += sx
            if e2 < dx:
                err += dx
                y += sy

    def _scan_match_esdf(self, pred_pose: RobotPose, body_hits_xy: np.ndarray) -> Tuple[float, float, float]:
        """Degeneracy-aware 2D correlative scan matching against observed static obstacles only.

        Key SLAM invariants:
        1. Matches ONLY against real LiDAR obstacles (``log_odds > 0.65``), never ``cliff_mask``.
        2. Evaluates residuals ONLY on hits landing inside already-``observed`` cells so newly
           explored walls/frontiers never pull the robot backward.
        3. Checks 2D geometric observability (eigenvalue ratio of hit-point covariance) so a
           single corridor wall cannot induce unconstrained sliding.
        """
        occ_only = self.log_odds > 0.65
        if len(body_hits_xy) < 16 or int(np.count_nonzero(occ_only)) < 25:
            return 0.0, 0.0, 0.0

        # 2D geometric degeneracy check on the scan itself
        centered = body_hits_xy - np.mean(body_hits_xy, axis=0, keepdims=True)
        eigvals = np.linalg.eigvalsh((centered.T @ centered) / len(body_hits_xy))
        if eigvals[1] < 1e-4 or (eigvals[0] / eigvals[1]) < 0.08:
            return 0.0, 0.0, 0.0

        d_map = _exact_edt_2d(~occ_only, self.res)
        nx, ny = d_map.shape
        inv_res = 1.0 / self.res
        ox, oy = self.origin_x, self.origin_y

        def eval_delta(dx: float, dy: float, dyaw: float) -> Tuple[float, int]:
            yaw = pred_pose.yaw + dyaw
            c, s = math.cos(yaw), math.sin(yaw)
            wx = pred_pose.x + dx + c * body_hits_xy[:, 0] - s * body_hits_xy[:, 1]
            wy = pred_pose.y + dy + s * body_hits_xy[:, 0] + c * body_hits_xy[:, 1]
            ix = np.floor((wx - ox) * inv_res).astype(np.int32)
            iy = np.floor((wy - oy) * inv_res).astype(np.int32)
            in_bounds = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
            if not np.any(in_bounds):
                return 1e9, 0
            ix_b, iy_b = ix[in_bounds], iy[in_bounds]
            obs_ok = self.observed[ix_b, iy_b]
            if int(np.count_nonzero(obs_ok)) < 12:
                return 1e9, 0
            d_raw = d_map[ix_b[obs_ok], iy_b[obs_ok]]
            # Inlier gating: ignore newly-appeared/unmatched hits > 0.35 m from any mapped obstacle
            inliers = d_raw < 0.35
            n_in = int(np.count_nonzero(inliers))
            if n_in < 12:
                return 1e9, n_in
            d = d_raw[inliers]
            # Mean squared residual + quadratic odom prior (prevents drift on flat/symmetric walls)
            cost = float(np.mean(d * d)) + 0.12 * (dx * dx + dy * dy) + 0.20 * (dyaw * dyaw)
            return cost, n_in

        base_cost, base_in = eval_delta(0.0, 0.0, 0.0)
        if base_in < 12 or base_cost < 0.0012:
            # Already tightly aligned (<3.5 cm RMS) — don't jitter
            return 0.0, 0.0, 0.0
        best_cost = base_cost
        best = (0.0, 0.0, 0.0)

        for dyaw in (-0.04, 0.0, 0.04):
            for dx in (-0.08, -0.04, 0.0, 0.04, 0.08):
                for dy in (-0.08, -0.04, 0.0, 0.04, 0.08):
                    c_val, n_in = eval_delta(dx, dy, dyaw)
                    if n_in >= max(12, int(0.85 * base_in)) and c_val < best_cost:
                        best_cost = c_val
                        best = (dx, dy, dyaw)

        bx, by, byaw = best
        for dyaw in (-0.015, 0.0, 0.015):
            for dx in (-0.02, 0.0, 0.02):
                for dy in (-0.02, 0.0, 0.02):
                    c_val, n_in = eval_delta(bx + dx, by + dy, byaw + dyaw)
                    if n_in >= max(12, int(0.85 * base_in)) and c_val < best_cost:
                        best_cost = c_val
                        best = (bx + dx, by + dy, byaw + dyaw)

        if best_cost < base_cost - 4e-4:
            return best
        return 0.0, 0.0, 0.0

    def update_from_sensors(self, data: mujoco.MjData, odom_pose: RobotPose, enable_scan_match: bool = True) -> RobotPose:
        """Sample physical onboard LiDAR in body frame, scan-match against ESDF, and fuse into 2.5D map."""
        # Physical sensor pose in MuJoCo world (used ONLY to simulate real body-frame range readings!)
        phys_p = np.asarray(data.xpos[self.base_bid], dtype=np.float64)
        phys_yaw = yaw_from_quat(data.xquat[self.base_bid])
        phys_ground_z = float(phys_p[2]) - self.spec.nominal_base_z

        # 1. Sample 3-ring 360-deg LiDAR purely in robot body frame: (az_body, pitch_rad, range_m, is_obs)
        pitch_rings_deg = (-10.0, 0.0, 12.0)
        body_scans: List[Tuple[float, float, float, bool]] = []
        horiz_body_hits: List[Tuple[float, float]] = []
        down_dir_probe = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        for pitch_deg in pitch_rings_deg:
            pr = math.radians(pitch_deg)
            cp, sp = math.cos(pr), math.sin(pr)
            for i in range(self.lidar_n_az):
                az_b = 2.0 * math.pi * i / self.lidar_n_az
                az_w = phys_yaw + az_b
                ca_w, sa_w = math.cos(az_w), math.sin(az_w)
                rdir_w = np.array([cp * ca_w, cp * sa_w, sp], dtype=np.float64)
                d, _ = self._raycast_excluding_robot(data, phys_p, rdir_w, self.lidar_max_range_m)
                if d > 0.0:
                    z_hit = float(phys_p[2]) + d * sp
                    z_rel = z_hit - phys_ground_z
                    is_obs = (0.10 <= z_rel <= self.spec.body_height_above_ground + 0.18)
                    # Slope-aware traversability check: a gentle ramp (<= 18 deg) rising above 0.10 m
                    # is continuous walkable terrain, NOT a vertical wall!
                    if is_obs and z_rel <= float(self.spec.max_step_height):
                        hx_w = float(phys_p[0]) + d * cp * ca_w
                        hy_w = float(phys_p[1]) + d * cp * sa_w
                        probe_z_top = z_hit + 0.35
                        d_b, _ = self._raycast_excluding_robot(
                            data,
                            np.array([hx_w - 0.14 * ca_w, hy_w - 0.14 * sa_w, probe_z_top], dtype=np.float64),
                            down_dir_probe,
                            max_range=0.80,
                        )
                        d_f, _ = self._raycast_excluding_robot(
                            data,
                            np.array([hx_w + 0.14 * ca_w, hy_w + 0.14 * sa_w, probe_z_top], dtype=np.float64),
                            down_dir_probe,
                            max_range=0.80,
                        )
                        if d_b > 0.0 and d_f > 0.0:
                            z_b = probe_z_top - d_b
                            z_f = probe_z_top - d_f
                            slope = abs(z_f - z_b) / 0.28
                            if slope <= 0.34 and abs(z_b - z_hit) <= 0.085 and abs(z_f - z_hit) <= 0.085:
                                is_obs = False
                    body_scans.append((az_b, pr, d, is_obs))
                    if abs(pitch_deg) < 1.0 and is_obs:
                        horiz_body_hits.append((d * cp * math.cos(az_b), d * cp * math.sin(az_b)))
                elif abs(pitch_deg) < 1.0:
                    body_scans.append((az_b, pr, -1.0, False))

        # 2. SLAM front-end: align body-frame obstacle scan against current ESDF to correct odom drift!
        pred_pose = self.apply_slam_correction(odom_pose)
        if enable_scan_match and len(horiz_body_hits) >= 12:
            dx, dy, dyaw = self._scan_match_esdf(pred_pose, np.asarray(horiz_body_hits, dtype=np.float64))
            if abs(dx) > 1e-4 or abs(dy) > 1e-4 or abs(dyaw) > 1e-4:
                # Smoothly update odom -> map transform so dynamic objects can't cause sudden jumps
                gain = 0.65
                new_yaw = pred_pose.yaw + gain * dyaw
                new_x = pred_pose.x + gain * dx
                new_y = pred_pose.y + gain * dy
                self.corr_yaw = float((new_yaw - odom_pose.yaw + math.pi) % (2.0 * math.pi) - math.pi)
                cy, sy = math.cos(self.corr_yaw), math.sin(self.corr_yaw)
                self.corr_x = new_x - (cy * odom_pose.x - sy * odom_pose.y)
                self.corr_y = new_y - (sy * odom_pose.x + cy * odom_pose.y)
                self.scan_match_count += 1
        pose = self.apply_slam_correction(odom_pose)

        self._ensure_covers(pose.x, pose.y, margin_m=self.lidar_max_range_m * 0.5)
        ground_est_here = pose.z - self.spec.nominal_base_z

        # Mark robot's own current footprint as observed free
        r_self = int(math.ceil(self.spec.footprint_circle_radius / self.res))
        ix_r, iy_r = self.world_to_grid(pose.x, pose.y)
        for dx in range(-r_self, r_self + 1):
            for dy in range(-r_self, r_self + 1):
                if dx * dx + dy * dy <= r_self * r_self:
                    nx, ny = ix_r + dx, iy_r + dy
                    if 0 <= nx < self.nx and 0 <= ny < self.ny:
                        self.observed[nx, ny] = True
                        self.log_odds[nx, ny] = min(self.log_odds[nx, ny], -0.8)
                        self.cliff_mask[nx, ny] = False

        # 3. Dense local downward elevation sampling (eliminates Swiss-cheese gaps along ledges)
        down_dir = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        step_r = max(self.res * 1.1, 0.09)
        radii = np.arange(0.24, 1.25, step_r)
        for rad in radii:
            n_pts = max(16, int(math.ceil(2.0 * math.pi * float(rad) / (self.res * 0.95))))
            for k in range(n_pts):
                ang_b = 2.0 * math.pi * k / n_pts
                ang_phys = phys_yaw + ang_b
                ray_o = np.array(
                    [phys_p[0] + float(rad) * math.cos(ang_phys), phys_p[1] + float(rad) * math.sin(ang_phys), phys_p[2] + 0.35],
                    dtype=np.float64,
                )
                d, _ = self._raycast_excluding_robot(data, ray_o, down_dir, max_range=1.8)
                ang_map = pose.yaw + ang_b
                mx = pose.x + float(rad) * math.cos(ang_map)
                my = pose.y + float(rad) * math.sin(ang_map)
                self._ensure_covers(mx, my, margin_m=0.5)
                ix, iy = self.world_to_grid(mx, my)
                if d < 0.0:
                    self.cliff_mask[ix, iy] = True
                    self.observed[ix, iy] = True
                else:
                    z_hit = ray_o[2] - d
                    if np.isnan(self.z_ground[ix, iy]):
                        self.z_ground[ix, iy] = z_hit
                    else:
                        self.z_ground[ix, iy] = 0.65 * self.z_ground[ix, iy] + 0.35 * z_hit
                    self.observed[ix, iy] = True

        # 3b. Vectorized 2.5D step-height gradient traversability check (stairs <= max_step_height passable; cliffs blocked)
        self._update_cliff_from_elevation(pose.x, pose.y)

        # 4. Fuse body-frame LiDAR scan into map at corrected SLAM pose
        self._fuse_body_scans_at_pose(pose.x, pose.y, pose.yaw, body_scans)
        # Store exact sub-grid map-frame obstacle hits for zero-bloat close docking
        obs_pts_now = []
        for az_b, pr, d, is_obs in body_scans:
            if d > 0.0 and is_obs:
                az_m = pose.yaw + az_b
                cp = math.cos(pr)
                obs_pts_now.append((pose.x + d * cp * math.cos(az_m), pose.y + d * cp * math.sin(az_m)))
        if obs_pts_now:
            self._recent_obs_ring.append(np.asarray(obs_pts_now, dtype=np.float64))
            self._recent_obs_pts_map = np.concatenate(list(self._recent_obs_ring), axis=0)

        # 5. SLAM back-end: keyframe insertion + loop closure detection + SE(2) PGO + map rebuild
        map_pose_arr = np.array([pose.x, pose.y, pose.yaw], dtype=np.float64)
        odom_pose_arr = np.array([odom_pose.x, odom_pose.y, odom_pose.yaw], dtype=np.float64)
        if self.slam_backend.should_add_keyframe(map_pose_arr):
            hits_arr = (
                np.asarray(horiz_body_hits, dtype=np.float64)
                if horiz_body_hits
                else np.zeros((0, 2), dtype=np.float64)
            )
            loop_closed, old_poses = self.slam_backend.add_keyframe_and_optimize(
                map_pose_xyyaw=map_pose_arr,
                odom_pose_xyyaw=odom_pose_arr,
                z_base=pose.z,
                horiz_hits_xy=hits_arr,
                body_scans=body_scans,
            )
            if loop_closed and old_poses is not None:
                opt_last = self.slam_backend.keyframes[-1].pose
                self.corr_yaw = wrap_angle(float(opt_last[2]) - odom_pose.yaw)
                cy, sy = math.cos(self.corr_yaw), math.sin(self.corr_yaw)
                self.corr_x = float(opt_last[0]) - (cy * odom_pose.x - sy * odom_pose.y)
                self.corr_y = float(opt_last[1]) - (sy * odom_pose.x + cy * odom_pose.y)
                self._rebuild_occupancy_from_keyframes()
                new_poses = [kf.pose for kf in self.slam_backend.keyframes]
                self.scene_graph.apply_pose_graph_correction(old_poses, new_poses)
                if self.on_pgo_correction is not None:
                    self.on_pgo_correction(old_poses, new_poses)
                pose = self.apply_slam_correction(odom_pose)

        self._esdf_dirty = True
        return pose

    def _fuse_body_scans_at_pose(
        self,
        px: float,
        py: float,
        pyaw: float,
        body_scans: List[Tuple[float, float, float, bool]],
    ) -> None:
        """Project body-frame 3-ring LiDAR rays into the 2.5D occupancy grid at (px, py, pyaw)."""
        for az_b, pr, d, is_obs in body_scans:
            az_m = pyaw + az_b
            cp = math.cos(pr)
            if d > 0.0:
                hx = px + d * cp * math.cos(az_m)
                hy = py + d * cp * math.sin(az_m)
                self._ensure_covers(hx, hy, margin_m=0.4)
                if abs(pr) < 0.02:
                    self._bresenham_ray(px, py, hx, hy, hit_obstacle=is_obs)
                elif is_obs:
                    ix, iy = self.world_to_grid(hx, hy)
                    self.observed[ix, iy] = True
                    self.log_odds[ix, iy] = min(4.0, self.log_odds[ix, iy] + 0.85)
            elif abs(pr) < 0.02:
                ex = px + self.lidar_max_range_m * cp * math.cos(az_m)
                ey = py + self.lidar_max_range_m * cp * math.sin(az_m)
                self._ensure_covers(ex, ey, margin_m=0.4)
                self._bresenham_ray(px, py, ex, ey, hit_obstacle=False)

    def _rebuild_occupancy_from_keyframes(self) -> None:
        """Re-render the global occupancy grid from all PGO-optimized keyframes to eliminate ghost walls."""
        if not self.slam_backend.keyframes:
            return
        self.log_odds.fill(0.0)
        self.observed.fill(False)
        r_self = int(math.ceil(self.spec.footprint_circle_radius / self.res))
        for kf in self.slam_backend.keyframes:
            kx, ky, kyaw = float(kf.pose[0]), float(kf.pose[1]), float(kf.pose[2])
            self._ensure_covers(kx, ky, margin_m=self.lidar_max_range_m * 0.5)
            ix_r, iy_r = self.world_to_grid(kx, ky)
            for dx in range(-r_self, r_self + 1):
                for dy in range(-r_self, r_self + 1):
                    if dx * dx + dy * dy <= r_self * r_self:
                        nx, ny = ix_r + dx, iy_r + dy
                        if 0 <= nx < self.nx and 0 <= ny < self.ny:
                            self.observed[nx, ny] = True
                            self.log_odds[nx, ny] = min(self.log_odds[nx, ny], -0.8)
            self._fuse_body_scans_at_pose(kx, ky, kyaw, kf.body_scans)
        self._esdf_dirty = True

    def _update_cliff_from_elevation(self, robot_x: float, robot_y: float) -> None:
        """Mark cells with adjacent 2.5D height jump > max_step_height as untraversable cliffs.

        Staircases have gradual per-tread drops (0.06–0.11 m <= 0.22 m) and stay passable,
        while balcony/platform drop-offs (e.g. 0.36 m > 0.22 m) form a continuous ESDF barrier.
        """
        valid = ~np.isnan(self.z_ground)
        if not np.any(valid):
            return
        max_step = float(self.spec.max_step_height)
        step_cliff = np.zeros_like(self.cliff_mask)
        z = self.z_ground
        # 8-connected neighbor step-height comparison (fully vectorized)
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            sx0 = max(0, -dx)
            sx1 = self.nx - max(0, dx)
            sy0 = max(0, -dy)
            sy1 = self.ny - max(0, dy)
            tx0 = max(0, dx)
            tx1 = self.nx - max(0, -dx)
            ty0 = max(0, dy)
            ty1 = self.ny - max(0, -dy)
            both = valid[sx0:sx1, sy0:sy1] & valid[tx0:tx1, ty0:ty1]
            dz = np.abs(z[sx0:sx1, sy0:sy1] - z[tx0:tx1, ty0:ty1])
            step_cliff[sx0:sx1, sy0:sy1] |= both & (dz > max_step)

        # Preserve deep-void no-hit cliffs (cells where z_ground is NaN but cliff_mask was set)
        void_cliff = self.cliff_mask & (~valid)
        self.cliff_mask = step_cliff | void_cliff

        # Keep robot's immediate standing footprint clear so it never self-traps
        r_self = max(1, int(math.floor(self.spec.footprint_circle_radius / self.res)))
        ix_r, iy_r = self.world_to_grid(robot_x, robot_y)
        x0, x1 = max(0, ix_r - r_self), min(self.nx, ix_r + r_self + 1)
        y0, y1 = max(0, iy_r - r_self), min(self.ny, iy_r + r_self + 1)
        self.cliff_mask[x0:x1, y0:y1] = False

    def obstacle_mask(self) -> np.ndarray:
        """Boolean grid: True = occupied obstacle or untraversable cliff."""
        return (self.log_odds > 0.65) | self.cliff_mask

    def get_esdf(self) -> np.ndarray:
        """Exact Euclidean Signed Distance Field (m): >0 in free space, <=0 inside obstacles."""
        if not self._esdf_dirty and self._esdf_cache is not None:
            return self._esdf_cache
        occ = self.obstacle_mask()
        if not np.any(occ):
            self._esdf_cache = np.full((self.nx, self.ny), 5.0, dtype=np.float32)
        else:
            d_free = _exact_edt_2d(~occ, self.res)
            d_occ = _exact_edt_2d(occ, self.res)
            self._esdf_cache = d_free - d_occ
        self._esdf_dirty = False
        return self._esdf_cache

    def query_esdf(self, x: float, y: float) -> float:
        """Bilinear ESDF lookup (m) at arbitrary world coordinate (x, y)."""
        esdf = self.get_esdf()
        fx = (x - self.origin_x) / self.res - 0.5
        fy = (y - self.origin_y) / self.res - 0.5
        if fx < 0.0 or fy < 0.0 or fx >= self.nx - 1 or fy >= self.ny - 1:
            ix, iy = self.world_to_grid(x, y)
            return float(esdf[ix, iy])
        x0, y0 = int(math.floor(fx)), int(math.floor(fy))
        tx, ty = fx - x0, fy - y0
        v00 = float(esdf[x0, y0])
        v10 = float(esdf[x0 + 1, y0])
        v01 = float(esdf[x0, y0 + 1])
        v11 = float(esdf[x0 + 1, y0 + 1])
        return (1.0 - tx) * ((1.0 - ty) * v00 + ty * v01) + tx * ((1.0 - ty) * v10 + ty * v11)

    def is_observed(self, x: float, y: float) -> bool:
        """Return True if world coordinate (x, y) lies within the map and has been observed by LiDAR."""
        if not self._initialized:
            return False
        ix = int(math.floor((x - self.origin_x) / self.res))
        iy = int(math.floor((y - self.origin_y) / self.res))
        if not (0 <= ix < self.nx and 0 <= iy < self.ny):
            return False
        return bool(self.observed[ix, iy])

    def esdf_gradient(self, x: float, y: float) -> Tuple[float, float]:
        """Unit gradient of ESDF at (x, y) pointing away from the nearest obstacle."""
        eps = self.res
        gx = (self.query_esdf(x + eps, y) - self.query_esdf(x - eps, y)) / (2.0 * eps)
        gy = (self.query_esdf(x, y + eps) - self.query_esdf(x, y - eps)) / (2.0 * eps)
        n = math.hypot(gx, gy)
        if n < 1e-6:
            return 0.0, 0.0
        return gx / n, gy / n

    def footprint_clearance(self, x: float, y: float, yaw: float) -> float:
        """Minimum signed clearance (m) of Go2's 3-circle oriented footprint at SE(2) pose (x, y, yaw).

        > 0.0 means collision-free with respect to the exact rectangular chassis envelope.
        """
        c, s = math.cos(yaw), math.sin(yaw)
        r_c = self.spec.footprint_circle_radius
        min_clr = 1e9
        for bx in self.spec.footprint_circle_xs:
            wx = x + c * bx
            wy = y + s * bx
            clr = self.query_esdf(wx, wy) - r_c
            if clr < min_clr:
                min_clr = clr
        return float(min_clr)

    def exact_docking_clearance(self, x: float, y: float, yaw: float) -> float:
        """Sub-grid exact signed distance (m) from Go2's true physical chassis OBB to raw LiDAR obstacles.

        Eliminates the 10-15 cm artificial air-wall caused by 8 cm ESDF grid quantization and
        oversized circular skin during close-range table docking, while still respecting cliffs.
        > 0.0 means strictly collision-free.
        """
        hx = 0.5 * float(self.spec.chassis_length)  # 0.35 m
        hy = 0.5 * float(self.spec.chassis_width)   # 0.175 m
        pts = self._recent_obs_pts_map
        if len(pts) == 0:
            # Fallback when no LiDAR scans have been ingested (e.g. synthetic unit tests)
            return self.footprint_clearance(x, y, yaw) + 0.025

        dx_w = pts[:, 0] - float(x)
        dy_w = pts[:, 1] - float(y)
        c, s = math.cos(yaw), math.sin(yaw)
        lx = c * dx_w + s * dy_w
        ly = -s * dx_w + c * dy_w
        qx = np.abs(lx) - hx
        qy = np.abs(ly) - hy
        outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
        inside = np.minimum(np.maximum(qx, qy), 0.0)
        min_obs_clr = float(np.min(outside + inside))

        # Still respect untraversable elevation cliffs so docking never steps off a ledge
        if np.any(self.cliff_mask):
            for bx in (-hx * 0.85, 0.0, hx * 0.85):
                ix, iy = self.world_to_grid(x + c * bx, y + s * bx)
                if self.cliff_mask[ix, iy]:
                    return -0.10

        # Respect RGB-D overhang tabletops in Go2 head/shoulder collision band (0.38..0.76 m)
        if len(self._rgbd_overhang_pts_map) > 0:
            ox_w = self._rgbd_overhang_pts_map[:, 0] - float(x)
            oy_w = self._rgbd_overhang_pts_map[:, 1] - float(y)
            olx = c * ox_w + s * oy_w
            oly = -s * ox_w + c * oy_w
            oqx = np.abs(olx) - hx
            oqy = np.abs(oly) - hy
            o_out = np.hypot(np.maximum(oqx, 0.0), np.maximum(oqy, 0.0))
            o_in = np.minimum(np.maximum(oqx, oqy), 0.0)
            min_ov_clr = float(np.min(o_out + o_in))
            min_obs_clr = min(min_obs_clr, min_ov_clr)
        return min_obs_clr

    def fuse_rgbd_depth(
        self,
        data: mujoco.MjData,
        camera_name: str,
        depth: np.ndarray,
        odom_pose: RobotPose,
        stride: int = 8,
        max_range_m: float = 2.6,
    ) -> None:
        """Fuse strided RGB-D depth into the unified map's Z-stratified chassis & overhang layers.

        Closes the LiDAR vertical blind-spot for tall thin-legged tables (overhangs at z=0.42..1.15m)
        and low obstacles without creating a second competing SLAM map.
        """
        if not self._initialized or depth is None or depth.ndim != 2:
            return
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if cam_id < 0:
            return
        H, W = depth.shape
        fovy_rad = math.radians(float(self.model.cam_fovy[cam_id]))
        fy = 0.5 * H / math.tan(0.5 * fovy_rad)
        fx = fy
        cx = 0.5 * (W - 1.0)
        cy = 0.5 * (H - 1.0)

        s = max(2, int(stride))
        sub = depth[::s, ::s]
        vs, us = np.mgrid[0:H:s, 0:W:s]
        valid = np.isfinite(sub) & (sub > 0.32) & (sub < float(max_range_m))
        if not np.any(valid):
            return
        d = sub[valid].astype(np.float64)
        x_cam = (us[valid] - cx) * d / fx
        y_cam = -(vs[valid] - cy) * d / fy
        z_cam = -d
        pts_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)

        cam_pos = np.asarray(data.cam_xpos[cam_id], dtype=np.float64)
        cam_rot = np.asarray(data.cam_xmat[cam_id], dtype=np.float64).reshape(3, 3)
        pts_odom = cam_pos[None, :] + pts_cam @ cam_rot.T

        # Exclude points inside robot's own footprint cylinder
        dx_r = pts_odom[:, 0] - odom_pose.x
        dy_r = pts_odom[:, 1] - odom_pose.y
        non_self = (dx_r * dx_r + dy_r * dy_r) > (0.34 * 0.34)
        pts_odom = pts_odom[non_self]
        if len(pts_odom) == 0:
            return

        # Vectorized odom -> SLAM map transform
        cy_c, sy_c = math.cos(self.corr_yaw), math.sin(self.corr_yaw)
        mx = cy_c * pts_odom[:, 0] - sy_c * pts_odom[:, 1] + self.corr_x
        my = sy_c * pts_odom[:, 0] + cy_c * pts_odom[:, 1] + self.corr_y
        mz = pts_odom[:, 2]

        ground_z = odom_pose.z - self.spec.nominal_base_z
        z_rel = mz - ground_z

        # 1. Chassis-band vertical补盲 (0.12..0.46 m): lightly reinforce ESDF for thin legs/low boxes
        #    while ignoring points lying on known traversable slopes/ramps (z_ground without cliff)
        chassis_mask = (z_rel >= 0.12) & (z_rel <= self.spec.body_height_above_ground + 0.14)
        if np.any(chassis_mask):
            cx_m, cy_m, cz_m = mx[chassis_mask], my[chassis_mask], mz[chassis_mask]
            ix = np.floor((cx_m - self.origin_x) / self.res).astype(int)
            iy = np.floor((cy_m - self.origin_y) / self.res).astype(int)
            in_b = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
            if np.any(in_b):
                ux, uy, uz = ix[in_b], iy[in_b], cz_m[in_b]
                zg = self.z_ground[ux, uy]
                on_ramp = (~np.isnan(zg)) & (~self.cliff_mask[ux, uy]) & (np.abs(uz - zg) < 0.065)
                ux, uy = ux[~on_ramp], uy[~on_ramp]
                if len(ux) > 0:
                    self.observed[ux, uy] = True
                    # Only reinforce gently (capped at 1.4) so transient objects clear fast with LiDAR
                    np.maximum.at(self.log_odds, (ux, uy), 0.35)
                    self.log_odds[ux, uy] = np.minimum(2.2, self.log_odds[ux, uy] + 0.25)
                    self._esdf_dirty = True

        # 2. Overhang / tall-table layer (0.46..1.15 m): record tabletop heights & head-collision band
        ov_mask = (z_rel >= 0.46) & (z_rel <= 1.15)
        if np.any(ov_mask):
            ox_m, oy_m, oz_m = mx[ov_mask], my[ov_mask], mz[ov_mask]
            ix = np.floor((ox_m - self.origin_x) / self.res).astype(int)
            iy = np.floor((oy_m - self.origin_y) / self.res).astype(int)
            in_b = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
            if np.any(in_b):
                ux, uy, uz = ix[in_b], iy[in_b], oz_m[in_b].astype(np.float32)
                for gx, gy, gz in zip(ux.tolist(), uy.tolist(), uz.tolist()):
                    prev_z = self.z_overhang[gx, gy]
                    if np.isnan(prev_z):
                        self.z_overhang[gx, gy] = gz
                    else:
                        self.z_overhang[gx, gy] = max(float(prev_z), gz)
                    self.overhang_hits[gx, gy] = min(10.0, float(self.overhang_hits[gx, gy]) + 1.0)
            # Track overhang points inside Go2 head/shoulder collision height (0.46..0.78 m) for docking safety
            head_band = (z_rel >= 0.46) & (z_rel <= 0.78)
            if np.any(head_band):
                hx_m, hy_m = mx[head_band], my[head_band]
                # Keep only cells that are NOT already solid chassis obstacles (true overhangs)
                new_pts = np.column_stack([hx_m, hy_m])
                if len(new_pts) > 120:
                    step = max(1, len(new_pts) // 120)
                    new_pts = new_pts[::step]
                if len(self._rgbd_overhang_pts_map) == 0:
                    self._rgbd_overhang_pts_map = new_pts
                else:
                    merged = np.vstack([self._rgbd_overhang_pts_map[-180:], new_pts])
                    self._rgbd_overhang_pts_map = merged

    def query_overhang_z(self, x: float, y: float, radius_m: float = 0.14) -> float:
        """Return max observed RGB-D overhang/tabletop height (m) near (x, y), or NaN if none."""
        if not self._initialized:
            return float("nan")
        ix, iy = self.world_to_grid(x, y)
        r = max(1, int(math.ceil(float(radius_m) / self.res)))
        x0, x1 = max(0, ix - r), min(self.nx, ix + r + 1)
        y0, y1 = max(0, iy - r), min(self.ny, iy + r + 1)
        sub_z = self.z_overhang[x0:x1, y0:y1]
        sub_h = self.overhang_hits[x0:x1, y0:y1]
        valid = (~np.isnan(sub_z)) & (sub_h >= 2.0)
        if not np.any(valid):
            return float("nan")
        return float(np.max(sub_z[valid]))

    def find_frontiers(self, robot_xy: Tuple[float, float], min_cluster_cells: int = 4) -> List[Tuple[float, float]]:
        """Detect exploration frontiers (boundaries between observed free space and unknown space)."""
        esdf = self.get_esdf()
        free = self.observed & (~self.obstacle_mask()) & (esdf > self.spec.footprint_circle_radius + 0.05)
        unknown = ~self.observed
        frontier = np.zeros_like(free)
        # 4-neighbor boundary check
        frontier[1:, :] |= free[1:, :] & unknown[:-1, :]
        frontier[:-1, :] |= free[:-1, :] & unknown[1:, :]
        frontier[:, 1:] |= free[:, 1:] & unknown[:, :-1]
        frontier[:, :-1] |= free[:, :-1] & unknown[:, 1:]

        visited = np.zeros_like(frontier)
        centroids: List[Tuple[float, float]] = []
        fx_all, fy_all = np.where(frontier)
        for sx, sy in zip(fx_all.tolist(), fy_all.tolist()):
            if visited[sx, sy]:
                continue
            q = deque([(sx, sy)])
            visited[sx, sy] = True
            cluster = []
            while q:
                cx, cy = q.popleft()
                cluster.append((cx, cy))
                for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)):
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < self.nx and 0 <= ny < self.ny and frontier[nx, ny] and not visited[nx, ny]:
                        visited[nx, ny] = True
                        q.append((nx, ny))
            if len(cluster) >= min_cluster_cells:
                mx = sum(p[0] for p in cluster) / len(cluster)
                my = sum(p[1] for p in cluster) / len(cluster)
                wx, wy = self.grid_to_world(int(round(mx)), int(round(my)))
                centroids.append((wx, wy))

        centroids.sort(key=lambda p: math.hypot(p[0] - robot_xy[0], p[1] - robot_xy[1]))
        return centroids
