"""Independent World Belief Store, Inverse-Variance Fusion & Depth-Frustum Maintenance.

Decouples perception sources (low-rate VLM semantics, mid-rate RGB-D geometry,
high-rate SLAM/odometry, 500 Hz force-residual contact observer) from decision
controllers (navigation, active gaze, grasping, placement).

Key invariants:
  - No controller consumes a one-shot perception snapshot blindly.
  - Every observation carries an explicit spatial uncertainty ``pos_std_m``,
    appearance signature ``color_rgb``, lifecycle state, and Bayesian existence
    log-odds ``exist_log_odds``.
  - Fusion uses inverse-variance weighting so a close-up eye-in-hand RGB-D
    measurement (std ~ 0.008 m) cleanly overrides a coarse far-range VLM
    estimate (std ~ 0.08 m) instead of averaging them 50/50.
  - Semantic Depth-Frustum Negative Carving (analogous to SLAM free-space
    ray-clearing) erodes ``exist_log_odds`` whenever a camera depth ray passes
    cleanly through a remembered object's 3D volume, auto-invalidating moved or
    removed objects without extra LLM calls.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence

import mujoco
import numpy as np

from .perception_map import SemanticNode, SemanticSceneGraph
from .slam_backend import wrap_angle


class ContactState(str, Enum):
    FREE = "FREE"
    LIGHT_TOUCH = "LIGHT_TOUCH"
    CLAMPED = "CLAMPED"
    COLLISION = "COLLISION"


class ObjectLifecycle(str, Enum):
    OBSERVED = "OBSERVED"
    NEEDS_REVERIFY = "NEEDS_REVERIFY"
    HELD_BY_ROBOT = "HELD_BY_ROBOT"
    DROPPED_SEARCH = "DROPPED_SEARCH"
    MISSING = "MISSING"


@dataclass
class TargetBelief:
    """Fused 3D geometric, semantic, and appearance belief for a tracked entity in map frame."""

    label: str
    pos_map: np.ndarray            # (3,) fused 3D centroid in map frame
    normal_map: np.ndarray         # (3,) unit surface/approach normal in map frame
    extents: np.ndarray            # (3,) half-extents (hx, hy, hz)
    support_z: float = float("nan")
    pos_std_m: float = 0.08        # spatial 1-sigma uncertainty (m)
    yaw_principal_rad: Optional[float] = None  # OBB short/major axis yaw in map frame
    confidence: float = 0.5
    source: str = "unknown"
    last_update_t: float = 0.0
    updates: int = 1
    stale: bool = False
    mode: str = "object"
    lifecycle: ObjectLifecycle = ObjectLifecycle.OBSERVED
    exist_log_odds: float = 2.0
    color_rgb: Optional[np.ndarray] = None  # (3,) normalized foreground RGB in [0, 1]
    drop_hint_map: Optional[np.ndarray] = None  # (3,) approximate drop spot in map frame
    last_known_pos_map: Optional[np.ndarray] = None  # (3,) preserved pose for targeted re-verification

    @property
    def variance(self) -> float:
        s = max(float(self.pos_std_m), 1e-3)
        return s * s


@dataclass
class RobotBeliefSnapshot:
    """Latest proprioceptive & contact state shared across all reactive controllers."""

    sim_time: float = 0.0
    holding_object: bool = False
    carried_label: str = ""
    contact_state: ContactState = ContactState.FREE
    ee_force_n: float = 0.0
    arm_in_safe_envelope: bool = True
    fallen: bool = False
    q_grip_ref: float = 0.0
    q_grip_now: float = 0.0
    grip_slip_rad: float = 0.0
    slip_warning: bool = False
    object_dropped: bool = False
    last_drop_pos_map: Optional[np.ndarray] = None
    estimated_payload_kg: float = 0.0


class BeliefStore:
    """Shared asynchronous belief store backed by inverse-variance fusion & depth carving."""

    def __init__(self, scene_graph: Optional[SemanticSceneGraph] = None):
        self.scene_graph = scene_graph
        self.targets: Dict[str, TargetBelief] = {}
        self.robot = RobotBeliefSnapshot()

    def clear(self) -> None:
        self.targets.clear()
        self.robot = RobotBeliefSnapshot()

    def update_target(
        self,
        label: str,
        pos_map: np.ndarray,
        normal_map: Optional[np.ndarray] = None,
        extents: Optional[np.ndarray] = None,
        support_z: float = float("nan"),
        pos_std_m: float = 0.05,
        confidence: float = 0.85,
        sim_time: float = 0.0,
        source: str = "rgbd",
        mode: str = "object",
        yaw_principal_rad: Optional[float] = None,
        color_rgb: Optional[np.ndarray] = None,
        sync_scene_graph: bool = True,
    ) -> TargetBelief:
        """Fuse a new 3D observation into the belief for ``label`` using inverse-variance weighting."""
        pos = np.asarray(pos_map, dtype=np.float64).reshape(3)
        nrm = (
            np.asarray(normal_map, dtype=np.float64).reshape(3)
            if normal_map is not None
            else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        )
        nn = float(np.linalg.norm(nrm))
        if nn > 1e-6:
            nrm = nrm / nn
        ext = (
            np.asarray(extents, dtype=np.float64).reshape(3)
            if extents is not None
            else np.array([0.04, 0.04, 0.05], dtype=np.float64)
        )
        std_new = max(float(pos_std_m), 0.004)
        var_new = std_new * std_new
        col_new = np.asarray(color_rgb, dtype=np.float64).reshape(3) if color_rgb is not None else None

        prev = self.targets.get(label)
        if prev is not None and not prev.stale and prev.lifecycle == ObjectLifecycle.OBSERVED:
            dist = float(np.linalg.norm(prev.pos_map - pos))
            # If the object jumped significantly (>0.35m) or new observation is much sharper,
            # reset variance instead of dragging the new estimate toward an obsolete position.
            if dist > 0.35 or (std_new <= 0.35 * prev.pos_std_m):
                w_new = 1.0
                var_fused = var_new
            else:
                var_old = prev.variance
                w_new = var_old / (var_old + var_new)
                var_fused = (var_old * var_new) / (var_old + var_new)
            fused_pos = (1.0 - w_new) * prev.pos_map + w_new * pos
            fused_nrm = (1.0 - w_new) * prev.normal_map + w_new * nrm
            fn = float(np.linalg.norm(fused_nrm))
            if fn > 1e-6:
                fused_nrm /= fn
            fused_ext = (1.0 - w_new) * prev.extents + w_new * ext
            fused_sup = support_z if not math.isnan(support_z) else prev.support_z
            if not math.isnan(support_z) and not math.isnan(prev.support_z) and w_new < 0.99:
                fused_sup = (1.0 - w_new) * prev.support_z + w_new * support_z
            fused_col = (
                col_new.copy()
                if col_new is not None and (prev.color_rgb is None or w_new >= 0.8)
                else (
                    (1.0 - 0.5 * w_new) * prev.color_rgb + (0.5 * w_new) * col_new
                    if (col_new is not None and prev.color_rgb is not None)
                    else (prev.color_rgb.copy() if prev.color_rgb is not None else None)
                )
            )
            belief = TargetBelief(
                label=label,
                pos_map=fused_pos,
                normal_map=fused_nrm,
                extents=fused_ext,
                support_z=fused_sup,
                pos_std_m=max(0.004, math.sqrt(var_fused)),
                yaw_principal_rad=yaw_principal_rad if yaw_principal_rad is not None else prev.yaw_principal_rad,
                confidence=max(prev.confidence, float(confidence)),
                source=source,
                last_update_t=float(sim_time),
                updates=prev.updates + 1,
                stale=False,
                mode=mode,
                lifecycle=ObjectLifecycle.OBSERVED,
                exist_log_odds=min(4.0, max(prev.exist_log_odds, 0.5) + 1.5),
                color_rgb=fused_col,
                drop_hint_map=None,
                last_known_pos_map=fused_pos.copy(),
            )
        else:
            prev_col = prev.color_rgb.copy() if (prev is not None and prev.color_rgb is not None) else None
            belief = TargetBelief(
                label=label,
                pos_map=pos.copy(),
                normal_map=nrm.copy(),
                extents=ext.copy(),
                support_z=float(support_z),
                pos_std_m=std_new,
                yaw_principal_rad=yaw_principal_rad,
                confidence=float(confidence),
                source=source,
                last_update_t=float(sim_time),
                updates=1,
                stale=False,
                mode=mode,
                lifecycle=ObjectLifecycle.OBSERVED,
                exist_log_odds=2.2,
                color_rgb=col_new.copy() if col_new is not None else prev_col,
                drop_hint_map=None,
                last_known_pos_map=pos.copy(),
            )

        self.targets[label] = belief

        if sync_scene_graph and self.scene_graph is not None:
            node = self.scene_graph.upsert(
                label=label,
                pos_3d=belief.pos_map,
                normal_3d=belief.normal_map,
                extents_3d=belief.extents,
                confidence=belief.confidence,
                sim_time=sim_time,
                attributes={
                    "support_z": belief.support_z,
                    "mode": mode,
                    "pos_std_m": round(belief.pos_std_m, 4),
                    "source": source,
                },
            )
            # Keep SceneGraph node exactly aligned with the inverse-variance fused belief
            node.pos_3d = belief.pos_map.copy()
            node.normal_3d = belief.normal_map.copy()
            node.extents_3d = belief.extents.copy()
        return belief

    def get_target(self, label: str, allow_stale: bool = False) -> Optional[TargetBelief]:
        b = self.targets.get(label)
        if b is not None:
            if allow_stale or (not b.stale and b.lifecycle == ObjectLifecycle.OBSERVED):
                return b
            return None
        # Lazy hydrate from SemanticSceneGraph if populated externally
        if self.scene_graph is not None:
            node: Optional[SemanticNode] = self.scene_graph.query(label, allow_stale=allow_stale)
            if node is not None:
                return self.update_target(
                    label=label,
                    pos_map=node.pos_3d,
                    normal_map=node.normal_3d,
                    extents=node.extents_3d,
                    support_z=float(node.attributes.get("support_z", float("nan"))),
                    pos_std_m=float(node.attributes.get("pos_std_m", 0.06)),
                    confidence=node.confidence,
                    sim_time=node.last_seen_t,
                    source=str(node.attributes.get("source", "scene_graph")),
                    mode=str(node.attributes.get("mode", "object")),
                    sync_scene_graph=False,
                )
        return None

    def get_drop_hint(self, label: str) -> Optional[np.ndarray]:
        """Return approximate map-frame drop coordinates if this object was recently dropped."""
        b = self.targets.get(label)
        if b is not None and b.drop_hint_map is not None:
            return b.drop_hint_map.copy()
        if self.robot.last_drop_pos_map is not None:
            return self.robot.last_drop_pos_map.copy()
        return None

    def get_last_known_pos(self, label: str) -> Optional[np.ndarray]:
        """Return last known map-frame 3D position for targeted re-verification (e.g. after GRASP_MISSED).

        Returns None if the object was explicitly proven MISSING (depth-carved empty) or HELD_BY_ROBOT.
        """
        b = self.targets.get(label)
        if b is None:
            return None
        if b.lifecycle in (ObjectLifecycle.MISSING, ObjectLifecycle.HELD_BY_ROBOT):
            return None
        if b.last_known_pos_map is not None:
            return b.last_known_pos_map.copy()
        return b.pos_map.copy()

    def mark_needs_reverify(self, label: str) -> None:
        """Soft invalidation: object likely stayed in place (e.g. grasp miss), so require a direct look-at
        re-verification instead of wiping memory and triggering a blind 360-deg spin!
        """
        if not label:
            return
        if label in self.targets:
            b = self.targets[label]
            if b.last_known_pos_map is None:
                b.last_known_pos_map = b.pos_map.copy()
            b.stale = True
            b.lifecycle = ObjectLifecycle.NEEDS_REVERIFY
            b.pos_std_m = max(b.pos_std_m, 0.08)

    def mark_stale(self, label: str) -> None:
        if not label:
            return
        if label in self.targets:
            self.targets[label].stale = True
            self.targets[label].lifecycle = ObjectLifecycle.MISSING
            self.targets[label].exist_log_odds = min(self.targets[label].exist_log_odds, -1.5)
            self.targets[label].pos_std_m = max(self.targets[label].pos_std_m, 0.15)
        if self.scene_graph is not None:
            self.scene_graph.mark_stale(label)

    def mark_held(self, label: str) -> None:
        """Physically consistent update: picked object is no longer sitting at its old table pose."""
        if not label:
            return
        self.robot.carried_label = label
        if label in self.targets:
            b = self.targets[label]
            b.stale = True
            b.lifecycle = ObjectLifecycle.HELD_BY_ROBOT
            b.exist_log_odds = -2.0
            b.drop_hint_map = None
        if self.scene_graph is not None:
            self.scene_graph.mark_stale(label)

    def mark_dropped(self, label: str, drop_pos_map: Optional[np.ndarray] = None) -> None:
        """Physically consistent update on proprioceptive slip-drop: evict old pose & record drop hint."""
        hint = np.asarray(drop_pos_map, dtype=np.float64).reshape(3) if drop_pos_map is not None else None
        self.robot.carried_label = ""
        self.robot.last_drop_pos_map = hint.copy() if hint is not None else None
        if label:
            if label in self.targets:
                b = self.targets[label]
                b.stale = True
                b.lifecycle = ObjectLifecycle.DROPPED_SEARCH
                b.exist_log_odds = -2.0
                b.pos_std_m = max(b.pos_std_m, 0.35)
                b.drop_hint_map = hint.copy() if hint is not None else None
            if self.scene_graph is not None:
                # Fully remove old table node so SceneGraph never drags robot back to empty table
                self.scene_graph.remove_label(label)

    def inflate_uncertainty(self, label: str, add_std_m: float = 0.04) -> None:
        """Called when base moved or object may have shifted, encouraging re-measurement."""
        b = self.targets.get(label)
        if b is not None:
            b.pos_std_m = math.hypot(b.pos_std_m, float(add_std_m))

    def apply_pose_graph_correction(
        self,
        old_poses: List[np.ndarray],
        new_poses: List[np.ndarray],
    ) -> None:
        """Synchronize stored TargetBelief map coordinates with SLAM PGO loop-closure corrections."""
        if not self.targets or not old_poses or len(old_poses) != len(new_poses):
            return
        old_xy = np.asarray([[p[0], p[1]] for p in old_poses], dtype=np.float64)
        for b in self.targets.values():
            dists = np.hypot(old_xy[:, 0] - b.pos_map[0], old_xy[:, 1] - b.pos_map[1])
            k = int(np.argmin(dists))
            p_old = old_poses[k]
            p_new = new_poses[k]
            dyaw = wrap_angle(float(p_new[2] - p_old[2]))
            c, s = math.cos(dyaw), math.sin(dyaw)
            rx = float(b.pos_map[0] - p_old[0])
            ry = float(b.pos_map[1] - p_old[1])
            b.pos_map[0] = float(p_new[0]) + c * rx - s * ry
            b.pos_map[1] = float(p_new[1]) + s * rx + c * ry
            nx_v, ny_v = float(b.normal_map[0]), float(b.normal_map[1])
            b.normal_map[0] = c * nx_v - s * ny_v
            b.normal_map[1] = s * nx_v + c * ny_v
            if b.drop_hint_map is not None:
                hx = float(b.drop_hint_map[0] - p_old[0])
                hy = float(b.drop_hint_map[1] - p_old[1])
                b.drop_hint_map[0] = float(p_new[0]) + c * hx - s * hy
                b.drop_hint_map[1] = float(p_new[1]) + s * hx + c * hy
            if b.last_known_pos_map is not None:
                lx = float(b.last_known_pos_map[0] - p_old[0])
                ly = float(b.last_known_pos_map[1] - p_old[1])
                b.last_known_pos_map[0] = float(p_new[0]) + c * lx - s * ly
                b.last_known_pos_map[1] = float(p_new[1]) + s * lx + c * ly

    @staticmethod
    def _project_and_sample_depth(
        model: mujoco.MjModel,
        data: mujoco.MjData,
        camera_name: str,
        depth: np.ndarray,
        pos_odom: np.ndarray,
        half_patch: int = 3,
    ) -> Optional[tuple]:
        """Project ``pos_odom`` into ``camera_name`` and return ``(d_exp, valid_depths)`` or None if outside FOV."""
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if cam_id < 0 or depth is None or depth.ndim != 2:
            return None
        H, W = depth.shape
        cam_pos = np.asarray(data.cam_xpos[cam_id], dtype=np.float64)
        cam_rot = np.asarray(data.cam_xmat[cam_id], dtype=np.float64).reshape(3, 3)
        p_rel = cam_rot.T @ (np.asarray(pos_odom, dtype=np.float64).reshape(3) - cam_pos)
        d_exp = float(-p_rel[2])
        if d_exp < 0.20 or d_exp > 2.80:
            return None

        fovy_rad = math.radians(float(model.cam_fovy[cam_id]))
        fy = 0.5 * H / math.tan(0.5 * fovy_rad)
        fx = fy
        cx = 0.5 * (W - 1.0)
        cy = 0.5 * (H - 1.0)
        u = cx + p_rel[0] * fx / d_exp
        v = cy - p_rel[1] * fy / d_exp
        margin = max(12, half_patch + 4)
        if u < margin or u > (W - 1 - margin) or v < margin or v > (H - 1 - margin):
            return None

        iu, iv = int(round(u)), int(round(v))
        patch = depth[iv - half_patch : iv + half_patch + 1, iu - half_patch : iu + half_patch + 1]
        valid = patch[np.isfinite(patch) & (patch > 0.12) & (patch < 5.0)]
        if len(valid) < 5:
            return None
        return d_exp, valid

    def check_target_physically_present_in_depth(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        camera_name: str,
        depth: np.ndarray,
        pos_odom: np.ndarray,
        extents: Optional[np.ndarray] = None,
    ) -> Optional[bool]:
        """Fast geometric presence check at ``pos_odom`` using current depth image.

        Returns:
          - ``False`` if depth rays clearly pierce past the expected object volume (empty space!).
          - ``True`` if solid geometry exists at the expected depth (or foreground occludes it).
          - ``None`` if target is outside camera FOV / invalid depth (inconclusive).
        """
        proj = self._project_and_sample_depth(model, data, camera_name, depth, pos_odom, half_patch=4)
        if proj is None:
            return None
        d_exp, valid = proj
        half_r = float(np.max(extents[:2])) if extents is not None else 0.045
        half_r = float(np.clip(half_r, 0.025, 0.10))
        pierced_ratio = float(np.mean(valid > (d_exp + half_r + 0.055)))
        if pierced_ratio >= 0.65:
            return False
        return True

    def carve_from_depth_frustum(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        camera_name: str,
        depth: np.ndarray,
        emap: Any,
        sim_time: float = 0.0,
        skip_labels: Sequence[str] = (),
    ) -> List[str]:
        """Semantic Depth-Frustum Negative Carving (free-space ray verification without LLM).

        Projects every active movable object belief into the current depth camera; if depth rays
        cleanly pierce through its remembered 3D volume, erodes ``exist_log_odds`` and marks the
        belief ``MISSING / stale`` once evidence drops below threshold. Occluded objects are untouched.
        """
        carved: List[str] = []
        skip_set = set(skip_labels)
        if self.robot.carried_label:
            skip_set.add(self.robot.carried_label)

        for label, b in list(self.targets.items()):
            if b.stale or b.mode != "object" or b.lifecycle != ObjectLifecycle.OBSERVED or label in skip_set:
                continue
            pos_odom = emap.map_point_to_odom(b.pos_map) if emap is not None else b.pos_map
            proj = self._project_and_sample_depth(model, data, camera_name, depth, pos_odom, half_patch=3)
            if proj is None:
                continue
            d_exp, valid = proj
            half_r = float(np.clip(float(np.max(b.extents[:2])), 0.025, 0.10))
            d_med = float(np.median(valid))
            pierced_ratio = float(np.mean(valid > (d_exp + half_r + 0.055)))

            if pierced_ratio >= 0.65:
                # Ray pierced cleanly through remembered object volume -> strong negative evidence
                b.exist_log_odds -= 1.8
                if b.exist_log_odds <= -1.0:
                    self.mark_stale(label)
                    carved.append(label)
                    print(
                        f"  [BELIEF-CARVE t={sim_time:.2f}s] {label} pierced empty in {camera_name} "
                        f"(d_exp={d_exp:.2f}m, d_meas={d_med:.2f}m) -> marked MISSING/stale",
                        flush=True,
                    )
            elif abs(d_med - d_exp) <= (half_r + 0.055):
                # Consistent solid surface at remembered position -> mildly reinforce presence
                b.exist_log_odds = min(4.0, b.exist_log_odds + 0.35)
            # Else (d_med < d_exp - half_r - 0.055): occluded by foreground object -> preserve belief!
        return carved
