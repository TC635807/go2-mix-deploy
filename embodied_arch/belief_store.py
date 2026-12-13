"""Independent World Belief Store & Inverse-Variance Target Fusion.

Decouples perception sources (low-rate VLM semantics, mid-rate RGB-D geometry,
high-rate SLAM/odometry, 500 Hz force-residual contact observer) from decision
controllers (navigation, active gaze, grasping, placement).

Key invariant:
  - No controller consumes a one-shot perception snapshot blindly.
  - Every observation carries an explicit spatial uncertainty ``pos_std_m``.
  - Fusion uses inverse-variance weighting so a close-up eye-in-hand RGB-D
    measurement (std ~ 0.008 m) cleanly overrides a coarse far-range VLM
    estimate (std ~ 0.08 m) instead of averaging them 50/50.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional

import numpy as np

from .perception_map import SemanticNode, SemanticSceneGraph


class ContactState(str, Enum):
    FREE = "FREE"
    LIGHT_TOUCH = "LIGHT_TOUCH"
    CLAMPED = "CLAMPED"
    COLLISION = "COLLISION"


@dataclass
class TargetBelief:
    """Fused 3D geometric & semantic belief for a tracked object/surface in map frame."""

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

    @property
    def variance(self) -> float:
        s = max(float(self.pos_std_m), 1e-3)
        return s * s


@dataclass
class RobotBeliefSnapshot:
    """Latest proprioceptive & contact state shared across all reactive controllers."""

    sim_time: float = 0.0
    holding_object: bool = False
    contact_state: ContactState = ContactState.FREE
    ee_force_n: float = 0.0
    arm_in_safe_envelope: bool = True
    fallen: bool = False


class BeliefStore:
    """Shared asynchronous belief store backed by inverse-variance fusion."""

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

        prev = self.targets.get(label)
        if prev is not None and not prev.stale:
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
            )
        else:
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
        if b is not None and (allow_stale or not b.stale):
            return b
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

    def mark_stale(self, label: str) -> None:
        if label in self.targets:
            self.targets[label].stale = True
            self.targets[label].pos_std_m = max(self.targets[label].pos_std_m, 0.15)
        if self.scene_graph is not None:
            self.scene_graph.mark_stale(label)

    def inflate_uncertainty(self, label: str, add_std_m: float = 0.04) -> None:
        """Called when base moved or object may have shifted, encouraging re-measurement."""
        b = self.targets.get(label)
        if b is not None:
            b.pos_std_m = math.hypot(b.pos_std_m, float(add_std_m))
