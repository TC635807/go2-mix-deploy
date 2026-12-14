#!/usr/bin/env python3
"""Reusable glue between Google Scanned Objects (GSO) meshes and the Go2 + Z1 MuJoCo scenes.

The assets are downloaded by ``scripts/fetch_gso_assets.py`` into the git-ignored
``third_party/mujoco_scanned_objects/models/<model_name>/`` folder.  This module never
downloads anything: it only parses ``model.obj`` / ``model_collision_*.obj``, computes the
true metric AABB, and attaches the model to an ``mujoco.MjSpec`` with physically sane
mass, friction and contact parameters.

Why a custom attach path instead of loading ``model.xml`` directly?
  * The stock GSO XML has 32 V-HACD collision meshes per object but no mass/density and no
    free joint; MuJoCo's default density makes a mug weigh ~0.49 kg and a bowl ~1.1 kg.
  * We need exact bottom-face placement (``support_z - z_min*scale + 2 mm``) so objects do
    not spawn inside the table and get launched by the first contact.
  * We need the visual mesh (group 2) to stay renderable by ``head_cam`` / ``wrist_cam``
    while collision meshes (group 3) stay invisible but collide.

Zero scene priors: nothing here knows where an object is used; callers pass the pose.
"""

from __future__ import annotations

import functools
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

DEPLOY_ROOT = Path(__file__).resolve().parents[1]
GSO_ROOT = DEPLOY_ROOT / "third_party/mujoco_scanned_objects"
GSO_MODELS_DIR = GSO_ROOT / "models"

# Physical contact parameters used for every GSO object (chosen for 1 kHz Z1 pad grasping).
GSO_CONDIM = 6
GSO_FRICTION = [2.2, 0.05, 0.015]
GSO_SOLREF = [0.006, 1.0]
GSO_SOLIMP = [0.95, 0.99, 0.001, 0.5, 2.0]


def model_dir(model_name: str) -> Path:
    return GSO_MODELS_DIR / model_name


def model_available(model_name: str) -> bool:
    d = model_dir(model_name)
    return (d / "model.xml").is_file() and (d / "model.obj").is_file() and (d / "texture.png").is_file()


def require_model(model_name: str) -> Path:
    d = model_dir(model_name)
    if not model_available(model_name):
        raise FileNotFoundError(
            f"GSO model {model_name!r} is not cached under {d}. "
            "Run: .venv/bin/python scripts/fetch_gso_assets.py"
        )
    return d


def _read_obj_vertices(path: Path) -> np.ndarray:
    verts: List[Tuple[float, float, float]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as fp:
        for line in fp:
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
    if not verts:
        raise ValueError(f"no vertices in {path}")
    return np.asarray(verts, dtype=np.float64)


@functools.lru_cache(maxsize=32)
def visual_aabb(model_name: str) -> Tuple[np.ndarray, np.ndarray]:
    """Object-frame AABB of the *visual* mesh (``model.obj``)."""
    d = require_model(model_name)
    v = _read_obj_vertices(d / "model.obj")
    return v.min(axis=0), v.max(axis=0)


@functools.lru_cache(maxsize=32)
def collision_part_volumes(model_name: str) -> Tuple[float, ...]:
    """Bounding-box volume proxy for each V-HACD part (used only to split total mass)."""
    d = require_model(model_name)
    vols: List[float] = []
    for path in sorted(d.glob("model_collision_*.obj")):
        v = _read_obj_vertices(path)
        ext = v.max(axis=0) - v.min(axis=0)
        vols.append(float(max(ext[0], 1e-6) * max(ext[1], 1e-6) * max(ext[2], 1e-6)))
    return tuple(vols)


def collision_mesh_count(model_name: str) -> int:
    return len(list(require_model(model_name).glob("model_collision_*.obj")))


def object_metrics(model_name: str, target_max_width_m: Optional[float] = None) -> Dict[str, object]:
    """Size/scale facts used in reports and smoke tests (no MuJoCo compilation)."""
    lo, hi = visual_aabb(model_name)
    size = hi - lo
    width = float(max(size[0], size[1]))
    scale = 1.0
    if target_max_width_m is not None and width > float(target_max_width_m):
        scale = float(target_max_width_m) / width
    return {
        "model_name": model_name,
        "aabb_min": lo.round(5).tolist(),
        "aabb_max": hi.round(5).tolist(),
        "size_xyz_m": size.round(5).tolist(),
        "width_m": round(width, 5),
        "scale": round(scale, 5),
        "scaled_size_xyz_m": (size * scale).round(5).tolist(),
        "collision_mesh_count": collision_mesh_count(model_name),
        "z_min_m": round(float(lo[2]), 6),
    }


def attach_gso_object(
    spec: mujoco.MjSpec,
    model_name: str,
    instance_name: str,
    pos_xy: Sequence[float],
    support_z: float,
    mass_kg: float,
    target_max_width_m: Optional[float] = None,
    yaw_rad: float = 0.0,
    condim: int = GSO_CONDIM,
) -> Dict[str, object]:
    """Attach one GSO model as a free-floating rigid body on a support surface.

    Parameters
    ----------
    spec : MjSpec
        Parent scene spec (already loaded, e.g. ``MjSpec.from_file(scene_flat.xml)``).
    model_name : str
        GSO folder name (must be cached by ``scripts/fetch_gso_assets.py``).
    instance_name : str
        Unique prefix for body / assets / free joint. The rigid body ends up named
        ``f"{instance_name}_model"`` and its free joint ``f"{instance_name}_free"``.
    pos_xy : (x, y)
        Desired world XY of the object's visual AABB **center**.
    support_z : float
        World Z of the support surface (table top / floor). The visual bottom face is
        placed at ``support_z - z_min*scale + 0.002`` (2 mm clearance, no interpenetration).
    mass_kg : float
        True total mass in kg, split across V-HACD parts by bbox volume.
    target_max_width_m : float, optional
        Only for grasp targets: uniformly scale the model down when its horizontal width
        exceeds the Z1 jaw aperture (~0.105 m used here as a conservative limit).
    yaw_rad : float
        Yaw about world +Z.
    condim : int
        Contact dimensionality for all collision parts (6 = sliding + torsion + rolling).

    Returns
    -------
    dict with body/joint names, original & scaled sizes, scale, z_min, mass, n_collision.
    """
    d = require_model(model_name)
    lo, hi = visual_aabb(model_name)
    size = hi - lo
    center_xy = 0.5 * (lo[:2] + hi[:2])
    z_min = float(lo[2])
    width = float(max(size[0], size[1]))
    scale = 1.0
    if target_max_width_m is not None and width > float(target_max_width_m):
        scale = float(target_max_width_m) / width

    child = mujoco.MjSpec.from_file(str(d / "model.xml"))
    for mesh in child.meshes:
        mesh.scale = [scale, scale, scale]

    cy, sy = math.cos(float(yaw_rad)), math.sin(float(yaw_rad))
    dx = (center_xy[0] * cy - center_xy[1] * sy) * scale
    dy = (center_xy[0] * sy + center_xy[1] * cy) * scale
    frame_pos = [
        float(pos_xy[0]) - dx,
        float(pos_xy[1]) - dy,
        float(support_z) - z_min * scale + 0.002,
    ]
    frame = spec.worldbody.add_frame(pos=frame_pos, quat=[cy, 0.0, 0.0, sy])
    spec.attach(child, prefix=f"{instance_name}_", frame=frame)

    body_name = f"{instance_name}_model"
    body = spec.body(body_name)
    joint_name = f"{instance_name}_free"
    body.add_freejoint(name=joint_name)

    parts = collision_part_volumes(model_name)
    weights = np.asarray(parts, dtype=np.float64)
    if weights.size == 0 or float(weights.sum()) <= 0.0:
        weights = np.ones(max(1, len(body.geoms) - 1), dtype=np.float64)
    weights = weights / float(weights.sum())

    n_collision = 0
    ci = 0
    for geom in body.geoms:
        if int(geom.group) == 3:  # V-HACD collision part
            geom.condim = int(condim)
            geom.friction = list(GSO_FRICTION)
            geom.solref = list(GSO_SOLREF)
            geom.solimp = list(GSO_SOLIMP)
            w = float(weights[ci]) if ci < len(weights) else 1.0 / max(1, len(weights))
            geom.mass = float(mass_kg) * w
            ci += 1
            n_collision += 1
        else:
            # visual-only mesh: remove its density-derived inertia so total mass is exact
            geom.density = 0.0
            geom.mass = 0.0

    return {
        "model_name": model_name,
        "instance_name": instance_name,
        "body_name": body_name,
        "joint_name": joint_name,
        "frame_pos": [round(float(v), 5) for v in frame_pos],
        "yaw_rad": round(float(yaw_rad), 5),
        "mass_kg": round(float(mass_kg), 4),
        "scale": round(float(scale), 5),
        "size_xyz_m": size.round(5).tolist(),
        "scaled_size_xyz_m": (size * scale).round(5).tolist(),
        "z_min_m": round(z_min, 6),
        "support_z": round(float(support_z), 5),
        "pos_xy": [round(float(pos_xy[0]), 5), round(float(pos_xy[1]), 5)],
        "spawn_bottom_z": round(float(support_z) - z_min * scale + 0.002, 5),
        "collision_mesh_count": int(n_collision),
        "condim": int(condim),
        "friction": list(GSO_FRICTION),
    }


def free_joint_qpos(model: mujoco.MjModel, joint_name: str, data: mujoco.MjData) -> np.ndarray:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if jid < 0:
        raise KeyError(joint_name)
    adr = int(model.jnt_qposadr[jid])
    return np.asarray(data.qpos[adr : adr + 7], dtype=np.float64).copy()


def set_free_joint_qpos(
    model: mujoco.MjModel,
    joint_name: str,
    data: mujoco.MjData,
    pos_xyz: Sequence[float],
    quat_wxyz: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
    zero_velocity: bool = True,
) -> None:
    """Teleport a free body (used for the human-intervention event)."""
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if jid < 0:
        raise KeyError(joint_name)
    qadr = int(model.jnt_qposadr[jid])
    data.qpos[qadr : qadr + 3] = np.asarray(pos_xyz, dtype=np.float64)
    data.qpos[qadr + 3 : qadr + 7] = np.asarray(quat_wxyz, dtype=np.float64)
    if zero_velocity:
        vadr = int(model.jnt_dofadr[jid])
        data.qvel[vadr : vadr + 6] = 0.0


def body_xy(model: mujoco.MjModel, body_name: str, data: mujoco.MjData) -> np.ndarray:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    return np.asarray(data.xpos[bid][:2], dtype=np.float64).copy()


def body_tilt_deg(model: mujoco.MjModel, body_name: str, data: mujoco.MjData) -> float:
    """Angle between body +Z and world +Z (deg); 0 = upright, 90 = on its side."""
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    mat = np.asarray(data.xmat[bid], dtype=np.float64).reshape(3, 3)
    up = mat[:, 2]
    return float(math.degrees(math.acos(float(np.clip(up[2], -1.0, 1.0)))))
