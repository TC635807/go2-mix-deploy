"""Two-story Apartment-to-Lobby Takeout Delivery MuJoCo scene for Go2 + Unitree Z1.

Layout (+X from 2F apartment -> doorway -> staircase -> 1F lobby):
- 2F Floor (z = 0.48 m): x in [-1.20, 2.82], y in [-1.80, 1.50]
  * Robot spawn: (0.00, 0.00, 0.79), facing +X
  * Dropoff table (2F): (0.00, -1.24), top z = 0.98 m, green tray at (0.00, -1.06, 0.983)
  * Wall + hinged door at x = 1.45, doorway y in [-0.58, +0.58] (1.16 m wide)
  * Door hinge at (1.45, +0.56, 0.48), swings outward (+X) 0..100 deg; yellow push-bar handle
- Staircase (6 drops of 0.08 m, 5 treads of 0.36 m): x in [2.82, 4.62], y in [-0.75, +0.75]
- 1F Lobby (z = 0.00 m): x >= 4.62
  * Takeout counter at (6.20, 0.00), top z = 0.50 m
  * Red takeout bag (default 1.5 kg) at (6.02, 0.00, 0.54)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import mujoco
import numpy as np

from .types import SceneObject

DEPLOY_ROOT = Path("/home/tc63/mujoco/go2-mix-deploy")
GO2_Z1_SCENE = DEPLOY_ROOT / "sim_env/models/go2_z1/scene_flat.xml"

FLOOR_2F_Z = 0.36
STEP_RISE = 0.06
STEP_TREAD = 0.38
STAIR_START_X = 2.82
N_TREADS = 5  # 5 intermediate treads (0.30, 0.24, 0.18, 0.12, 0.06) -> 6 drops of 0.06 m = 0.36 m


def build_takeout_delivery_model(
    takeout_mass_kg: float = 1.5,
) -> Tuple[mujoco.MjModel, Dict[str, SceneObject]]:
    """Build 2-story takeout delivery scene with Go2 + Z1 + articulated door + stairs + takeout bag."""
    spec = mujoco.MjSpec.from_file(str(GO2_Z1_SCENE))
    spec.visual.global_.offwidth = 960
    spec.visual.global_.offheight = 640

    # Onboard RGB-D cameras
    base_body = spec.body("base_link")
    base_body.add_camera(
        name="head_cam",
        pos=[0.30, 0.0, 0.09],
        xyaxes=[0.0, -1.0, 0.0, -0.25, 0.0, 0.968],
        fovy=74.0,
    )
    link06 = spec.body("z1_link06")
    link06.add_camera(
        name="wrist_cam",
        pos=[0.085, 0.0, 0.115],
        xyaxes=[0.0, -1.0, 0.0, 0.24, 0.0, 0.971],
        fovy=72.0,
    )

    # ---- 1. 2F Floor Platform (top at z = 0.48 m) ----
    # x in [-1.20, 2.82] -> center 0.81, half 2.01; y in [-1.80, 1.50] -> center -0.15, half 1.65
    floor_2f = spec.worldbody.add_body(name="floor_2f", pos=[0.81, -0.15, FLOOR_2F_Z * 0.5])
    floor_2f.add_geom(
        name="floor_2f_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[2.01, 1.65, FLOOR_2F_Z * 0.5],
        rgba=[0.78, 0.75, 0.68, 1.0],
        friction=[1.0, 0.02, 0.01],
    )

    # ---- 2. 2F Partition Wall + Articulated Hinged Door at x = 1.45 ----
    wall_h = 1.10
    wall_z = FLOOR_2F_Z + wall_h * 0.5
    # Left wall: y in [0.58, 1.50] -> center 1.04, half 0.46
    w_left = spec.worldbody.add_body(name="wall_2f_left", pos=[1.45, 1.04, wall_z])
    w_left.add_geom(
        name="wall_2f_left_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.05, 0.46, wall_h * 0.5],
        rgba=[0.86, 0.86, 0.88, 1.0],
        friction=[0.6, 0.02, 0.005],
    )
    # Right wall: y in [-1.80, -0.58] -> center -1.19, half 0.61
    w_right = spec.worldbody.add_body(name="wall_2f_right", pos=[1.45, -1.19, wall_z])
    w_right.add_geom(
        name="wall_2f_right_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.05, 0.61, wall_h * 0.5],
        rgba=[0.86, 0.86, 0.88, 1.0],
        friction=[0.6, 0.02, 0.005],
    )
    # Overhead lintel (visual doorway frame)
    w_top = spec.worldbody.add_body(name="wall_2f_lintel", pos=[1.45, 0.0, FLOOR_2F_Z + wall_h + 0.08])
    w_top.add_geom(
        name="wall_2f_lintel_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.06, 0.64, 0.08],
        rgba=[0.42, 0.30, 0.20, 1.0],
        contype=0,
        conaffinity=0,
    )

    # Hinged door panel: hinge at (1.45, +0.56, FLOOR_2F_Z), rotates +theta around +Z -> swings into +X
    door = spec.worldbody.add_body(name="door_panel", pos=[1.45, 0.56, FLOOR_2F_Z])
    door.add_joint(
        name="door_hinge",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 0.0, 1.0],
        range=[0.0, 1.75],  # 0..100 deg outward
        damping=0.8,
        frictionloss=0.20,
    )
    # Door leaf: spans y_local in [-1.08, -0.02] (width 1.06 m), height 1.02 m, thickness 0.04 m
    door.add_geom(
        name="door_leaf_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, -0.55, 0.52],
        size=[0.02, 0.53, 0.50],
        mass=1.8,
        rgba=[0.56, 0.37, 0.22, 1.0],
        friction=[0.5, 0.01, 0.005],
    )
    # Bright yellow-orange push bar / handle on the -X (apartment) face of the door
    # World pos when closed: (1.40, -0.08, FLOOR_2F_Z + 0.46 = 0.94 m)
    door.add_geom(
        name="door_handle_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-0.048, -0.64, 0.46],
        size=[0.022, 0.16, 0.028],
        mass=0.25,
        rgba=[0.96, 0.76, 0.10, 1.0],
        friction=[0.7, 0.02, 0.005],
    )
    door.add_site(name="door_handle_site", pos=[-0.048, -0.64, 0.46], size=[0.015, 0.015, 0.015])

    # ---- 3. Staircase descending 2F (z=0.48) -> 1F (z=0.00) ----
    # 5 treads at z = 0.40, 0.32, 0.24, 0.16, 0.08 (each 0.36 m deep, 1.50 m wide)
    for i in range(N_TREADS):
        top_z = FLOOR_2F_Z - (i + 1) * STEP_RISE
        cx = STAIR_START_X + (i + 0.5) * STEP_TREAD
        sb = spec.worldbody.add_body(name=f"stair_step_{i+1}", pos=[cx, 0.0, top_z * 0.5])
        shade = 0.62 - 0.03 * i
        sb.add_geom(
            name=f"stair_step_{i+1}_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[STEP_TREAD * 0.5, 0.85, top_z * 0.5],
            rgba=[shade, shade + 0.02, shade + 0.05, 1.0],
            friction=[1.0, 0.02, 0.01],
        )
    # Staircase side curbs (visual + safety guide, low enough not to occlude camera)
    stair_len = N_TREADS * STEP_TREAD
    stair_cx = STAIR_START_X + stair_len * 0.5
    for side, sy in (("left", 0.89), ("right", -0.89)):
        curb = spec.worldbody.add_body(name=f"stair_curb_{side}", pos=[stair_cx, sy, 0.30])
        curb.add_geom(
            name=f"stair_curb_{side}_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[stair_len * 0.5 + 0.05, 0.04, 0.30],
            rgba=[0.48, 0.52, 0.58, 1.0],
        )

    # ---- 4. 1F Takeout Counter + Takeout Bag (1.5 kg) ----
    table_1f = spec.worldbody.add_body(name="table_takeout", pos=[6.22, 0.0, 0.25])
    table_1f.add_geom(
        name="table_takeout_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.28, 0.42, 0.25],
        rgba=[0.50, 0.58, 0.68, 1.0],
        friction=[0.8, 0.02, 0.005],
    )
    bag_pos = [6.04, 0.0, 0.540]
    bag_size = (0.034, 0.034, 0.038)
    bag_body = spec.worldbody.add_body(name="takeout_bag", pos=bag_pos)
    bag_body.add_freejoint(name="takeout_bag_free")
    bag_body.add_geom(
        name="takeout_bag_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=list(bag_size),
        mass=float(takeout_mass_kg),
        rgba=[0.90, 0.16, 0.14, 1.0],  # bright red takeout bag
        friction=[1.2, 0.02, 0.005],
        condim=4,
    )
    # Decorative white strap/label on top (visual only)
    bag_body.add_geom(
        name="takeout_bag_label",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.041],
        size=[0.024, 0.008, 0.004],
        rgba=[0.98, 0.96, 0.90, 1.0],
        contype=0,
        conaffinity=0,
    )

    # ---- 5. 2F Apartment Dropoff Table + Green Tray ----
    table_2f = spec.worldbody.add_body(name="table_dropoff", pos=[0.0, -1.24, FLOOR_2F_Z + 0.25])
    table_2f.add_geom(
        name="table_dropoff_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.35, 0.28, 0.25],
        rgba=[0.68, 0.52, 0.36, 1.0],
        friction=[0.8, 0.02, 0.005],
    )
    tray_pos = [0.0, -1.06, FLOOR_2F_Z + 0.503]
    tray_body = spec.worldbody.add_body(name="dropoff_tray", pos=tray_pos)
    tray_body.add_geom(
        name="dropoff_tray_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.10, 0.10, 0.004],
        rgba=[0.16, 0.80, 0.34, 1.0],  # bright green dropoff mat
        contype=0,
        conaffinity=0,
    )

    # ---- 6. Grasp Equality Weld (z1_link06 <-> takeout_bag) ----
    eq = spec.add_equality(name="takeout_weld")
    eq.type = mujoco.mjtEq.mjEQ_WELD
    eq.objtype = mujoco.mjtObj.mjOBJ_BODY
    eq.name1 = "z1_link06"
    eq.name2 = "takeout_bag"
    eq.active = False
    eq.data = [0.0, 0.0, 0.0, 0.186, 0.0, -0.0125, 1.0, 0.0, 0.0, 0.0, 1.0]
    eq.solref = [0.01, 1.0]
    eq.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]

    model = spec.compile()
    model.opt.timestep = 0.002

    # Semantic scene catalog (coarse topological priors; exact 3D poses refined online by RGB-D!)
    objects = {
        "door_handle": SceneObject(
            obj_id="door_handle",
            color="yellow",
            category="door",
            zone="2f_doorway",
            pos_est=np.array([1.402, -0.08, FLOOR_2F_Z + 0.46], dtype=np.float64),
            size=(0.022, 0.16, 0.028),
            mass_kg=0.0,
        ),
        "takeout_bag": SceneObject(
            obj_id="takeout_bag",
            color="red",
            category="takeout",
            zone="1f_lobby",
            pos_est=np.array(bag_pos, dtype=np.float64),
            size=bag_size,
            mass_kg=float(takeout_mass_kg),
        ),
        "dropoff_tray": SceneObject(
            obj_id="dropoff_tray",
            color="green",
            category="container",
            zone="2f_apartment",
            pos_est=np.array(tray_pos, dtype=np.float64),
            size=(0.10, 0.10, 0.004),
            mass_kg=0.0,
        ),
    }
    return model, objects
