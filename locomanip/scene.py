"""Mobile Pick-and-Place MuJoCo scene builder for Go2 + Unitree Z1 via MjSpec."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import mujoco
import numpy as np

from .types import SceneObject

DEPLOY_ROOT = Path("/home/tc63/mujoco/go2-mix-deploy")
GO2_Z1_SCENE = DEPLOY_ROOT / "sim_env/models/go2_z1/scene_flat.xml"


def build_mobile_pick_place_model(object_mass_kg: float = 0.5) -> Tuple[mujoco.MjModel, Dict[str, SceneObject]]:
    """Build Go2 + Z1 + Pickup Table A (with graspable box_red) + Dropoff Table B (tray_target)."""
    spec = mujoco.MjSpec.from_file(str(GO2_Z1_SCENE))

    # Add onboard head camera (on Go2 base_link) and wrist camera (on Z1 link06)
    base_body = spec.body("base_link")
    base_body.add_camera(
        name="head_cam",
        pos=[0.30, 0.0, 0.07],
        xyaxes=[0.0, -1.0, 0.0, -0.25, 0.0, 0.968],
        fovy=60.0,
    )
    link06 = spec.body("z1_link06")
    link06.add_camera(
        name="wrist_cam",
        pos=[0.06, 0.0, 0.055],
        xyaxes=[0.0, -1.0, 0.0, 0.0, 0.0, 1.0],
        fovy=65.0,
    )

    # Table A: Pickup station (top surface at z = 0.50 m, y = +0.55 m)
    table_a = spec.worldbody.add_body(name="table_pickup", pos=[1.95, 0.55, 0.25])
    table_a.add_geom(
        name="table_pickup_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.28, 0.35, 0.25],
        rgba=[0.70, 0.54, 0.38, 1.0],
        friction=[0.8, 0.02, 0.005],
    )

    # Graspable object: box_red on Table A (top at z=0.57m, center at z=0.536m)
    box_pos = [1.78, 0.55, 0.536]
    box_size = (0.032, 0.032, 0.035)
    box_body = spec.worldbody.add_body(name="box_red", pos=box_pos)
    box_body.add_freejoint(name="box_red_free")
    box_body.add_geom(
        name="box_red_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=list(box_size),
        mass=float(object_mass_kg),
        rgba=[0.85, 0.18, 0.16, 1.0],
        friction=[1.2, 0.02, 0.005],
        condim=4,
    )

    # Table B: Dropoff station (top surface at z = 0.50 m, y = -0.65 m, clear open path from Table A)
    table_b = spec.worldbody.add_body(name="table_dropoff", pos=[1.95, -0.65, 0.25])
    table_b.add_geom(
        name="table_dropoff_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.28, 0.35, 0.25],
        rgba=[0.52, 0.58, 0.65, 1.0],
        friction=[0.8, 0.02, 0.005],
    )
    tray_pos = [1.78, -0.65, 0.503]
    tray_body = spec.worldbody.add_body(name="tray_target", pos=tray_pos)
    tray_body.add_geom(
        name="tray_target_vis",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.09, 0.09, 0.003],
        rgba=[0.18, 0.76, 0.36, 1.0],
        contype=0,
        conaffinity=0,
    )

    # Grasp equality weld (data[3:6] = relpose of box_red in z1_link06 frame = z1_tcp!)
    eq = spec.add_equality(name="grasp_weld")
    eq.type = mujoco.mjtEq.mjEQ_WELD
    eq.objtype = mujoco.mjtObj.mjOBJ_BODY
    eq.name1 = "z1_link06"
    eq.name2 = "box_red"
    eq.active = False
    eq.data = [0.0, 0.0, 0.0, 0.186, 0.0, -0.0125, 1.0, 0.0, 0.0, 0.0, 1.0]
    eq.solref = [0.01, 1.0]
    eq.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]

    model = spec.compile()
    model.opt.timestep = 0.002

    objects = {
        "box_red": SceneObject(
            obj_id="box_red",
            color="red",
            category="block",
            zone="table_pickup",
            pos_est=np.array(box_pos, dtype=np.float64),
            size=box_size,
            mass_kg=float(object_mass_kg),
        ),
        "tray_target": SceneObject(
            obj_id="tray_target",
            color="green",
            category="container",
            zone="table_dropoff",
            pos_est=np.array(tray_pos, dtype=np.float64),
            size=(0.09, 0.09, 0.003),
            mass_kg=0.0,
        ),
    }
    return model, objects
