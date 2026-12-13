"""Complex Cluttered & Obstacle-Slalom Realistic Indoor Parcel Scene (1.0 kg, ZERO mjEQ_WELD).

Stress-test upgrades over realistic_parcel_scene.py:
1. Three real rigid-body navigation obstacles forcing S-curve slalom detours:
   - obs_2f_crate: 2F hallway landing crate right after doorway (forces left veer before stairs)
   - obs_1f_crate: 1F lobby centerline obstacle crate + plant blocking straight path to counter
   - obs_2f_coffee_table: 2F living-room coffee table blocking straight path to far-corner desk
2. Cluttered 1F white marble counter with 4 real RoboCasa Lightwheel everyday objects (all with
   real collision & freejoints so bumping any distractor knocks it over and fails clutter audit!):
   - parcel_item: 1.0 kg RoboCasa Juice001 yellow bottle (target)
   - distractor_kettle: RoboCasa Kettle001 (28 cm away)
   - distractor_jar: RoboCasa Jar001 (26 cm away)
   - distractor_bowl: RoboCasa FruitBowl001
3. Strictly model.neq == 0 (ZERO mjEQ_WELD): 1.0 kg payload held purely by condim=6 silicone
   contact friction and real Z1 clamping torque.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import mujoco
import numpy as np

from .realistic_parcel_scene import (
    FLOOR_2F_Z,
    GO2_Z1_SCENE,
    N_TREADS,
    OBJ_LW,
    STAIR_START_X,
    STEP_RISE,
    STEP_TREAD,
    TEX_DIR,
    _add_pbr_mat,
    _attach_robocasa_visual_prop,
)
from .types import SceneObject


def _add_distractor_freebody(
    spec: mujoco.MjSpec,
    name: str,
    cat_dir: Path,
    pos: list[float],
    half_extents: list[float],
    mass_kg: float,
    scale: float,
    fallback_rgba: list[float],
) -> None:
    """Add a real rigid-body distractor with freejoint + collision + RoboCasa visual mesh."""
    b = spec.worldbody.add_body(name=name, pos=pos)
    b.add_freejoint(name=f"{name}_free")
    b.add_geom(
        name=f"{name}_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=half_extents,
        mass=mass_kg,
        friction=[0.9, 0.02, 0.005],
        rgba=[fallback_rgba[0], fallback_rgba[1], fallback_rgba[2], 0.0],
    )
    inst_dirs = sorted([d for d in cat_dir.glob("*") if (d / "visual").exists()]) if cat_dir.exists() else []
    attached = False
    if inst_dirs:
        vdir = inst_dirs[0] / "visual"
        objs = sorted(vdir.glob("*.obj"))
        texs = sorted(vdir.glob("*BC*.png")) or sorted(vdir.glob("*.png"))
        if objs:
            mesh = spec.add_mesh(name=f"mesh_{name}", file=str(objs[0]), scale=[scale, scale, scale])
            mat_name = ""
            if texs:
                tx = spec.add_texture(name=f"tex_{name}", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(texs[0]))
                mt = spec.add_material(name=f"mat_{name}")
                mt.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tx.name
                mt.rgba = [1.0, 1.0, 1.0, 1.0]
                mt.specular = 0.25
                mat_name = mt.name
            kw = dict(
                name=f"{name}_vis",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=mesh.name,
                contype=0,
                conaffinity=0,
            )
            if mat_name:
                kw["material"] = mat_name
            b.add_geom(**kw)
            attached = True
    if not attached:
        b.add_geom(
            name=f"{name}_vis_fb",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=half_extents,
            rgba=fallback_rgba,
            contype=0,
            conaffinity=0,
        )


def build_complex_parcel_model(parcel_mass_kg: float = 1.0) -> Tuple[mujoco.MjModel, Dict[str, SceneObject]]:
    """Build the complex obstacle-slalom + cluttered-counter 1.0 kg RoboCasa scene (model.neq == 0)."""
    spec = mujoco.MjSpec.from_file(str(GO2_Z1_SCENE))
    spec.visual.global_.offwidth = 960
    spec.visual.global_.offheight = 640
    spec.visual.headlight.ambient = [0.42, 0.40, 0.38]
    spec.visual.headlight.diffuse = [0.75, 0.73, 0.70]
    spec.visual.headlight.specular = [0.25, 0.25, 0.25]

    # High-friction condim=6 silicone gripper pads (for 1.0 kg pure friction hold, ZERO weld!)
    for g in spec.geoms:
        cname = g.classname.name if g.classname else ""
        if "pad_collision" in (g.name or "") or "gripper_stator_pad" in cname or "gripper_mover_pad" in cname:
            g.condim = 6
            g.friction = [2.5, 0.06, 0.02]
            g.solref = [0.005, 1.0]
            g.solimp = [0.95, 0.995, 0.001, 0.5, 2.0]

    # Onboard RGB-D cameras
    base_body = spec.body("base_link")
    base_body.add_camera(
        name="head_cam",
        pos=[0.30, 0.0, 0.09],
        xyaxes=[0.0, -1.0, 0.0, -0.22, 0.0, 0.975],
        fovy=74.0,
    )
    link06 = spec.body("z1_link06")
    link06.add_camera(
        name="wrist_cam",
        pos=[0.075, 0.0, 0.088],
        xyaxes=[0.0, -1.0, 0.0, 0.0, 0.0, 1.0],
        fovy=68.0,
    )

    # ---- RoboCasa PBR Materials ----
    mat_floor_2f = _add_pbr_mat(spec, "floor_2f", "wood/dark_wood_parquet.png", (1.8, 1.8), (0.95, 0.92, 0.88, 1.0), 0.3, 0.4, 0.06)
    mat_floor_1f = _add_pbr_mat(spec, "floor_1f", "tiles/black_marble_tiles.png", (2.2, 2.2), (0.88, 0.90, 0.92, 1.0), 0.35, 0.5, 0.10)
    mat_wall_plaster = _add_pbr_mat(spec, "wall_plaster", "flat/light_gray.png" if (TEX_DIR / "flat/light_gray.png").exists() else "bricks/option1.png", (1.2, 1.2), (0.94, 0.92, 0.88, 1.0), 0.1, 0.15)
    mat_stair_stone = _add_pbr_mat(spec, "stair_stone", "marble/granite.png", (1.5, 1.5), (0.90, 0.90, 0.92, 1.0), 0.25, 0.35)
    mat_stair_wall = _add_pbr_mat(spec, "stair_wall", "bricks/stone_bricks.png", (1.2, 1.2), (0.92, 0.90, 0.86, 1.0), 0.1, 0.2)
    mat_door_wood = _add_pbr_mat(spec, "door_wood", "wood/dark_wood_planks.png", (1.0, 1.0), (0.92, 0.85, 0.78, 1.0), 0.25, 0.35)
    mat_door_frame = _add_pbr_mat(spec, "door_frame", "wood/dark_wood_planks_2.png", (1.0, 1.0), (0.75, 0.68, 0.60, 1.0), 0.2, 0.3)
    mat_crate_wood = _add_pbr_mat(spec, "crate_wood", "wood/light_wood.png" if (TEX_DIR / "wood/light_wood.png").exists() else "wood/bamboo.png", (1.0, 1.0), (0.88, 0.76, 0.58, 1.0), 0.15, 0.2)
    mat_brass = _add_pbr_mat(spec, "brass", "metals/brass.png", (1.0, 1.0), (1.0, 0.88, 0.32, 1.0), 0.8, 0.7, 0.15)
    mat_steel = _add_pbr_mat(spec, "steel", "metals/bright_metal.png", (1.0, 1.0), (0.90, 0.92, 0.95, 1.0), 0.7, 0.6, 0.12)
    mat_counter_marble = _add_pbr_mat(spec, "counter_marble", "marble/marble.png", (1.5, 1.5), (0.95, 0.96, 0.98, 1.0), 0.4, 0.5, 0.08)
    mat_table_wood = _add_pbr_mat(spec, "table_wood", "wood/bamboo.png", (1.2, 1.2), (0.95, 0.90, 0.82, 1.0), 0.25, 0.35)
    mat_window = _add_pbr_mat(spec, "window_bkg", "window_bkgs/bkg1.png", (1.0, 1.0), (1.0, 1.0, 1.0, 1.0), 0.1, 0.1)

    spec.worldbody.add_light(pos=[0.3, -0.2, 2.6], dir=[0.0, 0.0, -1.0], diffuse=[0.65, 0.62, 0.58], specular=[0.2, 0.2, 0.2])
    spec.worldbody.add_light(pos=[5.9, 0.0, 2.3], dir=[0.0, 0.0, -1.0], diffuse=[0.60, 0.63, 0.68], specular=[0.2, 0.2, 0.2])

    # ---- 1. 1F Lobby Tiled Floor (extended east to x=7.95 for S-curve obstacle slalom!) ----
    lobby_floor = spec.worldbody.add_body(name="floor_1f_lobby", pos=[6.15, 0.0, -0.005])
    lobby_floor.add_geom(
        name="floor_1f_lobby_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[2.15, 2.10, 0.006],
        material=mat_floor_1f,
        friction=[1.0, 0.02, 0.01],
    )
    w_1f_e = spec.worldbody.add_body(name="wall_1f_east", pos=[7.95, 0.0, 0.90])
    w_1f_e.add_geom(name="wall_1f_east_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 2.05, 0.90], material=mat_wall_plaster)
    w_1f_win = spec.worldbody.add_body(name="wall_1f_window", pos=[7.89, -0.55, 1.05])
    w_1f_win.add_geom(name="wall_1f_window_glass", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.01, 0.65, 0.42], material=mat_window, contype=0, conaffinity=0)
    w_1f_s = spec.worldbody.add_body(name="wall_1f_south", pos=[6.10, -2.00, 0.90])
    w_1f_s.add_geom(name="wall_1f_south_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[1.90, 0.05, 0.90], material=mat_wall_plaster)

    # ---- 2. 2F Hardwood Apartment Floor (top z = FLOOR_2F_Z = 0.36 m) ----
    floor_2f = spec.worldbody.add_body(name="floor_2f", pos=[0.75, -0.15, FLOOR_2F_Z * 0.5])
    floor_2f.add_geom(
        name="floor_2f_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[2.07, 1.75, FLOOR_2F_Z * 0.5],
        material=mat_floor_2f,
        friction=[1.0, 0.02, 0.01],
    )
    wall_h = 1.35
    wall_z = FLOOR_2F_Z + wall_h * 0.5
    w_back = spec.worldbody.add_body(name="wall_2f_back", pos=[-1.30, -0.15, wall_z])
    w_back.add_geom(name="wall_2f_back_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 1.75, wall_h * 0.5], material=mat_wall_plaster)
    win = spec.worldbody.add_body(name="wall_2f_window", pos=[-1.24, 0.15, FLOOR_2F_Z + 0.82])
    win.add_geom(name="wall_2f_window_glass", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.01, 0.55, 0.38], material=mat_window, contype=0, conaffinity=0)
    w_south = spec.worldbody.add_body(name="wall_2f_south", pos=[0.08, -1.88, wall_z])
    w_south.add_geom(name="wall_2f_south_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[1.42, 0.05, wall_h * 0.5], material=mat_wall_plaster)

    # ---- 3. 2F Partition Wall + Articulated Walnut Door at x = 1.45 ----
    w_left = spec.worldbody.add_body(name="wall_2f_left", pos=[1.45, 1.08, wall_z])
    w_left.add_geom(name="wall_2f_left_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.055, 0.50, wall_h * 0.5], material=mat_wall_plaster)
    w_right = spec.worldbody.add_body(name="wall_2f_right", pos=[1.45, -1.24, wall_z])
    w_right.add_geom(name="wall_2f_right_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.055, 0.66, wall_h * 0.5], material=mat_wall_plaster)
    w_top = spec.worldbody.add_body(name="wall_2f_lintel", pos=[1.45, 0.0, FLOOR_2F_Z + 1.15])
    w_top.add_geom(name="wall_2f_lintel_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.065, 0.64, 0.20], material=mat_door_frame, contype=0, conaffinity=0)

    door = spec.worldbody.add_body(name="door_panel", pos=[1.45, 0.56, FLOOR_2F_Z])
    door.add_joint(name="door_hinge", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0.0, 0.0, 1.0], range=[0.0, 1.75], damping=0.75, frictionloss=0.18)
    door.add_geom(name="door_leaf_geom", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.0, -0.55, 0.52], size=[0.022, 0.53, 0.50], mass=1.8, material=mat_door_wood, friction=[0.5, 0.01, 0.005])
    door.add_geom(name="door_handle_geom", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[-0.048, -0.64, 0.46], size=[0.022, 0.16, 0.028], mass=0.25, material=mat_brass, friction=[0.8, 0.02, 0.005])
    door.add_site(name="door_handle_site", pos=[-0.048, -0.64, 0.46], size=[0.015, 0.015, 0.015])

    # ---- 4. Granite Staircase + Curbs + Handrails ----
    for i in range(N_TREADS):
        top_z = FLOOR_2F_Z - (i + 1) * STEP_RISE
        cx = STAIR_START_X + (i + 0.5) * STEP_TREAD
        sb = spec.worldbody.add_body(name=f"stair_step_{i+1}", pos=[cx, 0.0, top_z * 0.5])
        sb.add_geom(name=f"stair_step_{i+1}_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[STEP_TREAD * 0.5, 0.85, top_z * 0.5], material=mat_stair_stone, friction=[1.0, 0.02, 0.01])
    stair_len = N_TREADS * STEP_TREAD
    stair_cx = STAIR_START_X + stair_len * 0.5
    for side, sy in (("left", 0.89), ("right", -0.89)):
        curb = spec.worldbody.add_body(name=f"stair_curb_{side}", pos=[stair_cx, sy, 0.28])
        curb.add_geom(name=f"stair_curb_{side}_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[stair_len * 0.5 + 0.05, 0.045, 0.28], material=mat_stair_wall)
        rail = spec.worldbody.add_body(name=f"stair_rail_{side}", pos=[stair_cx, sy, 0.62])
        rail.add_geom(name=f"stair_rail_{side}_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[stair_len * 0.5 + 0.05, 0.02, 0.02], material=mat_steel, contype=0, conaffinity=0)

    # ---- 5. THREE REAL COLLISION OBSTACLES FOR SLALOM AVOIDANCE ----
    # Obstacle 1: 2F Hallway landing crate (right side of landing, forces left veer before stairs)
    obs1 = spec.worldbody.add_body(name="obs_2f_crate", pos=[2.22, -0.52, FLOOR_2F_Z + 0.16])
    obs1.add_geom(name="obs_2f_crate_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.16, 0.18, 0.16], material=mat_crate_wood)

    # Obstacle 2: 1F Lobby centerline crate + potted plant (forces S-curve slalom while leaving clean stair-foot landing!)
    obs2 = spec.worldbody.add_body(name="obs_1f_crate", pos=[5.58, 0.36, 0.19])
    obs2.add_geom(name="obs_1f_crate_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.18, 0.22, 0.19], material=mat_crate_wood)
    plant_dirs = sorted((OBJ_LW / "plant").glob("Plant*")) if (OBJ_LW / "plant").exists() else []
    if plant_dirs:
        _attach_robocasa_visual_prop(spec, "obs_1f_plant", plant_dirs[0], pos=[5.58, 0.36, 0.44], scale=0.72)

    # Obstacle 3: 2F Living-room coffee table (blocks straight shortcut from doorway to far-corner dropoff desk!)
    obs3 = spec.worldbody.add_body(name="obs_2f_coffee_table", pos=[0.22, -0.56, FLOOR_2F_Z + 0.15])
    obs3.add_geom(name="obs_2f_coffee_table_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.20, 0.17, 0.15], material=mat_door_wood)
    vase_dirs = sorted((OBJ_LW / "flower_vase").glob("FlowerVase*")) if (OBJ_LW / "flower_vase").exists() else []
    if vase_dirs:
        _attach_robocasa_visual_prop(spec, "obs_2f_vase", vase_dirs[0], pos=[0.22, -0.56, FLOOR_2F_Z + 0.42], scale=0.65)

    # ---- 6. 1F Cluttered White Marble Counter (4 Real Rigid-Body RoboCasa Objects, ZERO WELD!) ----
    table_1f = spec.worldbody.add_body(name="table_parcel", pos=[6.72, 0.0, 0.25])
    table_1f.add_geom(
        name="table_parcel_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.30, 0.68, 0.25],
        material=mat_counter_marble,
        friction=[0.85, 0.02, 0.005],
    )

    # TARGET: 1.0 kg RoboCasa Juice001 yellow bottle (at y = -0.18, flanked by real distractors!)
    parcel_pos = [6.52, -0.18, 0.562]
    parcel_half = (0.040, 0.024, 0.060)
    parcel_body = spec.worldbody.add_body(name="parcel_item", pos=parcel_pos)
    parcel_body.add_freejoint(name="parcel_item_free")
    parcel_body.add_geom(
        name="parcel_item_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=list(parcel_half),
        mass=float(parcel_mass_kg),
        condim=6,
        friction=[2.4, 0.06, 0.02],
        solref=[0.005, 1.0],
        solimp=[0.95, 0.995, 0.001, 0.5, 2.0],
        rgba=[0.95, 0.80, 0.15, 0.0],
    )
    juice_dir = OBJ_LW / "juice/Juice001/visual"
    if (juice_dir / "Juice001.obj").exists():
        j_tex = spec.add_texture(name="tex_juice001", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(juice_dir / "T_BC001.png"))
        j_mat = spec.add_material(name="mat_juice001")
        j_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = j_tex.name
        j_mat.rgba = [1.0, 1.0, 1.0, 1.0]
        j_mat.specular = 0.35
        j_mat.shininess = 0.45
        j_mesh = spec.add_mesh(name="mesh_juice001", file=str(juice_dir / "Juice001.obj"), scale=[0.62, 0.62, 0.52])
        parcel_body.add_geom(name="parcel_item_vis", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=j_mesh.name, material=j_mat.name, contype=0, conaffinity=0)
    else:
        parcel_body.add_geom(name="parcel_item_vis_fb", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(parcel_half), rgba=[0.95, 0.80, 0.15, 1.0], contype=0, conaffinity=0)

    # DISTRACTORS on the same 1F marble counter (real freejoints + collision — must NOT be knocked over!)
    _add_distractor_freebody(spec, "distractor_kettle", OBJ_LW / "kettle", [6.58, 0.12, 0.575], [0.065, 0.065, 0.075], 0.60, 0.65, [0.22, 0.30, 0.42, 1.0])
    _add_distractor_freebody(spec, "distractor_jar", OBJ_LW / "jar", [6.58, -0.46, 0.558], [0.045, 0.045, 0.058], 0.40, 0.62, [0.75, 0.25, 0.22, 1.0])
    _add_distractor_freebody(spec, "distractor_bowl", OBJ_LW / "fruit_bowl", [6.76, 0.38, 0.555], [0.085, 0.085, 0.055], 0.50, 0.60, [0.55, 0.45, 0.35, 1.0])

    # ---- 7. 2F Far-Corner Bamboo Dropoff Desk + Green Tray (requires detour around coffee table!) ----
    table_2f = spec.worldbody.add_body(name="table_dropoff", pos=[-0.55, -1.28, FLOOR_2F_Z + 0.25])
    table_2f.add_geom(
        name="table_dropoff_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.38, 0.28, 0.25],
        material=mat_table_wood,
        friction=[0.85, 0.02, 0.005],
    )
    tray_pos = [-0.55, -1.10, FLOOR_2F_Z + 0.503]
    tray_body = spec.worldbody.add_body(name="dropoff_tray", pos=tray_pos)
    tray_body.add_geom(
        name="dropoff_tray_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.11, 0.11, 0.004],
        rgba=[0.14, 0.72, 0.34, 1.0],
        contype=0,
        conaffinity=0,
    )
    if plant_dirs:
        _attach_robocasa_visual_prop(spec, "plant_2f_corner", plant_dirs[0], pos=[-1.02, -1.45, FLOOR_2F_Z + 0.18], scale=0.80)

    model = spec.compile()
    model.opt.timestep = 0.002
    assert model.neq == 0, f"Expected ZERO mjEQ_WELD constraints, got neq={model.neq}"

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
        "parcel_item": SceneObject(
            obj_id="parcel_item",
            color="yellow",
            category="parcel",
            zone="1f_lobby",
            pos_est=np.array(parcel_pos, dtype=np.float64),
            size=parcel_half,
            mass_kg=float(parcel_mass_kg),
        ),
        "dropoff_tray": SceneObject(
            obj_id="dropoff_tray",
            color="green",
            category="container",
            zone="2f_apartment",
            pos_est=np.array(tray_pos, dtype=np.float64),
            size=(0.11, 0.11, 0.004),
            mass_kg=0.0,
        ),
    }
    return model, objects
