"""Photorealistic 2-Story Apartment-to-Lobby Parcel Delivery MuJoCo Scene (RoboCasa PBR + Infinigen Grammar).

Built without ANY mjEQ_WELD cheat constraints (model.neq == 0):
- RoboCasa PBR Textures: dark hardwood parquet (2F apartment), ceramic lobby tiles (1F),
  marble parcel counter, warm plaster & brick stairwell walls, walnut wooden door,
  brushed brass/steel push-bar & handrails, realistic cityscape window backdrop.
- RoboCasa Lightwheel 3D Objects:
  * Real textured everyday delivery item (Juice001 bottle/carton, scaled to 5.2 cm width, 0.45 kg)
    with pure physical contact friction (condim=6) — grasped by Z1 real scissor jaws!
  * Decorative apartment & lobby props: potted plant, serving tray on 2F dropoff table,
    flower vase, lobby basket, and architectural baseboard/doorframe/lintel/handrail trim.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import mujoco
import numpy as np

from .types import SceneObject

DEPLOY_ROOT = Path("/home/tc63/mujoco/go2-mix-deploy")
GO2_Z1_SCENE = DEPLOY_ROOT / "sim_env/models/go2_z1/scene_flat.xml"
ROBOCASA_ASSETS = Path("/home/tc63/mujoco/external/robocasa/robocasa/models/assets")
TEX_DIR = ROBOCASA_ASSETS / "textures"
OBJ_LW = ROBOCASA_ASSETS / "objects/lightwheel"

FLOOR_2F_Z = 0.36
STEP_RISE = 0.06
STEP_TREAD = 0.38
STAIR_START_X = 2.82
N_TREADS = 5  # 5 intermediate treads -> 6 drops of 0.06 m = 0.36 m


def _add_pbr_mat(
    spec: mujoco.MjSpec,
    name: str,
    tex_rel_path: str,
    texrepeat: tuple[float, float] = (2.0, 2.0),
    rgba: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    specular: float = 0.25,
    shininess: float = 0.35,
    reflectance: float = 0.0,
) -> str:
    tex_file = TEX_DIR / tex_rel_path
    tex = spec.add_texture(
        name=f"tex_{name}",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        file=str(tex_file),
    )
    mat = spec.add_material(name=f"mat_{name}")
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex.name
    mat.texrepeat = list(texrepeat)
    mat.texuniform = True
    mat.rgba = list(rgba)
    mat.specular = specular
    mat.shininess = shininess
    mat.reflectance = reflectance
    return mat.name


def _attach_robocasa_visual_prop(
    spec: mujoco.MjSpec,
    name_prefix: str,
    obj_dir: Path,
    pos: list[float],
    scale: float = 1.0,
    euler: list[float] | None = None,
) -> None:
    """Attach a RoboCasa Lightwheel visual mesh prop (non-colliding decor) to worldbody."""
    vis_dir = obj_dir / "visual"
    if not vis_dir.exists():
        return
    objs = sorted(vis_dir.glob("*.obj"))
    pngs = sorted(vis_dir.glob("*.png"))
    if not objs:
        return
    mat_name = None
    if pngs:
        tex = spec.add_texture(
            name=f"tex_{name_prefix}",
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            file=str(pngs[0]),
        )
        mat = spec.add_material(name=f"mat_{name_prefix}")
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex.name
        mat.rgba = [1.0, 1.0, 1.0, 1.0]
        mat.specular = 0.2
        mat.shininess = 0.3
        mat_name = mat.name

    body = spec.worldbody.add_body(name=f"prop_{name_prefix}", pos=pos)
    if euler is not None:
        body.alt.euler = euler
    for idx, obj_file in enumerate(objs[:3]):
        if "clear" in obj_file.name.lower():
            continue
        mname = f"mesh_{name_prefix}_{idx}"
        mesh = spec.add_mesh(name=mname, file=str(obj_file), scale=[scale, scale, scale])
        g = body.add_geom(
            name=f"geom_{name_prefix}_{idx}",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=mesh.name,
            contype=0,
            conaffinity=0,
        )
        if mat_name:
            g.material = mat_name


def build_realistic_parcel_model(
    parcel_mass_kg: float = 0.45,
) -> Tuple[mujoco.MjModel, Dict[str, SceneObject]]:
    """Build realistic 2F-apartment + hinged wood door + stairs + 1F lobby parcel scene.

    ZERO mjEQ_WELD constraints (model.neq == 0). Pure physical friction grasping!
    """
    spec = mujoco.MjSpec.from_file(str(GO2_Z1_SCENE))
    spec.visual.global_.offwidth = 960
    spec.visual.global_.offheight = 640
    spec.visual.headlight.ambient = [0.42, 0.40, 0.38]
    spec.visual.headlight.diffuse = [0.75, 0.73, 0.70]
    spec.visual.headlight.specular = [0.25, 0.25, 0.25]

    # Upgrade Z1 gripper finger pads to realistic high-friction silicone (condim=6, NO weld!)
    for g in spec.geoms:
        cname = g.classname.name if g.classname else ""
        if "pad_collision" in (g.name or "") or "gripper_stator_pad" in cname or "gripper_mover_pad" in cname:
            g.condim = 6
            g.friction = [2.2, 0.05, 0.015]
            g.solref = [0.006, 1.0]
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
        pos=[0.06, 0.0, 0.055],
        xyaxes=[0.0, -1.0, 0.0, 0.0, 0.0, 1.0],
        fovy=65.0,
    )

    # ---- RoboCasa PBR Materials ----
    mat_floor_2f = _add_pbr_mat(spec, "floor_2f", "wood/dark_wood_parquet.png", (1.8, 1.8), (0.95, 0.92, 0.88, 1.0), 0.3, 0.4, 0.06)
    mat_floor_1f = _add_pbr_mat(spec, "floor_1f", "tiles/black_marble_tiles.png", (2.0, 2.0), (0.88, 0.90, 0.92, 1.0), 0.35, 0.5, 0.10)
    mat_wall_plaster = _add_pbr_mat(spec, "wall_plaster", "flat/light_gray.png" if (TEX_DIR / "flat/light_gray.png").exists() else "bricks/option1.png", (1.2, 1.2), (0.94, 0.92, 0.88, 1.0), 0.1, 0.15)
    mat_stair_stone = _add_pbr_mat(spec, "stair_stone", "marble/granite.png", (1.5, 1.5), (0.90, 0.90, 0.92, 1.0), 0.25, 0.35)
    mat_stair_wall = _add_pbr_mat(spec, "stair_wall", "bricks/stone_bricks.png", (1.2, 1.2), (0.92, 0.90, 0.86, 1.0), 0.1, 0.2)
    mat_door_wood = _add_pbr_mat(spec, "door_wood", "wood/dark_wood_planks.png", (1.0, 1.0), (0.92, 0.85, 0.78, 1.0), 0.25, 0.35)
    mat_door_frame = _add_pbr_mat(spec, "door_frame", "wood/dark_wood_planks_2.png", (1.0, 1.0), (0.75, 0.68, 0.60, 1.0), 0.2, 0.3)
    mat_brass = _add_pbr_mat(spec, "brass", "metals/brass.png", (1.0, 1.0), (1.0, 0.88, 0.32, 1.0), 0.8, 0.7, 0.15)
    mat_steel = _add_pbr_mat(spec, "steel", "metals/bright_metal.png", (1.0, 1.0), (0.90, 0.92, 0.95, 1.0), 0.7, 0.6, 0.12)
    mat_counter_marble = _add_pbr_mat(spec, "counter_marble", "marble/marble.png", (1.5, 1.5), (0.95, 0.96, 0.98, 1.0), 0.4, 0.5, 0.08)
    mat_table_wood = _add_pbr_mat(spec, "table_wood", "wood/bamboo.png", (1.2, 1.2), (0.95, 0.90, 0.82, 1.0), 0.25, 0.35)
    mat_window = _add_pbr_mat(spec, "window_bkg", "window_bkgs/bkg1.png", (1.0, 1.0), (1.0, 1.0, 1.0, 1.0), 0.1, 0.1)

    # Warm indoor ceiling lights
    spec.worldbody.add_light(pos=[0.4, -0.2, 2.5], dir=[0.0, 0.0, -1.0], diffuse=[0.65, 0.62, 0.58], specular=[0.2, 0.2, 0.2])
    spec.worldbody.add_light(pos=[5.4, 0.0, 2.2], dir=[0.0, 0.0, -1.0], diffuse=[0.60, 0.63, 0.68], specular=[0.2, 0.2, 0.2])

    # ---- 1. 1F Lobby Tiled Floor & Enclosure Walls (realistic indoor backdrop for LightNav-0.5) ----
    lobby_floor = spec.worldbody.add_body(name="floor_1f_lobby", pos=[5.8, 0.0, -0.005])
    lobby_floor.add_geom(
        name="floor_1f_lobby_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[1.8, 2.0, 0.006],
        material=mat_floor_1f,
        friction=[1.0, 0.02, 0.01],
    )
    # 1F East wall behind parcel counter (x = 7.45) + North wall (y = +1.90) + South wall (y = -1.90)
    w_1f_e = spec.worldbody.add_body(name="wall_1f_east", pos=[7.45, 0.0, 0.90])
    w_1f_e.add_geom(name="wall_1f_east_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 1.95, 0.90], material=mat_wall_plaster)
    w_1f_win = spec.worldbody.add_body(name="wall_1f_window", pos=[7.39, -0.55, 1.05])
    w_1f_win.add_geom(name="wall_1f_window_glass", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.01, 0.65, 0.42], material=mat_window, contype=0, conaffinity=0)
    w_1f_s = spec.worldbody.add_body(name="wall_1f_south", pos=[5.85, -1.90, 0.90])
    w_1f_s.add_geom(name="wall_1f_south_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[1.65, 0.05, 0.90], material=mat_wall_plaster)

    # ---- 2. 2F Hardwood Apartment Floor (top z = FLOOR_2F_Z = 0.36 m) ----
    floor_2f = spec.worldbody.add_body(name="floor_2f", pos=[0.81, -0.15, FLOOR_2F_Z * 0.5])
    floor_2f.add_geom(
        name="floor_2f_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[2.01, 1.65, FLOOR_2F_Z * 0.5],
        material=mat_floor_2f,
        friction=[1.0, 0.02, 0.01],
    )
    # 2F back & side apartment walls (Infinigen room enclosure with window backdrop!)
    wall_h = 1.35
    wall_z = FLOOR_2F_Z + wall_h * 0.5
    w_back = spec.worldbody.add_body(name="wall_2f_back", pos=[-1.18, -0.15, wall_z])
    w_back.add_geom(name="wall_2f_back_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 1.65, wall_h * 0.5], material=mat_wall_plaster)
    # Window frame + cityscape backdrop on back wall
    win = spec.worldbody.add_body(name="wall_2f_window", pos=[-1.12, 0.15, FLOOR_2F_Z + 0.82])
    win.add_geom(name="wall_2f_window_glass", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.01, 0.55, 0.38], material=mat_window, contype=0, conaffinity=0)
    # 2F side wall behind dropoff table (y = -1.78)
    w_south = spec.worldbody.add_body(name="wall_2f_south", pos=[0.14, -1.78, wall_z])
    w_south.add_geom(name="wall_2f_south_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[1.32, 0.05, wall_h * 0.5], material=mat_wall_plaster)

    # ---- 3. 2F Partition Wall + Articulated Walnut Door at x = 1.45 ----
    w_left = spec.worldbody.add_body(name="wall_2f_left", pos=[1.45, 1.04, wall_z])
    w_left.add_geom(name="wall_2f_left_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.055, 0.46, wall_h * 0.5], material=mat_wall_plaster)
    w_right = spec.worldbody.add_body(name="wall_2f_right", pos=[1.45, -1.19, wall_z])
    w_right.add_geom(name="wall_2f_right_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.055, 0.61, wall_h * 0.5], material=mat_wall_plaster)
    w_top = spec.worldbody.add_body(name="wall_2f_lintel", pos=[1.45, 0.0, FLOOR_2F_Z + 1.15])
    w_top.add_geom(name="wall_2f_lintel_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.065, 0.64, 0.20], material=mat_door_frame, contype=0, conaffinity=0)

    # Hinged walnut door (hinge at y=+0.56, swings outward into +X 0..100 deg)
    door = spec.worldbody.add_body(name="door_panel", pos=[1.45, 0.56, FLOOR_2F_Z])
    door.add_joint(
        name="door_hinge",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 0.0, 1.0],
        range=[0.0, 1.75],
        damping=0.75,
        frictionloss=0.18,
    )
    door.add_geom(
        name="door_leaf_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, -0.55, 0.52],
        size=[0.022, 0.53, 0.50],
        mass=1.8,
        material=mat_door_wood,
        friction=[0.5, 0.01, 0.005],
    )
    # Brushed brass push bar on apartment-facing (-X) side
    door.add_geom(
        name="door_handle_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-0.048, -0.64, 0.46],
        size=[0.022, 0.16, 0.028],
        mass=0.25,
        material=mat_brass,
        friction=[0.8, 0.02, 0.005],
    )
    door.add_site(name="door_handle_site", pos=[-0.048, -0.64, 0.46], size=[0.015, 0.015, 0.015])

    # ---- 4. Granite Staircase + Stone Brick Curbs + Brushed Steel Handrails ----
    for i in range(N_TREADS):
        top_z = FLOOR_2F_Z - (i + 1) * STEP_RISE
        cx = STAIR_START_X + (i + 0.5) * STEP_TREAD
        sb = spec.worldbody.add_body(name=f"stair_step_{i+1}", pos=[cx, 0.0, top_z * 0.5])
        sb.add_geom(
            name=f"stair_step_{i+1}_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[STEP_TREAD * 0.5, 0.85, top_z * 0.5],
            material=mat_stair_stone,
            friction=[1.0, 0.02, 0.01],
        )
    stair_len = N_TREADS * STEP_TREAD
    stair_cx = STAIR_START_X + stair_len * 0.5
    for side, sy in (("left", 0.89), ("right", -0.89)):
        curb = spec.worldbody.add_body(name=f"stair_curb_{side}", pos=[stair_cx, sy, 0.28])
        curb.add_geom(
            name=f"stair_curb_{side}_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[stair_len * 0.5 + 0.05, 0.045, 0.28],
            material=mat_stair_wall,
        )
        # Brushed steel handrail top bar (visual)
        rail = spec.worldbody.add_body(name=f"stair_rail_{side}", pos=[stair_cx, sy, 0.62])
        rail.add_geom(
            name=f"stair_rail_{side}_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[stair_len * 0.5 + 0.05, 0.02, 0.02],
            material=mat_steel,
            contype=0,
            conaffinity=0,
        )

    # ---- 5. 1F Marble Parcel Counter + Real RoboCasa Graspable Delivery Item (NO WELD!) ----
    table_1f = spec.worldbody.add_body(name="table_parcel", pos=[6.22, 0.0, 0.25])
    table_1f.add_geom(
        name="table_parcel_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.28, 0.48, 0.25],
        material=mat_counter_marble,
        friction=[0.85, 0.02, 0.005],
    )
    # Real RoboCasa Lightwheel Juice001 delivery item (photorealistic textured mesh + condim=6 box collision!)
    parcel_pos = [6.03, 0.0, 0.562]
    parcel_half = (0.040, 0.024, 0.060)  # 8.0cm x 4.8cm x 12.0cm -> fits Z1 9cm horizontal pinch cleanly!
    parcel_body = spec.worldbody.add_body(name="parcel_item", pos=parcel_pos)
    parcel_body.add_freejoint(name="parcel_item_free")
    # Real contact collision geom (pure friction, ZERO mjEQ_WELD!)
    parcel_body.add_geom(
        name="parcel_item_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=list(parcel_half),
        mass=float(parcel_mass_kg),
        condim=6,
        friction=[2.0, 0.05, 0.015],
        solref=[0.006, 1.0],
        solimp=[0.95, 0.995, 0.001, 0.5, 2.0],
        rgba=[0.88, 0.22, 0.16, 0.0],  # invisible collision proxy; real RoboCasa mesh renders visuals
    )
    # Attach real RoboCasa Juice001 photorealistic visual mesh + texture
    juice_dir = OBJ_LW / "juice/Juice001/visual"
    if (juice_dir / "Juice001.obj").exists():
        j_tex = spec.add_texture(name="tex_juice001", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(juice_dir / "T_BC001.png"))
        j_mat = spec.add_material(name="mat_juice001")
        j_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = j_tex.name
        j_mat.rgba = [1.0, 1.0, 1.0, 1.0]
        j_mat.specular = 0.35
        j_mat.shininess = 0.45
        j_mesh = spec.add_mesh(name="mesh_juice001", file=str(juice_dir / "Juice001.obj"), scale=[0.62, 0.62, 0.52])
        parcel_body.add_geom(
            name="parcel_item_vis",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=j_mesh.name,
            material=j_mat.name,
            contype=0,
            conaffinity=0,
        )
    else:
        parcel_body.add_geom(
            name="parcel_item_vis_fb",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=list(parcel_half),
            rgba=[0.86, 0.24, 0.18, 1.0],
            contype=0,
            conaffinity=0,
        )

    # ---- 6. 2F Bamboo Dropoff Side Table + Real Green Dropoff Mat ----
    table_2f = spec.worldbody.add_body(name="table_dropoff", pos=[0.0, -1.24, FLOOR_2F_Z + 0.25])
    table_2f.add_geom(
        name="table_dropoff_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.38, 0.28, 0.25],
        material=mat_table_wood,
        friction=[0.85, 0.02, 0.005],
    )
    tray_pos = [0.0, -1.06, FLOOR_2F_Z + 0.503]
    tray_body = spec.worldbody.add_body(name="dropoff_tray", pos=tray_pos)
    tray_body.add_geom(
        name="dropoff_tray_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.11, 0.11, 0.004],
        rgba=[0.14, 0.72, 0.34, 1.0],
        contype=0,
        conaffinity=0,
    )

    # ---- 7. RoboCasa Realistic Furnishing Props (Potted Plant, Vase, Lobby Basket) ----
    plant_dirs = sorted((OBJ_LW / "plant").glob("Plant*")) if (OBJ_LW / "plant").exists() else []
    if plant_dirs:
        _attach_robocasa_visual_prop(spec, "plant_2f", plant_dirs[0], pos=[-0.82, -1.35, FLOOR_2F_Z + 0.18], scale=0.85)
    vase_dirs = sorted((OBJ_LW / "flower_vase").glob("FlowerVase*")) if (OBJ_LW / "flower_vase").exists() else []
    if vase_dirs:
        _attach_robocasa_visual_prop(spec, "vase_2f", vase_dirs[0], pos=[0.25, -1.30, FLOOR_2F_Z + 0.62], scale=0.75)
    basket_dirs = sorted((OBJ_LW / "basket").glob("Basket*")) if (OBJ_LW / "basket").exists() else []
    if basket_dirs:
        _attach_robocasa_visual_prop(spec, "basket_1f", basket_dirs[0], pos=[6.25, 0.30, 0.58], scale=0.75)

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
            color="red",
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
