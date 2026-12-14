#!/usr/bin/env python3
"""Realistic multi-task evaluation suite for Go2 + Z1 with real 3-D scanned objects.

Six non-"grasp the fixed cube" scenarios, all driven by the unmodified
``EmbodiedRobotRuntime`` + ``VLMTaskPlanner(enable_online_vlm=True)``:

1. ``gso_kitchen_clutter_tidy``   real GSO mugs / bowl / tape / dinosaur clutter
2. ``human_midtask_relocation``   human moves the target mid-task (wrapped physics hook)
3. ``tall_table_overhang_fetch``  thin-legged 0.54 m table; LiDAR at 0.30 m cannot see the top
4. ``floor_scattered_cleanup_bin``objects on the floor -> open-top fenced orange bin
5. ``uneven_ramp_rubble_delivery`` 7 deg ramp + 2.5-4 cm thresholds + 4% odometry drift
6. ``gate_patrol_inspect_and_clear`` hinged gate -> red-cone inspection -> GSO pick & place

Design rules enforced here
--------------------------
* ZERO hardcoded waypoints handed to the planner: only scene construction and post-hoc
  audit use world coordinates. The controller receives only the natural-language string.
* ZERO ``mjEQ_WELD``, ZERO ground-truth target injection into perception/planning.
* The dynamic human event mutates a free joint in physics only (a legitimate environment
  change), never the belief store.
* GSO assets are pulled by ``scripts/fetch_gso_assets.py`` into the git-ignored
  ``third_party/mujoco_scanned_objects/``; videos/logs go to ``outputs/realistic_scenarios/``.

Usage
-----
    .venv/bin/python scripts/eval_realistic_scenarios.py --scenarios gso_kitchen_clutter_tidy
    .venv/bin/python scripts/eval_realistic_scenarios.py --timeout 150
    .venv/bin/python scripts/eval_realistic_scenarios.py --offline      # no online VLM
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from embodied_arch.runtime import EmbodiedRobotRuntime, Q_ARM_PERISCOPE  # noqa: E402
from embodied_arch.vlm_planner import VLMTaskPlanner  # noqa: E402
from locomanip.takeout_orchestrator import HOME_Q_DEPLOY  # noqa: E402
from scripts.gso_objects import (  # noqa: E402
    GSO_FRICTION,
    attach_gso_object,
    body_tilt_deg,
    body_xy,
    free_joint_qpos,
    model_available,
    object_metrics,
    set_free_joint_qpos,
)

DEPLOY_ROOT = ROOT
FLAT_SCENE = DEPLOY_ROOT / "sim_env/models/go2_z1/scene_flat.xml"
DEFAULT_NPZ = DEPLOY_ROOT / "ros2_controller/policies/go2_expert_z1_armstance_v3.npz"
DEFAULT_OUT = DEPLOY_ROOT / "outputs/realistic_scenarios"

# GSO models used by the suite (all downloaded by scripts/fetch_gso_assets.py)
MUG_BLUE = "Cole_Hardware_Mug_Classic_Blue"
MUG_WHITE = "Room_Essentials_Mug_White_Yellow"
TAPE_GREEN = "3M_Vinyl_Tape_Green_1_x_36_yd"
CANISTER = "Nestle_Nesquik_Chocolate_Powder_Flavored_Milk_Additive_109_Oz_Canister"
DINO = "Great_Dinos_Triceratops_Toy"
BOWL = "Threshold_Bead_Cereal_Bowl_White"
CEREAL_BOX = "Vans_Cereal_Honey_Nut_Crunch_11_oz_box"

# Conservative Z1 jaw aperture (exact FK aperture is 0.1152 m; see report).
Z1_MAX_TARGET_WIDTH_M = 0.105


# ---------------------------------------------------------------------------
# scene-building primitives
# ---------------------------------------------------------------------------
def _attach_cameras_and_pads(spec: mujoco.MjSpec) -> None:
    """Onboard RGB-D cameras + high-friction condim=6 Z1 pads (no weld, pure friction)."""
    spec.visual.global_.offwidth = 960
    spec.visual.global_.offheight = 640
    spec.visual.headlight.ambient = [0.46, 0.46, 0.47]
    spec.visual.headlight.diffuse = [0.78, 0.78, 0.75]
    spec.visual.headlight.specular = [0.24, 0.24, 0.24]
    for g in spec.geoms:
        cname = g.classname.name if g.classname else ""
        if "pad_collision" in (g.name or "") or "gripper_stator_pad" in cname or "gripper_mover_pad" in cname:
            g.condim = 6
            g.friction = [2.5, 0.06, 0.02]
            g.solref = [0.005, 1.0]
            g.solimp = [0.95, 0.995, 0.001, 0.5, 2.0]
    base_body = spec.body("base_link")
    base_body.add_camera(
        name="head_cam",
        pos=[0.30, 0.0, 0.09],
        xyaxes=[0.0, -1.0, 0.0, 0.20, 0.0, 0.980],
        fovy=74.0,
    )
    link06 = spec.body("z1_link06")
    link06.add_camera(
        name="wrist_cam",
        pos=[0.075, 0.0, 0.088],
        xyaxes=[0.0, -1.0, 0.0, 0.0, 0.0, 1.0],
        fovy=68.0,
    )


def _new_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(FLAT_SCENE))
    _attach_cameras_and_pads(spec)
    # The stock scene uses a blue-gray checker floor; repaint it to neutral warm concrete
    # so that "blue"/"green" semantics are not confounded by the background (real rooms are
    # not blue). Visual-only: collision, LiDAR and dynamics are untouched.
    try:
        tex = spec.texture("groundplane")
        tex.rgb1 = [0.60, 0.58, 0.55]
        tex.rgb2 = [0.44, 0.43, 0.41]
        tex.markrgb = [0.52, 0.51, 0.49]
        mat = spec.material("groundplane")
        mat.reflectance = 0.08
    except Exception:
        pass
    return spec


def _add_box(
    spec: mujoco.MjSpec,
    name: str,
    pos: Sequence[float],
    half_size: Sequence[float],
    rgba: Sequence[float],
    friction: Sequence[float] = (0.8, 0.02, 0.01),
    quat: Optional[Sequence[float]] = None,
) -> int:
    b = spec.worldbody.add_body(name=name, pos=list(pos))
    if quat is not None:
        b.quat = list(quat)
    g = b.add_geom(
        name=f"{name}_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=list(half_size),
        rgba=list(rgba),
        friction=list(friction),
    )
    return int(g.id)


def _add_cylinder(
    spec: mujoco.MjSpec,
    name: str,
    pos: Sequence[float],
    radius: float,
    half_height: float,
    rgba: Sequence[float],
    friction: Sequence[float] = (0.9, 0.02, 0.01),
) -> int:
    b = spec.worldbody.add_body(name=name, pos=list(pos))
    g = b.add_geom(
        name=f"{name}_geom",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[float(radius), float(half_height), 0.0],
        rgba=list(rgba),
        friction=list(friction),
    )
    return int(g.id)


def _add_cone(
    spec: mujoco.MjSpec,
    name: str,
    pos: Sequence[float],
    radius: float,
    half_height: float,
    rgba: Sequence[float],
    segments: int = 40,
) -> int:
    """Traffic-cone mesh (MuJoCo 3.12 dropped ``mjGEOM_CONE``; build it explicitly)."""
    verts: List[float] = [0.0, 0.0, 2.0 * float(half_height)]  # apex
    for k in range(segments):
        a = 2.0 * math.pi * k / segments
        verts.extend([float(radius) * math.cos(a), float(radius) * math.sin(a), 0.0])
    verts.extend([0.0, 0.0, 0.0])  # base center
    center = 1 + segments
    faces: List[int] = []
    for k in range(segments):
        i0 = 1 + k
        i1 = 1 + (k + 1) % segments
        faces.extend([0, i0, i1])
        faces.extend([center, i1, i0])
    spec.add_mesh(name=f"{name}_mesh", uservert=verts, userface=faces)
    b = spec.worldbody.add_body(name=name, pos=list(pos))
    g = b.add_geom(
        name=f"{name}_geom",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=f"{name}_mesh",
        rgba=list(rgba),
        friction=[0.9, 0.02, 0.01],
    )
    return int(g.id)


def _add_tray(
    spec: mujoco.MjSpec,
    name: str,
    xy: Sequence[float],
    top_z: float,
    half_xy: float = 0.19,
    rgba: Sequence[float] = (0.16, 0.78, 0.28, 1.0),
) -> int:
    """Thin tray plate whose TOP surface is exactly ``top_z``."""
    return _add_box(
        spec,
        name,
        [float(xy[0]), float(xy[1]), float(top_z) - 0.006],
        [half_xy, half_xy, 0.006],
        rgba,
        friction=[1.0, 0.02, 0.005],
    )


def _add_table(
    spec: mujoco.MjSpec,
    name: str,
    xy: Sequence[float],
    top_z: float,
    half_x: float = 0.30,
    half_y: float = 0.30,
    rgba: Sequence[float] = (0.55, 0.42, 0.28, 1.0),
) -> int:
    return _add_box(
        spec,
        name,
        [float(xy[0]), float(xy[1]), float(top_z) * 0.5],
        [half_x, half_y, float(top_z) * 0.5],
        rgba,
        friction=[0.9, 0.02, 0.01],
    )


def _add_low_stand(
    spec: mujoco.MjSpec,
    name: str,
    xy: Sequence[float],
    top_z: float,
    half_xy: float = 0.18,
    rgba: Sequence[float] = (0.38, 0.40, 0.44, 1.0),
) -> int:
    return _add_box(
        spec,
        name,
        [float(xy[0]), float(xy[1]), float(top_z) * 0.5],
        [half_xy, half_xy, float(top_z) * 0.5],
        rgba,
    )


def _gso(
    spec: mujoco.MjSpec,
    model_name: str,
    instance_name: str,
    xy: Sequence[float],
    support_z: float,
    mass: float,
    max_width: Optional[float] = None,
    yaw: float = 0.0,
) -> Dict[str, object]:
    if not model_available(model_name):
        raise FileNotFoundError(
            f"missing GSO model {model_name}; run .venv/bin/python scripts/fetch_gso_assets.py"
        )
    return attach_gso_object(
        spec,
        model_name,
        instance_name,
        xy,
        support_z=support_z,
        mass_kg=mass,
        target_max_width_m=max_width,
        yaw_rad=yaw,
        condim=6,
    )


# ---------------------------------------------------------------------------
# Scenario 1: real 3-D scanned clutter on a kitchen counter
# ---------------------------------------------------------------------------
def build_gso_kitchen_clutter_tidy() -> Tuple[mujoco.MjModel, Dict[str, object]]:
    spec = _new_spec()
    _add_table(spec, "kitchen_counter", [1.20, 0.0], 0.28, half_x=0.32, half_y=0.56, rgba=(0.62, 0.48, 0.33, 1.0))
    _add_table(spec, "tray_counter", [1.30, 1.02], 0.28, half_x=0.24, half_y=0.24, rgba=(0.62, 0.48, 0.33, 1.0))
    _add_tray(spec, "green_tray", [1.30, 1.02], 0.292, half_xy=0.18, rgba=(0.15, 0.72, 0.28, 1.0))

    objs = [
        _gso(spec, MUG_BLUE, "blue_mug", [1.15, -0.08], 0.28, 0.34, Z1_MAX_TARGET_WIDTH_M, yaw=0.35),
        _gso(spec, BOWL, "white_bowl", [1.16, 0.11], 0.28, 0.42, None, yaw=-0.3),
        _gso(spec, TAPE_GREEN, "tape_roll", [1.14, -0.30], 0.28, 0.25, None, yaw=0.0),
        _gso(spec, DINO, "dino_toy", [1.30, -0.22], 0.28, 0.30, None, yaw=1.1),
    ]
    model = spec.compile()
    return model, {
        "scenario": "gso_kitchen_clutter_tidy",
        "instruction": "Pick up the blue coffee mug on the cluttered kitchen counter and place it on the green tray.",
        "odom_drift": 0.02,
        "spawn": [0.0, 0.0, 0.305],
        "objects": objs,
        "target_joint": "blue_mug_free",
        "target_body": "blue_mug_model",
        "target_label": "blue coffee mug",
        "place_xy": [1.30, 1.02],
        "place_z": 0.304,
        "distractors": ["white_bowl_model", "tape_roll_model", "dino_toy_model"],
        "distractor_names": {"white_bowl_model": BOWL, "tape_roll_model": TAPE_GREEN, "dino_toy_model": DINO},
        "focus": "real 3-D scanned clutter: mug with handle + bowl + ring tape + dinosaur at 19-22 cm",
    }


# ---------------------------------------------------------------------------
# Scenario 2: human relocates the target mid-task
# ---------------------------------------------------------------------------
def build_human_midtask_relocation() -> Tuple[mujoco.MjModel, Dict[str, object]]:
    spec = _new_spec()
    _add_table(spec, "dining_table_a", [1.85, -0.10], 0.28, half_x=0.30, half_y=0.30)
    _add_table(spec, "stool_b", [1.70, 1.32], 0.24, half_x=0.15, half_y=0.15, rgba=(0.50, 0.38, 0.25, 1.0))
    _add_table(spec, "tray_table", [2.62, -1.18], 0.28, half_x=0.24, half_y=0.24)
    _add_tray(spec, "yellow_tray", [2.62, -1.18], 0.292, half_xy=0.18, rgba=(0.94, 0.78, 0.12, 1.0))

    mug = _gso(spec, MUG_BLUE, "blue_mug", [1.83, -0.10], 0.28, 0.34, Z1_MAX_TARGET_WIDTH_M, yaw=0.2)
    model = spec.compile()
    return model, {
        "scenario": "human_midtask_relocation",
        "instruction": "Pick up the blue coffee mug and place it on the yellow tray.",
        "odom_drift": 0.02,
        "spawn": [0.05, 0.0, 0.305],
        "objects": [mug],
        "target_joint": "blue_mug_free",
        "target_body": "blue_mug_model",
        "target_label": "blue coffee mug",
        "place_xy": [2.62, -1.18],
        "place_z": 0.304,
        "distractors": [],
        "human_event": {
            "table_xy": [1.85, -0.10],
            "trigger_sim_time_s": 4.5,
            "trigger_dist_m": 1.45,
            "new_xyz": [1.70, 1.32, 0.242],
            "new_quat_wxyz": [0.980, 0.0, 0.0, 0.199],  # yaw ~= 0.4 rad
            "description": "human carries the mug from dining_table_a to stool_b",
        },
        "focus": "dynamic relocation: target is teleported to a stool after the robot commits to table A",
    }


# ---------------------------------------------------------------------------
# Scenario 3: thin-legged overhanging tall table (LiDAR blind spot)
# ---------------------------------------------------------------------------
def build_tall_table_overhang_fetch() -> Tuple[mujoco.MjModel, Dict[str, object]]:
    spec = _new_spec()
    tall_geoms: List[int] = []
    top_z = 0.54
    top_bottom = 0.50
    # 4 x 5 cm diameter legs, no cross-brace: a 2-D LiDAR at ~0.30 m sees only 4 thin poles.
    for i, (lx, ly) in enumerate(((1.31, -0.26), (1.31, 0.26), (1.79, -0.26), (1.79, 0.26))):
        tall_geoms.append(
            _add_cylinder(spec, f"tall_leg_{i}", [lx, ly, top_bottom * 0.5], 0.025, top_bottom * 0.5, (0.55, 0.57, 0.60, 1.0))
        )
    tall_geoms.append(
        _add_box(
            spec,
            "tall_tabletop",
            [1.55, 0.0, 0.5 * (top_z + top_bottom)],
            [0.28, 0.30, 0.5 * (top_z - top_bottom)],
            (0.58, 0.50, 0.38, 1.0),
        )
    )
    _add_table(spec, "low_table", [0.58, 1.38], 0.28, half_x=0.24, half_y=0.24)
    _add_tray(spec, "green_tray", [0.58, 1.38], 0.292, half_xy=0.18, rgba=(0.15, 0.72, 0.28, 1.0))

    mug = _gso(spec, MUG_BLUE, "blue_mug", [1.50, 0.0], top_z, 0.34, Z1_MAX_TARGET_WIDTH_M, yaw=0.0)
    model = spec.compile()
    return model, {
        "scenario": "tall_table_overhang_fetch",
        "instruction": "Pick up the blue coffee mug on the tall table and place it on the green tray.",
        "odom_drift": 0.02,
        "spawn": [0.0, 0.0, 0.305],
        "objects": [mug],
        "target_joint": "blue_mug_free",
        "target_body": "blue_mug_model",
        "target_label": "blue coffee mug",
        "place_xy": [0.58, 1.38],
        "place_z": 0.304,
        "distractors": [],
        "tall_table": {
            "top_geom_ids": tall_geoms,
            "top_bottom_z": top_bottom,
            "top_z": top_z,
            "xy": [1.55, 0.0],
            "half_x": 0.28,
            "half_y": 0.30,
        },
        "focus": "0.50-0.54 m overhanging top on 2.5 cm legs; LiDAR plane at 0.30 m is blind to the top",
    }


# ---------------------------------------------------------------------------
# Scenario 4: floor clutter -> fenced open-top bin
# ---------------------------------------------------------------------------
def build_floor_scattered_cleanup_bin() -> Tuple[mujoco.MjModel, Dict[str, object]]:
    spec = _new_spec()
    _add_box(spec, "bin_pallet", [2.45, 0.05, 0.03], [0.24, 0.24, 0.03], (0.42, 0.40, 0.36, 1.0))

    # Free-standing open-top orange bin: 0.38 x 0.38 m outer, 12 cm walls, 1.1 kg.
    bin_body = spec.worldbody.add_body(name="storage_bin", pos=[2.45, 0.05, 0.06])
    bin_body.add_freejoint(name="storage_bin_free")
    bin_parts = [
        ("bin_floor", [0.0, 0.0, 0.008], [0.18, 0.18, 0.008]),
        ("bin_wall_px", [0.17, 0.0, 0.064], [0.012, 0.18, 0.064]),
        ("bin_wall_nx", [-0.17, 0.0, 0.064], [0.012, 0.18, 0.064]),
        ("bin_wall_py", [0.0, 0.17, 0.064], [0.17, 0.012, 0.064]),
        ("bin_wall_ny", [0.0, -0.17, 0.064], [0.17, 0.012, 0.064]),
    ]
    for name, p, s in bin_parts:
        g = bin_body.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=p,
            size=s,
            rgba=[0.92, 0.42, 0.08, 1.0],
            mass=1.1 / len(bin_parts),
        )
        g.condim = 6
        g.friction = [1.1, 0.02, 0.005]

    objs = [
        _gso(spec, TAPE_GREEN, "tape_roll", [1.28, -0.30], 0.0, 0.25, Z1_MAX_TARGET_WIDTH_M, yaw=0.0),
        _gso(spec, CANISTER, "coffee_canister", [1.38, 0.30], 0.0, 0.52, None, yaw=0.4),
        _gso(spec, DINO, "dino_toy", [1.10, -0.62], 0.0, 0.30, None, yaw=-0.7),
    ]
    model = spec.compile()
    return model, {
        "scenario": "floor_scattered_cleanup_bin",
        "instruction": "Pick up the green tape roll on the floor and place it inside the orange storage bin.",
        "odom_drift": 0.02,
        "spawn": [0.0, 0.0, 0.305],
        "objects": objs,
        "target_joint": "tape_roll_free",
        "target_body": "tape_roll_model",
        "target_label": "green tape roll",
        "place_xy": [2.45, 0.05],
        "place_z": 0.076,
        "distractors": ["coffee_canister_model", "dino_toy_model"],
        "bin": {"body": "storage_bin", "center_xy": [2.45, 0.05], "inner_half_xy": 0.155, "floor_z": 0.068, "rim_z": 0.188},
        "focus": "floor-level grasp + 12 cm fenced bin; bin is a free body that can be pushed over",
    }


# ---------------------------------------------------------------------------
# Scenario 5: 7 deg ramp + thresholds + 4% odometry drift
# ---------------------------------------------------------------------------
def build_uneven_ramp_rubble_delivery() -> Tuple[mujoco.MjModel, Dict[str, object]]:
    spec = _new_spec()
    _add_low_stand(spec, "pickup_stand", [0.88, -0.52], 0.28, half_xy=0.18)

    def _ramp(name: str, x0: float, x1: float, z0: float, z1: float, width: float = 0.92) -> int:
        length = math.hypot(x1 - x0, z1 - z0)
        angle = math.atan2(z1 - z0, x1 - x0)
        cx = 0.5 * (x0 + x1)
        cz = 0.5 * (z0 + z1) - 0.02 * math.cos(angle)
        q = [math.cos(0.5 * angle), 0.0, math.sin(0.5 * angle), 0.0]
        return _add_box(
            spec,
            name,
            [cx, 0.0, cz],
            [0.5 * length, width * 0.5, 0.02],
            (0.50, 0.48, 0.44, 1.0),
            friction=[1.05, 0.02, 0.005],
            quat=q,
        )

    _ramp("ramp_up", 1.20, 2.60, 0.0, 0.17)
    _add_box(spec, "ramp_plateau", [2.85, 0.0, 0.152], [0.26, 0.46, 0.018], (0.50, 0.48, 0.44, 1.0), friction=[1.05, 0.02, 0.005])
    _ramp("ramp_down", 3.10, 4.50, 0.17, 0.0)

    # 2.5-4 cm low thresholds / rubble on the flat floor, staggered so feet can traverse.
    for i, (x, h, y) in enumerate(((4.78, 0.030, -0.06), (5.12, 0.040, 0.08), (5.46, 0.025, -0.02))):
        _add_box(
            spec,
            f"threshold_{i}",
            [x, y, h * 0.5],
            [0.055, 0.34, h * 0.5],
            (0.46, 0.43, 0.38, 1.0),
            friction=[0.95, 0.02, 0.005],
        )

    _add_table(spec, "far_table", [6.05, 0.12], 0.40, half_x=0.30, half_y=0.30)
    _add_tray(spec, "blue_tray", [6.05, 0.12], 0.412, half_xy=0.28, rgba=(0.06, 0.26, 0.95, 1.0))

    canister = _gso(spec, CANISTER, "coffee_canister", [0.88, -0.52], 0.28, 0.52, Z1_MAX_TARGET_WIDTH_M, yaw=0.35)
    model = spec.compile()
    return model, {
        "scenario": "uneven_ramp_rubble_delivery",
        "instruction": "Pick up the coffee canister and deliver it across the rough floor to the blue tray.",
        "odom_drift": 0.04,
        "spawn": [0.0, 0.0, 0.305],
        "objects": [canister],
        "target_joint": "coffee_canister_free",
        "target_body": "coffee_canister_model",
        "target_label": "coffee canister",
        "place_xy": [6.05, 0.12],
        "place_z": 0.424,
        "distractors": [],
        "terrain": {"ramp_deg": 7.0, "thresholds_cm": [3.0, 4.0, 2.5], "ramp_x": [1.2, 4.5]},
        "focus": "non-flat traversal with a 0.52 kg payload and 4% leg-odometry drift",
    }


# ---------------------------------------------------------------------------
# Scenario 6: hinged gate -> red-cone inspection -> GSO pick & place
# ---------------------------------------------------------------------------
def build_gate_patrol_inspect_and_clear() -> Tuple[mujoco.MjModel, Dict[str, object]]:
    spec = _new_spec()
    wall_c = [0.60, 0.58, 0.55, 1.0]
    _add_box(spec, "gate_wall_n", [1.55, 1.45, 0.70], [0.08, 1.00, 0.70], wall_c)
    _add_box(spec, "gate_wall_s", [1.55, -1.45, 0.70], [0.08, 1.00, 0.70], wall_c)
    _add_box(spec, "room_wall_e", [4.60, 0.0, 0.70], [0.08, 2.45, 0.70], wall_c)
    _add_box(spec, "room_wall_n", [3.10, 2.45, 0.70], [1.60, 0.08, 0.70], wall_c)
    _add_box(spec, "room_wall_s", [3.10, -2.45, 0.70], [1.60, 0.08, 0.70], wall_c)

    door = spec.worldbody.add_body(name="hinged_gate", pos=[1.61, 0.44, 0.0])
    door.add_joint(
        name="door_hinge",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 0.0, 1.0],
        range=[-0.05, 1.75],
        damping=2.2,
        stiffness=0.15,
    ).armature = 0.05
    door.add_geom(
        name="gate_panel",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, -0.45, 0.56],
        size=[0.025, 0.42, 0.55],
        mass=2.2,
        rgba=[0.55, 0.36, 0.20, 1.0],
    )
    door.add_geom(
        name="gate_push_bar",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-0.045, -0.45, 0.48],
        size=[0.025, 0.26, 0.025],
        rgba=[0.95, 0.78, 0.15, 1.0],
    )

    cone = _add_cone(spec, "safety_cone", [2.55, 0.52, 0.0], 0.13, 0.22, (0.90, 0.06, 0.05, 1.0))
    _add_cylinder(spec, "cone_band", [2.55, 0.52, 0.26], 0.058, 0.018, (0.96, 0.96, 0.94, 1.0))

    _add_table(spec, "pick_stand", [2.95, -0.55], 0.28, half_x=0.20, half_y=0.20, rgba=(0.50, 0.38, 0.25, 1.0))
    _add_table(spec, "drop_table", [3.75, 0.35], 0.28, half_x=0.24, half_y=0.24, rgba=(0.50, 0.38, 0.25, 1.0))
    _add_tray(spec, "green_tray", [3.75, 0.35], 0.292, half_xy=0.18, rgba=(0.15, 0.72, 0.28, 1.0))

    mug = _gso(spec, MUG_BLUE, "blue_mug", [2.95, -0.55], 0.28, 0.34, Z1_MAX_TARGET_WIDTH_M, yaw=-0.5)
    model = spec.compile()
    return model, {
        "scenario": "gate_patrol_inspect_and_clear",
        "instruction": (
            "Open the closed gate using the yellow push bar, go inspect the red safety cone inside, "
            "and then pick up the blue coffee mug and place it on the green tray."
        ),
        "odom_drift": 0.02,
        "spawn": [0.0, 0.0, 0.305],
        "objects": [mug],
        "target_joint": "blue_mug_free",
        "target_body": "blue_mug_model",
        "target_label": "blue coffee mug",
        "place_xy": [3.75, 0.35],
        "place_z": 0.304,
        "distractors": [],
        "door_joint": "door_hinge",
        "cone": {"body": "safety_cone", "xy": [2.55, 0.52], "inspect_radius_m": 1.0, "geom_id": cone},
        "focus": "compound non-grasp-only mission: push gate >=45 deg, inspect cone <=1.0 m, then GSO pick & place",
    }


BUILDERS = {
    "gso_kitchen_clutter_tidy": build_gso_kitchen_clutter_tidy,
    "human_midtask_relocation": build_human_midtask_relocation,
    "tall_table_overhang_fetch": build_tall_table_overhang_fetch,
    "floor_scattered_cleanup_bin": build_floor_scattered_cleanup_bin,
    "uneven_ramp_rubble_delivery": build_uneven_ramp_rubble_delivery,
    "gate_patrol_inspect_and_clear": build_gate_patrol_inspect_and_clear,
}


# ---------------------------------------------------------------------------
# Audit hook: physics-side only, never feeds the planner
# ---------------------------------------------------------------------------
class _Tee:
    """Tee stdout into a log file while keeping an in-memory line buffer for evidence."""

    def __init__(self, stream, path: Path):
        self.stream = stream
        self.path = path
        self.lines: List[str] = []
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fp = path.open("w", encoding="utf-8")

    def write(self, s: str) -> int:
        self.stream.write(s)
        try:
            self.fp.write(s)
            self.fp.flush()
        except Exception:
            pass
        self.lines.extend(s.splitlines())
        return len(s)

    def flush(self) -> None:
        self.stream.flush()
        try:
            self.fp.flush()
        except Exception:
            pass

    def close(self) -> None:
        try:
            self.fp.close()
        except Exception:
            pass


class SceneAudit:
    """Per-scene post-hoc instrumentation installed by wrapping ``_step_physics``."""

    SAMPLE_EVERY = 10  # 200 Hz physics -> 20 Hz audit

    def __init__(self, rt: EmbodiedRobotRuntime, model: mujoco.MjModel, meta: Dict[str, object]):
        self.rt = rt
        self.model = model
        self.meta = meta
        self.recorder = None
        self.samples = 0
        self.human_event_fired = False
        self.human_event_sim_time = None
        self.min_cone_dist_m = 999.0
        self.table_contact_samples = 0
        self.table_contact_pairs: set = set()
        self.max_table_penetration_m = 0.0
        self.base_under_table_samples = 0
        self.min_base_table_gap_m = 999.0
        self.max_object_z: Dict[str, float] = {}
        self.min_object_z: Dict[str, float] = {}
        self.bin_max_xy_disp_m = 0.0
        self.bin_max_tilt_deg = 0.0
        self.max_tilt_on_terrain_deg = 0.0
        self.final_free_qpos: Dict[str, List[float]] = {}
        self._target_joint = str(meta.get("target_joint", ""))
        self._target_body = str(meta.get("target_body", ""))
        self._place_xy = meta.get("place_xy")
        self._bin_cfg = meta.get("bin") or {}
        self._cone_cfg = meta.get("cone") or {}
        self._table_cfg = meta.get("tall_table") or {}
        self._terrain_cfg = meta.get("terrain") or {}
        self._human_cfg = meta.get("human_event") or {}
        self._initial_bin_xy: Optional[np.ndarray] = None
        self._initial_object_xy: Dict[str, np.ndarray] = {}
        self._base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self._robot_root = self._root_body(self._base_bid)
        self._robot_geoms = {
            i for i in range(model.ngeom) if self._root_body(int(model.geom_bodyid[i])) == self._robot_root
        }
        self._table_geoms = set(int(v) for v in (self._table_cfg.get("top_geom_ids") or self._table_cfg.get("geom_ids") or []))
        self._cone_geom = int(self._cone_cfg.get("geom_id", -1))

    def _root_body(self, bid: int) -> int:
        while bid > 0 and int(self.model.body_parentid[bid]) != 0:
            bid = int(self.model.body_parentid[bid])
        return bid

    def install(self) -> None:
        orig = self.rt._step_physics

        def wrapped(*args, **kwargs):
            self._pre_step()
            ok = orig(*args, **kwargs)
            self._post_step()
            return ok

        self.rt._step_physics = wrapped  # type: ignore[method-assign]

    # -- human event ------------------------------------------------------
    def _pre_step(self) -> None:
        cfg = self._human_cfg
        if not cfg or self.human_event_fired:
            return
        if self.rt.holding_object:
            return
        t = self.rt.sim_time
        if t < float(cfg.get("trigger_sim_time_s", 4.5)):
            return
        base_xy = np.asarray(self.rt.data.xpos[self._base_bid][:2], dtype=np.float64)
        table_xy = np.asarray(cfg["table_xy"], dtype=np.float64)
        dist = float(np.linalg.norm(base_xy - table_xy))
        if dist >= float(cfg.get("trigger_dist_m", 1.45)):
            return
        set_free_joint_qpos(
            self.model,
            str(self.meta["target_joint"]),
            self.rt.data,
            cfg["new_xyz"],
            cfg.get("new_quat_wxyz", (1.0, 0.0, 0.0, 0.0)),
            zero_velocity=True,
        )
        self.human_event_fired = True
        self.human_event_sim_time = round(t, 2)
        msg = (
            f"HUMAN-EVENT t={t:.2f}s: {cfg.get('description', 'object moved')} "
            f"-> {np.round(np.asarray(cfg['new_xyz'], dtype=float), 3).tolist()} "
            f"(robot {dist:.2f} m from old table; velocities zeroed)"
        )
        print(f"  [HUMAN-EVENT] {msg}", flush=True)
        if self.recorder is not None:
            self.recorder.log_event("HUMAN", msg)

    # -- periodic sampling ------------------------------------------------
    def _post_step(self) -> None:
        self.samples += 1
        if self.samples % self.SAMPLE_EVERY != 0:
            return
        data = self.rt.data
        base = np.asarray(data.xpos[self._base_bid], dtype=np.float64)
        # cone inspection distance
        if self._cone_cfg:
            cxy = np.asarray(self._cone_cfg["xy"], dtype=np.float64)
            self.min_cone_dist_m = min(self.min_cone_dist_m, float(np.linalg.norm(base[:2] - cxy)))
        # object z envelope
        if self._target_body:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, self._target_body)
            if bid >= 0:
                z = float(data.xpos[bid][2])
                self.max_object_z[self._target_body] = max(self.max_object_z.get(self._target_body, -9.9), z)
                self.min_object_z[self._target_body] = min(self.min_object_z.get(self._target_body, 9.9), z)
        # tall table: contact + under-table intrusion
        if self._table_cfg:
            cfg = self._table_cfg
            top_bottom = float(cfg["top_bottom_z"])
            half_x, half_y = float(cfg["half_x"]), float(cfg["half_y"])
            cx, cy = cfg["xy"]
            inside = abs(base[0] - float(cx)) < half_x + 0.20 and abs(base[1] - float(cy)) < half_y + 0.20
            if inside:
                gap = top_bottom - (float(base[2]) + 0.19)
                self.min_base_table_gap_m = min(self.min_base_table_gap_m, gap)
                if gap < 0.0:
                    self.base_under_table_samples += 1
            for i in range(int(data.ncon)):
                c = data.contact[i]
                g1, g2 = int(c.geom1), int(c.geom2)
                if (g1 in self._table_geoms and g2 in self._robot_geoms) or (
                    g2 in self._table_geoms and g1 in self._robot_geoms
                ):
                    self.table_contact_samples += 1
                    self.table_contact_pairs.add(tuple(sorted((g1, g2))))
                    self.max_table_penetration_m = max(self.max_table_penetration_m, float(-c.dist))
        # bin displacement / tilt
        if self._bin_cfg:
            body = str(self._bin_cfg["body"])
            xy = body_xy(self.model, body, data)
            if self._initial_bin_xy is None:
                self._initial_bin_xy = xy.copy()
            self.bin_max_xy_disp_m = max(self.bin_max_xy_disp_m, float(np.linalg.norm(xy - self._initial_bin_xy)))
            self.bin_max_tilt_deg = max(self.bin_max_tilt_deg, body_tilt_deg(self.model, body, data))
        # terrain-region body tilt
        terrain = self._terrain_cfg
        if terrain:
            x0, x1 = terrain.get("ramp_x", [0.0, 0.0])
            if float(x0) - 0.4 <= base[0] <= float(x1) + 0.6:
                q = np.asarray(data.xquat[self._base_bid], dtype=np.float64)
                w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
                pitch = math.asin(float(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))
                roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
                self.max_tilt_on_terrain_deg = max(
                    self.max_tilt_on_terrain_deg, math.degrees(max(abs(roll), abs(pitch)))
                )

    # -- final snapshot ---------------------------------------------------
    def finalize(self) -> Dict[str, object]:
        data = self.rt.data
        if self._target_joint:
            try:
                self.final_free_qpos[self._target_joint] = free_joint_qpos(
                    self.model, self._target_joint, data
                ).round(4).tolist()
            except Exception:
                pass
        return {
            "audit_samples": self.samples,
            "human_event_fired": self.human_event_fired,
            "human_event_sim_time_s": self.human_event_sim_time,
            "min_cone_inspect_dist_m": round(self.min_cone_dist_m, 3) if self.min_cone_dist_m < 900 else None,
            "tall_table_contact_samples": self.table_contact_samples,
            "tall_table_contact_pairs": len(self.table_contact_pairs),
            "tall_table_max_penetration_m": round(self.max_table_penetration_m, 4),
            "base_under_tall_table_samples": self.base_under_table_samples,
            "min_base_to_tabletop_gap_m": (
                round(self.min_base_table_gap_m, 4) if self.min_base_table_gap_m < 900 else None
            ),
            "bin_max_xy_disp_cm": round(self.bin_max_xy_disp_m * 100.0, 2),
            "bin_max_tilt_deg": round(self.bin_max_tilt_deg, 2),
            "max_tilt_on_terrain_deg": round(self.max_tilt_on_terrain_deg, 2),
            "max_object_z_m": {k: round(v, 3) for k, v in self.max_object_z.items()},
            "min_object_z_m": {k: round(v, 3) for k, v in self.min_object_z.items()},
            "final_free_qpos": self.final_free_qpos,
        }


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------
def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def _setup_robot(model: mujoco.MjModel, meta: Dict[str, object]) -> EmbodiedRobotRuntime:
    rt = EmbodiedRobotRuntime(
        model=model,
        npz_path=DEFAULT_NPZ,
        odom_drift_rate=float(meta["odom_drift"]),
        use_stance_wbc=True,
    )
    rt.reset()
    spawn = meta.get("spawn", [0.0, 0.0, 0.305])
    rt.data.qpos[0:3] = np.asarray(spawn, dtype=np.float64)
    rt.data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    rt.data.qpos[rt.leg.qadr] = HOME_Q_DEPLOY
    rt.data.qpos[rt.arm.kin.arm_qpos_idx] = Q_ARM_PERISCOPE
    mujoco.mj_forward(model, rt.data)
    rt.odom.reset()
    pose0 = rt.odom.get_pose(rt.data)
    rt.emap.reset(pose0)
    rt.emap.update_from_sensors(rt.data, pose0)
    rt.planner.reset_watchdog(pose0, 0.0)
    return rt


def run_scenario(
    name: str,
    online_vlm: bool = True,
    timeout_s: float = 150.0,
    video_path: Optional[Path] = None,
) -> Dict[str, object]:
    t_wall = time.time()
    model, meta = BUILDERS[name]()
    rt = _setup_robot(model, meta)
    audit = SceneAudit(rt, model, meta)
    planner = VLMTaskPlanner(enable_online_vlm=online_vlm)
    recorder = None
    stdout_tee: Optional[_Tee] = None
    old_stdout = sys.stdout

    try:
        # settle objects + robot under the real controller before taking baselines
        rt.settle(0.35)
        init_free = {
            str(o["joint_name"]): free_joint_qpos(model, str(o["joint_name"]), rt.data).round(4).tolist()
            for o in meta["objects"]
        }
        distractor_init = {
            b: np.asarray(rt.data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b)]).copy()
            for b in meta["distractors"]
        }
        bin_body = (meta.get("bin") or {}).get("body")
        if bin_body:
            audit._initial_bin_xy = body_xy(model, str(bin_body), rt.data)

        if video_path is not None:
            from scripts.eval_embodied_slam_video import TriViewRecorder

            recorder = TriViewRecorder(
                rt,
                video_path,
                f"Realistic scenario: {name}",
                capture_every_steps=100,  # 5 fps at dt=0.002
                fps=5,
            )
            audit.recorder = recorder
            stdout_tee = _Tee(old_stdout, Path(video_path).with_suffix(".runtime.log"))
            sys.stdout = stdout_tee

        audit.install()
        print(f"\n==================== REALISTIC SCENARIO: {name} ====================", flush=True)
        print(f"[SCENE] {meta['instruction']}", flush=True)
        print(f"[SCENE] focus: {meta['focus']}", flush=True)

        res = rt.execute_nl_task(
            instruction=str(meta["instruction"]),
            planner=planner,
            max_replans=3,
            timeout_s=timeout_s,
        )
        if recorder is not None:
            recorder.status_text = "SUCCESS" if res.get("success") else "FAILED"

        audit_info = audit.finalize()

        # ---- post-hoc physical audits -----------------------------------
        target_result: Dict[str, object] = {}
        if meta.get("target_joint"):
            p_end = free_joint_qpos(model, str(meta["target_joint"]), rt.data)[:3]
            place_xy = np.asarray(meta["place_xy"], dtype=np.float64)
            place_z = float(meta["place_z"])
            d_place = float(np.linalg.norm(p_end[:2] - place_xy))
            inside_bin = None
            if meta.get("bin"):
                cfg = meta["bin"]
                rel = p_end[:2] - np.asarray(cfg["center_xy"], dtype=np.float64)
                inside_bin = bool(
                    abs(rel[0]) < float(cfg["inner_half_xy"])
                    and abs(rel[1]) < float(cfg["inner_half_xy"])
                    and float(cfg["floor_z"]) - 0.02 < p_end[2] < float(cfg["rim_z"]) + 0.05
                )
            placed = inside_bin if inside_bin is not None else bool(d_place < 0.30 and p_end[2] > place_z - 0.05)
            target_result = {
                "label": meta.get("target_label"),
                "end_xyz": p_end.round(3).tolist(),
                "place_dist_m": round(d_place, 3),
                "place_z_target": place_z,
                "inside_bin": inside_bin,
                "placed": placed,
            }

        distractor_disps = {}
        distractors_clean = True
        for bname, p0 in distractor_init.items():
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
            disp_cm = float(np.linalg.norm(rt.data.xpos[bid] - p0)) * 100.0
            distractor_disps[bname] = round(disp_cm, 2)
            if disp_cm > 8.0:
                distractors_clean = False

        extra: Dict[str, object] = {}
        if meta.get("door_joint"):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, str(meta["door_joint"]))
            if jid >= 0:
                extra["door_angle_deg"] = round(
                    math.degrees(float(rt.data.qpos[int(model.jnt_qposadr[jid])])), 1
                )
        if meta.get("cone"):
            extra["cone_inspected"] = bool(
                audit_info["min_cone_inspect_dist_m"] is not None
                and float(audit_info["min_cone_inspect_dist_m"]) <= float(meta["cone"]["inspect_radius_m"])
            )
        if meta.get("tall_table"):
            extra["tall_table_overhang_hit"] = bool(audit_info["tall_table_contact_samples"] > 0)
        if meta.get("bin"):
            extra["bin_stable"] = bool(
                audit_info["bin_max_xy_disp_cm"] <= 5.0 and audit_info["bin_max_tilt_deg"] <= 10.0
            )
        if meta.get("human_event"):
            extra["human_event_fired"] = bool(audit_info["human_event_fired"])

        runtime_lines = stdout_tee.lines if stdout_tee is not None else []
        markers = {
            "belief_carve_lines": [ln for ln in runtime_lines if "[BELIEF-CARVE" in ln][:6],
            "belief_moved_lines": [ln for ln in runtime_lines if "[BELIEF-MOVED" in ln][:6],
            "belief_drop_lines": [ln for ln in runtime_lines if "[BELIEF-DROP" in ln][:6],
            "target_moved_failures": [ln for ln in runtime_lines if "TARGET_MOVED_OR_MISSING" in ln][:6],
        }

        diag = rt.diag
        rep: Dict[str, object] = {
            "scenario": name,
            "instruction": meta["instruction"],
            "focus": meta["focus"],
            "bt_success": bool(res.get("success")),
            "target": target_result,
            "task_physically_satisfied": bool(target_result.get("placed")) if target_result else None,
            "distractor_disps_cm": distractor_disps,
            "distractors_clean": distractors_clean,
            "replans": res.get("replans", []),
            "failure_code": res.get("failure_code"),
            "failure_reason": res.get("failure_reason"),
            "sim_time_s": round(diag.sim_time_s, 2),
            "wall_time_s": round(time.time() - t_wall, 1),
            "fallen": bool(diag.fallen),
            "max_tilt_deg": round(diag.max_tilt_deg, 2),
            "max_slam_err_m": round(diag.max_slam_pose_err_m, 3),
            "max_raw_odom_drift_m": round(diag.max_raw_odom_drift_m, 3),
            "loop_closures": diag.loop_closures,
            "keyframes": diag.keyframes,
            "vlm_calls": diag.vlm_calls,
            "vlm_avg_latency_ms": diag.vlm_avg_latency_ms,
            "grasp_verifications": diag.grasp_verifications,
            "initial_free_qpos": init_free,
            "audit": audit_info,
            "log_markers": markers,
            "objects": meta["objects"],
            "video": str(video_path) if video_path is not None else None,
            "log": str(Path(video_path).with_suffix(".log")) if video_path is not None else None,
            "runtime_log": str(Path(video_path).with_suffix(".runtime.log")) if video_path is not None else None,
            **extra,
        }
        return _jsonable(rep)
    finally:
        try:
            rt.close()
        finally:
            if recorder is not None:
                recorder.close()
            if stdout_tee is not None:
                sys.stdout = old_stdout
                stdout_tee.close()


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Realistic multi-task GSO benchmark for Go2 + Z1")
    ap.add_argument("--scenarios", nargs="+", default=list(BUILDERS), choices=list(BUILDERS))
    ap.add_argument("--offline", action="store_true", help="disable online VLM (heuristic fallback)")
    ap.add_argument("--timeout", type=float, default=150.0, help="max sim seconds per scenario")
    ap.add_argument("--video-dir", type=str, default=str(DEFAULT_OUT))
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--keep-going", action="store_true", help="continue after a scenario raises")
    args = ap.parse_args(argv)

    out_dir = Path(args.video_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    reports: List[Dict[str, object]] = []
    for name in args.scenarios:
        print(f"\n########## {name} ##########", flush=True)
        video_path = None if args.no_video else out_dir / f"{name}.mp4"
        try:
            rep = run_scenario(name, online_vlm=not args.offline, timeout_s=args.timeout, video_path=video_path)
        except Exception as exc:  # never let one broken scene hide the others
            import traceback

            traceback.print_exc()
            rep = {"scenario": name, "error": f"{type(exc).__name__}: {exc}"}
            if not args.keep_going:
                reports.append(rep)
                break
        reports.append(rep)
        (out_dir / f"{name}.summary.json").write_text(
            json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)

    (out_dir / "summary.json").write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {len(reports)} scenario report(s) to {out_dir}", flush=True)
    return 0 if all("error" not in r for r in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
