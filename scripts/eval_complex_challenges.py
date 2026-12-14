"""Complex Multi-Challenge Evaluation Suite for Go2 + Z1 (Zero Scene Priors).

Designed to stress-test the decoupled embodied_arch v2 stack across 4 distinct
real-world failure modes (ZERO hardcoded waypoints, ZERO mjEQ_WELD, ZERO GT):

  1. ``maze_slalom_heavy``:
     S-curve narrow-aisle slalom around staggered partitions, 5% leg-odom drift,
     and a heavy 0.85 kg parcel requiring StanceQPWBC payload stabilization.
  2. ``cluttered_distractor_pick``:
     Cluttered tabletop with 3 nearby rigid-body distractors (15-18 cm away, real
     freejoints). Tests VLM semantic disambiguation, tight eye-in-hand depth
     clustering, and collision-free grasping (audits distractor displacement).
  3. ``multi_step_sorting``:
     Long-horizon 2-object sequential sorting ("pick red parcel -> blue tray,
     then pick yellow parcel -> green tray") with 3% odom drift.
  4. ``door_blocked_delivery``:
     Closed hinged door blocking the target room. Tests proactive/reactive
     door-pushing (LiDAR-verified opening) followed by pick-and-place delivery.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np

from embodied_arch.runtime import EmbodiedRobotRuntime, Q_ARM_PERISCOPE
from embodied_arch.vlm_planner import VLMTaskPlanner
from locomanip.takeout_orchestrator import HOME_Q_DEPLOY

DEPLOY_ROOT = Path(__file__).resolve().parents[1]
FLAT_SCENE = DEPLOY_ROOT / "sim_env/models/go2_z1/scene_flat.xml"
DEFAULT_NPZ = DEPLOY_ROOT / "ros2_controller/policies/go2_expert_z1_armstance_v3.npz"


def _attach_cameras_and_pads(spec: mujoco.MjSpec) -> None:
    """Attach standard onboard RGB-D cameras and high-friction condim=6 gripper pads."""
    spec.visual.global_.offwidth = 960
    spec.visual.global_.offheight = 640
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


def _add_static_box(spec: mujoco.MjSpec, name: str, pos: List[float], size: List[float], rgba: List[float]) -> None:
    b = spec.worldbody.add_body(name=name, pos=pos)
    b.add_geom(name=f"{name}_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=size, rgba=rgba, friction=[0.8, 0.02, 0.01])


def _add_free_box(
    spec: mujoco.MjSpec,
    name: str,
    pos: List[float],
    size: List[float],
    mass: float,
    rgba: List[float],
) -> None:
    b = spec.worldbody.add_body(name=name, pos=pos)
    b.add_freejoint(name=f"{name}_free")
    g = b.add_geom(
        name=f"{name}_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=size,
        mass=mass,
        rgba=rgba,
    )
    g.condim = 6
    g.friction = [2.4, 0.06, 0.02]


# ---------------------------------------------------------------------------
# Challenge 1: S-Curve Narrow-Aisle Slalom + Heavy 0.85 kg Parcel + 5% Drift
# ---------------------------------------------------------------------------
def build_maze_slalom_heavy() -> Tuple[mujoco.MjModel, Dict[str, object]]:
    spec = mujoco.MjSpec.from_file(str(FLAT_SCENE))
    _attach_cameras_and_pads(spec)

    # Outer perimeter (x in [-1.0, 6.2], y in [-2.4, 2.4])
    wall_c = [0.55, 0.58, 0.62, 1.0]
    _add_static_box(spec, "wall_w", [-1.0, 0.0, 0.65], [0.06, 2.4, 0.65], wall_c)
    _add_static_box(spec, "wall_e", [6.2, 0.0, 0.65], [0.06, 2.4, 0.65], wall_c)
    _add_static_box(spec, "wall_n", [2.6, 2.4, 0.65], [3.6, 0.06, 0.65], wall_c)
    _add_static_box(spec, "wall_s", [2.6, -2.4, 0.65], [3.6, 0.06, 0.65], wall_c)

    # Staggered S-curve partitions forcing wide detours
    _add_static_box(spec, "baffle_1", [2.15, -0.55, 0.48], [0.12, 1.35, 0.48], [0.42, 0.48, 0.56, 1.0])
    _add_static_box(spec, "baffle_2", [3.75, 0.65, 0.48], [0.12, 1.35, 0.48], [0.42, 0.48, 0.56, 1.0])

    # Pickup stand before first baffle (neutral dark slate so VLM never confuses it with yellow_tray)
    _add_static_box(spec, "pickup_stand", [1.35, 0.65, 0.14], [0.24, 0.24, 0.14], [0.36, 0.38, 0.42, 1.0])
    _add_free_box(spec, "blue_parcel", [1.35, 0.65, 0.34], [0.036, 0.036, 0.060], mass=0.85, rgba=[0.12, 0.38, 0.92, 1.0])

    # Hidden dropoff tray behind second baffle
    _add_static_box(spec, "dropoff_table", [5.05, -0.85, 0.13], [0.28, 0.28, 0.13], [0.45, 0.45, 0.48, 1.0])
    _add_static_box(spec, "yellow_tray", [5.05, -0.85, 0.27], [0.20, 0.20, 0.012], [0.94, 0.80, 0.14, 1.0])

    model = spec.compile()
    return model, {
        "challenge": "maze_slalom_heavy",
        "instruction": "Pick up the blue parcel and place it on the yellow tray.",
        "odom_drift": 0.05,
        "targets": [("blue_parcel_free", [5.05, -0.85])],
        "distractors": [],
    }


# ---------------------------------------------------------------------------
# Challenge 2: Cluttered Tabletop with 3 Close Rigid-Body Distractors
# ---------------------------------------------------------------------------
def build_cluttered_distractor_pick() -> Tuple[mujoco.MjModel, Dict[str, object]]:
    spec = mujoco.MjSpec.from_file(str(FLAT_SCENE))
    _attach_cameras_and_pads(spec)

    # Wide cluttered counter at x = 1.45 m
    _add_static_box(spec, "cluttered_counter", [1.45, 0.0, 0.14], [0.30, 0.58, 0.14], [0.84, 0.82, 0.78, 1.0])

    # Target: green bottle/box in the middle-right; 3 distractors only 16-20 cm away!
    _add_free_box(spec, "green_parcel", [1.40, -0.10, 0.340], [0.030, 0.030, 0.060], mass=0.40, rgba=[0.14, 0.78, 0.28, 1.0])
    _add_free_box(spec, "dist_red", [1.40, 0.10, 0.335], [0.032, 0.032, 0.055], mass=0.35, rgba=[0.88, 0.18, 0.16, 1.0])
    _add_free_box(spec, "dist_yellow", [1.42, -0.30, 0.330], [0.035, 0.035, 0.050], mass=0.35, rgba=[0.95, 0.78, 0.12, 1.0])
    _add_free_box(spec, "dist_blue", [1.56, 0.00, 0.335], [0.032, 0.032, 0.055], mass=0.35, rgba=[0.18, 0.42, 0.90, 1.0])

    # Dropoff tray on separate table
    _add_static_box(spec, "dropoff_table", [0.45, 1.45, 0.13], [0.26, 0.26, 0.13], [0.45, 0.45, 0.48, 1.0])
    _add_static_box(spec, "orange_tray", [0.45, 1.45, 0.27], [0.19, 0.19, 0.012], [0.95, 0.45, 0.10, 1.0])

    model = spec.compile()
    return model, {
        "challenge": "cluttered_distractor_pick",
        "instruction": "Pick up the green parcel on the cluttered counter and place it on the orange tray.",
        "odom_drift": 0.02,
        "targets": [("green_parcel_free", [0.45, 1.45])],
        "distractors": ["dist_red", "dist_yellow", "dist_blue"],
    }


# ---------------------------------------------------------------------------
# Challenge 3: Long-Horizon 2-Object Sequential Sorting (4 Manip Steps)
# ---------------------------------------------------------------------------
def build_multi_step_sorting() -> Tuple[mujoco.MjModel, Dict[str, object]]:
    spec = mujoco.MjSpec.from_file(str(FLAT_SCENE))
    _attach_cameras_and_pads(spec)

    # Station 1: Red parcel -> Blue tray
    _add_static_box(spec, "stand_red", [1.35, 0.50, 0.14], [0.22, 0.22, 0.14], [0.55, 0.42, 0.28, 1.0])
    _add_free_box(spec, "red_parcel", [1.35, 0.50, 0.335], [0.032, 0.032, 0.055], mass=0.35, rgba=[0.88, 0.18, 0.16, 1.0])

    _add_static_box(spec, "table_blue", [0.45, 1.65, 0.13], [0.26, 0.26, 0.13], [0.45, 0.45, 0.48, 1.0])
    _add_static_box(spec, "blue_tray", [0.45, 1.65, 0.27], [0.19, 0.19, 0.012], [0.15, 0.45, 0.90, 1.0])

    # Station 2: Yellow parcel -> Green tray
    _add_static_box(spec, "stand_yellow", [1.45, -0.75, 0.14], [0.22, 0.22, 0.14], [0.55, 0.42, 0.28, 1.0])
    _add_free_box(spec, "yellow_parcel", [1.45, -0.75, 0.335], [0.032, 0.032, 0.055], mass=0.35, rgba=[0.95, 0.80, 0.14, 1.0])

    _add_static_box(spec, "table_green", [-0.35, -1.55, 0.13], [0.26, 0.26, 0.13], [0.45, 0.45, 0.48, 1.0])
    _add_static_box(spec, "green_tray", [-0.35, -1.55, 0.27], [0.19, 0.19, 0.012], [0.16, 0.78, 0.28, 1.0])

    model = spec.compile()
    return model, {
        "challenge": "multi_step_sorting",
        "instruction": "Pick up the red parcel and place it on the blue tray, then pick up the yellow parcel and place it on the green tray.",
        "odom_drift": 0.03,
        "targets": [("red_parcel_free", [0.45, 1.65]), ("yellow_parcel_free", [-0.35, -1.55])],
        "distractors": [],
    }


# ---------------------------------------------------------------------------
# Challenge 4: Closed Hinged Door Blocking Target Room
# ---------------------------------------------------------------------------
def build_door_blocked_delivery() -> Tuple[mujoco.MjModel, Dict[str, object]]:
    spec = mujoco.MjSpec.from_file(str(FLAT_SCENE))
    _attach_cameras_and_pads(spec)

    # Partition wall at x = 1.40 with a 0.94 m doorway (y in [-0.47, +0.47])
    wall_c = [0.62, 0.60, 0.58, 1.0]
    _add_static_box(spec, "room_wall_n", [1.40, 1.47, 0.70], [0.07, 1.00, 0.70], wall_c)
    _add_static_box(spec, "room_wall_s", [1.40, -1.47, 0.70], [0.07, 1.00, 0.70], wall_c)
    _add_static_box(spec, "room_wall_e", [3.60, 0.0, 0.70], [0.07, 2.45, 0.70], wall_c)
    _add_static_box(spec, "room_wall_back_n", [2.50, 2.45, 0.70], [1.15, 0.07, 0.70], wall_c)
    _add_static_box(spec, "room_wall_back_s", [2.50, -2.45, 0.70], [1.15, 0.07, 0.70], wall_c)

    # Hinged wooden door mounted cleanly on inward (+X) jamb face so it swings freely 0..100 deg without wall jam
    door_b = spec.worldbody.add_body(name="hinged_door", pos=[1.46, 0.44, 0.0])
    j_hinge = door_b.add_joint(
        name="door_hinge",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 0.0, 1.0],
        range=[-0.05, 1.75],
        damping=2.2,
        stiffness=0.15,
    )
    j_hinge.armature = 0.05
    door_b.add_geom(
        name="door_panel",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, -0.45, 0.56],
        size=[0.025, 0.42, 0.55],
        mass=2.2,
        rgba=[0.55, 0.36, 0.20, 1.0],
    )
    # Bright yellow brass push bar handle at z = 0.48 m
    door_b.add_geom(
        name="door_push_bar",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-0.045, -0.45, 0.48],
        size=[0.025, 0.26, 0.025],
        rgba=[0.95, 0.78, 0.15, 1.0],
    )

    # Inside Room B: red parcel + green tray
    _add_static_box(spec, "room_pick_stand", [2.45, 0.75, 0.14], [0.22, 0.22, 0.14], [0.55, 0.42, 0.28, 1.0])
    _add_free_box(spec, "red_parcel", [2.45, 0.75, 0.335], [0.032, 0.032, 0.055], mass=0.35, rgba=[0.88, 0.18, 0.16, 1.0])

    _add_static_box(spec, "room_drop_table", [2.65, -0.95, 0.13], [0.26, 0.26, 0.13], [0.45, 0.45, 0.48, 1.0])
    _add_static_box(spec, "green_tray", [2.65, -0.95, 0.27], [0.19, 0.19, 0.012], [0.16, 0.78, 0.28, 1.0])

    model = spec.compile()
    return model, {
        "challenge": "door_blocked_delivery",
        "instruction": "Open the closed door using the yellow push bar, then pick up the red parcel and place it on the green tray.",
        "odom_drift": 0.02,
        "targets": [("red_parcel_free", [2.65, -0.95])],
        "distractors": [],
    }


# ---------------------------------------------------------------------------
# Challenge 5: 180-deg Blind-Back Spawn + Pillars + 6% High Odom Drift
# ---------------------------------------------------------------------------
def build_high_drift_blind_search() -> Tuple[mujoco.MjModel, Dict[str, object]]:
    spec = mujoco.MjSpec.from_file(str(FLAT_SCENE))
    _attach_cameras_and_pads(spec)

    # 3 industrial pillars forcing curved paths
    _add_static_box(spec, "pillar_1", [-0.95, 0.55, 0.55], [0.22, 0.22, 0.55], [0.75, 0.55, 0.18, 1.0])
    _add_static_box(spec, "pillar_2", [-1.65, -0.65, 0.55], [0.22, 0.22, 0.55], [0.75, 0.55, 0.18, 1.0])
    _add_static_box(spec, "pillar_3", [0.85, -1.10, 0.55], [0.22, 0.22, 0.55], [0.75, 0.55, 0.18, 1.0])

    # Target parcel BEHIND the robot (-X side, completely out of initial FOV!)
    _add_static_box(spec, "blind_stand", [-1.85, 0.15, 0.14], [0.24, 0.24, 0.14], [0.36, 0.38, 0.42, 1.0])
    _add_free_box(spec, "red_parcel", [-1.85, 0.15, 0.335], [0.032, 0.032, 0.055], mass=0.35, rgba=[0.88, 0.18, 0.16, 1.0])

    # Dropoff tray on opposite (+X, -Y) side
    _add_static_box(spec, "drop_table", [1.55, -1.45, 0.13], [0.26, 0.26, 0.13], [0.45, 0.45, 0.48, 1.0])
    _add_static_box(spec, "green_tray", [1.55, -1.45, 0.27], [0.19, 0.19, 0.012], [0.16, 0.78, 0.28, 1.0])

    model = spec.compile()
    return model, {
        "challenge": "high_drift_blind_search",
        "instruction": "Find the red parcel behind you and place it on the green tray.",
        "odom_drift": 0.06,
        "targets": [("red_parcel_free", [1.55, -1.45])],
        "distractors": [],
    }


# ---------------------------------------------------------------------------
# Challenge 6: Narrow Corridor Handoff (1.15 m wide corridor + mid crate)
# ---------------------------------------------------------------------------
def build_narrow_corridor_handoff() -> Tuple[mujoco.MjModel, Dict[str, object]]:
    spec = mujoco.MjSpec.from_file(str(FLAT_SCENE))
    _attach_cameras_and_pads(spec)

    # Long narrow corridor: x in [-0.8, 4.2], y in [-0.62, +0.62] (1.24 m clear width)
    wall_c = [0.56, 0.60, 0.64, 1.0]
    _add_static_box(spec, "corr_wall_n", [1.70, 0.68, 0.55], [2.60, 0.06, 0.55], wall_c)
    _add_static_box(spec, "corr_wall_s", [1.70, -0.68, 0.55], [2.60, 0.06, 0.55], wall_c)
    _add_static_box(spec, "corr_wall_w", [-0.90, 0.0, 0.55], [0.06, 0.74, 0.55], wall_c)
    _add_static_box(spec, "corr_wall_e", [4.30, 0.0, 0.55], [0.06, 0.74, 0.55], wall_c)

    # Mid-corridor partial offset crate forcing S-bend inside narrow hallway
    _add_static_box(spec, "corr_crate", [2.15, -0.28, 0.22], [0.18, 0.24, 0.22], [0.64, 0.48, 0.28, 1.0])

    # Pickup stand at x = 1.10, y = 0.25
    _add_static_box(spec, "corr_pick_stand", [1.10, 0.25, 0.14], [0.20, 0.20, 0.14], [0.36, 0.38, 0.42, 1.0])
    _add_free_box(spec, "red_parcel", [1.10, 0.25, 0.335], [0.032, 0.032, 0.055], mass=0.35, rgba=[0.88, 0.18, 0.16, 1.0])

    # Dropoff tray at far east end x = 3.55, y = 0.0
    _add_static_box(spec, "corr_drop_table", [3.55, 0.0, 0.13], [0.24, 0.24, 0.13], [0.45, 0.45, 0.48, 1.0])
    _add_static_box(spec, "green_tray", [3.55, 0.0, 0.27], [0.18, 0.18, 0.012], [0.16, 0.78, 0.28, 1.0])

    model = spec.compile()
    return model, {
        "challenge": "narrow_corridor_handoff",
        "instruction": "Pick up the red parcel and place it on the green tray at the end of the corridor.",
        "odom_drift": 0.03,
        "targets": [("red_parcel_free", [3.55, 0.0])],
        "distractors": [],
    }


BUILDERS = {
    "maze_slalom_heavy": build_maze_slalom_heavy,
    "cluttered_distractor_pick": build_cluttered_distractor_pick,
    "multi_step_sorting": build_multi_step_sorting,
    "door_blocked_delivery": build_door_blocked_delivery,
    "high_drift_blind_search": build_high_drift_blind_search,
    "narrow_corridor_handoff": build_narrow_corridor_handoff,
}


def run_challenge(
    name: str,
    online_vlm: bool = True,
    timeout_s: float = 150.0,
    video_path: Optional[Path] = None,
) -> Dict[str, object]:
    model, meta = BUILDERS[name]()
    rt = EmbodiedRobotRuntime(
        model=model,
        npz_path=DEFAULT_NPZ,
        odom_drift_rate=float(meta["odom_drift"]),
        use_stance_wbc=True,
    )
    planner = VLMTaskPlanner(enable_online_vlm=online_vlm)
    recorder = None

    try:
        rt.reset()
        rt.data.qpos[0:3] = [0.0, 0.0, 0.305]
        rt.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        rt.data.qpos[rt.leg.qadr] = HOME_Q_DEPLOY
        rt.data.qpos[rt.arm.kin.arm_qpos_idx] = Q_ARM_PERISCOPE
        mujoco.mj_forward(rt.model, rt.data)
        rt.odom.reset()
        pose0 = rt.odom.get_pose(rt.data)
        rt.emap.reset(pose0)
        rt.emap.update_from_sensors(rt.data, pose0)
        rt.planner.reset_watchdog(pose0, 0.0)

        # Snapshot initial distractor positions
        dist_init = {}
        for dname in meta["distractors"]:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, dname)
            if bid >= 0:
                dist_init[dname] = rt.data.xpos[bid].copy()

        if video_path is not None:
            from scripts.eval_embodied_slam_video import TriViewRecorder

            recorder = TriViewRecorder(
                rt,
                video_path,
                f"Challenge: {name}",
                capture_every_steps=100,
                fps=5,
            )

        rt.settle(0.35)
        res = rt.execute_nl_task(
            instruction=str(meta["instruction"]),
            planner=planner,
            max_replans=3,
            timeout_s=timeout_s,
        )
        if recorder is not None:
            recorder.status_text = "SUCCESS" if res["success"] else "FAILED"

        # Post-hoc placement audit
        target_results = []
        all_placed = True
        for jnt_name, tray_xy in meta["targets"]:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jnt_name)
            p_adr = int(model.jnt_qposadr[jid])
            p_end = rt.data.qpos[p_adr : p_adr + 3].copy()
            d_tray = float(math.hypot(p_end[0] - tray_xy[0], p_end[1] - tray_xy[1]))
            ok = (d_tray < 0.30) and (float(p_end[2]) > 0.24)
            all_placed = all_placed and ok
            target_results.append({"joint": jnt_name, "end_xyz": np.round(p_end, 3).tolist(), "tray_dist_m": round(d_tray, 3), "placed": ok})

        # Post-hoc distractor safety audit
        dist_disps = {}
        distractors_clean = True
        for dname, p0 in dist_init.items():
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, dname)
            disp_cm = float(np.linalg.norm(rt.data.xpos[bid] - p0)) * 100.0
            dist_disps[dname] = round(disp_cm, 2)
            if disp_cm > 8.0:
                distractors_clean = False

        extra = {}
        door_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "door_hinge")
        if door_jid >= 0:
            extra["door_angle_deg"] = round(math.degrees(float(rt.data.qpos[int(model.jnt_qposadr[door_jid])])), 1)

        diag = rt.diag
        return {
            "challenge": name,
            "bt_success": bool(res["success"]),
            "all_placed": all_placed,
            "distractors_clean": distractors_clean,
            "distractor_disps_cm": dist_disps,
            "targets": target_results,
            "replans": res.get("replans", []),
            "sim_time_s": round(diag.sim_time_s, 2),
            "fallen": diag.fallen,
            "max_tilt_deg": round(diag.max_tilt_deg, 2),
            "max_slam_err_m": round(diag.max_slam_pose_err_m, 3),
            "loop_closures": diag.loop_closures,
            "vlm_calls": diag.vlm_calls,
            **extra,
        }
    finally:
        if recorder is not None:
            recorder.close()
        rt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Complex Challenge Evaluation Suite for Go2 + Z1")
    parser.add_argument(
        "--challenges",
        nargs="+",
        default=["maze_slalom_heavy", "cluttered_distractor_pick", "multi_step_sorting", "door_blocked_delivery"],
        choices=list(BUILDERS.keys()),
    )
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--timeout", type=float, default=150.0)
    parser.add_argument("--video-dir", type=str, default="outputs/complex_challenges")
    args = parser.parse_args()

    vdir = Path(args.video_dir) if args.video_dir else None
    reports = []
    for ch in args.challenges:
        print(f"\n==================== CHALLENGE: {ch} ====================", flush=True)
        vp = (vdir / f"{ch}.mp4") if vdir is not None else None
        rep = run_challenge(ch, online_vlm=not args.offline, timeout_s=args.timeout, video_path=vp)
        reports.append(rep)
        print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)

    if vdir is not None:
        vdir.mkdir(parents=True, exist_ok=True)
        (vdir / "summary.json").write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
