"""
End-to-End Natural-Language Randomized Environment Evaluation for Go2 + Z1.

Zero hardcoded zones/coordinates:
  - Procedurally spawns randomized objects, tables/trays, obstacles, and robot pose.
  - Uses deepseek-v4.1-flash (.env) for natural-language planning & Inner-Monologue replanning,
    plus LightNav or deepseek-v4.1-flash BBox visual grounding + RGB-D 3D clustering.
  - Uses RL walking (MixPolicyV2) for locomotion and 500 Hz Sim2Real Stance QP-WBC
    for zero-slip whole-body CoM-stabilized manipulation & torque-residual wrench sensing.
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


def build_randomized_nl_scene(
    seed: int = 0,
    with_door_obstacle: bool = False,
) -> Tuple[mujoco.MjModel, Dict[str, object]]:
    """Procedurally generate a randomized MuJoCo tabletop/floor task scene with onboard RGB-D cams."""
    rng = np.random.default_rng(seed)
    spec = mujoco.MjSpec.from_file(str(FLAT_SCENE))

    # Attach Sim2Real onboard RGB-D cameras matching hardware geometry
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

    # Randomized robot initial pose
    robot_x = float(rng.uniform(-0.3, 0.3))
    robot_y = float(rng.uniform(-0.4, 0.4))
    robot_yaw = float(rng.uniform(-0.6, 0.6))

    # Randomized pickup stand + object (front-ish arc 1.2..2.2m away so explore/scan finds naturally)
    ang_obj = robot_yaw + float(rng.uniform(-0.55, 0.55))
    dist_obj = float(rng.uniform(1.15, 1.85))
    stand_x = robot_x + dist_obj * math.cos(ang_obj)
    stand_y = robot_y + dist_obj * math.sin(ang_obj)

    ped = spec.worldbody.add_body(name="pedestal_pick", pos=[stand_x, stand_y, 0.14])
    ped.add_geom(
        name="pedestal_pick_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.22, 0.22, 0.14],
        rgba=[0.55, 0.42, 0.28, 1.0],
    )

    obj_b = spec.worldbody.add_body(name="red_parcel", pos=[stand_x, stand_y, 0.335])
    obj_b.add_freejoint(name="red_parcel_free")
    og = obj_b.add_geom(
        name="red_parcel_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.032, 0.032, 0.055],
        mass=0.35,
        rgba=[0.88, 0.18, 0.16, 1.0],
    )
    og.condim = 6
    og.friction = [2.4, 0.06, 0.02]

    # Randomized dropoff green tray at distinct randomized angle
    ang_drop = robot_yaw + float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.65, 1.25))
    dist_drop = float(rng.uniform(1.25, 1.95))
    drop_x = robot_x + dist_drop * math.cos(ang_drop)
    drop_y = robot_y + dist_drop * math.sin(ang_drop)

    drop_ped = spec.worldbody.add_body(name="dropoff_table", pos=[drop_x, drop_y, 0.13])
    drop_ped.add_geom(
        name="dropoff_table_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.26, 0.26, 0.13],
        rgba=[0.45, 0.45, 0.48, 1.0],
    )
    tray = spec.worldbody.add_body(name="green_tray", pos=[drop_x, drop_y, 0.27])
    tray.add_geom(
        name="green_tray_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.18, 0.18, 0.012],
        rgba=[0.16, 0.78, 0.28, 1.0],
    )

    # Randomized clutter obstacle box (away from spawn pedestals)
    obs_ang = robot_yaw + float(rng.uniform(-1.6, 1.6))
    obs_r = float(rng.uniform(0.95, 1.55))
    obs_x = robot_x + obs_r * math.cos(obs_ang)
    obs_y = robot_y + obs_r * math.sin(obs_ang)
    if math.hypot(obs_x - stand_x, obs_y - stand_y) > 0.65 and math.hypot(obs_x - drop_x, obs_y - drop_y) > 0.65:
        obs_b = spec.worldbody.add_body(name="clutter_crate", pos=[obs_x, obs_y, 0.18])
        obs_b.add_geom(
            name="clutter_crate_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.14, 0.14, 0.18],
            rgba=[0.25, 0.35, 0.65, 1.0],
        )

    model = spec.compile()
    meta = {
        "seed": seed,
        "robot_start": [round(robot_x, 3), round(robot_y, 3), round(robot_yaw, 3)],
        "parcel_pos": [round(stand_x, 3), round(stand_y, 3), 0.335],
        "tray_pos": [round(drop_x, 3), round(drop_y, 3), 0.27],
    }
    return model, meta


def run_nl_trial(
    seed: int = 0,
    instruction: str = "Pick up the red parcel and place it on the green tray.",
    npz_path: Path = DEFAULT_NPZ,
    online_vlm: bool = True,
    timeout_s: float = 95.0,
    video_path: Optional[Path] = None,
) -> Dict[str, object]:
    model, meta = build_randomized_nl_scene(seed=seed)
    rt = EmbodiedRobotRuntime(model=model, npz_path=npz_path, use_stance_wbc=True)
    planner = VLMTaskPlanner(enable_online_vlm=online_vlm)
    recorder = None

    try:
        rt.reset()
        # Apply randomized start pose cleanly
        rx, ry, ryaw = meta["robot_start"]
        rt.data.qpos[0] = rx
        rt.data.qpos[1] = ry
        rt.data.qpos[2] = 0.305
        rt.data.qpos[3:7] = [math.cos(0.5 * ryaw), 0.0, 0.0, math.sin(0.5 * ryaw)]
        rt.data.qpos[rt.leg.qadr] = HOME_Q_DEPLOY
        rt.data.qpos[rt.arm.kin.arm_qpos_idx] = Q_ARM_PERISCOPE
        mujoco.mj_forward(rt.model, rt.data)
        rt.odom.reset()
        pose0 = rt.odom.get_pose(rt.data)
        rt.emap.reset(pose0)
        rt.emap.update_from_sensors(rt.data, pose0)
        rt.planner.reset_watchdog(pose0, 0.0)
        if video_path is not None:
            from scripts.eval_embodied_slam_video import TriViewRecorder

            recorder = TriViewRecorder(
                rt,
                video_path,
                f"NL Task (seed={seed}): {instruction[:42]}",
                capture_every_steps=100,
                fps=5,
            )
        rt.settle(0.35)

        res = rt.execute_nl_task(instruction=instruction, planner=planner, max_replans=3, timeout_s=timeout_s)
        if recorder is not None:
            recorder.status_text = "SUCCESS" if res["success"] else "FAILED"

        # Post-hoc verification (simulation evaluation only)
        parcel_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "red_parcel_free")
        p_adr = int(model.jnt_qposadr[parcel_jnt])
        parcel_end = rt.data.qpos[p_adr : p_adr + 3].copy()
        tray_xy = np.array(meta["tray_pos"][:2], dtype=np.float64)
        drop_dist = float(np.linalg.norm(parcel_end[:2] - tray_xy))
        placed_on_tray = drop_dist < 0.32 and float(parcel_end[2]) > 0.24

        diag = rt.diag
        return {
            "seed": seed,
            "instruction": instruction,
            "bt_success": bool(res["success"]),
            "placed_on_tray": placed_on_tray,
            "parcel_end": [round(float(v), 3) for v in parcel_end],
            "tray_dist_m": round(drop_dist, 3),
            "plan_reasoning": res.get("plan_reasoning", ""),
            "replans": res.get("replans", []),
            "sim_time_s": round(diag.sim_time_s, 2),
            "fallen": diag.fallen,
            "max_tilt_deg": round(diag.max_tilt_deg, 2),
            "max_ik_err_m": round(diag.max_ik_err_m, 4),
            "max_ee_force_n": round(diag.max_ee_force_n, 2),
            "vlm_calls": diag.vlm_calls,
            "meta": meta,
        }
    finally:
        if recorder is not None:
            recorder.close()
        rt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Randomized NL task evaluation for refactored Go2+Z1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--instruction", type=str, default="Pick up the red parcel and place it on the green tray.")
    parser.add_argument("--offline", action="store_true", help="Disable live VLM calls (heuristic fallback only)")
    parser.add_argument("--timeout", type=float, default=95.0)
    parser.add_argument("--video", type=str, default="", help="Optional output .mp4 path for tri-view recording")
    args = parser.parse_args()

    reports = []
    for k in range(args.trials):
        vp = Path(args.video) if (args.video and k == 0) else None
        r = run_nl_trial(
            seed=args.seed + k,
            instruction=args.instruction,
            online_vlm=not args.offline,
            timeout_s=args.timeout,
            video_path=vp,
        )
        reports.append(r)
        print(json.dumps(r, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
