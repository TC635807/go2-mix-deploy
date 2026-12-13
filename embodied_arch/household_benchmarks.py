"""Everyday Household Benchmark Suite for Architectural Stress-Testing (Zero Scene Priors).

Purpose: Expose architectural bottlenecks in Perception/Map, SE(2) Planning, 3D Point-Cloud
Manipulation, and Behavior Tree orchestration — NOT to force a scripted demo to pass.

Benchmarks:
1. ``tidy_living_room``: Find a juice bottle on a cluttered counter (with distractors) in an
   unseen layout, pick it up purely from onboard RGB-D + VLM grounding, navigate around a
   central obstacle, and place it onto a side-table tray.
2. ``open_door_and_pass``: In the 2F apartment of ``complex_parcel_scene``, autonomously find
   the closed door handle, push open the hinged door, and navigate through the narrow doorway
   past the landing crate using SE(2) 3-circle ESDF planning.
3. ``tidy_with_odom_drift``: Same as ``tidy_living_room`` but with realistic 5% leg-odometry
   drift injected to expose SLAM/scan-matching gaps.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

DEPLOY_ROOT = Path("/home/tc63/mujoco/go2-mix-deploy")
sys.path.insert(0, str(DEPLOY_ROOT))

import mujoco
import numpy as np

from embodied_arch.behavior_tree import Action, Blackboard, Condition, Fallback, Retry, Sequence, Status
from embodied_arch.runtime import EmbodiedRobotRuntime, Q_ARM_PERISCOPE
from locomanip.complex_parcel_scene import build_complex_parcel_model


def build_bt_find_and_pick(rt: EmbodiedRobotRuntime, label: str, prompt: str) -> Sequence:
    """Reusable BT subtree: Find target (Scan or FrontierExplore) -> Approach -> Pick (with Retry)."""
    return Sequence(
        f"FindAndPick({label})",
        [
            Fallback(
                f"Locate({label})",
                [
                    Condition(
                        f"InSceneGraph({label})",
                        lambda bb: (
                            rt.emap.scene_graph.query(label) is not None,
                            "cached" if rt.emap.scene_graph.query(label) else "not_seen_yet",
                        ),
                    ),
                    Action(
                        f"ScanInPlace({label})",
                        lambda bb: rt.skill_scan_and_ground(
                            label, prompt, mode="object", arm_pose=Q_ARM_PERISCOPE, pan_angles_rad=(0.0, 0.65, -0.65)
                        )[:2],
                    ),
                    Action(
                        f"FrontierExplore({label})",
                        lambda bb: rt.skill_frontier_explore(label, prompt, mode="object", max_frontiers=3),
                    ),
                ],
            ),
            Retry(
                f"ApproachAndPick({label})",
                Sequence(
                    f"ApproachThenPick({label})",
                    [
                        Action(f"Approach({label})", lambda bb: rt.skill_approach_target(label, prompt=prompt, mode="object", timeout_s=30.0)),
                        Action(f"Pick({label})", lambda bb: rt.skill_pick_object(label, prompt)),
                    ],
                ),
                max_attempts=2,
            ),
        ],
    )


def build_bt_find_and_place(rt: EmbodiedRobotRuntime, label: str, prompt: str) -> Sequence:
    """Reusable BT subtree: Locate placement surface -> Approach -> Place."""
    return Sequence(
        f"FindAndPlace({label})",
        [
            Fallback(
                f"LocateSurface({label})",
                [
                    Condition(
                        f"SurfaceInGraph({label})",
                        lambda bb: (
                            rt.emap.scene_graph.query(label) is not None,
                            "cached" if rt.emap.scene_graph.query(label) else "not_seen_yet",
                        ),
                    ),
                    Action(
                        f"ScanSurface({label})",
                        lambda bb: rt.skill_scan_and_ground(
                            label, prompt, mode="surface", arm_pose=Q_ARM_PERISCOPE, pan_angles_rad=(0.0, 0.70, -0.70)
                        )[:2],
                    ),
                    Action(
                        f"ExploreSurface({label})",
                        lambda bb: rt.skill_frontier_explore(label, prompt, mode="surface", max_frontiers=3),
                    ),
                ],
            ),
            Retry(
                f"ApproachAndPlace({label})",
                Sequence(
                    f"ApproachThenPlace({label})",
                    [
                        Action(f"Approach({label})", lambda bb: rt.skill_approach_target(label, prompt=prompt, mode="object", timeout_s=30.0)),
                        Action(f"Place({label})", lambda bb: rt.skill_place_object(label, prompt)),
                    ],
                ),
                max_attempts=2,
            ),
        ],
    )


def build_bt_open_door_and_exit(rt: EmbodiedRobotRuntime) -> Sequence:
    """Reusable BT subtree: Locate door handle -> Approach -> Push door -> Explore beyond doorway."""
    door_label = "door_handle"
    door_prompt = "the horizontal yellow brass push bar handle on the wooden door"
    return Sequence(
        "OpenDoorAndPass",
        [
            Fallback(
                "LocateDoor",
                [
                    Action(
                        "ScanDoor",
                        lambda bb: rt.skill_scan_and_ground(
                            door_label, door_prompt, mode="door", arm_pose=Q_ARM_PERISCOPE, pan_angles_rad=(0.0, 0.55, -0.55)
                        )[:2],
                    ),
                    Action(
                        "ExploreForDoor",
                        lambda bb: rt.skill_frontier_explore(door_label, door_prompt, mode="door", max_frontiers=2),
                    ),
                ],
            ),
            Action("ApproachDoor", lambda bb: rt.skill_approach_target(door_label, timeout_s=25.0)),
            Retry(
                "PushDoorRetry",
                Action("PushDoor", lambda bb: rt.skill_push_door(door_label, door_prompt)),
                max_attempts=2,
            ),
        ],
    )


def run_benchmark(
    bench_name: str,
    npz_path: Path,
    vlm_url: str,
    odom_drift: float = 0.0,
) -> Dict[str, object]:
    """Run one architectural stress-test benchmark and return full diagnostic telemetry."""
    model, objects = build_complex_parcel_model(parcel_mass_kg=0.45)
    rt = EmbodiedRobotRuntime(model, npz_path, vlm_url=vlm_url, odom_drift_rate=odom_drift)
    try:
        rt.reset()
        bb = Blackboard(sim_time_fn=lambda: rt.sim_time)

        if bench_name == "open_door_and_pass":
            # Robot starts at default 2F apartment pose (behind closed walnut door)
            rt.settle(0.4)
            tree = build_bt_open_door_and_exit(rt)
            status = tree.tick(bb)
            # Post-hoc ground-truth telemetry (ONLY for evaluation, NEVER used by controller!)
            door_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "door_hinge")
            door_deg = math.degrees(float(rt.data.qpos[int(model.jnt_qposadr[door_jid])]))
            extra_eval = {
                "gt_door_angle_deg": round(door_deg, 1),
                "gt_final_robot_xy": rt.data.qpos[0:2].round(2).tolist(),
            }

        elif bench_name in ("tidy_1f_cluttered", "tidy_1f_with_odom_drift"):
            # Spawn robot on 1F lobby (facing cluttered counter across obs_1f_crate) to test:
            # 1) 3D perception & obstacle avoidance around crate,
            # 2) Object-local 3D point-cloud pick on cluttered marble counter,
            # 3) Closed-loop grasp verification & distractor safety!
            rt.data.qpos[0:3] = np.array([4.35, -0.15, 0.34], dtype=np.float64)
            rt.data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            mujoco.mj_forward(model, rt.data)
            pose0 = rt.odom.get_pose(rt.data)
            rt.emap.reset(pose0)
            rt.emap.update_from_sensors(rt.data, pose0)
            rt.settle(0.4)

            # Record initial distractor positions for post-hoc evaluation only
            distractors = ("distractor_kettle", "distractor_jar", "distractor_bowl")
            d_bids = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in distractors}
            d_init = {n: rt.data.xpos[bid].copy() for n, bid in d_bids.items()}
            p_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "parcel_item")

            tree = build_bt_find_and_pick(rt, "juice_bottle", "the yellow juice bottle on the white marble counter")
            status = tree.tick(bb)

            disps = {n: round(float(np.linalg.norm(rt.data.xpos[bid] - d_init[n])) * 100.0, 2) for n, bid in d_bids.items()}
            extra_eval = {
                "gt_bottle_z_m": round(float(rt.data.xpos[p_bid][2]), 3),
                "gt_bottle_lifted": bool(float(rt.data.xpos[p_bid][2]) > 0.65),
                "gt_distractor_disps_cm": disps,
                "gt_final_robot_xy": rt.data.qpos[0:2].round(2).tolist(),
            }
        else:
            raise ValueError(f"Unknown benchmark: {bench_name}")

        return {
            "benchmark": bench_name,
            "odom_drift_rate": odom_drift,
            "bt_status": status.value,
            "diagnostics": asdict(rt.diag),
            "scene_graph_nodes": {
                k: {
                    "label": n.label,
                    "pos_3d": n.pos_3d.round(3).tolist(),
                    "normal_3d": n.normal_3d.round(2).tolist(),
                    "extents_3d": n.extents_3d.round(3).tolist(),
                    "hits": n.hits,
                }
                for k, n in rt.emap.scene_graph.nodes.items()
            },
            "bt_trace": [asdict(e) for e in bb.trace],
            "posthoc_gt_eval": extra_eval,
        }
    finally:
        rt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=["open_door_and_pass", "tidy_1f_cluttered", "tidy_1f_with_odom_drift"],
    )
    parser.add_argument("--policy", type=str, default=str(DEPLOY_ROOT / "ros2_controller/policies/go2_expert_z1_armstance_v3.npz"))
    parser.add_argument("--vlm-url", type=str, default="http://127.0.0.1:8055")
    args = parser.parse_args()

    results: List[Dict[str, object]] = []
    for b in args.benchmarks:
        drift = 0.05 if "drift" in b else 0.0
        print(f"\n========== Running Benchmark: {b} (odom_drift={drift}) ==========", flush=True)
        res = run_benchmark(b, Path(args.policy), args.vlm_url, odom_drift=drift)
        results.append(res)
        print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)

    out_path = DEPLOY_ROOT / "logs/arch_benchmark_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full architectural benchmark results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
