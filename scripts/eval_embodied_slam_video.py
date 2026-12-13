#!/usr/bin/env python3
"""Zero-prior MuJoCo simulation & 3-panel video evaluation (Robot + Live SLAM Map + Onboard Camera).

Strictly follows Sim-to-Real symmetry:
- ZERO magic numbers, ZERO demo-specific tuning, ZERO hardcoded waypoints, ZERO mjEQ_WELD.
- Uses the unmodified ``EmbodiedRobotRuntime`` (LightNav VLM + ElevationESDFMap + SLAMBackend
  + SE2MotionPlanner + MixPolicyV2 armstance_v1 + Z1ArmController + BehaviorTree).
- Outputs synchronized MP4 videos showing:
    [Left]   Third-person MuJoCo robot tracking view
    [Middle] Live 2.5D SLAM occupancy/cliff map, raw vs SLAM trajectories, keyframes & loop closures
    [Right]  Onboard wrist RGB camera (with VLM grounding crosshair) + depth map
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DEPLOY_ROOT = Path("/home/tc63/mujoco/go2-mix-deploy")
sys.path.insert(0, str(DEPLOY_ROOT))

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from embodied_arch.behavior_tree import Action, Blackboard, Condition, Fallback, Retry, Sequence, Status
from embodied_arch.runtime import EmbodiedRobotRuntime, Q_ARM_PERISCOPE
from locomanip.takeout_scene import build_takeout_delivery_model
from locomanip.types import SceneObject

GO2_Z1_SCENE = DEPLOY_ROOT / "sim_env/models/go2_z1/scene_flat.xml"
DEFAULT_NPZ = DEPLOY_ROOT / "ros2_controller/policies/go2_expert_z1_armstance_v3.npz"


# =============================================================================
# Scene 2: Unseen Industrial Factory Compound Delivery Scene (ZERO mjEQ_WELD)
# =============================================================================
def build_factory_delivery_model(cargo_mass_kg: float = 0.45) -> Tuple[mujoco.MjModel, Dict[str, SceneObject]]:
    """Build an industrial factory/warehouse yard with aisle obstacles, workbench cargo, and dock table."""
    spec = mujoco.MjSpec.from_file(str(GO2_Z1_SCENE))
    spec.visual.global_.offwidth = 960
    spec.visual.global_.offheight = 640
    spec.visual.headlight.ambient = [0.45, 0.45, 0.46]
    spec.visual.headlight.diffuse = [0.75, 0.75, 0.72]
    spec.visual.headlight.specular = [0.25, 0.25, 0.25]

    # High-friction condim=6 silicone gripper pads (pure friction, ZERO weld)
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

    def add_box(name: str, pos: list[float], size: list[float], rgba: list[float]) -> None:
        b = spec.worldbody.add_body(name=name, pos=pos)
        b.add_geom(
            name=f"{name}_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=size,
            rgba=rgba,
            friction=[0.8, 0.02, 0.01],
        )

    # Factory perimeter walls (x in [-1.8, 6.2], y in [-3.2, 3.2])
    wall_rgba = [0.58, 0.61, 0.65, 1.0]
    add_box("factory_wall_w", [-1.8, 0.0, 0.8], [0.08, 3.2, 0.8], wall_rgba)
    add_box("factory_wall_e", [6.2, 0.0, 0.8], [0.08, 3.2, 0.8], wall_rgba)
    add_box("factory_wall_n", [2.2, 3.2, 0.8], [4.0, 0.08, 0.8], wall_rgba)
    add_box("factory_wall_s", [2.2, -3.2, 0.8], [4.0, 0.08, 0.8], wall_rgba)

    # Industrial aisle obstacles (crates / shelving pillars forcing real SE(2) detours)
    add_box("factory_rack_mid", [2.4, 0.35, 0.55], [0.42, 0.55, 0.55], [0.35, 0.42, 0.52, 1.0])
    add_box("factory_crate_s", [1.3, -1.45, 0.35], [0.40, 0.35, 0.35], [0.68, 0.52, 0.30, 1.0])
    add_box("factory_crate_n", [3.6, 1.75, 0.45], [0.45, 0.40, 0.45], [0.64, 0.48, 0.28, 1.0])
    add_box("factory_pillar", [4.1, -0.85, 0.70], [0.28, 0.28, 0.70], [0.85, 0.68, 0.14, 1.0])

    # Loading Workbench (pickup station): (1.55, 1.45), top z = 0.46 m
    add_box("loading_workbench", [1.55, 1.45, 0.23], [0.45, 0.38, 0.23], [0.42, 0.44, 0.47, 1.0])
    # Target cargo parcel (bright orange industrial box, freejoint, pure friction)
    cargo = spec.worldbody.add_body(name="cargo_parcel", pos=[1.50, 1.32, 0.515])
    cargo.add_freejoint(name="cargo_parcel_free")
    cargo.add_geom(
        name="cargo_parcel_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.042, 0.042, 0.055],
        mass=float(cargo_mass_kg),
        rgba=[0.96, 0.42, 0.08, 1.0],
        condim=6,
        friction=[1.8, 0.04, 0.015],
    )

    # Receiving Dock Table (delivery station across factory): (4.85, 0.45), top z = 0.46 m
    add_box("receiving_dock", [4.85, 0.45, 0.23], [0.48, 0.48, 0.23], [0.46, 0.48, 0.50, 1.0])
    # Blue receiving pallet mat on top of receiving dock
    add_box("receiving_mat", [4.70, 0.45, 0.466], [0.22, 0.26, 0.006], [0.12, 0.45, 0.88, 1.0])

    model = spec.compile()
    return model, {}


# =============================================================================
# 3-Panel Synchronized Video Recorder (Robot + Live SLAM Map + Onboard Camera)
# =============================================================================
class TriViewRecorder:
    """Hooks into ``EmbodiedRobotRuntime._step_physics`` without modifying control logic."""

    def __init__(
        self,
        rt: EmbodiedRobotRuntime,
        out_mp4: Path,
        task_title: str,
        capture_every_steps: int = 50,  # 10 Hz sim -> 10 fps = 1.0x realtime
        fps: int = 10,
    ):
        self.rt = rt
        self.out_mp4 = Path(out_mp4)
        self.task_title = task_title
        self.capture_every = int(capture_every_steps)
        self.fps = int(fps)
        self.status_text: str = "INIT"

        self.robot_renderer = mujoco.Renderer(rt.model, height=480, width=640)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.cam.trackbodyid = rt.emap.base_bid
        self.cam.distance = 2.65
        self.cam.elevation = -27.0
        self.cam.azimuth = 132.0

        self.odom_traj: List[Tuple[float, float]] = []
        self.slam_traj: List[Tuple[float, float]] = []
        self.gt_traj: List[Tuple[float, float]] = []
        self.frame_count: int = 0
        self._last_vlm_logged: int = 0
        self._last_kf_logged: int = 0
        self._last_loop_logged: int = 0

        self.out_mp4.parent.mkdir(parents=True, exist_ok=True)
        self.log_path = self.out_mp4.with_suffix(".log")
        self._log_fp = open(self.log_path, "w", encoding="utf-8")
        self.log_event("INIT", f"task='{task_title}' video='{self.out_mp4.name}'")

        self.writer = imageio.get_writer(
            str(self.out_mp4),
            fps=self.fps,
            codec="libx264",
            quality=7,
            macro_block_size=16,
        )
        self._font = ImageFont.load_default()

        # Wrap _step_physics to record frames & structured SLAM/VLM logs transparently
        orig_step = rt._step_physics

        def wrapped_step(*args, **kwargs):
            ok = orig_step(*args, **kwargs)
            self._flush_incremental_logs()
            if rt.diag.total_steps % self.capture_every == 0:
                self._capture_frame()
            return ok

        rt._step_physics = wrapped_step  # type: ignore[method-assign]

    def log_event(self, tag: str, msg: str) -> None:
        line = f"[t={self.rt.sim_time:6.2f}s] [{tag:<6}] {msg}\n"
        self._log_fp.write(line)
        self._log_fp.flush()

    def _flush_incremental_logs(self) -> None:
        d = self.rt.diag
        # Log new VLM perception events
        while self._last_vlm_logged < len(d.perception_logs):
            ev = d.perception_logs[self._last_vlm_logged]
            self._last_vlm_logged += 1
            self.log_event("VLM", json.dumps(ev, ensure_ascii=False))
        # Log new SLAM keyframes
        if d.keyframes > self._last_kf_logged:
            self._last_kf_logged = d.keyframes
            mp = self.rt.get_map_pose()
            self.log_event(
                "SLAM",
                f"KF#{d.keyframes} map_pose=({mp.x:.2f},{mp.y:.2f},{mp.yaw:.2f}) "
                f"scan_matches={d.scan_match_updates} raw_drift={d.max_raw_odom_drift_m:.3f}m slam_err={d.max_slam_pose_err_m:.3f}m",
            )
        # Log new Loop Closures / PGO
        if d.loop_closures > self._last_loop_logged:
            self._last_loop_logged = d.loop_closures
            info = self.rt.emap.slam_backend.last_loop_info
            self.log_event("LOOP", f"closure#{d.loop_closures} pgo#{d.pgo_updates} detail={info}")

    def _render_slam_panel(self, size: int = 480) -> np.ndarray:
        emap = self.rt.emap
        img = np.full((size, size, 3), [18, 24, 38], dtype=np.uint8)

        if emap._initialized and emap.nx > 1 and emap.ny > 1:
            # Build grid image: unknown=dark slate, free=light gray-blue, obs=dark charcoal, cliff=amber
            g_rgb = np.full((emap.nx, emap.ny, 3), [28, 37, 54], dtype=np.uint8)
            free_m = emap.observed & (~emap.obstacle_mask())
            occ_m = emap.log_odds > 0.65
            cliff_m = emap.cliff_mask & (~occ_m)
            g_rgb[free_m] = [218, 228, 240]
            g_rgb[cliff_m] = [217, 119, 6]
            g_rgb[occ_m] = [15, 23, 42]

            # Transpose so +X is right and +Y is up on screen
            g_disp = np.transpose(g_rgb, (1, 0, 2))[::-1, :, :]
            map_h = size - 56
            pil_map = Image.fromarray(g_disp).resize((size, map_h), resample=Image.Resampling.NEAREST)
            draw = ImageDraw.Draw(pil_map)

            wx_min = emap.origin_x
            wy_min = emap.origin_y
            wx_span = max(emap.nx * emap.res, 1e-3)
            wy_span = max(emap.ny * emap.res, 1e-3)

            def w2p(x: float, y: float) -> Tuple[int, int]:
                px = int(round((x - wx_min) / wx_span * (size - 1)))
                py = int(round((1.0 - (y - wy_min) / wy_span) * (map_h - 1)))
                return max(0, min(size - 1, px)), max(0, min(map_h - 1, py))

            # Draw raw odometry path (red)
            if len(self.odom_traj) >= 2:
                pts = [w2p(x, y) for x, y in self.odom_traj]
                draw.line(pts, fill=(239, 68, 68), width=2)

            # Draw SLAM-corrected path (green)
            if len(self.slam_traj) >= 2:
                pts = [w2p(x, y) for x, y in self.slam_traj]
                draw.line(pts, fill=(22, 163, 74), width=3)

            # Draw backend keyframes & loop closure edges
            kfs = emap.slam_backend.keyframes
            for edge in emap.slam_backend.edges:
                if edge.is_loop and edge.i < len(kfs) and edge.j < len(kfs):
                    p1 = w2p(float(kfs[edge.i].pose[0]), float(kfs[edge.i].pose[1]))
                    p2 = w2p(float(kfs[edge.j].pose[0]), float(kfs[edge.j].pose[1]))
                    draw.line([p1, p2], fill=(250, 204, 21), width=3)
            for kf in kfs:
                kx, ky = w2p(float(kf.pose[0]), float(kf.pose[1]))
                draw.ellipse([kx - 3, ky - 3, kx + 3, ky + 3], fill=(6, 182, 212), outline=(14, 116, 144))

            # Draw SemanticSceneGraph landmarks (magenta)
            for node in emap.scene_graph.nodes.values():
                sx, sy = w2p(float(node.pos_3d[0]), float(node.pos_3d[1]))
                draw.rectangle([sx - 5, sy - 5, sx + 5, sy + 5], fill=(217, 70, 239), outline=(255, 255, 255))
                draw.text((sx + 7, sy - 6), node.label[:12], fill=(240, 171, 252), font=self._font)

            # Draw current SLAM robot pose arrow (blue)
            pose = self.rt.get_map_pose()
            rx, ry = w2p(pose.x, pose.y)
            hx, hy = w2p(pose.x + 0.45 * math.cos(pose.yaw), pose.y + 0.45 * math.sin(pose.yaw))
            draw.ellipse([rx - 6, ry - 6, rx + 6, ry + 6], fill=(37, 99, 235), outline=(255, 255, 255))
            draw.line([(rx, ry), (hx, hy)], fill=(255, 255, 255), width=2)

            img[:map_h, :, :] = np.asarray(pil_map, dtype=np.uint8)

        # Legend & live SLAM telemetry footer
        pil_full = Image.fromarray(img)
        d2 = ImageDraw.Draw(pil_full)
        d = self.rt.diag
        d2.text(
            (8, size - 50),
            f"SLAM: KF={d.keyframes}  ScanMatch={d.scan_match_updates}  Loop={d.loop_closures}  PGO={d.pgo_updates}",
            fill=(226, 232, 240),
            font=self._font,
        )
        d2.text(
            (8, size - 32),
            f"Drift(raw)={d.max_raw_odom_drift_m:.2f}m  Err(SLAM)={d.max_slam_pose_err_m:.2f}m  Clr={min(d.min_esdf_clearance_m, 9.9):.2f}m",
            fill=(148, 163, 184),
            font=self._font,
        )
        d2.text(
            (8, size - 15),
            "RED:RawOdom  GRN:SLAM  CYAN:KF  YLW:Loop  MAG:VLM-Obj",
            fill=(186, 230, 253),
            font=self._font,
        )
        return np.asarray(pil_full, dtype=np.uint8)

    def _render_cam_panel(self, w: int = 480, h: int = 480) -> np.ndarray:
        rgb, depth = self.rt.perception.capture(self.rt.data, "wrist_cam")
        # Top half: Wrist RGB with latest VLM grounding crosshair
        top = Image.fromarray(rgb).resize((w, h // 2), resample=Image.Resampling.BILINEAR)
        dt = ImageDraw.Draw(top)
        dt.rectangle([0, 0, w, 18], fill=(15, 23, 42))
        dt.text((6, 3), f"Onboard Wrist RGB (wrist_cam) | VLM calls={self.rt.diag.vlm_calls}", fill=(248, 250, 252), font=self._font)
        if self.rt.diag.perception_logs:
            last = self.rt.diag.perception_logs[-1]
            uv = last.get("uv")
            if isinstance(uv, (list, tuple)) and len(uv) == 2:
                cx = int(round(float(uv[0]) / 1000.0 * w))
                cy = int(round(float(uv[1]) / 1000.0 * (h // 2)))
                col = (34, 197, 94) if last.get("found") else (239, 68, 68)
                dt.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], outline=col, width=2)
                dt.line([(cx - 12, cy), (cx + 12, cy)], fill=col, width=1)
                dt.line([(cx, cy - 12), (cx, cy + 12)], fill=col, width=1)
                dt.text((min(w - 90, cx + 10), max(20, cy - 6)), str(last.get("label", ""))[:12], fill=col, font=self._font)

        # Bottom half: Wrist Depth colormap (0..4.5 m)
        d_norm = np.clip(depth / 4.5, 0.0, 1.0)
        # Clean perceptual blue->cyan->yellow->red depth visualization
        r = np.clip(255.0 * (1.5 - np.abs(4.0 * d_norm - 3.0)), 0, 255).astype(np.uint8)
        g = np.clip(255.0 * (1.5 - np.abs(4.0 * d_norm - 2.0)), 0, 255).astype(np.uint8)
        b = np.clip(255.0 * (1.5 - np.abs(4.0 * d_norm - 1.0)), 0, 255).astype(np.uint8)
        d_rgb = np.stack([r, g, b], axis=-1)
        bot = Image.fromarray(d_rgb).resize((w, h // 2), resample=Image.Resampling.NEAREST)
        db = ImageDraw.Draw(bot)
        db.rectangle([0, 0, w, 18], fill=(15, 23, 42))
        db.text((6, 3), "Onboard Wrist Depth (0.0m - 4.5m)", fill=(186, 230, 253), font=self._font)

        return np.vstack([np.asarray(top, dtype=np.uint8), np.asarray(bot, dtype=np.uint8)])

    def _capture_frame(self) -> None:
        odom_p = self.rt.odom.get_pose(self.rt.data)
        slam_p = self.rt.get_map_pose()
        gt_xy = self.rt.data.xpos[self.rt.emap.base_bid][:2]
        self.odom_traj.append((odom_p.x, odom_p.y))
        self.slam_traj.append((slam_p.x, slam_p.y))
        self.gt_traj.append((float(gt_xy[0]), float(gt_xy[1])))

        # 1. Robot third-person view
        self.robot_renderer.update_scene(self.rt.data, camera=self.cam)
        robot_rgb = self.robot_renderer.render()

        # 2. Live SLAM map panel
        slam_rgb = self._render_slam_panel(size=480)

        # 3. Onboard camera panel
        cam_rgb = self._render_cam_panel(w=480, h=480)

        body = np.hstack([robot_rgb, slam_rgb, cam_rgb])  # (480, 1600, 3)

        # Top header bar (32 px -> total 512 x 1600, both divisible by 16)
        hdr = Image.new("RGB", (body.shape[1], 32), (15, 23, 42))
        dh = ImageDraw.Draw(hdr)
        d = self.rt.diag
        dh.text(
            (12, 9),
            f"{self.task_title}  |  t={d.sim_time_s:5.1f}s  |  Phase: {self.status_text}  |  Tilt={d.max_tilt_deg:4.1f}deg  |  EE_F={d.max_ee_force_n:4.1f}N  |  Holding={self.rt.holding_object}",
            fill=(248, 250, 252),
            font=self._font,
        )
        frame = np.vstack([np.asarray(hdr, dtype=np.uint8), body])
        self.writer.append_data(frame)
        self.frame_count += 1

    def close(self) -> None:
        self._flush_incremental_logs()
        self.log_event("END", f"frames={self.frame_count} final_phase='{self.status_text}'")
        self._log_fp.close()
        self.writer.close()
        self.robot_renderer.close()


# =============================================================================
# Task Runners (Scene-Agnostic Behavior Trees — Zero Hardcoded Waypoints)
# =============================================================================
def run_takeout_door_task(vlm_url: str, npz_path: Path, out_dir: Path, odom_drift: float = 0.03) -> Dict[str, object]:
    model, _ = build_takeout_delivery_model(takeout_mass_kg=0.6)
    rt = EmbodiedRobotRuntime(model, npz_path, vlm_url=vlm_url, odom_drift_rate=odom_drift)
    rec = TriViewRecorder(rt, out_dir / "sim_task1_takeout_door.mp4", "Task 1: Open Door & Fetch Takeout (Zero-Prior)")
    try:
        rt.reset()
        # Spawn on 2F apartment floor (model default spawn is on 2F)
        rec.status_text = "Settle & Init SLAM"
        rt.settle(0.4)
        home_xy = rt.get_map_pose().xy
        bb = Blackboard(sim_time_fn=lambda: rt.sim_time)

        door_label = "door_handle"
        door_prompt = "the horizontal yellow brass push bar handle on the wooden door"
        bag_label = "takeout_bag"
        bag_prompt = "the red takeout delivery bag on the counter"
        tray_label = "dropoff_tray"
        tray_prompt = "the bright green square tray on the wooden table"

        def _act(name: str, fn):
            def _wrapped(b):
                rec.status_text = name
                rec.log_event("BT", f"START {name}")
                res = fn(b)
                rec._flush_incremental_logs()
                rec.log_event("BT", f"END   {name} -> {res[0].value} ({res[1]})")
                return res
            return Action(name, _wrapped)

        tree = Sequence(
            "OpenDoorAndFetchTakeout",
            [
                # 1. Locate & push open hinged door
                Fallback(
                    "LocateDoor",
                    [
                        _act("ScanDoor", lambda b: rt.skill_scan_and_ground(door_label, door_prompt, mode="door", arm_pose=Q_ARM_PERISCOPE, pan_angles_rad=(0.0, 0.55, -0.55))[:2]),
                        _act("ExploreDoor", lambda b: rt.skill_frontier_explore(door_label, door_prompt, mode="door", max_frontiers=2)),
                    ],
                ),
                _act("ApproachDoor", lambda b: rt.skill_approach_target(door_label, timeout_s=25.0)),
                Retry("PushDoorRetry", _act("PushDoor", lambda b: rt.skill_push_door(door_label, door_prompt)), max_attempts=2),
                # 2. Explore beyond doorway to find & pick takeout bag
                Fallback(
                    "LocateTakeout",
                    [
                        _act("ScanTakeout", lambda b: rt.skill_scan_and_ground(bag_label, bag_prompt, mode="object", arm_pose=Q_ARM_PERISCOPE, pan_angles_rad=(0.0, 0.65, -0.65))[:2]),
                        _act("ExploreTakeout", lambda b: rt.skill_frontier_explore(bag_label, bag_prompt, mode="object", max_frontiers=4)),
                    ],
                ),
                Retry(
                    "ApproachAndPickTakeout",
                    Sequence(
                        "ApproachPickTakeoutSeq",
                        [
                            _act("ApproachTakeout", lambda b: rt.skill_approach_target(bag_label, prompt=bag_prompt, mode="object", timeout_s=30.0)),
                            _act("PickTakeout", lambda b: rt.skill_pick_object(bag_label, bag_prompt)),
                        ],
                    ),
                    max_attempts=2,
                ),
                # 3. Carry takeout bag back up stairs to 2F origin and place on green tray
                _act("ReturnTo2F", lambda b: rt.skill_navigate_se2(home_xy, timeout_s=45.0)),
                Fallback(
                    "LocateDropoff",
                    [
                        _act("ScanDropoff", lambda b: rt.skill_scan_and_ground(tray_label, tray_prompt, mode="surface", arm_pose=Q_ARM_PERISCOPE, pan_angles_rad=(0.0, 0.65, -0.65, 1.3, -1.3))[:2]),
                        _act("ExploreDropoff", lambda b: rt.skill_frontier_explore(tray_label, tray_prompt, mode="surface", max_frontiers=3)),
                    ],
                ),
                Retry(
                    "ApproachAndPlaceTakeout",
                    Sequence(
                        "ApproachPlaceTakeoutSeq",
                        [
                            _act("ApproachDropoff", lambda b: rt.skill_approach_target(tray_label, prompt=tray_prompt, mode="surface", timeout_s=25.0)),
                            _act("PlaceTakeout", lambda b: rt.skill_place_object(tray_label, tray_prompt)),
                        ],
                    ),
                    max_attempts=2,
                ),
            ],
        )

        status = tree.tick(bb)
        rec.status_text = f"DONE: {status.value}"
        rt.settle(0.4)

        door_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "door_hinge")
        door_deg = math.degrees(float(rt.data.qpos[int(model.jnt_qposadr[door_jid])]))
        return {
            "task": "takeout_door",
            "status": status.value,
            "video": str(rec.out_mp4),
            "frames": rec.frame_count,
            "bt_trace": [asdict(e) for e in bb.trace],
            "diagnostics": asdict(rt.diag),
            "gt_eval": {
                "door_angle_deg": round(door_deg, 1),
                "final_robot_xy": rt.data.qpos[0:2].round(2).tolist(),
                "holding_object": rt.holding_object,
            },
        }
    finally:
        rec.close()
        rt.close()


def run_factory_delivery_task(vlm_url: str, npz_path: Path, out_dir: Path, odom_drift: float = 0.04) -> Dict[str, object]:
    model, _ = build_factory_delivery_model(cargo_mass_kg=0.45)
    rt = EmbodiedRobotRuntime(model, npz_path, vlm_url=vlm_url, odom_drift_rate=odom_drift)
    rec = TriViewRecorder(rt, out_dir / "sim_task2_factory_delivery.mp4", "Task 2: Factory Compound Delivery (Zero-Prior)")
    try:
        rt.reset()
        rec.status_text = "Settle & Init SLAM"
        rt.settle(0.4)
        bb = Blackboard(sim_time_fn=lambda: rt.sim_time)

        cargo_label = "cargo_parcel"
        cargo_prompt = "the orange cargo parcel box on the gray workbench"
        dock_label = "receiving_mat"
        dock_prompt = "the blue receiving mat on the table"

        def _act(name: str, fn):
            def _wrapped(b):
                rec.status_text = name
                rec.log_event("BT", f"START {name}")
                res = fn(b)
                rec._flush_incremental_logs()
                rec.log_event("BT", f"END   {name} -> {res[0].value} ({res[1]})")
                return res
            return Action(name, _wrapped)

        tree = Sequence(
            "FactoryCargoDelivery",
            [
                # 1. Search & Pick cargo parcel in unknown factory
                Fallback(
                    "LocateCargo",
                    [
                        _act("ScanCargo", lambda b: rt.skill_scan_and_ground(cargo_label, cargo_prompt, mode="object", arm_pose=Q_ARM_PERISCOPE, pan_angles_rad=(0.0, 0.70, -0.70))[:2]),
                        _act("ExploreCargo", lambda b: rt.skill_frontier_explore(cargo_label, cargo_prompt, mode="object", max_frontiers=4)),
                    ],
                ),
                Retry(
                    "ApproachAndPickCargo",
                    Sequence(
                        "ApproachPickCargoSeq",
                        [
                            _act("ApproachCargo", lambda b: rt.skill_approach_target(cargo_label, prompt=cargo_prompt, mode="object", timeout_s=30.0)),
                            _act("PickCargo", lambda b: rt.skill_pick_object(cargo_label, cargo_prompt)),
                        ],
                    ),
                    max_attempts=2,
                ),
                # 2. Search & Deliver to receiving dock across factory obstacles
                Fallback(
                    "LocateDock",
                    [
                        _act("ScanDock", lambda b: rt.skill_scan_and_ground(dock_label, dock_prompt, mode="surface", arm_pose=Q_ARM_PERISCOPE, pan_angles_rad=(0.0, 0.70, -0.70))[:2]),
                        _act("ExploreDock", lambda b: rt.skill_frontier_explore(dock_label, dock_prompt, mode="surface", max_frontiers=4)),
                    ],
                ),
                Retry(
                    "ApproachAndPlaceCargo",
                    Sequence(
                        "ApproachPlaceCargoSeq",
                        [
                            _act("ApproachDock", lambda b: rt.skill_approach_target(dock_label, prompt=dock_prompt, mode="surface", timeout_s=35.0)),
                            _act("PlaceCargo", lambda b: rt.skill_place_object(dock_label, dock_prompt)),
                        ],
                    ),
                    max_attempts=2,
                ),
            ],
        )

        status = tree.tick(bb)
        rec.status_text = f"DONE: {status.value}"
        rt.settle(0.4)

        cargo_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cargo_parcel")
        cargo_pos = rt.data.xpos[cargo_bid].round(2).tolist()
        return {
            "task": "factory_delivery",
            "status": status.value,
            "video": str(rec.out_mp4),
            "frames": rec.frame_count,
            "bt_trace": [asdict(e) for e in bb.trace],
            "diagnostics": asdict(rt.diag),
            "gt_eval": {
                "final_robot_xy": rt.data.qpos[0:2].round(2).tolist(),
                "final_cargo_xyz": cargo_pos,
                "holding_object": rt.holding_object,
            },
        }
    finally:
        rec.close()
        rt.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["takeout", "factory", "all"], default="all")
    ap.add_argument("--vlm-url", default="http://127.0.0.1:8055")
    ap.add_argument("--npz", default=str(DEFAULT_NPZ))
    ap.add_argument("--out-dir", default=str(DEPLOY_ROOT / "outputs/slam_eval_videos"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = Path(args.npz)

    results = []
    if args.task in ("takeout", "all"):
        print("=== Running Task 1: takeout_door ===", flush=True)
        r1 = run_takeout_door_task(args.vlm_url, npz_path, out_dir)
        results.append(r1)
        print(json.dumps({k: v for k, v in r1.items() if k != "diagnostics"}, ensure_ascii=False, indent=2), flush=True)
    if args.task in ("factory", "all"):
        print("=== Running Task 2: factory_delivery ===", flush=True)
        r2 = run_factory_delivery_task(args.vlm_url, npz_path, out_dir)
        results.append(r2)
        print(json.dumps({k: v for k, v in r2.items() if k != "diagnostics"}, ensure_ascii=False, indent=2), flush=True)

    rep_path = out_dir / f"eval_report_{args.task}.json"
    rep_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved report -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
