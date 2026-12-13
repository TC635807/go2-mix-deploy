#!/usr/bin/env python3
"""Complex Stress-Test Runner: LightNav-0.5 + RoboCasa Cluttered Counter + 3-Obstacle Slalom + 1.0 kg Pure Friction Grasp (NO WELD)."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List

DEPLOY_ROOT = Path("/home/tc63/mujoco/go2-mix-deploy")
sys.path.insert(0, str(DEPLOY_ROOT))

import mujoco
import numpy as np

from locomanip.complex_parcel_scene import build_complex_parcel_model
from locomanip.lightnav_orchestrator import LightNavParcelOrchestrator, LightNavParcelReport, Q_CARRY_FRICTION
from locomanip.realistic_parcel_scene import FLOOR_2F_Z
from locomanip.takeout_orchestrator import Q_STOW_CARRY
from ros2_controller.mix_v2 import yaw_from_quat
from scripts.run_lightnav_parcel_demo import save_storyboard, save_video


@dataclass
class ComplexStressReport(LightNavParcelReport):
    obstacle_collision_steps: int = 0
    max_distractor_disp_cm: float = 0.0
    distractors_undisturbed: bool = False
    distractor_disps_cm: Dict[str, float] = field(default_factory=dict)


class ComplexStressOrchestrator(LightNavParcelOrchestrator):
    """Extends LightNavParcelOrchestrator with 1.0 kg clamping, clutter audit, and obstacle-collision auditing."""

    DISTRACTORS = ("distractor_kettle", "distractor_jar", "distractor_bowl")
    OBSTACLES = ("obs_2f_crate", "obs_1f_crate", "obs_2f_coffee_table")

    def __init__(self, model: mujoco.MjModel, objects, npz_path: Path, lightnav_url: str = "http://127.0.0.1:8055"):
        super().__init__(model, objects, npz_path, lightnav_url=lightnav_url)
        self.distractor_bids = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in self.DISTRACTORS}
        self.obstacle_bids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in self.OBSTACLES}
        # Only count real contacts between obstacles and the robot (Go2 + Z1 bodies, excluding world/floors!)
        self.robot_bids = {
            bid
            for bid in range(1, model.nbody)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or "").startswith(
                ("base_link", "FL_", "FR_", "RL_", "RR_", "z1_")
            )
        }
        self.distractor_init: Dict[str, np.ndarray] = {}
        self.obstacle_collision_steps: int = 0
        self.report = ComplexStressReport(parcel_mass_kg=objects["parcel_item"].mass_kg, neq_constraints=int(model.neq))

    def reset(self) -> None:
        super().reset()
        # Restore all scene freejoints from compiled qpos0
        for jn in ("parcel_item_free", "distractor_kettle_free", "distractor_jar_free", "distractor_bowl_free"):
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            adr = int(self.model.jnt_qposadr[jid])
            self.data.qpos[adr : adr + 7] = self.model.qpos0[adr : adr + 7]
        mujoco.mj_forward(self.model, self.data)
        self.distractor_init = {n: self.data.xpos[bid].copy() for n, bid in self.distractor_bids.items()}
        self.obstacle_collision_steps = 0

    def _step_physics(self, cmd, stand_firm: bool, arm_fn) -> bool:
        ok = super()._step_physics(cmd, stand_firm=stand_firm, arm_fn=arm_fn)
        # Audit real MuJoCo contacts strictly between robot (Go2+Z1) and the 3 slalom obstacles
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            b1 = int(self.model.geom_bodyid[c.geom1])
            b2 = int(self.model.geom_bodyid[c.geom2])
            if (b1 in self.obstacle_bids and b2 in self.robot_bids) or (b2 in self.obstacle_bids and b1 in self.robot_bids):
                self.obstacle_collision_steps += 1
                break
        return ok

    def _pure_friction_pick_parcel(self) -> bool:
        """100% Eye-in-Hand wrist_cam + LightNav-0.5 /ground 1.0 kg pure friction grasp (ZERO GT fallback, ZERO weld!)."""
        self.current_stage = "4. WristCam LightNav Pick 1.0kg"
        self.arm.admittance.reset()

        # 1) Raise Z1 to overhead look-down observation pose so wrist_cam sees ALL 4 objects unobstructed over the marble counter!
        q_look_down = np.array([0.0, 0.70, -0.75, 0.95, 0.0, 0.0], dtype=np.float64)
        if not self._stow_arm(q_look_down, 0.75):
            return False

        # 2) Pure LightNav-0.5 /ground on wrist_cam (STRICTLY ZERO gt_parcel fallback!)
        parcel_est, opos, _ = self._ground_with_lightnav_pure(
            "the yellow juice bottle",
            camera_name="wrist_cam",
            depth_offset_m=0.024,
        )
        if parcel_est is None:
            return False
        gt_parcel = self.data.xpos[self.parcel_bid].copy()
        self.report.perception_errors_cm["parcel_item"] = round(float(np.linalg.norm(parcel_est - gt_parcel)) * 100.0, 2)
        # Keep vertical grasp height aligned with bottle center (counter top + 6cm)
        parcel_est[2] = float(np.clip(parcel_est[2] + 0.025, 0.545, 0.580))

        p_cur, _ = self.arm.kin.fk(self.data.qpos)
        p_pre = np.array([parcel_est[0] - 0.14, parcel_est[1] + 0.040, parcel_est[2]])
        p_grasp = np.array([parcel_est[0] + 0.015, parcel_est[1] + 0.040, parcel_est[2]])
        p_lift = np.array([parcel_est[0] - 0.02, parcel_est[1] + 0.040, parcel_est[2] + 0.18])

        if not self._move_tcp(p_cur, p_pre, 1.1, gripper_des=-1.35, wrist_roll_rad=math.pi * 0.5):
            return False
        if not self._move_tcp(p_pre, p_grasp, 1.0, gripper_des=-1.35, wrist_roll_rad=math.pi * 0.5):
            return False

        # Clamp 1.0 kg with 22-24 N*m real physical torque (ZERO mjEQ_WELD!)
        self.holding_friction = True
        self.clamp_torque_nm = 22.0
        for _ in range(int(0.60 / self.dt)):
            if not self._step_physics(
                None,
                stand_firm=True,
                arm_fn=lambda: self.arm.apply_joint_pd(self.data, self.arm.q_des, 0.0, grav_comp=True, payload_mass_kg=self._payload_mass()),
            ):
                return False
        self.clamp_torque_nm = 24.0
        if not self._move_tcp(p_grasp, p_lift, 1.1, gripper_des=0.0, wrist_roll_rad=math.pi * 0.5):
            return False

        p_now = self.data.xpos[self.parcel_bid]
        lifted = bool(float(p_now[2]) > 0.65)
        self.report.pure_friction_grasp_lifted = lifted
        self.report.stage_log.append(
            {
                "stage": "pure_friction_pick_1kg",
                "lifted": lifted,
                "parcel_z": round(float(p_now[2]), 3),
                "grip_q": round(float(self.data.qpos[self.grip_qadr]), 3),
                "lightnav_opos": opos,
            }
        )
        self._capture_storyboard("4. Semantic 1.0kg Pick (0 Weld)")
        return self._stow_arm(Q_CARRY_FRICTION, 1.1)

    def run_mission(self, instruction: str, record_video: bool = True) -> ComplexStressReport:
        self.reset()
        self.report = ComplexStressReport(
            instruction=instruction,
            parcel_mass_kg=self.objects["parcel_item"].mass_kg,
            neq_constraints=int(self.model.neq),
        )
        self.storyboard_frames = []
        self.video_frames = []
        self._traj_snapshots = []
        self._record_traj = bool(record_video)

        self._video_renderer = mujoco.Renderer(self.model, height=480, width=640)
        self._video_cam = mujoco.MjvCamera()
        self._video_cam.distance = 2.85
        self._video_cam.azimuth = -124.0
        self._video_cam.elevation = -26.0

        self.current_stage = "1. 2F Room Start"
        self._settle_firm(0.4)
        self._query_lightnav()
        self._capture_storyboard("1. 2F Start (3 Obstacles)")
        print("[COMPLEX] 1. Approach & Push 2F Door", flush=True)

        ok = self._navigate_with_lightnav(
            "1. Approach 2F Door",
            "Walk forward to the closed wooden door with the brass handle and stop in front of it.",
            [(0.88, -0.06, 0.0)],
            timeout_s=14.0,
        )
        if ok:
            ok = self._open_door_admittance()
            print(f"[COMPLEX]    door_deg={self.report.door_angle_deg}, ok={ok}", flush=True)

        # Stage 2: Veer left around 2F crate -> Descend stairs -> S-curve south around 1F crate -> Cluttered Counter
        if ok:
            print(f"[COMPLEX] 2. Slalom 2F Crate -> Stairs -> Slalom 1F Crate (pos={self.data.qpos[0:3].round(2)})", flush=True)
            ok = self._navigate_with_lightnav(
                "3. Slalom Obstacles -> 1F",
                "Go around the wooden crate on the landing, descend the granite stairs, detour south around the lobby crate with the plant, and stop in front of the yellow bottle on the cluttered marble counter.",
                [
                    (2.48, 0.18),
                    (4.80, -0.35),
                    (5.32, -0.62),
                    (5.78, -0.45),
                    (5.92, -0.18, 0.0),
                ],
                timeout_s=60.0,
            )
            print(f"[COMPLEX]    arrived 1F pos={self.data.qpos[0:3].round(2)}, reached={self.nav.reached}, obs_col={self.obstacle_collision_steps}", flush=True)
            if ok and float(self.data.qpos[0]) > 5.65 and float(self.data.qpos[2]) < 0.42:
                self.report.descended_stairs = True
            self._capture_storyboard("3. Slalom -> Cluttered 1F")

        # Stage 3: Semantic pick 1.0 kg yellow bottle among 3 distractors (ZERO weld!)
        if ok and self.report.descended_stairs:
            print("[COMPLEX] 3. Pure Friction Pick 1.0kg (Zero Weld, 3 Distractors)", flush=True)
            ok = self._pure_friction_pick_parcel()
            print(f"[COMPLEX]    lifted={self.report.pure_friction_grasp_lifted}, ok={ok}", flush=True)

        # Stage 4: Back off 1.2s from counter -> Clockwise turnaround into open -Y lane -> S-curve around 1F crate -> Climb stairs w/ 1.0kg -> Detour around 2F coffee table!
        if ok and self.report.pure_friction_grasp_lifted:
            print(f"[COMPLEX] 4. Back-off, Clockwise Turn & Climb Stairs w/ 1.0kg + 2F Coffee Table Detour", flush=True)
            self.current_stage = "5. Slalom + Climb w/ 1.0kg"
            q_hold = self.arm.q_des.copy()
            pm = self._payload_mass()
            # 1) Slight step-back & right-shift away from marble counter into open -Y corridor
            for _ in range(int(1.2 / self.dt)):
                if not self._step_physics(
                    (-0.18, -0.12, 0.0),
                    stand_firm=False,
                    arm_fn=lambda: self.arm.apply_joint_pd(self.data, q_hold, 0.0, grav_comp=True, payload_mass_kg=pm),
                ):
                    ok = False
                    break
            # 2) Clockwise turnaround (wz = -0.65) swinging smoothly into the wide-open -Y south lane!
            if ok:
                for _ in range(int(14.0 / self.dt)):
                    yaw = yaw_from_quat(self.data.qpos[3:7])
                    err = (math.pi - yaw + math.pi) % (2.0 * math.pi) - math.pi
                    if abs(err) < 0.16:
                        break
                    if not self._step_physics(
                        (0.08, 0.0, -0.65),
                        stand_firm=False,
                        arm_fn=lambda: self.arm.apply_joint_pd(self.data, q_hold, 0.0, grav_comp=True, payload_mass_kg=pm),
                    ):
                        ok = False
                        break
            if ok:
                self._settle_firm(0.3)
                # 4a) Slalom around 1F crate on flat ground to stair foot (stay well east of x=4.70!)
                ok = self._navigate_with_lightnav(
                    "5a. Slalom 1F Crate -> Stair Foot",
                    "Detour south around the lobby crate with the plant and stop in front of the granite stairs.",
                    [
                        (5.65, -0.66),
                        (5.14, -0.64),
                        (5.12, -0.04),
                    ],
                    timeout_s=35.0,
                )
            if ok:
                # Pure in-place yaw alignment to yaw=pi on flat 1F ground
                for _ in range(int(10.0 / self.dt)):
                    yaw = yaw_from_quat(self.data.qpos[3:7])
                    err = (math.pi - yaw + math.pi) % (2.0 * math.pi) - math.pi
                    if abs(err) < 0.08:
                        break
                    wz = 0.65 if err >= 0.0 else -0.65
                    if not self._step_physics(
                        (0.0, 0.0, wz),
                        stand_firm=False,
                        arm_fn=lambda: self.arm.apply_joint_pd(self.data, q_hold, 0.0, grav_comp=True, payload_mass_kg=pm),
                    ):
                        ok = False
                        break
                print(f"[COMPLEX]    4a stair-foot aligned pos={self.data.qpos[0:3].round(2)}, yaw={math.degrees(yaw_from_quat(self.data.qpos[3:7])):.1f}deg, obs_col={self.obstacle_collision_steps}", flush=True)
                self._settle_firm(0.35)
            if ok:
                # 4b+4c) Climb straight up stairs to (2.55, 0.0) at vx<=0.48 -> Veer around 2F crate -> Detour north around 2F coffee table -> Far-Corner Desk!
                ok = self._navigate_with_lightnav(
                    "5b. Climb 1.0kg -> 2F Desk",
                    "Climb straight up the granite stairs carrying the 1kg bottle, go around the landing crate through the open wooden doorway, detour north around the living-room coffee table, and stop in front of the green tray on the corner bamboo desk.",
                    [
                        (2.55, 0.0),
                        (2.15, 0.24),
                        (1.60, 0.12),
                        (0.45, 0.34),
                        (-0.55, 0.28),
                        (-0.55, -0.58, -math.pi * 0.5),
                    ],
                    timeout_s=75.0,
                )
                if ok and float(self.data.qpos[2]) > FLOOR_2F_Z + 0.18:
                    self.report.ascended_stairs = True
                tcp, _ = self.arm.kin.fk(self.data.qpos)
                dist_held = float(np.linalg.norm(self.data.xpos[self.parcel_bid] - tcp))
                self.report.parcel_held_upstairs = bool(dist_held < 0.16)
                print(
                    f"[COMPLEX]    arrived 2F pos={self.data.qpos[0:3].round(2)}, ascended={self.report.ascended_stairs}, held_dist={dist_held:.3f}m, obs_col={self.obstacle_collision_steps}",
                    flush=True,
                )
                self._capture_storyboard("5. Carried 1.0kg -> 2F Desk")

        # Stage 5: Gentle placement & release onto far-corner 2F green tray
        if ok and self.report.ascended_stairs and self.report.parcel_held_upstairs:
            print("[COMPLEX] 5. Place 1.0kg on Far-Corner 2F Tray", flush=True)
            ok = self._pure_friction_place_parcel()
            print(f"[COMPLEX]    placed_on_tray={self.report.placed_on_tray}, ok={ok}", flush=True)

        # Final clutter & obstacle audits
        disps = {}
        for n, bid in self.distractor_bids.items():
            disps[n] = round(float(np.linalg.norm(self.data.xpos[bid] - self.distractor_init[n])) * 100.0, 2)
        self.report.distractor_disps_cm = disps
        self.report.max_distractor_disp_cm = max(disps.values()) if disps else 0.0
        self.report.distractors_undisturbed = bool(self.report.max_distractor_disp_cm < 3.0)
        self.report.obstacle_collision_steps = int(self.obstacle_collision_steps)

        self.report.total_sim_time_s = round(self.step_count * self.dt, 2)
        if self._latencies_ms:
            self.report.lightnav_avg_latency_ms = round(float(np.mean(self._latencies_ms)), 1)
        self.report.success = bool(
            ok
            and (not self.report.fallen)
            and self.report.door_opened
            and self.report.descended_stairs
            and self.report.pure_friction_grasp_lifted
            and self.report.parcel_held_upstairs
            and self.report.ascended_stairs
            and self.report.placed_on_tray
            and self.report.distractors_undisturbed
        )
        return self.report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--instruction",
        type=str,
        default="从二楼推门出来，绕开走廊和一楼大厅的障碍箱，在一楼杂乱大理石柜台的多个物品中精准抓取 1kg 黄色饮料瓶（不碰倒干扰物），再携物绕障爬楼返回二楼，绕过客厅茶几放到角落书桌的绿色托盘上。",
    )
    parser.add_argument("--mass", type=float, default=1.0)
    parser.add_argument("--policy", type=str, default=str(DEPLOY_ROOT / "ros2_controller/policies/go2_expert_z1_heavy10kg_v2.npz"))
    parser.add_argument("--lightnav-url", type=str, default="http://127.0.0.1:8055")
    parser.add_argument("--tag", type=str, default="lightnav05_complex_1kg_slalom")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--render-video", action="store_true")
    args = parser.parse_args()

    model, objects = build_complex_parcel_model(parcel_mass_kg=args.mass)
    orch = ComplexStressOrchestrator(model, objects, Path(args.policy), lightnav_url=args.lightnav_url)
    try:
        if not orch.vlm.health():
            raise SystemExit(f"LightNav-0.5 server not reachable at {args.lightnav_url}")
        report = orch.run_mission(args.instruction, record_video=(not args.no_video))
        out_dir = DEPLOY_ROOT / "logs"
        out_dir.mkdir(parents=True, exist_ok=True)

        rep_path = out_dir / f"report_{args.tag}.json"
        rep_json = json.dumps(asdict(report), ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        rep_path.write_text(rep_json, encoding="utf-8")

        sb_path = out_dir / f"storyboard_{args.tag}.png"
        save_storyboard(orch.storyboard_frames, sb_path)

        vid_path = None
        if (not args.no_video) and (report.success or args.render_video):
            orch.render_recorded_video()
            if orch.video_frames:
                vid_path = save_video(orch.video_frames, out_dir / f"video_{args.tag}.mp4", fps=10)

        print("\n=== COMPLEX STRESS-TEST REPORT (1.0kg, 3 OBSTACLES, 3 DISTRACTORS, 0 WELD) ===")
        print(rep_json)
        print(f"Report: {rep_path}")
        print(f"Storyboard: {sb_path} ({len(orch.storyboard_frames)} panels)")
        if vid_path is not None:
            print(f"Video: {vid_path} ({len(orch.video_frames)} frames @ 10fps)")
        else:
            print(f"Video: skipped (success={report.success}, snapshots={len(orch._traj_snapshots)})")
    finally:
        orch.close()


if __name__ == "__main__":
    main()
