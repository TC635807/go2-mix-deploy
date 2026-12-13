#!/usr/bin/env python3
"""Plan A (Decoupled RL Leg + Model-Based IK/Admittance Arm) benchmark & demo for Go2 + Unitree Z1.

Scenarios:
1. Walk + World-Frame EE Stabilization (50 Hz MixPolicyV2 legs + 500 Hz floating-base DLS IK arm)
   Compares arm-locked vs active world-frame stabilization while walking at vx=0.5 m/s.
2. Navigate -> Stop -> 6D Admittance Compliant Tabletop Press
   Go2 walks up to a rigid tabletop (z=0.52m), stops, and Z1 descends 6 cm past the surface
   under 6D admittance control without tipping Go2 or spiking contact force.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

DEPLOY_ROOT = Path("/home/tc63/mujoco/go2-mix-deploy")
if str(DEPLOY_ROOT) not in sys.path:
    sys.path.insert(0, str(DEPLOY_ROOT))

from ros2_controller.mix_v2 import MixObsBuilderV2, MixPolicyV2
from ros2_controller.z1_arm import AdmittanceParams, Z1ArmController, Z1_Q_HOME

SCENE_XML = DEPLOY_ROOT / "sim_env/models/go2_z1/scene_flat.xml"
DEFAULT_NPZ = DEPLOY_ROOT / "ros2_controller/policies/go2_expert_rough_v1_3k.npz"
OUT_DIR = DEPLOY_ROOT / "logs/go2_z1_audit"

# Deploy order: FR, FL, RR, RL x (hip, thigh, calf)
DEPLOY_LEG_NAMES = [
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
]
HOME_Q_DEPLOY = np.array([-0.1, 0.8, -1.5, 0.1, 0.8, -1.5, -0.1, 1.0, -1.5, 0.1, 1.0, -1.5], dtype=np.float64)


def quat_to_rpy(q: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = q
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(float(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


class Go2LegPolicyRunner:
    """Runs a 50 Hz MixPolicyV2 (.npz) directly on Go2's 12 leg actuators inside MuJoCo."""

    def __init__(self, model: mujoco.MjModel, npz_path: Path, kp: float = 20.0, kd: float = 1.0, delay_steps: int = 1):
        self.model = model
        self.policy = MixPolicyV2.from_npz(str(npz_path))
        self.builder = MixObsBuilderV2(self.policy, HOME_Q_DEPLOY, command=(0.5, 0.0, 0.0))
        self.kp = kp
        self.kd = kd
        self.delay_steps = delay_steps

        self.qadr = np.array(
            [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in DEPLOY_LEG_NAMES],
            dtype=int,
        )
        self.dadr = np.array(
            [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in DEPLOY_LEG_NAMES],
            dtype=int,
        )
        self.act_idx = np.array(
            [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n.replace("_joint", "")) for n in DEPLOY_LEG_NAMES],
            dtype=int,
        )
        self.tau_lim = np.array([model.actuator_ctrlrange[a, 1] for a in self.act_idx], dtype=np.float64)
        jlo = np.array([model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n), 0] for n in DEPLOY_LEG_NAMES])
        jhi = np.array([model.jnt_range[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n), 1] for n in DEPLOY_LEG_NAMES])
        margin = 0.5 * (1.0 - self.policy.soft_limit_factor) * (jhi - jlo)
        self.soft_lo = jlo + margin
        self.soft_hi = jhi - margin
        self.imu_gyro_adr = model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")]
        self.reset()

    def reset(self) -> None:
        self.builder.reset()
        self._delay_buf = [np.zeros(12, dtype=np.float64) for _ in range(self.delay_steps + 1)]
        self.q_des_deploy = HOME_Q_DEPLOY.copy()

    def update_50hz(self, data: mujoco.MjData, cmd_vx_vy_wz: tuple[float, float, float]) -> None:
        quat = data.qpos[3:7].copy()
        gyro = data.sensordata[self.imu_gyro_adr : self.imu_gyro_adr + 3].copy()
        q_dep = data.qpos[self.qadr]
        dq_dep = data.qvel[self.dadr]
        # On flat ground (z=0), scan distance from base to ground is simply base_z
        scan_dist = np.full(self.builder.scan_n, float(data.qpos[2]), dtype=np.float64)
        scan_mask = np.ones(self.builder.scan_n, dtype=np.float64)
        obs = self.builder.build(
            ang_vel_b=gyro,
            quat_wxyz=quat,
            q_deploy=q_dep,
            dq_deploy=dq_dep,
            scan_dist_m=scan_dist,
            scan_mask=scan_mask,
            command=cmd_vx_vy_wz,
        )
        act_isaac = self.policy.act(obs)
        self.builder.commit_action(act_isaac)
        self._delay_buf.append(act_isaac.copy())
        exec_isaac = self._delay_buf.pop(0)
        exec_deploy = exec_isaac[self.policy.isaac_to_deploy]
        self.q_des_deploy = np.clip(HOME_Q_DEPLOY + self.policy.action_scale * exec_deploy, self.soft_lo, self.soft_hi)

    def apply_500hz_pd(self, data: mujoco.MjData, stand_override: bool = False) -> None:
        q = data.qpos[self.qadr]
        dq = data.qvel[self.dadr]
        if stand_override:
            tau = 60.0 * (HOME_Q_DEPLOY - q) - 5.0 * dq
        else:
            tau = self.kp * (self.q_des_deploy - q) - self.kd * dq
        data.ctrl[self.act_idx] = np.clip(tau, -self.tau_lim, self.tau_lim)


def run_scenario_walk_stabilize(npz_path: Path, stabilize: bool, duration_s: float = 6.0, vx_cmd: float = 0.5) -> dict:
    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    model.opt.timestep = 0.002
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    leg = Go2LegPolicyRunner(model, npz_path)
    arm = Z1ArmController(model, dt=0.002)

    # Comfortable forward-ready pose for stabilization
    q_ready = np.array([0.0, 1.05, -1.05, -0.40, 0.0, 0.0], dtype=np.float64)
    data.qpos[arm.kin.arm_qpos_idx] = q_ready
    mujoco.mj_forward(model, data)
    arm.q_des = q_ready.copy()
    init_tcp_pos, init_tcp_quat = arm.kin.fk(data.qpos)
    target_z = float(init_tcp_pos[2]) - 0.03  # 3cm lower for comfortable reach margin
    x_offset = float(init_tcp_pos[0] - data.qpos[0])

    steps = int(round(duration_s / 0.002))
    tcp_z_hist, tcp_y_hist, base_z_hist, vx_hist, roll_hist, pitch_hist = [], [], [], [], [], []
    fallen = False

    for k in range(steps):
        t = k * 0.002
        if k % 10 == 0:  # 50 Hz leg RL
            if t >= 0.5:
                leg.update_50hz(data, (vx_cmd, 0.0, 0.0))
        leg.apply_500hz_pd(data, stand_override=(t < 0.5))

        if stabilize and t >= 0.5:
            # Hold world Z, world Y=0, and follow base X + x_offset (3D pos stabilization for max bandwidth)
            tgt_pos = np.array([data.qpos[0] + x_offset, 0.0, target_z], dtype=np.float64)
            tcp_pos, _ = arm.step_world_target(data, tgt_pos, target_quat_wxyz=None, use_admittance=False, pos_only=True)
        else:
            arm.apply_joint_pd(data, q_ready, 0.0, grav_comp=True)
            tcp_pos, _ = arm.kin.fk(data.qpos)

        mujoco.mj_step(model, data)

        r, p, _ = quat_to_rpy(data.qpos[3:7])
        if data.qpos[2] < 0.16 or abs(r) > 1.0 or abs(p) > 1.0:
            fallen = True
            break
        if t >= 1.5:  # measure steady-state walking window
            tcp_z_hist.append(tcp_pos[2])
            tcp_y_hist.append(tcp_pos[1])
            base_z_hist.append(data.qpos[2])
            vx_hist.append(data.qvel[0])
            roll_hist.append(abs(math.degrees(r)))
            pitch_hist.append(abs(math.degrees(p)))

    return {
        "fallen": fallen,
        "dx": float(data.qpos[0]),
        "mean_vx": float(np.mean(vx_hist)) if vx_hist else 0.0,
        "mean_base_z": float(np.mean(base_z_hist)) if base_z_hist else float(data.qpos[2]),
        "max_roll": float(np.max(roll_hist)) if roll_hist else 0.0,
        "max_pitch": float(np.max(pitch_hist)) if pitch_hist else 0.0,
        "tcp_z_std_mm": float(np.std(tcp_z_hist) * 1000.0) if tcp_z_hist else 0.0,
        "tcp_z_p2p_mm": float((np.max(tcp_z_hist) - np.min(tcp_z_hist)) * 1000.0) if tcp_z_hist else 0.0,
        "tcp_y_std_mm": float(np.std(tcp_y_hist) * 1000.0) if tcp_y_hist else 0.0,
        "base_z_p2p_mm": float((np.max(base_z_hist) - np.min(base_z_hist)) * 1000.0) if base_z_hist else 0.0,
    }


def run_scenario_nav_admittance(npz_path: Path, use_admittance: bool = True, render_frames: bool = True) -> dict:
    """Go2 walks to a tabletop at x=2.0m, stops, and Z1 presses 6 cm past the surface with admittance."""
    spec = mujoco.MjSpec.from_file(str(SCENE_XML))
    # Add a rigid workbench tabletop (top surface at z = 0.52 m, x in [1.75, 2.35])
    table = spec.worldbody.add_body(name="workbench", pos=[2.05, 0.0, 0.26])
    table.add_geom(
        name="table_top",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.30, 0.45, 0.26],
        rgba=[0.72, 0.55, 0.38, 1.0],
        friction=[0.6, 0.01, 0.001],
    )
    # Visual target pad on tabletop
    pad = spec.worldbody.add_body(name="target_pad", pos=[1.85, 0.0, 0.522])
    pad.add_geom(
        name="pad_vis",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.06, 0.002, 0.0],
        rgba=[0.15, 0.75, 0.35, 1.0],
        contype=0,
        conaffinity=0,
    )
    model = spec.compile()
    model.opt.timestep = 0.002
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    leg = Go2LegPolicyRunner(model, npz_path)
    adm_params = AdmittanceParams(
        k=(180.0, 180.0, 120.0, 20.0, 20.0, 20.0),
        d=(35.0, 35.0, 32.0, 6.0, 6.0, 6.0),
        m=(2.0, 2.0, 2.0, 0.5, 0.5, 0.5),
        axes=(1, 1, 1, 0, 0, 0),
        max_delta_pos=0.10,
    )
    arm = Z1ArmController(model, dt=0.002, admittance_params=adm_params)

    q_travel = np.array([0.0, 0.65, -0.85, -0.35, 0.0, 0.0], dtype=np.float64)
    data.qpos[arm.kin.arm_qpos_idx] = q_travel
    mujoco.mj_forward(model, data)
    arm.q_des = q_travel.copy()

    # Goal stand position in front of table
    goal_x = 1.38
    goal_y = 0.0
    arrived = False
    t_arrive = 999.0
    max_ee_fz = 0.0
    max_tilt_contact = 0.0
    min_tcp_z = 999.0
    fallen = False

    captured = []
    capture_times = [0.2, 2.2, 4.2, 6.5, 8.2]
    renderer = None
    cam = None
    if render_frames:
        try:
            renderer = mujoco.Renderer(model, height=360, width=480)
            cam = mujoco.MjvCamera()
            cam.distance = 1.8
            cam.azimuth = 125.0
            cam.elevation = -20.0
        except Exception:
            renderer = None

    total_s = 9.0
    steps = int(round(total_s / 0.002))
    for k in range(steps):
        t = k * 0.002
        r, p, yaw = quat_to_rpy(data.qpos[3:7])
        if data.qpos[2] < 0.16 or abs(r) > 1.0 or abs(p) > 1.0:
            fallen = True
            break

        # Phase A: Navigate to table -> Phase B: Stop -> Phase C: Admittance press
        dist_x = goal_x - float(data.qpos[0])
        if not arrived and dist_x < 0.08 and t > 1.0:
            arrived = True
            t_arrive = t

        if not arrived:
            if k % 10 == 0 and t >= 0.4:
                vx = float(np.clip(0.9 * dist_x, 0.25, 0.55))
                vy = float(np.clip(-0.8 * data.qpos[1], -0.25, 0.25))
                wz = float(np.clip(-1.2 * yaw, -0.5, 0.5))
                leg.update_50hz(data, (vx, vy, wz))
            leg.apply_500hz_pd(data, stand_override=(t < 0.4))
            arm.apply_joint_pd(data, q_travel, 0.0, grav_comp=True)
        else:
            dt_arr = t - t_arrive
            if dt_arr < 0.6:
                # Decelerate cleanly to stop
                if k % 10 == 0:
                    leg.update_50hz(data, (0.0, 0.0, 0.0))
                leg.apply_500hz_pd(data, stand_override=False)
                arm.apply_joint_pd(data, q_travel, 0.0, grav_comp=True)
            else:
                # Firm PD stand while manipulating
                leg.apply_500hz_pd(data, stand_override=True)
                s_manip = dt_arr - 0.6
                # Smoothly approach above target pad (1.85, 0, 0.66) then press down to z=0.46 (6cm below surface!)
                if s_manip < 1.5:
                    alpha = min(1.0, s_manip / 1.5)
                    tgt = np.array([data.qpos[0] + 0.35 + alpha * (1.85 - (data.qpos[0] + 0.35)), 0.0, 0.72 - 0.06 * alpha])
                else:
                    alpha = min(1.0, (s_manip - 1.5) / 2.0)
                    tgt = np.array([1.85, 0.0, 0.66 - 0.20 * alpha])  # 0.66 -> 0.46 (surface at 0.52!)
                tcp_pos, _ = arm.step_world_target(data, tgt, target_quat_wxyz=None, use_admittance=use_admittance, pos_only=True)
                from ros2_controller.z1_arm import contact_wrench_on_gripper
                fz = float(np.linalg.norm(contact_wrench_on_gripper(model, data)[:3]))
                max_ee_fz = max(max_ee_fz, fz)
                min_tcp_z = min(min_tcp_z, float(tcp_pos[2]))
                if s_manip >= 1.5:
                    max_tilt_contact = max(max_tilt_contact, abs(math.degrees(r)), abs(math.degrees(p)))

        mujoco.mj_step(model, data)

        if renderer is not None and capture_times and t >= capture_times[0]:
            capture_times.pop(0)
            cam.lookat[:] = [min(1.6, data.qpos[0] + 0.25), 0.0, 0.40]
            renderer.update_scene(data, camera=cam)
            captured.append(renderer.render().copy())

    if renderer is not None:
        renderer.close()
        if captured and use_admittance:
            from PIL import Image
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            strip = np.concatenate(captured, axis=1)
            Image.fromarray(strip).save(OUT_DIR / "go2_z1_plan_a_strip.png")

    return {
        "fallen": fallen,
        "arrived": arrived,
        "t_arrive": t_arrive if arrived else -1.0,
        "final_x": float(data.qpos[0]),
        "min_tcp_z": min_tcp_z,
        "max_ee_force_N": max_ee_fz,
        "max_tilt_contact_deg": max_tilt_contact,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", type=str, default=str(DEFAULT_NPZ))
    parser.add_argument("--vx", type=float, default=0.5)
    args = parser.parse_args()
    npz_path = Path(args.npz)
    print(f"Policy: {npz_path.name}")

    print("\n=== SCENARIO 1: WALK (vx=0.5 m/s, 6.0s) + EE STABILIZATION ===")
    r_lock = run_scenario_walk_stabilize(npz_path, stabilize=False, vx_cmd=args.vx)
    r_stab = run_scenario_walk_stabilize(npz_path, stabilize=True, vx_cmd=args.vx)
    print(
        f"  [Arm Locked    ] fallen={r_lock['fallen']} | dx={r_lock['dx']:.2f}m | vx={r_lock['mean_vx']:.2f}m/s | "
        f"base_z={r_lock['mean_base_z']:.3f}m (p2p={r_lock['base_z_p2p_mm']:.1f}mm) | "
        f"max_roll/pitch={r_lock['max_roll']:.1f}/{r_lock['max_pitch']:.1f}deg | "
        f"tcp_z_std={r_lock['tcp_z_std_mm']:.1f}mm (p2p={r_lock['tcp_z_p2p_mm']:.1f}mm) | tcp_y_std={r_lock['tcp_y_std_mm']:.1f}mm"
    )
    print(
        f"  [IK Stabilized ] fallen={r_stab['fallen']} | dx={r_stab['dx']:.2f}m | vx={r_stab['mean_vx']:.2f}m/s | "
        f"base_z={r_stab['mean_base_z']:.3f}m (p2p={r_stab['base_z_p2p_mm']:.1f}mm) | "
        f"max_roll/pitch={r_stab['max_roll']:.1f}/{r_stab['max_pitch']:.1f}deg | "
        f"tcp_z_std={r_stab['tcp_z_std_mm']:.1f}mm (p2p={r_stab['tcp_z_p2p_mm']:.1f}mm) | tcp_y_std={r_stab['tcp_y_std_mm']:.1f}mm"
    )

    print("\n=== SCENARIO 2: NAVIGATE -> STOP -> ADMITTANCE TABLETOP PRESS ===")
    r_adm = run_scenario_nav_admittance(npz_path, use_admittance=True, render_frames=True)
    r_stiff = run_scenario_nav_admittance(npz_path, use_admittance=False, render_frames=False)
    print(
        f"  [6D Admittance ] fallen={r_adm['fallen']} | arrived={r_adm['arrived']} (t={r_adm['t_arrive']:.2f}s, x={r_adm['final_x']:.2f}m) | "
        f"min_tcp_z={r_adm['min_tcp_z']:.3f}m | max_ee_force={r_adm['max_ee_force_N']:.1f}N | max_tilt={r_adm['max_tilt_contact_deg']:.2f}deg"
    )
    print(
        f"  [Stiff (No Adm)] fallen={r_stiff['fallen']} | arrived={r_stiff['arrived']} (t={r_stiff['t_arrive']:.2f}s, x={r_stiff['final_x']:.2f}m) | "
        f"min_tcp_z={r_stiff['min_tcp_z']:.3f}m | max_ee_force={r_stiff['max_ee_force_N']:.1f}N | max_tilt={r_stiff['max_tilt_contact_deg']:.2f}deg"
    )


if __name__ == "__main__":
    main()
