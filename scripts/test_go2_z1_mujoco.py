#!/usr/bin/env python3
"""Comprehensive MuJoCo collision, physics, and stability audit for Go2 + Unitree Z1."""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

SCENE_XML = Path("/home/tc63/mujoco/go2-mix-deploy/sim_env/models/go2_z1/scene_flat.xml")
OUT_IMG_DIR = Path("/home/tc63/mujoco/go2-mix-deploy/logs/go2_z1_audit")

GO2_Q_HOME = np.array([0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5, -0.1, 1.0, -1.5], dtype=float)
Z1_Q_HOME = np.array([0.0, 0.785, -0.785, -0.523, 0.0, 0.0, 0.0], dtype=float)

# PD gains for stand + arm hold
LEG_KP = np.full(12, 60.0)
LEG_KD = np.full(12, 5.0)
ARM_KP = np.array([80.0, 120.0, 80.0, 50.0, 40.0, 30.0, 30.0])
ARM_KD = np.array([4.0, 6.0, 4.0, 2.5, 2.0, 1.5, 1.5])


def quat_to_rpy(q: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = q
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr, cosr)
    sinp = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = math.asin(sinp)
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny, cosy)
    return roll, pitch, yaw


def inspect_contacts(model: mujoco.MjModel, data: mujoco.MjData, ignore_floor: bool = True):
    pairs = []
    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    for i in range(data.ncon):
        c = data.contact[i]
        if ignore_floor and (c.geom1 == floor_id or c.geom2 == floor_id):
            continue
        b1 = model.body(model.geom_bodyid[c.geom1]).name
        b2 = model.body(model.geom_bodyid[c.geom2]).name
        g1 = model.geom(c.geom1).name or f"geom{c.geom1}"
        g2 = model.geom(c.geom2).name or f"geom{c.geom2}"
        pairs.append((b1, g1, b2, g2, float(c.dist)))
    return pairs


def build_act_map(model: mujoco.MjModel):
    """Map actuator index -> (qpos_adr, dof_adr, kp, kd, tau_lim)."""
    jnt_kp = {}
    jnt_kd = {}
    leg_names = [
        "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
        "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
        "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
        "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    ]
    arm_names = [
        "z1_joint1", "z1_joint2", "z1_joint3", "z1_joint4",
        "z1_joint5", "z1_joint6", "z1_jointGripper",
    ]
    for n, kp, kd in zip(leg_names, LEG_KP, LEG_KD):
        jnt_kp[n], jnt_kd[n] = kp, kd
    for n, kp, kd in zip(arm_names, ARM_KP, ARM_KD):
        jnt_kp[n], jnt_kd[n] = kp, kd

    info = []
    for a in range(model.nu):
        jid = int(model.actuator_trnid[a, 0])
        jname = model.joint(jid).name
        qadr = int(model.jnt_qposadr[jid])
        dadr = int(model.jnt_dofadr[jid])
        lo, hi = model.actuator_ctrlrange[a]
        info.append((a, jname, qadr, dadr, jnt_kp[jname], jnt_kd[jname], float(lo), float(hi)))
    return info


def apply_pd(data: mujoco.MjData, act_info, q_des_by_qadr: dict[int, float]):
    for a, _jname, qadr, dadr, kp, kd, lo, hi in act_info:
        tau = kp * (q_des_by_qadr[qadr] - data.qpos[qadr]) - kd * data.qvel[dadr]
        data.ctrl[a] = float(np.clip(tau, lo, hi))


def main():
    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    data = mujoco.MjData(model)
    act_info = build_act_map(model)

    print("=== 1. STATIC SELF-COLLISION AUDIT (5 ARM POSES) ===")
    test_poses = {
        "home":          np.array([0.0,  0.785, -0.785, -0.523, 0.0, 0.0, 0.0]),
        "folded":        np.array([0.0,  0.30,  -0.60,  -0.30,  0.0, 0.0, 0.0]),
        "forward_reach": np.array([0.0,  1.40,  -1.10,  -0.30,  0.0, 0.0, -0.5]),
        "yaw_left_90":   np.array([1.57, 1.00,  -1.00,  -0.40,  0.0, 0.0, 0.0]),
        "yaw_right_90":  np.array([-1.57, 1.00, -1.00,  -0.40,  0.0, 0.0, 0.0]),
    }
    for name, q_arm in test_poses.items():
        mujoco.mj_resetData(model, data)
        data.qpos[:7] = [0.0, 0.0, 0.35, 1.0, 0.0, 0.0, 0.0]
        data.qpos[7:19] = GO2_Q_HOME
        data.qpos[19:26] = q_arm
        mujoco.mj_forward(model, data)
        self_cons = inspect_contacts(model, data, ignore_floor=True)
        tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "z1_tcp")
        tcp_pos = data.site_xpos[tcp_id]
        print(f"  [{name:14s}] self_contacts={len(self_cons)}, tcp=({tcp_pos[0]:+.3f}, {tcp_pos[1]:+.3f}, {tcp_pos[2]:+.3f})")
        for c in self_cons:
            print(f"      COLLISION: {c[0]}:{c[1]} <-> {c[2]}:{c[3]} (dist={c[4]:.4f}m)")

    print("\n=== 2. STATIC STAND SETTLING TEST (dt=0.002 vs dt=0.005, 3.0s) ===")
    for dt in (0.002, 0.005):
        model.opt.timestep = dt
        mujoco.mj_resetDataKeyframe(model, data, 0)
        q_des = {7 + i: float(GO2_Q_HOME[i]) for i in range(12)}
        for i in range(7):
            q_des[19 + i] = float(Z1_Q_HOME[i])

        steps = int(round(3.0 / dt))
        max_self_con = 0
        nan_flag = False
        for _ in range(steps):
            apply_pd(data, act_info, q_des)
            mujoco.mj_step(model, data)
            if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
                nan_flag = True
                break
            sc = inspect_contacts(model, data, ignore_floor=True)
            max_self_con = max(max_self_con, len(sc))

        r, p, y = quat_to_rpy(data.qpos[3:7])
        arm_err = np.max(np.abs(data.qpos[19:26] - Z1_Q_HOME))
        leg_err = np.max(np.abs(data.qpos[7:19] - GO2_Q_HOME))
        com = data.subtree_com[1]
        print(
            f"  dt={dt:.3f}s | nan={nan_flag} | base_z={data.qpos[2]:.4f}m | "
            f"roll={math.degrees(r):+.2f}deg pitch={math.degrees(p):+.2f}deg | "
            f"com=({com[0]:+.3f},{com[1]:+.3f},{com[2]:+.3f}) | "
            f"leg_err={leg_err:.3f}rad arm_err={arm_err:.3f}rad | self_con={max_self_con}"
        )

    print("\n=== 3. DYNAMIC ARM SWEEP ON STANDING GO2 (dt=0.002, 4.0s) ===")
    model.opt.timestep = 0.002
    mujoco.mj_resetDataKeyframe(model, data, 0)
    max_roll, max_pitch, max_self = 0.0, 0.0, 0
    min_z = 999.0
    max_arm_tau = 0.0
    max_leg_tau = 0.0
    steps = int(round(4.0 / 0.002))
    for k in range(steps):
        t = k * 0.002
        q_arm = Z1_Q_HOME.copy()
        if t > 0.5:
            s = math.sin(2.0 * math.pi * 0.4 * (t - 0.5))
            q_arm[0] = 0.8 * s
            q_arm[1] = 0.785 + 0.45 * s
            q_arm[2] = -0.785 - 0.35 * s
            q_arm[3] = -0.523 + 0.30 * s
        q_des = {7 + i: float(GO2_Q_HOME[i]) for i in range(12)}
        for i in range(7):
            q_des[19 + i] = float(q_arm[i])
        apply_pd(data, act_info, q_des)
        mujoco.mj_step(model, data)
        r, p, _ = quat_to_rpy(data.qpos[3:7])
        max_roll = max(max_roll, abs(math.degrees(r)))
        max_pitch = max(max_pitch, abs(math.degrees(p)))
        min_z = min(min_z, float(data.qpos[2]))
        max_leg_tau = max(max_leg_tau, float(np.max(np.abs(data.ctrl[:12]))))
        max_arm_tau = max(max_arm_tau, float(np.max(np.abs(data.ctrl[12:]))))
        max_self = max(max_self, len(inspect_contacts(model, data, ignore_floor=True)))

    print(
        f"  4s sweep | min_z={min_z:.4f}m | max_|roll|={max_roll:.2f}deg | "
        f"max_|pitch|={max_pitch:.2f}deg | max_leg_tau={max_leg_tau:.2f}Nm | "
        f"max_arm_tau={max_arm_tau:.2f}Nm | self_con={max_self}"
    )

    # Render visual + collision inspection frames if offscreen rendering works
    try:
        OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)
        from PIL import Image

        renderer = mujoco.Renderer(model, height=480, width=640)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.05, 0.0, 0.35]
        cam.distance = 1.4
        cam.azimuth = 135.0
        cam.elevation = -18.0

        renderer.update_scene(data, camera=cam)
        Image.fromarray(renderer.render()).save(OUT_IMG_DIR / "go2_z1_visual.png")

        opt = mujoco.MjvOption()
        opt.geomgroup[2] = 0  # hide visual
        opt.geomgroup[3] = 1  # show collision
        renderer.update_scene(data, camera=cam, scene_option=opt)
        Image.fromarray(renderer.render()).save(OUT_IMG_DIR / "go2_z1_collision.png")
        renderer.close()
        print(f"\nRendered inspection images to {OUT_IMG_DIR}")
    except Exception as e:
        print(f"\nSkipping render (headless GL unavailable): {e}")


if __name__ == "__main__":
    main()
