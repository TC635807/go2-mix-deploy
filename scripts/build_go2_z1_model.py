#!/usr/bin/env python3
"""Build self-contained Go2 + Unitree Z1 (with gripper) MJCF via MjSpec.

Keeps ``sim_env/models/go2`` completely untouched and generates
``sim_env/models/go2_z1/{go2_z1.xml, scene_flat.xml, assets/}`` with:
- Exact Go2 physics (mass, inertia, armature, damping, frictionloss, foot spheres)
- Official MuJoCo Menagerie Unitree Z1 + gripper attached to ``base_link``
- Unified ``<motor>`` torque actuators (12 Go2 + 7 Z1) + realistic Z1 armature=0.01
  so MuJoCo and Isaac Lab (IdealPDActuatorCfg) execute the exact same PD law.
- TCP site ``z1_tcp`` on ``z1_link06`` for IK / admittance control.
"""

from __future__ import annotations

import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco

DEPLOY_ROOT = Path("/home/tc63/mujoco/go2-mix-deploy")
GO2_DIR = DEPLOY_ROOT / "sim_env/models/go2"
Z1_DIR = DEPLOY_ROOT / "sim_env/models/unitree_z1"
OUT_DIR = DEPLOY_ROOT / "sim_env/models/go2_z1"

# Mounting pose of Z1 base (link00) on Go2 base_link (torso collision top is z=0.057m)
Z1_MOUNT_POS = [0.10, 0.0, 0.060]
Z1_MOUNT_QUAT = [1.0, 0.0, 0.0, 0.0]

# Torque limits from Unitree Z1 Menagerie (motor2=60 Nm, others=30 Nm)
Z1_TORQUE_LIMITS = {
    "z1_joint1": 30.0,
    "z1_joint2": 60.0,
    "z1_joint3": 30.0,
    "z1_joint4": 30.0,
    "z1_joint5": 30.0,
    "z1_joint6": 30.0,
    "z1_jointGripper": 30.0,
}

# Go2 stand pose in go2.xml joint order (FL, FR, RL, RR)
GO2_Q_HOME_XML = [0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5, -0.1, 1.0, -1.5]
# Z1 ready pose (compact, centered, zero self-collision)
Z1_Q_HOME = [0.0, 0.785, -0.785, -0.523, 0.0, 0.0, 0.0]


def copy_assets(out_assets: Path) -> None:
    out_assets.mkdir(parents=True, exist_ok=True)
    for src_dir in (GO2_DIR / "assets", Z1_DIR / "assets"):
        for f in src_dir.iterdir():
            if f.is_file():
                dst = out_assets / f.name
                if not dst.exists():
                    shutil.copy2(f, dst)


def build_go2_z1() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    copy_assets(OUT_DIR / "assets")

    go2_spec = mujoco.MjSpec.from_file(str(GO2_DIR / "go2.xml"))
    z1_spec = mujoco.MjSpec.from_file(str(Z1_DIR / "z1_gripper.xml"))

    # Remove keyframes from both specs before attaching (we add a unified home keyframe)
    for key in list(go2_spec.keys):
        go2_spec.delete(key)
    for key in list(z1_spec.keys):
        z1_spec.delete(key)

    # Remove Z1's affine <general> actuators; we add uniform <motor> actuators after attach
    for act in list(z1_spec.actuators):
        z1_spec.delete(act)

    # Set realistic reflected inertia (armature=0.01) on Z1 joints for MuJoCo/IsaacLab stability
    for jnt in z1_spec.joints:
        jnt.armature = 0.01

    # Add TCP site on Z1 link06 (midpoint between gripper pads)
    link06 = z1_spec.body("link06")
    if link06 is None:
        raise RuntimeError("Could not find link06 in z1_gripper.xml")
    link06.add_site(
        name="tcp",
        pos=[0.186, 0.0, -0.0125],
        size=[0.008, 0.008, 0.008],
        rgba=[1.0, 0.2, 0.2, 0.9],
    )

    # Attach Z1 onto Go2 base_link via a mounting frame
    base_body = go2_spec.body("base_link")
    if base_body is None:
        raise RuntimeError("Could not find base_link in go2.xml")
    mount_frame = base_body.add_frame(
        name="z1_mount",
        pos=Z1_MOUNT_POS,
        quat=Z1_MOUNT_QUAT,
    )
    go2_spec.attach(z1_spec, prefix="z1_", frame=mount_frame)

    # Add contact exclusion between Go2 torso and Z1 fixed base link00
    go2_spec.add_exclude(bodyname1="base_link", bodyname2="z1_link00")

    # Add uniform <motor> actuators for Z1 joints
    for jname, tau_lim in Z1_TORQUE_LIMITS.items():
        act = go2_spec.add_actuator(name=f"{jname}_motor")
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.target = jname
        act.ctrllimited = True
        act.ctrlrange = [-tau_lim, tau_lim]

    # Add unified home keyframe (7 root + 12 Go2 + 7 Z1 = 26 qpos, 19 ctrl)
    qpos_home = [0.0, 0.0, 0.32, 1.0, 0.0, 0.0, 0.0] + GO2_Q_HOME_XML + Z1_Q_HOME
    go2_spec.add_key(name="home", qpos=qpos_home, ctrl=[0.0] * 19)

    go2_spec.modelname = "go2_z1"
    go2_spec.compiler.meshdir = "assets"
    go2_spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    # Compile to verify validity before saving
    model = go2_spec.compile()
    xml_str = go2_spec.to_xml()

    # Clean up mesh file paths so they are relative to assets/
    root = ET.fromstring(xml_str)
    for mesh_el in root.findall(".//asset/mesh"):
        f = mesh_el.get("file", "")
        if f:
            mesh_el.set("file", os.path.basename(f))
    out_xml = OUT_DIR / "go2_z1.xml"
    ET.indent(root, space="  ")
    out_xml.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")

    # Create flat scene wrapper matching sim_env/models/go2/scene_flat.xml
    scene_xml = OUT_DIR / "scene_flat.xml"
    scene_xml.write_text(
        """<mujoco model="go2_z1 scene flat">
  <include file="go2_z1.xml"/>

  <statistic center="0 0 0.25" extent="1.0"/>

  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="-130" elevation="-20"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
      markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
  </asset>

  <worldbody>
    <light pos="0 0 2.0" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane"/>
  </worldbody>
</mujoco>
""",
        encoding="utf-8",
    )

    # Reload saved files from disk to verify self-contained loading
    m_reload = mujoco.MjModel.from_xml_path(str(scene_xml))
    print(f"Built {out_xml}")
    print(f"  nbody={m_reload.nbody}, njnt={m_reload.njnt}, nq={m_reload.nq}, nv={m_reload.nv}, nu={m_reload.nu}")
    print(f"  total_mass={float(m_reload.body_mass.sum()):.4f} kg")
    print(f"  joints={[m_reload.joint(i).name for i in range(1, m_reload.njnt)]}")
    return out_xml


if __name__ == "__main__":
    build_go2_z1()
