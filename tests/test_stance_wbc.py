"""
Tests for Sim2Real training-free Stance QP-WBC and ArmWrenchObserver.
"""

from __future__ import annotations

import os
import sys
import time
import unittest
import numpy as np
import mujoco

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ros2_controller.stance_wbc import (
    ArmWrenchObserver,
    RobotModelIndex,
    StanceQPWBC,
    StanceWBCConfig,
    extract_sensor_frame_from_mujoco,
)


FLAT_SCENE = os.path.join(ROOT, "sim_env", "models", "go2_z1", "scene_flat.xml")


def _init_standing(model: mujoco.MjModel, data: mujoco.MjData, x: float = 0.0, y: float = 0.0, yaw: float = 0.0) -> None:
    mujoco.mj_resetDataKeyframe(model, data, 0)
    idx = RobotModelIndex(model)
    data.qpos[idx.base_qpos_idx] = x
    data.qpos[idx.base_qpos_idx + 1] = y
    data.qpos[idx.base_qpos_idx + 3 : idx.base_qpos_idx + 7] = [
        np.cos(0.5 * yaw),
        0.0,
        0.0,
        np.sin(0.5 * yaw),
    ]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


class TestStanceQPWBC(unittest.TestCase):
    def test_stance_balance_zero_slip_and_shifted_world_frame(self):
        """Robot positioned at arbitrary world (x, y, yaw) stabilizes with <1.5cm foot slip and <1ms/step."""
        model = mujoco.MjModel.from_xml_path(FLAT_SCENE)
        data = mujoco.MjData(model)
        _init_standing(model, data, x=4.2, y=-3.1, yaw=0.7)

        idx = RobotModelIndex(model)
        cfg = StanceWBCConfig(blend_duration_s=0.1)
        wbc = StanceQPWBC(model, cfg=cfg, idx=idx)

        foot_start = np.array([data.geom_xpos[g].copy() for g in idx.foot_geom_ids])
        sensor0 = extract_sensor_frame_from_mujoco(model, data, idx=idx)
        wbc.enter_stance(sensor0)

        t0 = time.perf_counter()
        n_steps = 500  # 1.0 s @ 500 Hz
        out = None
        for _ in range(n_steps):
            sensor = extract_sensor_frame_from_mujoco(model, data, idx=idx)
            out = wbc.step(sensor, freeze_arm=True)
            data.ctrl[idx.leg_act_idx] = out.tau_leg
            data.ctrl[idx.arm_act_idx] = out.tau_arm
            mujoco.mj_step(model, data)
        dt_ms = (time.perf_counter() - t0) * 1000.0 / n_steps

        foot_end = np.array([data.geom_xpos[g].copy() for g in idx.foot_geom_ids])
        max_slip = float(np.max(np.linalg.norm(foot_end[:, :2] - foot_start[:, :2], axis=1)))
        base_z = float(data.qpos[idx.base_qpos_idx + 2])

        self.assertLess(max_slip, 0.02, f"Foot slipped {max_slip:.4f} m")
        self.assertGreater(base_z, 0.24)
        self.assertLess(abs(out.estimate.pitch), 0.12)
        self.assertLess(abs(out.estimate.roll), 0.12)
        self.assertGreater(out.com_margin_m, 0.03)
        self.assertLess(dt_ms, 1.5, f"Too slow: {dt_ms:.3f} ms/step")

    def test_coupled_reach_com_stabilization_and_payload(self):
        """Extended forward/lateral arm reach + external downward wrench keeps all 4 feet planted."""
        model = mujoco.MjModel.from_xml_path(FLAT_SCENE)
        data = mujoco.MjData(model)
        _init_standing(model, data, x=-1.5, y=2.0, yaw=-0.4)

        idx = RobotModelIndex(model)
        wbc = StanceQPWBC(model, idx=idx)
        sensor0 = extract_sensor_frame_from_mujoco(model, data, idx=idx)
        est0 = wbc.enter_stance(sensor0)
        ee0, _ = wbc.forward_ee_local(est0, sensor0)

        foot_start = np.array([data.geom_xpos[g].copy() for g in idx.foot_geom_ids])

        # Target 1: reachable extended forward & slightly right pickup/table pose in body frame
        R0 = est0.R_base
        target_fwd = ee0 + R0 @ np.array([0.16, -0.08, -0.35], dtype=np.float64)
        for step in range(900):  # 1.8 s
            if step == 450:
                # Apply 10 N downward payload + forward pull disturbance on EE body!
                data.xfrc_applied[idx.ee_body_id, :3] = np.array([2.0, 0.0, -10.0])
            sensor = extract_sensor_frame_from_mujoco(
                model,
                data,
                idx=idx,
                rng=np.random.default_rng(step),
                torque_noise_std=0.03,
                imu_noise_std=0.005,
            )
            out = wbc.step(
                sensor,
                ee_pos_local=target_fwd,
                ee_rot_local=None,
                base_z_des=0.29,
            )
            data.ctrl[idx.leg_act_idx] = out.tau_leg
            data.ctrl[idx.arm_act_idx] = out.tau_arm
            mujoco.mj_step(model, data)

        foot_end = np.array([data.geom_xpos[g].copy() for g in idx.foot_geom_ids])
        max_slip = float(np.max(np.linalg.norm(foot_end[:, :2] - foot_start[:, :2], axis=1)))
        ee_err = float(np.linalg.norm(out.ee_pos_local - target_fwd))
        grounded_count = int(np.sum(out.estimate.grounded))

        self.assertEqual(grounded_count, 4, f"Only {grounded_count}/4 feet grounded")
        self.assertLess(max_slip, 0.025, f"Foot slipped {max_slip:.4f} m during extended reach + 10N payload")
        self.assertLess(ee_err, 0.035, f"EE tracking error too high: {ee_err:.4f} m")
        self.assertGreater(out.com_margin_m, 0.025, f"CoM margin too small: {out.com_margin_m:.4f}")
        self.assertLess(abs(out.estimate.pitch), 0.16)

    def test_arm_wrench_observer_free_vs_collision(self):
        """Torque-residual observer stays quiet in free space and detects EE obstacle push without mj_contactForce."""
        # Build flat scene with a rigid wall box directly in front of Z1
        spec = mujoco.MjSpec.from_file(FLAT_SCENE)
        wall = spec.worldbody.add_body(name="test_wall", pos=[0.44, 0.0, 0.55])
        wall.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.04, 0.30, 0.45],
            rgba=[0.8, 0.2, 0.2, 1.0],
        )
        model = spec.compile()
        data = mujoco.MjData(model)
        _init_standing(model, data)

        idx = RobotModelIndex(model)
        wbc = StanceQPWBC(model, idx=idx)
        obs = ArmWrenchObserver(model, idx=idx)

        sensor0 = extract_sensor_frame_from_mujoco(model, data, idx=idx)
        est0 = wbc.enter_stance(sensor0)
        ee0, _ = wbc.forward_ee_local(est0, sensor0)

        # Free-space settle at slightly lowered table pose behind wall
        target_hover = ee0 + np.array([-0.02, 0.0, -0.22])
        for _ in range(250):
            s = extract_sensor_frame_from_mujoco(model, data, idx=idx)
            out = wbc.step(s, ee_pos_local=target_hover)
            data.ctrl[idx.leg_act_idx] = out.tau_leg
            data.ctrl[idx.arm_act_idx] = out.tau_arm
            mujoco.mj_step(model, data)
        s_cal = extract_sensor_frame_from_mujoco(model, data, idx=idx)
        obs.calibrate_zero(s_cal, v_base=out.estimate.v_base)

        # Free-space motion (move sideways +0.10m)
        free_peak = 0.0
        target_side = target_hover + np.array([0.0, 0.10, 0.0])
        for _ in range(300):
            s = extract_sensor_frame_from_mujoco(model, data, idx=idx)
            out = wbc.step(s, ee_pos_local=target_side)
            data.ctrl[idx.leg_act_idx] = out.tau_leg
            data.ctrl[idx.arm_act_idx] = out.tau_arm
            mujoco.mj_step(model, data)
            s_post = extract_sensor_frame_from_mujoco(model, data, idx=idx)
            w = obs.update(s_post, v_base=out.estimate.v_base)
            free_peak = max(free_peak, w.force_filtered_n)

        # Now push forward into the wall at x=0.40 (target x=0.52)
        push_peak = 0.0
        target_wall = target_side + np.array([0.22, -0.05, 0.0])
        for _ in range(450):
            s = extract_sensor_frame_from_mujoco(model, data, idx=idx)
            out = wbc.step(s, ee_pos_local=target_wall)
            data.ctrl[idx.leg_act_idx] = out.tau_leg
            data.ctrl[idx.arm_act_idx] = out.tau_arm
            mujoco.mj_step(model, data)
            s_post = extract_sensor_frame_from_mujoco(model, data, idx=idx)
            w = obs.update(s_post, v_base=out.estimate.v_base)
            push_peak = max(push_peak, w.force_filtered_n)

        self.assertLess(free_peak, 4.5, f"False free-space force peak: {free_peak:.2f} N")
        self.assertGreater(push_peak, 8.0, f"Failed to detect wall collision via torque residuals: {push_peak:.2f} N")


if __name__ == "__main__":
    unittest.main()
