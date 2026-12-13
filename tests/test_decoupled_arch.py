"""Tests for decoupled BeliefStore, ModeGuard, SustainedForceMonitor, and exact OBB docking clearance."""

from __future__ import annotations

import os
import sys
import unittest
import numpy as np
import mujoco

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from embodied_arch.belief_store import BeliefStore
from embodied_arch.mode_guard import (
    BumplessCartesianSegment,
    ModeGuard,
    SustainedForceMonitor,
)
from embodied_arch.perception_map import ElevationESDFMap, SemanticSceneGraph
from embodied_arch.robot_spec import Go2Z1Spec, RobotPose
from embodied_arch.se2_planner import SE2MotionPlanner

FLAT_SCENE = os.path.join(ROOT, "sim_env", "models", "go2_z1", "scene_flat.xml")


class TestDecoupledArchitecture(unittest.TestCase):
    def test_belief_store_inverse_variance_fusion(self):
        sg = SemanticSceneGraph()
        store = BeliefStore(scene_graph=sg)

        # Far-range coarse VLM observation (std = 0.08 m)
        store.update_target("red_parcel", np.array([1.50, 0.20, 0.33]), pos_std_m=0.08, sim_time=1.0, source="vlm_far")
        # Close-up eye-in-hand RGB-D observation (std = 0.008 m) shifted by 4 cm
        b = store.update_target("red_parcel", np.array([1.54, 0.22, 0.335]), pos_std_m=0.008, sim_time=5.0, source="rgbd_closeup")

        # Sharp close-up measurement must cleanly dominate the coarse far estimate (>98% weight)
        self.assertAlmostEqual(float(b.pos_map[0]), 1.54, places=3)
        self.assertAlmostEqual(float(b.pos_map[1]), 0.22, places=3)
        self.assertLessEqual(b.pos_std_m, 0.01)

        # Synced SceneGraph node must match fused belief
        node = sg.query("red_parcel")
        self.assertIsNotNone(node)
        self.assertAlmostEqual(float(node.pos_3d[0]), 1.54, places=3)

    def test_mode_guard_and_sustained_force_monitor(self):
        q_empty = np.array([0.0, 0.85, -0.85, 0.25, 0.0, 0.0])
        q_carry = np.array([0.0, 1.05, -2.00, 0.95, 0.0, 1.57])
        guard = ModeGuard(q_empty, q_carry, safe_joint_tol_rad=0.50)

        self.assertTrue(guard.is_arm_in_safe_envelope(q_empty, holding_object=False))
        # Extended arm must be rejected for RL walking
        q_extended = np.array([0.0, 1.80, -0.20, 0.10, 0.0, 0.0])
        self.assertFalse(guard.is_arm_in_safe_envelope(q_extended, holding_object=False))

        # SustainedForceMonitor rejects 1-frame spike but catches 40 ms sustained contact
        mon = SustainedForceMonitor(dt=0.002, sustain_s=0.04, hard_spike_mult=1.85)
        trig, _ = mon.update(42.0, limit_n=36.0)
        self.assertFalse(trig, "Single-frame 42N spike should be filtered")
        for _ in range(5):
            mon.update(2.0, limit_n=36.0)

        triggered = False
        for _ in range(25):  # 50 ms sustained > 40 ms
            trig, _ = mon.update(40.0, limit_n=36.0)
            if trig:
                triggered = True
                break
        self.assertTrue(triggered, "Sustained 40N force over 40ms must trigger collision")

        # Bumpless segment starts strictly at measured start pose
        p0 = np.array([0.41, -0.02, 0.38])
        p1 = np.array([0.55, 0.01, 0.34])
        seg = BumplessCartesianSegment(p0, p1, np.array([1.0, 0.0, 0.0, 0.0]), duration_s=0.2, dt=0.01)
        first = seg.next_ref()
        self.assertLess(float(np.linalg.norm(first - p0)), 0.005)

    def test_exact_docking_clearance_eliminates_grid_bloat(self):
        model = mujoco.MjModel.from_xml_path(FLAT_SCENE)
        spec = Go2Z1Spec()
        emap = ElevationESDFMap(model, spec=spec)
        emap.reset(RobotPose(x=0.0, y=0.0, z=0.33, roll=0.0, pitch=0.0, yaw=0.0))

        # Simulate a table edge at x = 0.40 m (chassis nose is at x = 0.35 m -> true physical gap = 0.05 m!)
        table_pts = np.array([[0.40, y] for y in np.linspace(-0.25, 0.25, 11)], dtype=np.float64)
        emap._recent_obs_ring.append(table_pts)
        emap._recent_obs_pts_map = table_pts.copy()

        clr_exact = emap.exact_docking_clearance(0.0, 0.0, 0.0)
        self.assertAlmostEqual(clr_exact, 0.05, delta=0.005)

        # Collision when nose overlaps x = 0.40 m (robot at x = 0.08 -> nose at 0.43 -> -0.03 m)
        clr_hit = emap.exact_docking_clearance(0.08, 0.0, 0.0)
        self.assertLess(clr_hit, 0.0)

        # SE2MotionPlanner in docking_mode accepts pose at 0.03 m clearance without repelling
        planner = SE2MotionPlanner(spec=spec)
        ap = planner.generate_approach_pose(
            emap,
            target_pos_3d=np.array([0.62, 0.0, 0.33]),
            target_normal_3d=np.array([-1.0, 0.0, 0.0]),
            robot_pose=RobotPose(x=-0.3, y=0.0, z=0.33, roll=0.0, pitch=0.0, yaw=0.0),
            docking_mode=True,
        )
        self.assertIsNotNone(ap)
        dist_to_target = float(np.hypot(ap[0] - 0.62, ap[1] - 0.0))
        self.assertLessEqual(dist_to_target, 0.70, f"Docking mode should place robot comfortably close, got {dist_to_target:.2f}m")


if __name__ == "__main__":
    unittest.main()
