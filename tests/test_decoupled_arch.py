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

    def test_proprioceptive_grasp_scaling_and_drop_guard(self):
        from pathlib import Path
        from embodied_arch.behavior_tree import BTRunner, Blackboard, Status
        from embodied_arch.runtime import EmbodiedRobotRuntime, Q_ARM_CARRY
        from embodied_arch.vlm_planner import PlannedStep, compile_step_to_bt

        # Carry pose must keep wrist roll = 0 so fixed lower jaw cradles gravity without hardware changes
        self.assertAlmostEqual(float(Q_ARM_CARRY[5]), 0.0, places=5)

        model = mujoco.MjModel.from_xml_path(FLAT_SCENE)
        npz_path = Path(ROOT) / "ros2_controller" / "policies" / "go2_expert_z1_armstance_v3.npz"
        rt = EmbodiedRobotRuntime(model, npz_path=npz_path)
        try:
            rt.reset()
            # Light parcel (0.35 kg) -> strong baseline clamp (~26.5 Nm), mild yaw cap
            rt.register_confirmed_grasp(q_grip=-0.95, est_mass_kg=0.35)
            self.assertGreaterEqual(rt.clamp_torque_nm, 26.0)
            vx_l, _, wz_l = rt._scale_cmd_for_payload((0.40, 0.0, 0.70))
            self.assertAlmostEqual(vx_l, 0.40, places=3)
            self.assertLessEqual(abs(wz_l), 0.50 + 1e-6)

            # Heavy parcel (0.85 kg) -> boosts clamp torque toward hardware limit & damps transit speed
            rt.register_confirmed_grasp(q_grip=-1.05, est_mass_kg=0.85)
            self.assertGreaterEqual(rt.clamp_torque_nm, 29.0)
            vx_h, _, wz_h = rt._scale_cmd_for_payload((0.40, 0.0, 0.70))
            self.assertLess(vx_h, 0.35)
            self.assertLessEqual(abs(wz_h), 0.45 + 1e-6)

            # Slip warning further damps velocity
            rt._slip_warning_active = True
            vx_s, _, wz_s = rt._scale_cmd_for_payload((0.40, 0.0, 0.70))
            self.assertLess(vx_s, 0.25)
            self.assertLessEqual(abs(wz_s), 0.35 + 1e-6)

            # Transit drop flag immediately preempts find_and_place BT on tick 1
            rt.clear_grasp_state(dropped=True)
            step = PlannedStep(op="find_and_place", label="green_tray", prompt="green tray", mode="surface")
            bt = compile_step_to_bt(rt, step, step_idx=1)
            bb = Blackboard(sim_time_fn=lambda: rt.sim_time)
            res = BTRunner(bt, bb).run_until_done(max_ticks=5, timeout_s=2.0)
            self.assertEqual(res.status, Status.FAILURE)
            self.assertEqual(res.failure_code, "OBJECT_DROPPED")

            # open_door compiles to guarded non-blocking ReactivePushDoorNode
            door_step = PlannedStep(op="open_door", label="yellow_door", prompt="yellow door", mode="door")
            door_bt = compile_step_to_bt(rt, door_step, step_idx=0)
            self.assertIn("Guarded_", door_bt.name)
        finally:
            rt.close()

    def test_dynamic_belief_carving_lifecycle_pgo_and_overhang(self) -> None:
        import math
        from pathlib import Path

        from embodied_arch.belief_store import BeliefStore, ObjectLifecycle
        from embodied_arch.manipulation_skills import (
            Object3DEstimate,
            ObjectGeometryEstimator,
            generate_grasp_candidates,
        )
        from embodied_arch.perception_map import ElevationESDFMap, SemanticSceneGraph
        from embodied_arch.robot_spec import Go2Z1Spec, RobotPose
        from embodied_arch.vlm_planner import PlannedStep, VLMTaskPlanner
        from locomanip.perception import OnboardRGBDPerception
        from ros2_controller.z1_arm import Z1ArmController

        # Build a clean scene with a thin-legged tall table (z=0.56m) + cluttered tabletop
        spec = mujoco.MjSpec.from_file(str(Path(ROOT) / "sim_env/models/go2_z1/scene_flat.xml"))
        spec.visual.global_.offwidth = 640
        spec.visual.global_.offheight = 480
        base_body = spec.body("base_link")
        base_body.add_camera(
            name="head_cam",
            pos=[0.30, 0.0, 0.09],
            xyaxes=[0.0, -1.0, 0.0, 0.15, 0.0, 0.988],
            fovy=74.0,
        )
        # Tall thin-legged table at x=1.20 (top at z=0.56 m, missed by horizontal 0.30 m LiDAR!)
        tb = spec.worldbody.add_body(name="tall_table", pos=[1.20, 0.0, 0.56])
        tb.add_geom(name="tall_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.22, 0.30, 0.02], rgba=[0.7, 0.65, 0.6, 1.0])
        # Two closely packed boxes on a low counter off to the left/right at x=1.15 for clustering test
        b_g = spec.worldbody.add_body(name="green_obj", pos=[1.15, -0.06, 0.63])
        b_g.add_geom(name="green_g", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.03, 0.03, 0.05], rgba=[0.12, 0.82, 0.22, 1.0])
        b_r = spec.worldbody.add_body(name="red_obj", pos=[1.15, 0.06, 0.63])
        b_r.add_geom(name="red_g", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.03, 0.03, 0.05], rgba=[0.88, 0.16, 0.14, 1.0])

        model = spec.compile()
        data = mujoco.MjData(model)
        data.qpos[2] = 0.30
        mujoco.mj_forward(model, data)

        sg = SemanticSceneGraph()
        bs = BeliefStore(scene_graph=sg)
        emap = ElevationESDFMap(model, spec=Go2Z1Spec())
        emap.reset(RobotPose(0.0, 0.0, 0.30, 0.0, 0.0, 0.0))
        emap.on_pgo_correction = bs.apply_pose_graph_correction

        # 1. Lifecycle: held -> dropped evicts old table node & records drop hint
        bs.update_target("red_parcel", np.array([-1.8, 0.15, 0.33]), sim_time=10.0)
        self.assertIsNotNone(bs.get_target("red_parcel"))
        bs.mark_held("red_parcel")
        self.assertIsNone(bs.get_target("red_parcel"))
        self.assertEqual(bs.targets["red_parcel"].lifecycle, ObjectLifecycle.HELD_BY_ROBOT)
        bs.mark_dropped("red_parcel", drop_pos_map=np.array([-0.70, 0.02, 0.04]))
        self.assertIsNone(bs.get_target("red_parcel"))
        self.assertIsNone(sg.query("red_parcel"))
        self.assertIsNotNone(bs.get_drop_hint("red_parcel"))

        # Offline replanner handles OBJECT_DROPPED by prepending pick + invalidating stale node
        planner = VLMTaskPlanner(enable_online_vlm=False)
        dec = planner.replan_on_failure(
            instruction="Pick up the red parcel and place it on the green tray.",
            remaining_steps=[PlannedStep("find_and_place", "green_tray", "green tray", mode="surface")],
            failed_step=PlannedStep("find_and_place", "green_tray", "green tray", mode="surface"),
            failure_code="OBJECT_DROPPED",
            failure_reason="slipped",
            rgb_image=None,
        )
        self.assertEqual(dec.steps[0].op, "find_and_pick")
        self.assertEqual(dec.invalidate_label, "red_parcel")

        # 2. PGO synchronization keeps BeliefStore aligned with SceneGraph
        bs.update_target("tray", np.array([2.0, 0.0, 0.27]), sim_time=12.0, mode="surface")
        bs.apply_pose_graph_correction([np.array([1.5, 0.0, 0.0])], [np.array([1.7, 0.2, 0.0])])
        np.testing.assert_allclose(bs.targets["tray"].pos_map[:2], np.array([2.2, 0.2]), atol=1e-5)

        # 3. Depth-frustum negative carving + RGB-D overhang layer + cluttered color refinement
        perc = OnboardRGBDPerception(model, width=320, height=240)
        try:
            rgb, depth = perc.capture(data, "head_cam")
            # Insert a phantom object at x=0.80, y=0.0, z=0.30 (empty air in front of the tall table!)
            bs.update_target("phantom_box", np.array([0.80, 0.0, 0.30]), extents=np.array([0.03, 0.03, 0.04]), sim_time=15.0)
            carved_all = []
            for k in range(3):
                carved_all.extend(bs.carve_from_depth_frustum(model, data, "head_cam", depth, emap, sim_time=15.0 + k))
            self.assertIn("phantom_box", carved_all)
            self.assertIsNone(bs.get_target("phantom_box"))

            # Tall table overhang fused into ElevationESDFMap
            for _ in range(3):
                emap.fuse_rgbd_depth(data, "head_cam", depth, RobotPose(0.0, 0.0, 0.30, 0.0, 0.0, 0.0), stride=4)
            ov_z = emap.query_overhang_z(1.20, 0.0, radius_m=0.16)
            self.assertFalse(math.isnan(ov_z))
            self.assertGreater(ov_z, 0.50)
            # Trying to park chassis right under tall table edge must report collision (negative clearance)
            self.assertLess(emap.exact_docking_clearance(0.95, 0.0, 0.0), 0.02)

            # Cluttered tabletop color-gated Euclidean clustering isolates green_obj (y=-0.06) from red_obj (y=+0.06)
            geom = ObjectGeometryEstimator(perc)
            ref = geom.refine_from_closeup_depth(
                data,
                "head_cam",
                depth,
                prior_centroid_odom=np.array([1.15, -0.02, 0.63]),
                prior_support_z=0.58,
                search_radius_xy_m=0.18,
                rgb=rgb,
                expected_color_rgb=np.array([0.12, 0.82, 0.22]),
            )
            self.assertTrue(ref.valid, f"expected valid cluster, got {ref.reason}")
            self.assertLess(float(ref.centroid_3d[1]), -0.02, f"should lock onto green (-0.06), got y={ref.centroid_3d[1]:.3f}")
        finally:
            perc.close()

        # 4. Floor object (support_z=0.0) prefers steep top-down grasp over flat floor-scraping sweep
        arm = Z1ArmController(model, dt=0.002)
        floor_est = Object3DEstimate(
            valid=True,
            centroid_3d=np.array([0.55, 0.0, 0.055]),
            surface_pt_3d=np.array([0.52, 0.0, 0.055]),
            surface_normal=np.array([-1.0, 0.0, 0.0]),
            extents_3d=np.array([0.032, 0.032, 0.055]),
            support_z=0.0,
            point_count=200,
        )
        cands = generate_grasp_candidates(
            floor_est,
            Go2Z1Spec(),
            arm,
            data.qpos,
            pose_map=RobotPose(0.0, 0.0, 0.30, 0.0, 0.0, 0.0),
        )
        self.assertGreater(len(cands), 0)
        self.assertGreaterEqual(cands[0].pitch_down_rad, math.pi / 4.0)

    def test_three_layer_world_map_visual_nbv_reverify_and_ramp(self) -> None:
        """Verify VisualMemoryMap (visibility, NBV, persistent frontiers, PGO), NEEDS_REVERIFY, and ramp traversability."""
        import math
        from pathlib import Path
        import mujoco
        from embodied_arch.belief_store import ObjectLifecycle
        from embodied_arch.perception_map import ElevationESDFMap
        from embodied_arch.robot_spec import RobotPose
        from embodied_arch.visual_map import VisualMemoryMap
        from locomanip.perception import OnboardRGBDPerception

        # 1. BeliefStore NEEDS_REVERIFY preserves last_known_pos while hard mark_stale clears it
        sg = SemanticSceneGraph()
        store = BeliefStore(scene_graph=sg)
        store.update_target("green_tape", np.array([1.30, -0.28, 0.035]), pos_std_m=0.02, sim_time=1.0)
        store.mark_needs_reverify("green_tape")
        self.assertIsNone(store.get_target("green_tape"))
        self.assertEqual(store.targets["green_tape"].lifecycle, ObjectLifecycle.NEEDS_REVERIFY)
        lk = store.get_last_known_pos("green_tape")
        self.assertIsNotNone(lk)
        self.assertAlmostEqual(float(lk[0]), 1.30, places=3)
        store.mark_stale("green_tape")
        self.assertIsNone(store.get_last_known_pos("green_tape"))

        # 2. Build a MuJoCo scene with a 7-deg ramp (+X) AND a vertical wall (-X)
        flat_xml = Path(ROOT) / "sim_env/models/go2_z1/scene_flat.xml"
        spec = mujoco.MjSpec.from_file(str(flat_xml))
        spec.visual.global_.offwidth = 640
        spec.visual.global_.offheight = 480
        base_b = spec.body("base_link")
        base_b.add_camera(name="head_cam", pos=[0.30, 0.0, 0.09], xyaxes=[0, -1, 0, 0.2, 0, 0.98], fovy=74.0)
        # 7-deg walkable ramp rising from z=0 to z=0.17m over x in [1.2, 2.6]
        angle = math.atan2(0.17, 1.40)
        ramp_b = spec.worldbody.add_body(
            name="ramp_up",
            pos=[1.90, 0.0, 0.085 - 0.02 * math.cos(angle)],
            quat=[math.cos(0.5 * angle), 0.0, math.sin(0.5 * angle), 0.0],
        )
        ramp_b.add_geom(name="ramp_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.71, 0.50, 0.02])
        # True vertical wall behind robot at x=-1.4
        wall_b = spec.worldbody.add_body(name="back_wall", pos=[-1.40, 0.0, 0.45])
        wall_b.add_geom(name="wall_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.08, 1.2, 0.45])

        model = spec.compile()
        data = mujoco.MjData(model)
        data.qpos[2] = 0.30
        mujoco.mj_forward(model, data)

        pose0 = RobotPose(0.0, 0.0, 0.30, 0.0, 0.0, 0.0)
        emap = ElevationESDFMap(model)
        emap.reset(pose0)
        emap.update_from_sensors(data, pose0, enable_scan_match=False)

        # Ramp center (x=1.90, y=0.0) must NOT be marked as a solid wall; back wall MUST be an obstacle!
        ix_r, iy_r = emap.world_to_grid(1.90, 0.0)
        self.assertFalse(bool(emap.obstacle_mask()[ix_r, iy_r]), "7-deg traversable ramp was falsely marked as wall!")
        ix_w, iy_w = emap.world_to_grid(-1.35, 0.0)
        self.assertTrue(bool(emap.obstacle_mask()[ix_w, iy_w]), "vertical back wall must be marked as obstacle")

        # 3. VisualMemoryMap: forward camera covers +X, leaves -Y/+Y unseen, NBV ranks unseen directions first
        vmap = VisualMemoryMap()
        vmap.reset(pose0)
        perc = OnboardRGBDPerception(model, width=320, height=240)
        try:
            _, depth = perc.capture(data, "head_cam")
            added = vmap.update_from_camera(model, data, "head_cam", depth, emap, sim_time=1.0, seen_labels=["ramp"])
            self.assertGreater(added, 15)
            self.assertTrue(vmap.is_visually_seen(1.2, 0.0, sim_time=2.0))
            self.assertFalse(vmap.is_visually_seen(0.0, 1.8, sim_time=2.0))

            # NBV must rank unseen lateral sectors ahead of already-seen yaw=0
            sectors = vmap.score_yaw_sectors(0.0, 0.0, 0.0, emap, sim_time=2.0, n_sectors=6)
            self.assertGreater(len(sectors), 0)
            self.assertGreater(abs(sectors[0][0]), 0.4, f"expected unseen sector first, got yaw={sectors[0][0]:.2f}")

            # Persistent visual frontiers filter out visited spots
            fronts = vmap.find_visual_frontiers((0.0, 0.0), emap, sim_time=2.0)
            self.assertGreater(len(fronts), 0)
            vmap.mark_frontier_visited(fronts[0][0], fronts[0][1], sim_time=2.0)
            fronts2 = vmap.find_visual_frontiers((0.0, 0.0), emap, sim_time=3.0)
            if fronts2:
                self.assertGreater(math.hypot(fronts2[0][0] - fronts[0][0], fronts2[0][1] - fronts[0][1]), 0.5)

            # PGO correction shifts visual keyframes and visited frontiers
            old_p = [np.array([0.0, 0.0, 0.0])]
            new_p = [np.array([0.5, -0.2, 0.0])]
            kf_x0 = float(vmap.keyframes[0].pose_map[0])
            vmap.apply_pose_graph_correction(old_p, new_p)
            self.assertAlmostEqual(float(vmap.keyframes[0].pose_map[0]), kf_x0 + 0.5, places=3)
        finally:
            perc.close()


if __name__ == "__main__":
    unittest.main()
