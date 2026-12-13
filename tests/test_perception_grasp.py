"""
Tests for upgraded RGB-D BBox object estimator, SemanticSceneGraph staleness,
and multi-candidate IK-verified grasp generator.
"""

from __future__ import annotations

import os
import sys
import unittest
import numpy as np
import mujoco

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from embodied_arch.manipulation_skills import (
    Object3DEstimate,
    ObjectGeometryEstimator,
    generate_grasp_candidates,
    unrectify_bbox_1000,
)
from embodied_arch.perception_map import ElevationESDFMap, SemanticSceneGraph
from embodied_arch.robot_spec import Go2Z1Spec, RobotPose
from locomanip.perception import OnboardRGBDPerception
from ros2_controller.z1_arm import Z1ArmController


FLAT_SCENE = os.path.join(ROOT, "sim_env", "models", "go2_z1", "scene_flat.xml")


class TestPerceptionAndGraspCandidates(unittest.TestCase):
    def test_scene_graph_staleness_and_eviction(self):
        sg = SemanticSceneGraph()
        sg.upsert("red_cup", np.array([1.2, 0.3, 0.2]), confidence=0.85, sim_time=1.0)
        sg.upsert("red_cup", np.array([3.5, -1.0, 0.2]), confidence=0.60, sim_time=2.0)

        self.assertIsNotNone(sg.query("red_cup"))
        sg.mark_stale("red_cup", near_pos=np.array([1.25, 0.3, 0.2]))
        # Now active query prefers non-stale node at (3.5, -1.0)
        q = sg.query("red_cup", ref_pos=np.array([1.0, 0.0, 0.2]))
        self.assertIsNotNone(q)
        self.assertGreater(float(q.pos_3d[0]), 2.0)

        # Second mark_stale evicts the hallucinated node permanently
        sg.mark_stale("red_cup", near_pos=np.array([1.25, 0.3, 0.2]))
        q_all = sg.query("red_cup", ref_pos=np.array([1.0, 0.0, 0.2]), allow_stale=True)
        self.assertGreater(float(q_all.pos_3d[0]), 2.0)

        summary = sg.to_prompt_summary(robot_pos=np.zeros(3))
        self.assertIn("red_cup", summary)

    def test_bbox_unrectify_roundtrip(self):
        bbox = (100, 200, 300, 400)
        for k in range(4):
            u = unrectify_bbox_1000(bbox, k)
            self.assertEqual(len(u), 4)
            self.assertLessEqual(u[0], u[2])
            self.assertLessEqual(u[1], u[3])

    def test_bbox_depth_estimation_and_grasp_candidates(self):
        spec = mujoco.MjSpec.from_file(FLAT_SCENE)
        base_body = spec.worldbody.first_body()
        # Ensure base_link has a forward-looking RGB-D camera
        for b in spec.bodies:
            if b.name == "base_link":
                base_body = b
                break
        base_body.add_camera(
            name="head_cam",
            pos=[0.28, 0.0, 0.12],
            quat=[0.5, 0.5, -0.5, -0.5],  # +X forward optical axis (-Z_cam)
            fovy=60.0,
        )
        box = spec.worldbody.add_body(name="target_box", pos=[0.75, 0.0, 0.36])
        box.add_geom(
            name="target_box_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.04, 0.04, 0.06],
            rgba=[0.9, 0.1, 0.1, 1.0],
        )
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)

        perc = OnboardRGBDPerception(model, width=160, height=120)
        geom_est = ObjectGeometryEstimator(perc)
        arm = Z1ArmController(model)
        robot_spec = Go2Z1Spec()

        # Render onboard camera RGB-D image
        cams = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(model.ncam)]
        cam_name = next((c for c in ("ee_cam", "head_cam", "front_cam") if c in cams), cams[0])
        _rgb, depth = perc.capture(data, camera_name=cam_name)

        est_bad = geom_est.estimate_from_bbox(data, cam_name, depth, [0, 0, 12, 12], min_points=30)
        self.assertFalse(est_bad.valid, "Tiny corner bbox should be rejected as sparse")

        # Full center bbox covering foreground box
        est_good = geom_est.estimate_from_bbox(data, cam_name, depth, [300, 200, 700, 800], mode="object", min_points=20)
        self.assertTrue(est_good.valid, f"Center bbox failed: {est_good.reason}")

        # Generate ranked grasp candidates around [0.46, 0.0, 0.36]
        synthetic_est = Object3DEstimate(
            valid=True,
            centroid_3d=np.array([0.46, 0.0, 0.36]),
            surface_pt_3d=np.array([0.42, 0.0, 0.36]),
            surface_normal=np.array([-1.0, 0.0, 0.0]),
            extents_3d=np.array([0.04, 0.04, 0.06]),
            support_z=0.30,
            point_count=80,
        )
        pose = RobotPose(x=float(data.qpos[0]), y=float(data.qpos[1]), z=float(data.qpos[2]), roll=0.0, pitch=0.0, yaw=0.0)
        cands = generate_grasp_candidates(synthetic_est, robot_spec, arm, data.qpos.copy(), pose)
        self.assertGreaterEqual(len(cands), 1, "Should produce at least 1 IK-verified grasp candidate")
        self.assertLessEqual(cands[0].ik_err_m, 0.055)


if __name__ == "__main__":
    unittest.main()
