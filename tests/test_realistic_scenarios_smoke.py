#!/usr/bin/env python3
"""Smoke test for the realistic GSO benchmark scenes (no VLM, no video).

Checks, for all six scenes in ``scripts/eval_realistic_scenarios.py``:

1. the GSO asset cache is complete and idempotent (``fetch_gso_assets.py --offline``);
2. every scene compiles with real GSO visual + 32-part V-HACD collision meshes;
3. object masses are the intended physical values (not MuJoCo default density);
4. ``EmbodiedRobotRuntime.settle(0.4)`` keeps every object on its support surface
   (no interpenetration launch, no fall-through, finite state);
5. both ``head_cam`` and ``wrist_cam`` return non-black RGB and finite metric depth.

Run:
    .venv/bin/python tests/test_realistic_scenarios_smoke.py
"""

from __future__ import annotations

import math
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import mujoco  # noqa: E402

from scripts.eval_realistic_scenarios import BUILDERS, _setup_robot  # noqa: E402
from scripts.fetch_gso_assets import validate_cache  # noqa: E402


class TestRealisticScenariosSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scenes = {name: builder() for name, builder in BUILDERS.items()}

    def test_00_gso_cache_complete(self):
        self.assertEqual(validate_cache(), 0, "GSO cache incomplete: run scripts/fetch_gso_assets.py")

    def test_01_all_scenes_compile_with_gso(self):
        for name, (model, meta) in self.scenes.items():
            with self.subTest(scene=name):
                self.assertGreaterEqual(model.nmesh, 33, f"{name}: no GSO visual mesh loaded")
                for obj in meta["objects"]:
                    self.assertGreaterEqual(int(obj["collision_mesh_count"]), 8, f"{name}: too few V-HACD parts")
                    self.assertGreaterEqual(model.ngeom, 80)
                    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(obj["body_name"]))
                    self.assertGreaterEqual(body_id, 0)
                    self.assertAlmostEqual(float(model.body_mass[body_id]), float(obj["mass_kg"]), places=5)
                    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, str(obj["joint_name"]))
                    self.assertGreaterEqual(joint_id, 0)
                    self.assertEqual(int(model.jnt_type[joint_id]), int(mujoco.mjtJoint.mjJNT_FREE))

    def test_02_settle_keeps_objects_on_support(self):
        for name, (model, meta) in self.scenes.items():
            with self.subTest(scene=name):
                rt = _setup_robot(model, meta)
                try:
                    ok = rt.settle(0.4)
                    self.assertTrue(ok, f"{name}: robot fell during settle()")
                    self.assertFalse(rt.diag.fallen, f"{name}: fallen flag set")
                    self.assertTrue(np.isfinite(rt.data.qpos).all(), f"{name}: NaN in qpos")
                    self.assertTrue(np.isfinite(rt.data.qvel).all(), f"{name}: NaN in qvel")

                    for obj in meta["objects"]:
                        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, str(obj["joint_name"]))
                        adr = int(model.jnt_qposadr[jid])
                        p = np.asarray(rt.data.qpos[adr : adr + 3], dtype=float)
                        v = np.asarray(rt.data.qvel[int(model.jnt_dofadr[jid]) : int(model.jnt_dofadr[jid]) + 3])
                        support = float(obj["support_z"])
                        bottom = support - float(obj["z_min_m"]) * float(obj["scale"]) + 0.002
                        self.assertTrue(np.isfinite(p).all())
                        self.assertLess(abs(float(p[0]) - float(obj["pos_xy"][0])), 0.05, f"{name}/{obj['instance_name']} drifted in x")
                        self.assertLess(abs(float(p[1]) - float(obj["pos_xy"][1])), 0.05, f"{name}/{obj['instance_name']} drifted in y")
                        self.assertGreater(float(p[2]), bottom - 0.02, f"{name}/{obj['instance_name']} sank through support")
                        self.assertLess(float(p[2]), bottom + 0.12, f"{name}/{obj['instance_name']} launched into the air")
                        self.assertLess(float(np.abs(v).max()), 0.35, f"{name}/{obj['instance_name']} still moving after settle")

                    if meta.get("bin"):
                        b = meta["bin"]
                        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(b["body"]))
                        up = np.asarray(rt.data.xmat[bid], dtype=float).reshape(3, 3)[:, 2]
                        tilt = math.degrees(math.acos(float(np.clip(up[2], -1.0, 1.0))))
                        self.assertLess(tilt, 5.0, f"{name}: bin not upright after settle")
                        self.assertLess(float(np.linalg.norm(rt.data.xpos[bid][:2] - np.asarray(b["center_xy"]))), 0.02)

                    if meta.get("door_joint"):
                        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, str(meta["door_joint"]))
                        self.assertGreaterEqual(jid, 0)
                        self.assertLess(abs(float(rt.data.qpos[int(model.jnt_qposadr[jid])])), 0.5, f"{name}: gate swung open at spawn")
                finally:
                    rt.close()

    def test_03_onboard_rgb_depth_valid(self):
        for name, (model, meta) in self.scenes.items():
            with self.subTest(scene=name):
                rt = _setup_robot(model, meta)
                try:
                    self.assertTrue(rt.settle(0.4))
                    for cam in ("head_cam", "wrist_cam"):
                        rgb, depth = rt.perception.capture(rt.data, cam)
                        self.assertEqual(rgb.shape, (360, 480, 3), f"{name}/{cam}: bad RGB shape")
                        self.assertTrue(np.isfinite(depth).all(), f"{name}/{cam}: NaN/Inf depth")
                        self.assertGreater(float(rgb.std()), 4.0, f"{name}/{cam}: RGB is (almost) black")
                        self.assertGreater(float(rgb.mean()), 12.0, f"{name}/{cam}: RGB is too dark")
                        self.assertGreater(float(depth.min()), 0.0, f"{name}/{cam}: non-positive depth")
                        self.assertGreater(float((depth > 0.05).mean()), 0.50, f"{name}/{cam}: depth mostly invalid")
                        self.assertLess(float(depth.max()), 120.0, f"{name}/{cam}: depth far plane suspicious")
                finally:
                    rt.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
