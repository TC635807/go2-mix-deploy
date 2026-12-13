"""
Tests for VLMTaskPlanner (.env loading, deepseek-v4.1-flash live planning & replanning,
offline heuristic fallback, and BT step compilation).
"""

from __future__ import annotations

import os
import sys
import unittest
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from embodied_arch.behavior_tree import Blackboard, Status
from embodied_arch.perception_map import SemanticSceneGraph
from embodied_arch.vlm_planner import PlannedStep, VLMTaskPlanner, compile_step_to_bt


class _MockRuntime:
    def __init__(self):
        self.sim_time = 0.0
        self.scene_graph = SemanticSceneGraph()
        self.calls = []
        self.fail_pick_once = True

    def skill_scan_and_ground(self, label, prompt, mode="object"):
        self.calls.append(("scan", label))
        self.scene_graph.upsert(label, np.array([1.2, 0.2, 0.2]), confidence=0.85)
        return True

    def skill_frontier_explore(self, label, prompt, mode="object", max_frontiers=3):
        self.calls.append(("explore", label))
        return False

    def skill_approach(self, label, standoff_m=0.42):
        self.calls.append(("approach", label))
        return True

    def skill_pick(self, label, prompt):
        self.calls.append(("pick", label))
        if self.fail_pick_once:
            self.fail_pick_once = False
            return False
        return True

    def skill_place(self, label, prompt):
        self.calls.append(("place", label))
        return True

    def skill_push_door(self, label, prompt):
        self.calls.append(("push_door", label))
        return True

    def skill_backup_escape(self, duration_s=0.9):
        self.calls.append(("backup", duration_s))
        return True


class TestVLMPlanner(unittest.TestCase):
    def test_offline_heuristic_and_bt_compile_recovery(self):
        planner = VLMTaskPlanner(enable_online_vlm=False)
        plan = planner.plan_from_instruction(
            "Open the door, pick up the red cup, and place it on the green tray.",
            rgb_image=None,
        )
        self.assertGreaterEqual(len(plan.steps), 2)

        rt = _MockRuntime()
        bb = Blackboard(sim_time_fn=lambda: rt.sim_time)
        # Compile pick step where first pick fails -> RetryWithRecovery should backup, invalidate, and retry!
        pick_step = PlannedStep("find_and_pick", "red_cup", "red cup", mode="object")
        node = compile_step_to_bt(rt, pick_step, step_idx=0)
        st = node.tick(bb)
        self.assertEqual(st, Status.SUCCESS)
        ops = [c[0] for c in rt.calls]
        self.assertIn("backup", ops)
        self.assertEqual(ops.count("pick"), 2)

    def test_live_deepseek_plan_and_replan(self):
        planner = VLMTaskPlanner(enable_online_vlm=True)
        if not planner.vlm.api_key:
            self.skipTest("OPENCODE_API_KEY not configured in .env")

        dummy_rgb = np.full((120, 160, 3), 140, dtype=np.uint8)
        plan = planner.plan_from_instruction(
            "Pick up the blue parcel and put it on the brown wooden table.",
            rgb_image=dummy_rgb,
            scene_graph_json='[{"label": "blue_parcel", "pos_m": [1.8, -0.4, 0.12], "conf": 0.9}]',
            frontiers_xy=[(2.5, 1.0), (-1.2, 0.5)],
            robot_state={"pos_m": [0.0, 0.0, 0.28], "carrying": False},
        )
        self.assertFalse(plan.used_fallback, f"Expected live VLM plan, got fallback: {plan.raw_content}")
        self.assertGreaterEqual(len(plan.steps), 2)
        ops = [s.op for s in plan.steps]
        self.assertTrue(any("pick" in o for o in ops), f"Missing pick op in {ops}")
        self.assertTrue(any("place" in o for o in ops), f"Missing place op in {ops}")

        replan = planner.replan_on_failure(
            instruction="Pick up the blue parcel and put it on the brown wooden table.",
            remaining_steps=plan.steps,
            failed_step=plan.steps[0],
            failure_code="APPROACH_STALLED",
            failure_reason="Obstacle/door blocked straight path to blue_parcel",
            rgb_image=dummy_rgb,
            scene_graph_json='[{"label": "blue_parcel", "pos_m": [1.8, -0.4, 0.12], "conf": 0.9}]',
            frontiers_xy=[(2.5, 1.0)],
            robot_state={"pos_m": [0.9, -0.2, 0.28], "carrying": False},
        )
        self.assertFalse(replan.used_fallback, f"Replan used fallback unexpectedly: {replan.diagnosis}")
        self.assertTrue(len(replan.diagnosis) > 0)
        self.assertGreaterEqual(len(replan.steps), 1)


if __name__ == "__main__":
    unittest.main()
