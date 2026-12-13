"""
Tests for reactive Behavior Tree engine and anti-oscillation SE2 planner watchdog.
"""

from __future__ import annotations

import os
import sys
import unittest
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from embodied_arch.behavior_tree import (
    Action,
    BTRunner,
    Blackboard,
    Condition,
    Parallel,
    ReactiveFallback,
    ReactiveSequence,
    RetryWithRecovery,
    Sequence,
    Status,
    Timeout,
)
from embodied_arch.perception_map import ElevationESDFMap
from embodied_arch.robot_spec import RobotPose
from embodied_arch.se2_planner import SE2MotionPlanner


class TestReactiveBehaviorTree(unittest.TestCase):
    def test_reactive_sequence_preempts_running_child(self):
        t = 0.0
        bb = Blackboard(sim_time_fn=lambda: t)
        bb.data["safe"] = True
        terminated = []

        def guard(b: Blackboard):
            return bool(b.data["safe"]), "safety_guard"

        def worker(b: Blackboard):
            return Status.RUNNING, "working"

        tree = ReactiveSequence(
            "Root",
            [
                Condition("GuardSafe", guard, failure_code="SAFETY_VIOLATION"),
                Action("MoveArm", worker, on_terminate=lambda b, st: terminated.append(st.value)),
            ],
        )

        self.assertEqual(tree.tick(bb), Status.RUNNING)
        self.assertEqual(terminated, [])

        # Turn guard false on next tick -> must preempt running worker immediately!
        bb.data["safe"] = False
        self.assertEqual(tree.tick(bb), Status.FAILURE)
        self.assertEqual(terminated, ["FAILURE"])
        self.assertEqual(bb.last_failure_code, "SAFETY_VIOLATION")

    def test_timeout_prevents_deadlock(self):
        clock = {"t": 0.0}
        bb = Blackboard(sim_time_fn=lambda: clock["t"])

        never_ends = Timeout(
            "NavTimeout",
            Action("StuckNav", lambda b: (Status.RUNNING, "stuck")),
            timeout_s=2.0,
        )
        runner = BTRunner(never_ends, bb)

        def step_clock(_tick, _st, _bb):
            clock["t"] += 0.5

        res = runner.run_until_done(max_ticks=50, on_tick=step_clock)
        self.assertEqual(res.status, Status.FAILURE)
        self.assertEqual(res.failure_code, "TIMEOUT")

    def test_retry_with_recovery_invokes_cleanup_and_succeeds(self):
        t = 0.0
        bb = Blackboard(sim_time_fn=lambda: t)
        bb.data["attempts"] = 0
        bb.data["stale_cleared"] = False

        def flaky(b: Blackboard):
            b.data["attempts"] += 1
            if not b.data["stale_cleared"]:
                return Status.FAILURE, "stale_target"
            return Status.SUCCESS, "picked"

        def recover(b: Blackboard, _attempt: int):
            b.data["stale_cleared"] = True

        tree = RetryWithRecovery(
            "PickRetry",
            Action("Pick", flaky),
            max_attempts=3,
            on_retry=recover,
        )
        res = BTRunner(tree, bb).run_until_done(max_ticks=10)
        self.assertEqual(res.status, Status.SUCCESS)
        self.assertTrue(bb.data["stale_cleared"])
        self.assertEqual(bb.data["attempts"], 2)

    def test_parallel_and_reactive_fallback(self):
        t = 0.0
        bb = Blackboard(sim_time_fn=lambda: t)
        bb.data["fast_ok"] = False

        p = Parallel(
            "DualCheck",
            [
                Action("Slow", lambda b: (Status.RUNNING, "wait")),
                Action("Done", lambda b: (Status.SUCCESS, "ok")),
            ],
            success_threshold=1,
        )
        self.assertEqual(p.tick(bb), Status.SUCCESS)

        fb = ReactiveFallback(
            "HighPriorityRecovery",
            [
                Condition("HasQuickFix", lambda b: (bool(b.data["fast_ok"]), "fix")),
                Action("SlowExplore", lambda b: (Status.RUNNING, "exploring")),
            ],
        )
        self.assertEqual(fb.tick(bb), Status.RUNNING)
        bb.data["fast_ok"] = True
        self.assertEqual(fb.tick(bb), Status.SUCCESS)


class TestSE2PlannerWatchdog(unittest.TestCase):
    def test_oscillation_in_place_triggers_stall(self):
        import mujoco

        flat_xml = os.path.join(ROOT, "sim_env", "models", "go2_z1", "scene_flat.xml")
        model = mujoco.MjModel.from_xml_path(flat_xml)
        emap = ElevationESDFMap(model)
        emap.reset(RobotPose(x=0.0, y=0.0, z=0.28, roll=0.0, pitch=0.0, yaw=0.0))
        planner = SE2MotionPlanner()

        # Oscillate yaw +/-0.3 rad repeatedly at same xy without closing distance to goal (3.0, 0.0)
        status_list = []
        for i in range(40):
            t = i * 0.35
            yaw = 0.32 if (i % 2 == 0) else -0.32
            x = 0.08 if (i % 2 == 0) else 0.0
            pose = RobotPose(x=x, y=0.0, z=0.28, roll=0.0, pitch=0.0, yaw=yaw)
            res = planner.compute_local_cmd(
                emap,
                pose,
                goal_xy=(3.0, 0.0),
                goal_yaw=0.0,
                sim_time=t,
                global_path=[(0.0, 0.0), (1.5, 0.0), (3.0, 0.0)],
                stall_timeout_s=3.0,
            )
            status_list.append(res.status)
            if res.status == "STALLED":
                break
        self.assertIn("STALLED", status_list, "Anti-oscillation watchdog should detect non-advancing oscillation")

        # Backup recovery command backs away cleanly
        vx, vy, wz = planner.compute_backup_recovery_cmd(emap, RobotPose(x=0.0, y=0.0, z=0.28, roll=0.0, pitch=0.0, yaw=0.0))
        self.assertLess(vx, 0.0)
        self.assertEqual(vy, 0.0)


if __name__ == "__main__":
    unittest.main()
