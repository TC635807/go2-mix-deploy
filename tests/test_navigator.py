"""Unit tests for ros2_controller.navigator (GoalNavigator + NavigatedController)."""

import math
import unittest

import numpy as np

from ros2_controller.navigator import (
    GoalNavigator,
    NavConfig,
    NavigatedController,
    Waypoint,
    wrap_pi,
    yaw_from_quat_wxyz,
)


class TestGoalNavigator(unittest.TestCase):
    def test_wrap_pi_and_quat(self):
        self.assertAlmostEqual(wrap_pi(math.pi + 0.1), -math.pi + 0.1, places=6)
        self.assertAlmostEqual(wrap_pi(-math.pi - 0.2), math.pi - 0.2, places=6)
        # 90 deg yaw about +Z
        q = (math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4))
        self.assertAlmostEqual(yaw_from_quat_wxyz(q), math.pi / 2, places=6)

    def test_straight_approach_and_reach(self):
        nav = GoalNavigator(NavConfig(max_vx=0.6, pos_tol=0.2))
        nav.set_goal(3.0, 0.0)
        x, y, yaw = 0.0, 0.0, 0.0
        dt = 0.02
        for _ in range(400):
            st = nav.compute(x, y, yaw, dt=dt, mode="rough")
            vx, vy, wz = st.cmd
            x += (vx * math.cos(yaw) - vy * math.sin(yaw)) * dt
            y += (vx * math.sin(yaw) + vy * math.cos(yaw)) * dt
            yaw = wrap_pi(yaw + wz * dt)
            if nav.reached:
                break
        self.assertTrue(nav.reached)
        self.assertLessEqual(math.hypot(3.0 - x, 0.0 - y), 0.21)

    def test_large_heading_aligns_then_approaches(self):
        nav = GoalNavigator(NavConfig(max_vx=0.6, max_wz=0.8))
        nav.set_goal(-2.0, 0.0)  # directly behind robot facing +x
        st = nav.compute(0.0, 0.0, 0.0, dt=0.02, mode="rough")
        self.assertEqual(st.state, "ALIGN")
        self.assertAlmostEqual(st.cmd[0], 0.0, places=6)
        self.assertNotAlmostEqual(st.cmd[2], 0.0)

    def test_waypoints_and_final_yaw(self):
        nav = GoalNavigator(NavConfig(max_vx=0.7, pos_tol=0.2, waypoint_tol=0.35, yaw_tol=0.15))
        wps = GoalNavigator.parse_waypoints_str("2.0,0.0; 2.0,2.0,1.57")
        self.assertEqual(len(wps), 2)
        nav.set_waypoints(wps)
        x, y, yaw = 0.0, 0.0, 0.0
        dt = 0.02
        for _ in range(1000):
            st = nav.compute(x, y, yaw, dt=dt, mode="rough")
            vx, vy, wz = st.cmd
            x += (vx * math.cos(yaw) - vy * math.sin(yaw)) * dt
            y += (vx * math.sin(yaw) + vy * math.cos(yaw)) * dt
            yaw = wrap_pi(yaw + wz * dt)
            if nav.reached:
                break
        self.assertTrue(nav.reached)
        self.assertLessEqual(math.hypot(2.0 - x, 2.0 - y), 0.22)
        self.assertLessEqual(abs(wrap_pi(1.57 - yaw)), 0.18)

    def test_stones_mode_envelope_and_centering(self):
        cfg = NavConfig(
            stones_max_vx=0.40, stones_min_vx=0.35,
            stones_max_wz=0.25, stones_k_yaw=0.55,
            stones_max_vy=0.10, stones_k_y=0.25,
        )
        nav = GoalNavigator(cfg)
        nav.set_goal(8.0, 0.0)
        # First call sets segment start at (0, 0)
        nav.compute(0.0, 0.0, 0.0, dt=0.02, mode="stones")
        # Robot drifted +0.35m left and yawed +15 deg left on stepping stones
        st = None
        for _ in range(40):  # let slew limiter settle
            st = nav.compute(2.0, 0.35, math.radians(15.0), dt=0.02, mode="stones")
        assert st is not None
        self.assertEqual(st.state, "APPROACH")
        self.assertGreaterEqual(st.cmd[0], 0.34)
        self.assertLessEqual(st.cmd[0], 0.401)
        self.assertLess(st.cmd[1], 0.0)   # steers right (negative body y) back to centerline
        self.assertLess(st.cmd[2], 0.0)   # turns right (negative wz) back toward lookahead
        self.assertGreaterEqual(st.cmd[2], -0.251)

    def test_navigated_controller_wrapper(self):
        class DummyPolicy:
            active_expert = "stones"

        class DummyCtrl:
            name = "dummy"
            policy = DummyPolicy()
            command = np.zeros(3)

            def reset(self):
                pass

            def update(self, state, t):
                return self.command.copy()

        nav = GoalNavigator()
        nav.set_goal(5.0, 0.0)
        inner = DummyCtrl()
        wrapped = NavigatedController(inner, nav, pose_fn=lambda _s, _t: (0.0, 0.0, 0.0))
        out = wrapped.update(object(), 0.02)
        self.assertGreater(out[0], 0.0)
        self.assertEqual(wrapped.last_status.mode, "stones")


if __name__ == "__main__":
    unittest.main()
