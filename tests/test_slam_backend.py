"""Unit and MuJoCo integration tests for the SE(2) SLAM back-end & loop closure."""

from __future__ import annotations

import math
import unittest

import mujoco
import numpy as np

from embodied_arch.perception_map import ElevationESDFMap
from embodied_arch.robot_spec import RobotPose
from embodied_arch.slam_backend import (
    Keyframe,
    LoopClosureDetector,
    PoseGraphEdge,
    PoseGraphOptimizer,
    SLAMBackend,
    compute_polar_fft_descriptor,
    se2_between,
    se2_compose,
    se2_edge_error_and_jacobians,
    wrap_angle,
)


def _raycast_room_scan(
    pose: np.ndarray,
    boxes: list[tuple[float, float, float, float]],
    n_az: int = 72,
    max_range: float = 4.5,
) -> np.ndarray:
    """Analytic 2D raycast against axis-aligned walls/boxes for fast synthetic SLAM tests."""
    px, py, pyaw = float(pose[0]), float(pose[1]), float(pose[2])
    hits = []
    for i in range(n_az):
        az_b = 2.0 * math.pi * i / n_az
        az_w = pyaw + az_b
        dx, dy = math.cos(az_w), math.sin(az_w)
        best_t = max_range + 1.0
        for x0, y0, x1, y1 in boxes:
            # Slab intersection
            t_min, t_max = 0.0, max_range
            if abs(dx) < 1e-9:
                if px < x0 or px > x1:
                    continue
            else:
                tx1 = (x0 - px) / dx
                tx2 = (x1 - px) / dx
                t_min = max(t_min, min(tx1, tx2))
                t_max = min(t_max, max(tx1, tx2))
            if abs(dy) < 1e-9:
                if py < y0 or py > y1:
                    continue
            else:
                ty1 = (y0 - py) / dy
                ty2 = (y1 - py) / dy
                t_min = max(t_min, min(ty1, ty2))
                t_max = min(t_max, max(ty1, ty2))
            if t_max >= t_min and t_min > 0.05 and t_min < best_t:
                best_t = t_min
        if best_t <= max_range:
            hits.append((best_t * math.cos(az_b), best_t * math.sin(az_b)))
    return np.asarray(hits, dtype=np.float64) if hits else np.zeros((0, 2), dtype=np.float64)


class TestSLAMBackend(unittest.TestCase):
    def test_analytical_jacobians_match_finite_diff(self) -> None:
        xi = np.array([1.2, -0.7, 0.55], dtype=np.float64)
        xj = np.array([3.4, 1.1, -0.82], dtype=np.float64)
        z = np.array([1.9, 1.5, -1.25], dtype=np.float64)

        e0, A, B = se2_edge_error_and_jacobians(xi, xj, z)
        eps = 1e-6
        A_fd = np.zeros((3, 3), dtype=np.float64)
        B_fd = np.zeros((3, 3), dtype=np.float64)
        for k in range(3):
            d = np.zeros(3)
            d[k] = eps
            ep, _, _ = se2_edge_error_and_jacobians(xi + d, xj, z)
            em, _, _ = se2_edge_error_and_jacobians(xi - d, xj, z)
            A_fd[:, k] = (ep - em) / (2.0 * eps)
            ep2, _, _ = se2_edge_error_and_jacobians(xi, xj + d, z)
            em2, _, _ = se2_edge_error_and_jacobians(xi, xj - d, z)
            B_fd[:, k] = (ep2 - em2) / (2.0 * eps)

        self.assertLess(float(np.max(np.abs(A - A_fd))), 1e-6)
        self.assertLess(float(np.max(np.abs(B - B_fd))), 1e-6)
        self.assertEqual(e0.shape, (3,))

    def test_pgo_closes_large_square_loop_drift(self) -> None:
        # Ground truth 4x4 m square loop (16 keyframes)
        gt_poses = []
        for s in range(4):
            gt_poses.append(np.array([float(s), 0.0, 0.0]))
        for s in range(4):
            gt_poses.append(np.array([4.0, float(s), math.pi / 2]))
        for s in range(4):
            gt_poses.append(np.array([4.0 - float(s), 4.0, math.pi]))
        for s in range(5):
            gt_poses.append(np.array([0.0, 4.0 - float(s), -math.pi / 2]))

        # Inject systematic odometry drift (+2.5 cm/step x, +1.5 cm/step y, +0.025 rad/step yaw)
        kfs = []
        edges = []
        odom_info = np.diag([40.0, 40.0, 25.0])
        loop_info = np.diag([400.0, 400.0, 300.0])

        curr = gt_poses[0].copy()
        kfs.append(Keyframe(0, curr.copy(), curr.copy(), 0.33, np.zeros((0, 2))))
        for i in range(1, len(gt_poses)):
            true_rel = se2_between(gt_poses[i - 1], gt_poses[i])
            noisy_rel = true_rel + np.array([0.025, 0.015, 0.025])
            curr = se2_compose(curr, noisy_rel)
            kfs.append(Keyframe(i, curr.copy(), curr.copy(), 0.33, np.zeros((0, 2))))
            edges.append(PoseGraphEdge(i - 1, i, noisy_rel, odom_info, is_loop=False))

        pre_err = float(np.linalg.norm(kfs[-1].pose[:2] - gt_poses[-1][:2]))
        self.assertGreater(pre_err, 0.45)

        # True loop closure constraint between kf 0 and kf 16
        true_loop_rel = se2_between(gt_poses[0], gt_poses[-1])
        edges.append(PoseGraphEdge(0, len(kfs) - 1, true_loop_rel, loop_info, is_loop=True))

        opt = PoseGraphOptimizer(max_iters=25, huber_delta=5.0)
        iters, init_cost, final_cost = opt.optimize(kfs, edges)

        post_err = float(np.linalg.norm(kfs[-1].pose[:2] - gt_poses[-1][:2]))
        self.assertGreater(iters, 0)
        self.assertLess(final_cost, init_cost * 0.2)
        self.assertLess(post_err, 0.06)

    def test_descriptor_rotation_invariance_and_loop_verification(self) -> None:
        # Structured asymmetric room (outer walls + 2 pillars)
        room = [
            (-3.0, -3.0, 3.0, -2.9),
            (-3.0, 2.9, 3.0, 3.0),
            (-3.0, -3.0, -2.9, 3.0),
            (2.9, -3.0, 3.0, 3.0),
            (0.8, 0.5, 1.4, 1.1),
            (-1.5, 0.9, -0.9, 1.6),
        ]
        p0 = np.array([0.0, 0.0, 0.0])
        p_rot = np.array([0.0, 0.0, 1.35])  # Same place, rotated by ~77 deg
        h0 = _raycast_room_scan(p0, room)
        h_rot = _raycast_room_scan(p_rot, room)

        d0 = compute_polar_fft_descriptor(h0)
        d_rot = compute_polar_fft_descriptor(h_rot)
        sim = float(np.dot(d0, d_rot))
        self.assertGreater(sim, 0.96)

        # Build a sequence of keyframes returning near p0 with +0.30m, -0.22m, +0.25rad drift
        backend = SLAMBackend(keyframe_dist_m=0.3, keyframe_yaw_rad=0.25)
        loop_path = [
            np.array([0.0, 0.0, 0.0]),
            np.array([0.6, 0.0, 0.0]),
            np.array([1.2, 0.0, 0.4]),
            np.array([1.6, 0.6, 1.2]),
            np.array([1.6, 1.3, 1.8]),
            np.array([1.0, 1.6, 2.8]),
            np.array([0.3, 1.4, -2.5]),
            np.array([-0.2, 0.7, -1.6]),
            np.array([0.05, 0.05, -0.8]),  # Revisit near origin!
        ]
        loop_triggered = False
        for idx, gt_p in enumerate(loop_path):
            hits = _raycast_room_scan(gt_p, room)
            # Inject progressive drift on map_pose
            drift = np.array([0.035 * idx, -0.028 * idx, 0.03 * idx])
            est_p = np.array([gt_p[0] + drift[0], gt_p[1] + drift[1], wrap_angle(gt_p[2] + drift[2])])
            closed, old_poses = backend.add_keyframe_and_optimize(est_p, est_p, 0.33, hits, [])
            if closed:
                loop_triggered = True
                self.assertIsNotNone(old_poses)

        self.assertTrue(loop_triggered)
        self.assertGreaterEqual(backend.loop_closure_count, 1)
        self.assertGreaterEqual(backend.pgo_count, 1)
        # Final pose error after loop closure should be dramatically smaller than injected drift (~0.36m)
        final_err = float(np.linalg.norm(backend.keyframes[-1].pose[:2] - loop_path[-1][:2]))
        self.assertLess(final_err, 0.08)

    def test_corridor_degeneracy_rejects_false_loop(self) -> None:
        # Pure featureless straight corridor (parallel walls only -> 1D degenerate hits)
        hits = np.vstack([
            np.column_stack([np.linspace(-2.0, 2.0, 20), np.full(20, 0.8)]),
            np.column_stack([np.linspace(-2.0, 2.0, 20), np.full(20, -0.8)]),
        ])
        # Collapse y spread so eig_min / eig_max < 0.08 (narrow corridor)
        hits[:, 1] *= 0.15
        det = LoopClosureDetector(min_keyframe_gap=2)
        kfs = [
            Keyframe(0, np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), 0.33, hits, [], compute_polar_fft_descriptor(hits)),
            Keyframe(1, np.array([0.5, 0.0, 0.0]), np.array([0.5, 0.0, 0.0]), 0.33, hits, [], compute_polar_fft_descriptor(hits)),
            Keyframe(2, np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), 0.33, hits, [], compute_polar_fft_descriptor(hits)),
        ]
        res = det.detect(kfs, 2)
        self.assertIsNone(res)

    def test_mujoco_elevation_esdf_loop_closure_and_scene_graph_sync(self) -> None:
        xml = """
        <mujoco model="slam_loop_room">
          <worldbody>
            <geom name="floor" type="plane" size="8 8 0.1"/>
            <geom name="w_s" type="box" pos="0 -2.6 0.6" size="3.0 0.08 0.6"/>
            <geom name="w_n" type="box" pos="0  2.6 0.6" size="3.0 0.08 0.6"/>
            <geom name="w_w" type="box" pos="-2.6 0 0.6" size="0.08 2.6 0.6"/>
            <geom name="w_e" type="box" pos="2.6  0 0.6" size="0.08 2.6 0.6"/>
            <geom name="pillar1" type="box" pos="1.0 0.9 0.6" size="0.35 0.35 0.6"/>
            <geom name="pillar2" type="box" pos="-1.1 0.8 0.6" size="0.25 0.45 0.6"/>
            <body name="base_link" pos="0 0 0.33">
              <freejoint/>
              <geom type="box" size="0.2 0.1 0.08" mass="10"/>
            </body>
          </worldbody>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        emap = ElevationESDFMap(model, res=0.08, enable_loop_closure=True)

        # Simulate a closed loop inside the MuJoCo room with artificial drift when scan_match is off
        waypoints = [
            (0.0, 0.0, 0.0),
            (0.6, -0.3, -0.3),
            (1.2, -0.8, -0.5),
            (1.6, -0.2, 1.0),
            (1.5, 0.4, 1.5),
            (0.8, -0.1, 2.6),
            (0.1, -0.6, 2.9),
            (-0.6, -0.5, 1.9),
            (-0.5, 0.2, 0.6),
            (0.05, 0.02, 0.1),  # Revisit start
        ]

        emap.reset(RobotPose(0.0, 0.0, 0.33, 0.0, 0.0, 0.0))
        emap.scene_graph.upsert("bottle", np.array([1.0, 0.9, 0.5]), sim_time=0.0)

        for idx, (gx, gy, gyaw) in enumerate(waypoints):
            data.qpos[0:3] = [gx, gy, 0.33]
            data.qpos[3:7] = [math.cos(0.5 * gyaw), 0.0, 0.0, math.sin(0.5 * gyaw)]
            mujoco.mj_forward(model, data)
            # Inject uncompensated drift into odom_pose while front-end scan match is disabled
            # so back-end loop closure must catch and correct it
            dx = 0.04 * idx
            dy = -0.03 * idx
            dyaw = 0.025 * idx
            odom = RobotPose(gx + dx, gy + dy, 0.33, 0.0, 0.0, wrap_angle(gyaw + dyaw))
            pose = emap.update_from_sensors(data, odom, enable_scan_match=False)

        self.assertGreaterEqual(emap.keyframe_count, 8)
        self.assertGreaterEqual(emap.loop_closure_count, 1)
        self.assertGreaterEqual(emap.pgo_count, 1)
        # Final map pose after PGO should be close to true revisit (0.05, 0.02) despite ~0.45m drift
        final_err = math.hypot(pose.x - 0.05, pose.y - 0.02)
        self.assertLess(final_err, 0.12)
        # ESDF must still be valid and positive at robot pose
        self.assertGreater(emap.query_esdf(pose.x, pose.y), 0.1)

    def test_25d_cliff_blocks_balcony_drop_but_allows_stairs(self) -> None:
        from embodied_arch.se2_planner import SE2MotionPlanner

        xml = """
        <mujoco model="cliff_vs_stairs">
          <worldbody>
            <geom name="floor_1f" type="plane" size="8 8 0.1"/>
            <!-- 2F platform z=0.36m, x in [-1.5, 1.5], y in [-1.0, 1.0] -->
            <geom name="floor_2f" type="box" pos="0 0 0.18" size="1.5 1.0 0.18"/>
            <!-- Gentle 0.06m staircase going +X from x=1.5 to x=3.3 (5 treads) -->
            <geom name="s1" type="box" pos="1.68 0 0.15" size="0.18 0.7 0.15"/>
            <geom name="s2" type="box" pos="2.04 0 0.12" size="0.18 0.7 0.12"/>
            <geom name="s3" type="box" pos="2.40 0 0.09" size="0.18 0.7 0.09"/>
            <geom name="s4" type="box" pos="2.76 0 0.06" size="0.18 0.7 0.06"/>
            <geom name="s5" type="box" pos="3.12 0 0.03" size="0.18 0.7 0.03"/>
            <body name="base_link" pos="0 0 0.69">
              <freejoint/>
              <geom type="box" size="0.2 0.1 0.08" mass="10"/>
            </body>
          </worldbody>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        emap = ElevationESDFMap(model, res=0.08, enable_loop_closure=False)
        emap.reset(RobotPose(0.5, -0.3, 0.69, 0.0, 0.0, 0.0))

        # Sample along the -Y balcony edge (y=-1.0) and near the +X staircase (x=1.5)
        for rx, ry in [(-0.8, -0.3), (0.0, -0.3), (0.5, -0.3), (1.0, -0.3), (1.2, 0.0)]:
            data.qpos[0:3] = [rx, ry, 0.69]
            data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            mujoco.mj_forward(model, data)
            emap.update_from_sensors(data, RobotPose(rx, ry, 0.69, 0.0, 0.0, 0.0), enable_scan_match=False)

        # Balcony drop-off along y=-1.0 (0.36m jump > 0.22m) MUST be marked as cliff
        ix_b, iy_b = emap.world_to_grid(0.5, -1.0)
        balcony_band = emap.cliff_mask[max(0, ix_b - 2) : ix_b + 3, max(0, iy_b - 1) : iy_b + 2]
        self.assertTrue(bool(np.any(balcony_band)), "0.36m balcony drop-off should trigger cliff_mask")

        # Gentle 0.06m staircase at (1.68, 0.0) MUST remain passable (cliff_mask False)
        ix_s, iy_s = emap.world_to_grid(1.68, 0.0)
        self.assertFalse(bool(emap.cliff_mask[ix_s, iy_s]), "0.06m staircase tread should remain passable")

        # Planner should NOT route straight across the sealed balcony edge at y=-1.0
        planner = SE2MotionPlanner()
        path = planner.plan_global_path(emap, (0.5, -0.3), (0.5, -1.8))
        # Any valid path to y=-1.8 must detour around the sealed balcony edge (x > 1.2)
        if path:
            max_x = max(p[0] for p in path)
            self.assertGreater(max_x, 1.2)


if __name__ == "__main__":
    unittest.main()
