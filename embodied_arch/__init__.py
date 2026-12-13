"""Zero-prior hierarchical embodied AI architecture for Go2 + Z1 mobile manipulation.

Layers:
1. ``robot_spec``, ``perception_map`` & ``slam_backend``: Physical robot specs, 2.5D elevation/traversability map,
   exact ESDF, frontier detection, 3D Semantic Scene Graph, loop closure detection, and SE(2) Pose Graph Optimization.
2. ``se2_planner``: Footprint-aware (3-circle SE(2)) global + local DWA/MPPI planner and
   geometry-driven approach pose generator.
3. ``manipulation_skills``: RGB-D local point-cloud 3D geometry/OBB estimation, object-local-frame
   pick/place/push-door skills, workspace check, and closed-loop contact verification.
4. ``behavior_tree``: Reactive Behavior Tree (Sequence/Fallback/Retry/Condition/Action) with
   blackboard state and structured architectural telemetry.
"""
