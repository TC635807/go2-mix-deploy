"""Core data contracts for Go2 + Z1 Plan-A loco-manipulation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np

from ros2_controller.z1_arm import AdmittanceParams

ComplianceLevel = Literal["stiff", "normal", "soft", "z_only"]
SkillName = Literal["navigate_to", "pick", "place", "stow", "done"]


COMPLIANCE_PRESETS: Dict[ComplianceLevel, AdmittanceParams] = {
    "stiff": AdmittanceParams(
        k=(450.0, 450.0, 400.0, 30.0, 30.0, 30.0),
        d=(60.0, 60.0, 55.0, 8.0, 8.0, 8.0),
        m=(2.0, 2.0, 2.0, 0.5, 0.5, 0.5),
        axes=(1, 1, 1, 0, 0, 0),
        max_delta_pos=0.05,
    ),
    "normal": AdmittanceParams(
        k=(220.0, 220.0, 160.0, 25.0, 25.0, 25.0),
        d=(40.0, 40.0, 34.0, 6.0, 6.0, 6.0),
        m=(2.0, 2.0, 2.0, 0.5, 0.5, 0.5),
        axes=(1, 1, 1, 0, 0, 0),
        max_delta_pos=0.08,
    ),
    "soft": AdmittanceParams(
        k=(140.0, 140.0, 100.0, 20.0, 20.0, 20.0),
        d=(32.0, 32.0, 28.0, 6.0, 6.0, 6.0),
        m=(2.0, 2.0, 2.0, 0.5, 0.5, 0.5),
        axes=(1, 1, 1, 0, 0, 0),
        max_delta_pos=0.10,
    ),
    "z_only": AdmittanceParams(
        k=(400.0, 400.0, 110.0, 25.0, 25.0, 25.0),
        d=(55.0, 55.0, 30.0, 6.0, 6.0, 6.0),
        m=(2.0, 2.0, 2.0, 0.5, 0.5, 0.5),
        axes=(0, 0, 1, 0, 0, 0),
        max_delta_pos=0.10,
    ),
}


@dataclass
class SceneObject:
    obj_id: str
    color: str
    category: str
    zone: str
    pos_est: np.ndarray  # (3,) estimated world position (from RGB-D unprojection or detector)
    size: Tuple[float, float, float]  # half-extents (hx, hy, hz)
    mass_kg: float = 0.5


@dataclass
class SkillCall:
    skill: SkillName
    target_id: str = ""
    compliance: ComplianceLevel = "soft"
    force_limit_n: float = 25.0
    reason: str = ""


@dataclass
class OrchestratorMetrics:
    task_text: str = ""
    vlm_mode: str = "mock"
    object_mass_kg: float = 0.5
    success: bool = False
    fallen: bool = False
    grasp_acquired: bool = False
    placed_in_tray: bool = False
    total_time_s: float = 0.0
    max_ee_force_n: float = 0.0
    max_tilt_walk_deg: float = 0.0
    max_tilt_manip_deg: float = 0.0
    min_base_z_m: float = 999.0
    skill_log: List[str] = field(default_factory=list)
