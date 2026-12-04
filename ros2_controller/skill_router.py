"""Terrain-Action Skill Router (Plan A: Decoupled Multi-Expert + Smooth Blending).

Drop-in replacement for ``MixPolicyV2`` that wraps:
- ``rough_policy``  (Expert 1: general complex terrain — flat, stairs, boxes, rough, slopes)
- ``stones_policy`` (Expert 2: sparse stepping stones / deep-pit footholds)

Routing is computed directly from the 25x17@5cm height scan inside ``obs``:
1. Detects deep-pit + discrete-island signature (``pit_frac >= enter_pit_frac`` and
   ``stone_frac >= min_stone_frac``) without false-triggering on stairs or boxes.
2. Uses asymmetric hysteresis (fast enter ~0.12s, conservative exit ~0.50s) to prevent chatter.
3. Linearly blends actions over ``blend_steps`` (~0.10s) during transitions so joint targets
   remain C0-continuous with zero torque spikes.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ros2_controller.mix_v2 import MixPolicyV2


class TerrainSkillRouterV2:
    """Drop-in ``MixPolicyV2``-compatible router between general-rough and stepping-stones experts."""

    def __init__(
        self,
        rough_policy: MixPolicyV2,
        stones_policy: MixPolicyV2,
        *,
        pit_depth_m: float = 0.16,
        stone_band_m: float = 0.08,
        enter_pit_frac: float = 0.14,
        exit_pit_frac: float = 0.07,
        min_stone_frac: float = 0.15,
        enter_steps: int = 6,
        exit_steps: int = 25,
        blend_steps: int = 5,
    ):
        if rough_policy.obs_dim != stones_policy.obs_dim:
            raise ValueError(
                f"Expert obs_dim mismatch: rough={rough_policy.obs_dim} vs stones={stones_policy.obs_dim}"
            )
        self.rough = rough_policy
        self.stones = stones_policy

        # Expose standard MixPolicyV2 contract attributes so MixControllerV2 & evaluators work unchanged
        self.layout = rough_policy.layout
        self.meta = dict(rough_policy.meta, router="terrain_skill_router_v2")
        self.obs_dim = rough_policy.obs_dim
        self.action_dim = rough_policy.action_dim
        self.action_scale = rough_policy.action_scale
        self.soft_limit_factor = rough_policy.soft_limit_factor
        self.scan_nx = rough_policy.scan_nx
        self.scan_ny = rough_policy.scan_ny
        self.scan_n = rough_policy.scan_n
        self.proprio_dim = rough_policy.proprio_dim
        self.history_len = rough_policy.history_len
        self.past_frames = rough_policy.past_frames
        self.deploy_to_isaac = rough_policy.deploy_to_isaac
        self.isaac_to_deploy = rough_policy.isaac_to_deploy

        self._scan_scale = float(self.layout["scan"]["scale"])
        # Precompute forward-region mask (x >= 0.05 m) so rear stair risers never trigger pit detection
        xr = self.layout["scan"]["x_range"]
        xs = np.linspace(float(xr[0]), float(xr[1]), self.scan_nx)
        # ordering="yx" -> reshape (nx, ny)
        fwd_2d = np.repeat((xs >= 0.05)[:, None], self.scan_ny, axis=1)
        self._fwd_mask = fwd_2d.reshape(-1)

        self.pit_depth_m = float(pit_depth_m)
        self.stone_band_m = float(stone_band_m)
        self.enter_pit_frac = float(enter_pit_frac)
        self.exit_pit_frac = float(exit_pit_frac)
        self.min_stone_frac = float(min_stone_frac)
        self.enter_steps = max(1, int(enter_steps))
        self.exit_steps = max(1, int(exit_steps))
        self.blend_steps = max(1, int(blend_steps))

        self.reset()

    @classmethod
    def from_npz(cls, rough_path: str, stones_path: str, **kwargs) -> "TerrainSkillRouterV2":
        return cls(MixPolicyV2.from_npz(rough_path), MixPolicyV2.from_npz(stones_path), **kwargs)

    def reset(self) -> None:
        self.active_expert: str = "rough"  # "rough" or "stones"
        self.alpha: float = 0.0            # 0.0 = pure rough, 1.0 = pure stones
        self._enter_cnt: int = 0
        self._exit_cnt: int = 0
        self.last_pit_frac: float = 0.0
        self.last_stone_frac: float = 0.0
        self.n_switches: int = 0

    def detect_stones(self, obs: np.ndarray) -> tuple[bool, float, float]:
        """Inspect forward height scan inside ``obs`` for deep-pit + discrete-island signature."""
        p = self.proprio_dim
        n = self.scan_n
        scan_h = np.asarray(obs[p : p + n], dtype=np.float64) / self._scan_scale
        scan_m = np.asarray(obs[p + n : p + 2 * n], dtype=np.float64)

        fwd = self._fwd_mask
        sh_f = scan_h[fwd]
        sm_f = scan_m[fwd]
        valid_f = sm_f > 0.5
        if not np.any(valid_f):
            return False, 0.0, 0.0

        # Upper-surface reference in forward window (smaller ray distance = higher stone top)
        surface_d = float(np.percentile(sh_f[valid_f], 25))
        # True stepping-stone pits drop >= 0.25 m below stone surface (near scan clip +0.35 m),
        # whereas stair treads step gradually by 0.10-0.16 m.
        deep_thresh = max(self.pit_depth_m, 0.25)
        pit_mask = (sh_f > surface_d + deep_thresh) | (~valid_f)
        stone_mask = valid_f & (sh_f <= surface_d + self.stone_band_m)

        pit_frac = float(np.mean(pit_mask))
        stone_frac = float(np.mean(stone_mask))
        thresh = self.exit_pit_frac if self.active_expert == "stones" else self.enter_pit_frac
        is_stones = (pit_frac >= thresh) and (stone_frac >= self.min_stone_frac)
        return is_stones, pit_frac, stone_frac

    def act(self, obs: np.ndarray) -> np.ndarray:
        is_stones, pit_frac, stone_frac = self.detect_stones(obs)
        self.last_pit_frac = pit_frac
        self.last_stone_frac = stone_frac

        if self.active_expert == "rough":
            if is_stones:
                self._enter_cnt += 1
                if self._enter_cnt >= self.enter_steps:
                    self.active_expert = "stones"
                    self._enter_cnt = 0
                    self._exit_cnt = 0
                    self.n_switches += 1
            else:
                self._enter_cnt = 0
        else:
            if not is_stones:
                self._exit_cnt += 1
                if self._exit_cnt >= self.exit_steps:
                    self.active_expert = "rough"
                    self._exit_cnt = 0
                    self._enter_cnt = 0
                    self.n_switches += 1
            else:
                self._exit_cnt = 0

        target_alpha = 1.0 if self.active_expert == "stones" else 0.0
        step = 1.0 / float(self.blend_steps)
        if self.alpha < target_alpha:
            self.alpha = min(target_alpha, self.alpha + step)
        elif self.alpha > target_alpha:
            self.alpha = max(target_alpha, self.alpha - step)

        # Avoid double inference when completely settled on one expert
        if self.alpha <= 1e-6:
            return self.rough.act(obs)
        if self.alpha >= 1.0 - 1e-6:
            return self.stones.act(obs)
        a_rough = self.rough.act(obs)
        a_stones = self.stones.act(obs)
        return (1.0 - self.alpha) * a_rough + self.alpha * a_stones
