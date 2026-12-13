"""Onboard RGB-D Perception for Go2 + Z1 mobile manipulation (zero ground-truth pose cheating).

Renders RGB + metric depth from ``head_cam`` or ``wrist_cam`` using ``mujoco.Renderer``
and unprojects detected target pixels ``(u, v, depth_m)`` into ``base_link`` and ``odom`` frames.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import mujoco
import numpy as np


@dataclass
class PerceptionResult:
    found: bool
    camera: str
    target_color: str
    pos_base: np.ndarray        # (3,) in base_link frame (m)
    pos_odom: np.ndarray        # (3,) in odom/world frame (m)
    pixel_uv: Tuple[float, float]
    depth_m: float
    pixel_count: int


class OnboardRGBDPerception:
    """Simulated onboard RGB-D sensor (e.g. RealSense D435i on head / wrist)."""

    def __init__(self, model: mujoco.MjModel, width: int = 320, height: int = 240):
        self.model = model
        self.width = int(width)
        self.height = int(height)
        self._rgb_renderer = mujoco.Renderer(model, height=self.height, width=self.width)
        self._depth_renderer = mujoco.Renderer(model, height=self.height, width=self.width)
        self._depth_renderer.enable_depth_rendering()
        self._base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")

    def close(self) -> None:
        self._rgb_renderer.close()
        self._depth_renderer.close()

    def capture(self, data: mujoco.MjData, camera_name: str = "head_cam") -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(rgb_uint8[H,W,3], depth_m_float32[H,W])``."""
        self._rgb_renderer.update_scene(data, camera=camera_name)
        rgb = self._rgb_renderer.render().copy()
        self._depth_renderer.update_scene(data, camera=camera_name)
        depth = self._depth_renderer.render().copy().astype(np.float64)
        return rgb, depth

    def unproject_pixel(
        self,
        data: mujoco.MjData,
        camera_name: str,
        u: float,
        v: float,
        depth_m: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Unproject image pixel ``(u, v)`` + metric depth ``z_cam = depth_m`` -> ``(p_base, p_odom)``.

        MuJoCo camera convention:
        - ``+X_cam`` right, ``+Y_cam`` up, ``-Z_cam`` forward (optical axis).
        - Image pixel ``u`` increases right, ``v`` increases down.
        """
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        fovy_rad = math.radians(float(self.model.cam_fovy[cam_id]))
        fy = 0.5 * self.height / math.tan(0.5 * fovy_rad)
        fx = fy  # square pixels
        cx = 0.5 * (self.width - 1.0)
        cy = 0.5 * (self.height - 1.0)

        x_cam = (u - cx) * depth_m / fx
        y_cam = -(v - cy) * depth_m / fy
        z_cam = -depth_m
        p_cam = np.array([x_cam, y_cam, z_cam], dtype=np.float64)

        cam_pos = np.asarray(data.cam_xpos[cam_id], dtype=np.float64)
        cam_rot = np.asarray(data.cam_xmat[cam_id], dtype=np.float64).reshape(3, 3)
        p_odom = cam_pos + cam_rot @ p_cam

        base_pos = np.asarray(data.xpos[self._base_bid], dtype=np.float64)
        base_rot = np.asarray(data.xmat[self._base_bid], dtype=np.float64).reshape(3, 3)
        p_base = base_rot.T @ (p_odom - base_pos)
        return p_base, p_odom

    @staticmethod
    def _color_mask(rgb: np.ndarray, color: str) -> np.ndarray:
        r = rgb[:, :, 0].astype(np.int16)
        g = rgb[:, :, 1].astype(np.int16)
        b = rgb[:, :, 2].astype(np.int16)
        c = color.lower()
        if c == "red":
            return (r > 135) & (r - g > 55) & (r - b > 55)
        if c == "green":
            return (g > 115) & (g - r > 35) & (g - b > 25)
        if c in ("yellow", "orange"):
            return (r > 155) & (g > 115) & (b < 85) & (r - b > 85)
        if c == "blue":
            return (b > 130) & (b - r > 45) & (b - g > 25)
        return np.zeros(rgb.shape[:2], dtype=bool)

    def localize_target(
        self,
        data: mujoco.MjData,
        target_color: str,
        camera_name: str = "head_cam",
        hint_uv_norm: Optional[Tuple[float, float]] = None,
        depth_offset_m: float = 0.0,
    ) -> PerceptionResult:
        """Detect a semantic target in RGB-D and return its 3D pose in ``base_link`` & ``odom``.

        Parameters
        ----------
        hint_uv_norm : optional (u_norm, v_norm) in [0, 1] from VLM; if provided, restricts search
            to a neighborhood around the VLM's visual grounding point.
        depth_offset_m : optional half-thickness added along the camera ray to estimate object center
            from its visible front surface (e.g. +0.032 m for a 6.8 cm takeout bag).
        """
        rgb, depth = self.capture(data, camera_name)
        mask = self._color_mask(rgb, target_color) & (depth > 0.12) & (depth < 3.0)

        if hint_uv_norm is not None:
            hu = float(hint_uv_norm[0]) * self.width
            hv = float(hint_uv_norm[1]) * self.height
            yy, xx = np.ogrid[: self.height, : self.width]
            roi = ((xx - hu) ** 2 + (yy - hv) ** 2) <= (0.22 * max(self.width, self.height)) ** 2
            if int(np.count_nonzero(mask & roi)) >= 8:
                mask = mask & roi

        ys, xs = np.nonzero(mask)
        if xs.size < 8:
            return PerceptionResult(
                found=False,
                camera=camera_name,
                target_color=target_color,
                pos_base=np.zeros(3),
                pos_odom=np.zeros(3),
                pixel_uv=(0.0, 0.0),
                depth_m=0.0,
                pixel_count=int(xs.size),
            )

        u = float(np.median(xs))
        v = float(np.median(ys))
        d_med = float(np.median(depth[ys, xs])) + float(depth_offset_m)
        p_base, p_odom = self.unproject_pixel(data, camera_name, u, v, d_med)
        return PerceptionResult(
            found=True,
            camera=camera_name,
            target_color=target_color,
            pos_base=p_base,
            pos_odom=p_odom,
            pixel_uv=(u, v),
            depth_m=d_med,
            pixel_count=int(xs.size),
        )
