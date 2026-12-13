"""HTTP Client for local LightOriginsHQ/LightNav-0.5 inference server."""

from __future__ import annotations

import base64
import io
import json
import urllib.request
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from PIL import Image


@dataclass
class LightNavPrediction:
    waypoints: np.ndarray               # (H, 3) robot-local [forward_m, lateral_m(+L), yaw_rad(+CCW)]
    is_stop: bool
    apos_xy: Optional[Tuple[int, int]]  # affordance pixel on 0..999 grid
    opos_xy: Optional[Tuple[int, int]]  # object pixel on 0..999 grid
    latency_ms: float
    text: str


class LightNavClient:
    """Zero-dependency client talking to local ``lightnav_http_server.py``."""

    def __init__(self, base_url: str = "http://127.0.0.1:8055", timeout_s: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        # Bypass HTTP proxy for localhost IPC!
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def health(self) -> bool:
        try:
            with self._opener.open(f"{self.base_url}/health", timeout=3.0) as r:
                return r.status == 200
        except Exception:
            return False

    def reset(self, instruction: str, max_lin_vel: float = 0.55, max_ang_vel: float = 0.70) -> None:
        payload = json.dumps(
            {"instruction": instruction, "max_lin_vel": max_lin_vel, "max_ang_vel": max_ang_vel}
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/reset",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with self._opener.open(req, timeout=self.timeout_s) as r:
            r.read()

    def step(self, rgb: np.ndarray, jpeg_quality: int = 85) -> LightNavPrediction:
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=jpeg_quality)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        payload = json.dumps({"rgb_b64": b64}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/step",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with self._opener.open(req, timeout=self.timeout_s) as r:
            d = json.loads(r.read().decode("utf-8"))
        return LightNavPrediction(
            waypoints=np.asarray(d["waypoints"], dtype=np.float64),
            is_stop=bool(d["is_stop"]),
            apos_xy=tuple(d["apos_xy"]) if d.get("apos_xy") is not None else None,
            opos_xy=tuple(d["opos_xy"]) if d.get("opos_xy") is not None else None,
            latency_ms=float(d.get("latency_ms", 0.0)),
            text=str(d.get("text", "")),
        )

    def ground(self, rgb: np.ndarray, target_desc: str, jpeg_quality: int = 90) -> Tuple[Optional[Tuple[int, int]], str, float]:
        """Direct 2D visual grounding using LightNav-0.5's underlying Qwen3.5 VLM (u, v in 0..1000)."""
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=jpeg_quality)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        payload = json.dumps({"rgb_b64": b64, "target": target_desc}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/ground",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with self._opener.open(req, timeout=self.timeout_s) as r:
            d = json.loads(r.read().decode("utf-8"))
        uv = tuple(d["uv_1000"]) if d.get("uv_1000") is not None else None
        return uv, str(d.get("raw_text", "")), float(d.get("latency_ms", 0.0))
