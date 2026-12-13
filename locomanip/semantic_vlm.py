"""Genuine Multimodal Semantic VLM Planner with Async Non-Blocking Worker & Latency Telemetry.

Uses OpenCode Go (OpenAI-compatible ``deepseek-v4.1-flash``) with real onboard ``head_cam`` RGB
images. The VLM observes the live camera frame, reasons about the causal relationship between the
user's instruction, physical constraints (e.g. closed door blocks stairwell, fragile food needs soft
admittance, arm should be stowed before stairs), and outputs the next structured SkillCall(s).
"""

from __future__ import annotations

import base64
import io
import json
import os
import threading
import time
import urllib.request
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from .types import ComplianceLevel, SkillCall

DEFAULT_API_URL = "https://opencode.ai/zen/go/v1/chat/completions"
DEFAULT_MODEL = "deepseek-v4.1-flash"


def load_dotenv_if_needed(env_path: Optional[str] = None) -> None:
    """Load key=value pairs from repo ``.env`` into ``os.environ`` if not already set."""
    candidates = [env_path] if env_path else [
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"),
        os.path.join(os.getcwd(), ".env"),
    ]
    for path in candidates:
        if not path or not os.path.isfile(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                for raw_line in f:
                    line = raw_line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip('"').strip("'")
                    if k and k not in os.environ:
                        os.environ[k] = v
            return
        except OSError:
            continue


@dataclass
class VLMDecision:
    visual_observation: str
    semantic_reasoning: str
    skills: List[SkillCall]
    latency_s: float
    payload_kb: float
    used_fallback: bool = False
    raw_content: str = ""
    epoch: int = 0


def encode_jpeg_b64(rgb: np.ndarray, size: tuple[int, int] = (320, 240), quality: int = 75) -> tuple[str, float]:
    """Downscale + JPEG-compress onboard RGB frame to minimize VLM upload & vision-token latency."""
    img = Image.fromarray(rgb)
    if img.size != size:
        img = img.resize(size, Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    raw = buf.getvalue()
    return base64.b64encode(raw).decode("ascii"), len(raw) / 1024.0


SYSTEM_PROMPT = """You are the high-level multimodal semantic planner for a Unitree Go2 quadruped robot equipped with a Unitree Z1 6-DoF arm and 6D Cartesian admittance control.

You receive:
1. A LIVE onboard head_cam RGB image from the robot.
2. The user's natural-language task instruction.
3. The robot's current semantic state (zone, holding, arm_stowed, recent action history).
4. The building's semantic topology (NOT a script — you must reason from visual + physical causality).

Building semantic topology:
- Zones:
  * "2f_apartment": 2nd-floor apartment where the robot starts and where "dropoff_tray" (green tray on wooden table) is located.
  * "2f_door": doorway separating "2f_apartment" from "2f_landing". Has an outward-swinging wooden door with a yellow push bar ("door_handle"). Physically, the robot CANNOT walk through the doorway to the stairs if the door is closed!
  * "2f_landing" <-> "1f_lobby": connected by a staircase. Carrying an object or walking on stairs requires the arm to be stowed ("stow") for low center-of-mass stability.
  * "1f_lobby": 1st-floor lobby containing the blue takeout counter where "takeout_bag" (red takeout bag) is placed.

Available skills (emit ONLY valid JSON):
- {"skill": "navigate_to", "target_id": "door_front" | "1f_takeout" | "2f_dropoff", "compliance": "normal", "reason": "..."}
  * "door_front": stand in front of the 2F door to inspect/open it.
  * "1f_takeout": walk through the open 2F door, descend the stairs, and stop in front of the 1F takeout counter. (Requires door to be open and arm stowed!)
  * "2f_dropoff": ascend the stairs back to 2F and stop in front of the 2F dropoff table. (Requires arm stowed!)
- {"skill": "open_door", "target_id": "door_handle", "compliance": "normal" | "stiff", "reason": "..."}
  * Must already be at "door_front". Uses Z1 admittance push on the yellow handle to swing the door open.
- {"skill": "pick", "target_id": "takeout_bag", "compliance": "soft" | "normal" | "stiff", "reason": "..."}
  * Must already be at "1f_takeout". Visually localizes with RGB-D and grasps the bag. Use "soft" if user mentions soup/drinks/fragile/gentle.
- {"skill": "place", "target_id": "dropoff_tray", "compliance": "soft" | "normal" | "stiff", "reason": "..."}
  * Must already be at "2f_dropoff" and holding an object. Visually localizes green tray and places gently.
- {"skill": "stow", "target_id": "", "compliance": "normal", "reason": "..."}
  * Folds arm into compact low-CoM carry pose.
- {"skill": "done", "target_id": "", "compliance": "normal", "reason": "..."}
  * Call when the entire user goal is satisfied.

Output STRICTLY a compact JSON object (keep visual_observation and semantic_reasoning concise, <= 1 short sentence each):
{
  "visual_observation": "<1 short sentence: what you literally see in head_cam>",
  "semantic_reasoning": "<1 short sentence: causal link between instruction, visual evidence, and next skill>",
  "next_skills": [
    {"skill": "...", "target_id": "...", "compliance": "soft|normal|stiff", "reason": "<short>"}
  ]
}
Emit ONLY the immediate next 1 or 2 skills needed before the next visual checkpoint (do NOT dump the entire mission at once; you will receive a fresh camera image after these skills execute)."""


class SemanticVLMPlanner:
    """Real OpenCode Go multimodal VLM planner with async worker support."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_url: Optional[str] = None,
        model: Optional[str] = None,
        reasoning_effort: str = "low",
        timeout_s: float = 30.0,
    ):
        load_dotenv_if_needed()
        self.api_key = api_key or os.environ.get("OPENCODE_API_KEY") or os.environ.get("VLM_API_KEY") or ""
        self.api_url = api_url or os.environ.get("VLM_API_URL") or DEFAULT_API_URL
        self.model = model or os.environ.get("VLM_MODEL") or DEFAULT_MODEL
        self.reasoning_effort = reasoning_effort
        self.timeout_s = float(timeout_s)
        self.session_id = f"go2-embodied-{uuid.uuid4().hex[:12]}"

    def chat_json(
        self,
        system_prompt: str,
        user_text: str,
        rgb_images: Optional[List[np.ndarray]] = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        timeout_s: Optional[float] = None,
        image_size: tuple[int, int] = (384, 288),
    ) -> tuple[Optional[Dict[str, Any]], str, float]:
        """Generic multimodal JSON call to OpenCode Go (deepseek-v4.1-flash)."""
        content: Any
        if rgb_images:
            blocks: List[Dict[str, Any]] = [{"type": "text", "text": user_text}]
            for img in rgb_images:
                b64, _ = encode_jpeg_b64(img, size=image_size, quality=78)
                blocks.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
            content = blocks
        else:
            content = user_text

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "response_format": {"type": "json_object"},
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort

        req = urllib.request.Request(
            self.api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "x-opencode-session": self.session_id,
                "User-Agent": "curl/8.0",
            },
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=float(timeout_s or self.timeout_s)) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            dt = time.perf_counter() - t0
            raw = (body["choices"][0]["message"].get("content") or "").strip()
            cleaned = raw
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            return json.loads(cleaned), raw, dt
        except Exception as e:
            return None, str(e), time.perf_counter() - t0

    def ground_bbox(
        self,
        rgb_image: np.ndarray,
        target_description: str,
        timeout_s: float = 20.0,
    ) -> Optional[Dict[str, Any]]:
        """
        Ask deepseek-v4.1-flash for normalized 2D bbox [xmin, ymin, xmax, ymax] (0..1000)
        and center point [u, v] of ``target_description`` in ``rgb_image``.
        """
        sys_p = (
            "You are a precise robotic visual grounding module. Given a live camera RGB image and a target description, "
            "locate the target in normalized image coordinates [0..1000] where (0,0) is top-left and (1000,1000) is bottom-right. "
            "Do NOT mistake empty checkered/tiled floor patterns or blank walls for the target; only set found=true when a genuine matching object/tray/table/door is visible. "
            "Output strict JSON:\n"
            '{"found": true/false, "bbox_1000": [xmin, ymin, xmax, ymax], "center_uv": [u, v], "confidence": 0.0..1.0, "reason": "..."}'
        )
        user_p = f"Locate object/landmark matching: {target_description!r}. If not clearly visible, set found=false."
        parsed, _raw, _dt = self.chat_json(
            sys_p,
            user_p,
            rgb_images=[rgb_image],
            max_tokens=1024,
            timeout_s=timeout_s,
            image_size=(480, 360),
        )
        if not parsed or not parsed.get("found", False):
            return None
        bbox = parsed.get("bbox_1000")
        if not isinstance(bbox, list) or len(bbox) != 4:
            return None
        x0, y0, x1, y1 = [int(np.clip(round(float(v)), 0, 1000)) for v in bbox]
        if x1 <= x0 + 6 or y1 <= y0 + 6:
            return None
        uv = parsed.get("center_uv")
        if isinstance(uv, list) and len(uv) == 2:
            u = int(np.clip(round(float(uv[0])), x0, x1))
            v = int(np.clip(round(float(uv[1])), y0, y1))
        else:
            u = (x0 + x1) // 2
            v = (y0 + y1) // 2
        return {
            "found": True,
            "bbox_1000": (x0, y0, x1, y1),
            "uv_1000": (u, v),
            "confidence": float(parsed.get("confidence", 0.7)),
            "reason": str(parsed.get("reason", "")),
        }

    def decide_sync(
        self,
        instruction: str,
        rgb_image: np.ndarray,
        robot_state: Dict[str, Any],
        epoch: int = 0,
    ) -> VLMDecision:
        """Query the VLM synchronously with live head_cam JPEG + semantic state."""
        b64_jpg, kb = encode_jpeg_b64(rgb_image, size=(320, 240), quality=75)
        user_text = (
            f"User instruction: {instruction}\n"
            f"Current robot state: {json.dumps(robot_state, ensure_ascii=False)}\n"
            "Inspect the attached live head_cam image and decide the immediate next skill(s)."
        )
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_jpg}"}},
                    ],
                },
            ],
            "temperature": 0.0,
            "max_tokens": 1536,
            "response_format": {"type": "json_object"},
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort

        req = urllib.request.Request(
            self.api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "x-opencode-session": self.session_id,
                "User-Agent": "curl/8.0",
            },
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            dt = time.perf_counter() - t0
            raw = (body["choices"][0]["message"].get("content") or "").strip()
            cleaned = raw
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            parsed = json.loads(cleaned)
            skills: List[SkillCall] = []
            for it in parsed.get("next_skills", []):
                comp = it.get("compliance", "normal")
                if comp not in ("stiff", "normal", "soft", "z_only"):
                    comp = "normal"
                flim = 22.0 if comp == "soft" else 35.0
                skills.append(
                    SkillCall(
                        skill=str(it["skill"]),
                        target_id=str(it.get("target_id", "")),
                        compliance=comp,  # type: ignore[arg-type]
                        force_limit_n=flim,
                        reason=str(it.get("reason", "")),
                    )
                )
            return VLMDecision(
                visual_observation=str(parsed.get("visual_observation", "")),
                semantic_reasoning=str(parsed.get("semantic_reasoning", "")),
                skills=skills,
                latency_s=dt,
                payload_kb=kb,
                used_fallback=False,
                raw_content=raw,
                epoch=epoch,
            )
        except Exception as e:
            dt = time.perf_counter() - t0
            return VLMDecision(
                visual_observation=f"[VLM API error: {e}]",
                semantic_reasoning="Fallback triggered due to API/parse error",
                skills=[],
                latency_s=dt,
                payload_kb=kb,
                used_fallback=True,
                raw_content=str(e),
                epoch=epoch,
            )


class AsyncVLMWorker:
    """Non-blocking background worker with epoch guard so 500 Hz control never stalls."""

    def __init__(self, planner: SemanticVLMPlanner):
        self.planner = planner
        self._lock = threading.Lock()
        self._epoch: int = 0
        self._busy: bool = False
        self._result: Optional[VLMDecision] = None

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._busy

    def invalidate(self) -> None:
        """Advance epoch (e.g. on safety event) so any in-flight stale VLM reply is dropped."""
        with self._lock:
            self._epoch += 1
            self._result = None

    def submit(self, instruction: str, rgb_image: np.ndarray, robot_state: Dict[str, Any]) -> int:
        with self._lock:
            self._epoch += 1
            ep = self._epoch
            self._busy = True
            self._result = None
        rgb_copy = rgb_image.copy()
        state_copy = json.loads(json.dumps(robot_state))

        def _run() -> None:
            dec = self.planner.decide_sync(instruction, rgb_copy, state_copy, epoch=ep)
            with self._lock:
                if ep == self._epoch:
                    self._result = dec
                self._busy = False

        t = threading.Thread(target=_run, daemon=True)
        t.start()
        return ep

    def poll(self) -> Optional[VLMDecision]:
        with self._lock:
            if self._result is not None:
                res = self._result
                self._result = None
                return res
            return None
