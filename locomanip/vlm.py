"""Slow-loop VLM / LLM task planner (OpenAI-compatible API + deterministic MockVLM).

Strictly outputs structured ``SkillCall`` sequences (never joint angles or torques).
"""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.request
from typing import Dict, List, Optional

import numpy as np

from .types import ComplianceLevel, SceneObject, SkillCall


def _encode_png_b64(rgb: np.ndarray) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class MockVLMPlanner:
    """Deterministic offline planner following the exact same SkillCall schema as API VLM."""

    def plan(self, instruction: str, objects: Dict[str, SceneObject], holding: Optional[str]) -> List[SkillCall]:
        text = instruction.lower()
        # Infer compliance preset from natural language cues
        compliance: ComplianceLevel = "normal"
        if any(k in text for k in ("轻", "柔", "易碎", "soft", "gentle", "fragile")):
            compliance = "soft"
        elif any(k in text for k in ("紧", "重", "刚", "stiff", "heavy", "firm")):
            compliance = "stiff"
        elif any(k in text for k in ("竖直", "下压", "z_only")):
            compliance = "z_only"

        # Match target graspable object
        target_obj = "box_red"
        for oid, obj in objects.items():
            if obj.category == "container":
                continue
            if oid in text or obj.color in text or (obj.color == "red" and "红" in text) or (obj.color == "blue" and "蓝" in text):
                target_obj = oid
                break

        # Match destination container
        target_dst = "tray_target"
        for oid, obj in objects.items():
            if obj.category == "container":
                target_dst = oid
                break

        force_lim = 22.0 if compliance == "soft" else 35.0
        plan: List[SkillCall] = []
        if holding is None:
            plan.append(SkillCall("navigate_to", target_id=target_obj, compliance=compliance, force_limit_n=force_lim, reason="接近目标物体所在工作台"))
            plan.append(SkillCall("pick", target_id=target_obj, compliance=compliance, force_limit_n=force_lim, reason=f"导纳柔顺抓取 {target_obj}"))
            plan.append(SkillCall("stow", target_id="", compliance="normal", force_limit_n=force_lim, reason="收臂至低重心搬运姿态"))
        plan.append(SkillCall("navigate_to", target_id=target_dst, compliance=compliance, force_limit_n=force_lim, reason=f"搬运前往目标区 {target_dst}"))
        plan.append(SkillCall("place", target_id=target_dst, compliance=compliance, force_limit_n=force_lim, reason=f"导纳柔顺放置到 {target_dst}"))
        plan.append(SkillCall("stow", target_id="", compliance="normal", force_limit_n=force_lim, reason="收臂复位"))
        plan.append(SkillCall("done", reason="任务完成"))
        return plan


class OpenAIVLMPlanner:
    """OpenAI-compatible multimodal VLM planner (falls back to MockVLM if env vars unset)."""

    def __init__(self, api_url: Optional[str] = None, api_key: Optional[str] = None, model: Optional[str] = None):
        self.api_url = api_url or os.environ.get("VLM_API_URL") or os.environ.get("AI_API_URL") or ""
        self.api_key = api_key or os.environ.get("VLM_API_KEY") or os.environ.get("AI_API_KEY") or ""
        self.model = model or os.environ.get("VLM_MODEL") or os.environ.get("AI_MODEL") or "gpt-4o-mini"
        self._fallback = MockVLMPlanner()

    def plan(
        self,
        instruction: str,
        objects: Dict[str, SceneObject],
        holding: Optional[str],
        rgb_image: Optional[np.ndarray] = None,
    ) -> List[SkillCall]:
        if not self.api_url or not self.api_key:
            return self._fallback.plan(instruction, objects, holding)

        scene_summary = [
            {"id": o.obj_id, "color": o.color, "category": o.category, "zone": o.zone}
            for o in objects.values()
        ]
        prompt = (
            "You are a mobile manipulator task planner for Go2+Z1. Return ONLY a JSON array of steps: "
            "[{\"skill\": \"navigate_to|pick|stow|place|done\", \"target_id\": \"...\", "
            "\"compliance\": \"stiff|normal|soft|z_only\", \"reason\": \"...\"}].\n"
            f"Scene objects: {json.dumps(scene_summary, ensure_ascii=False)}\n"
            f"Currently holding: {holding}\n"
            f"User instruction: {instruction}"
        )
        content = [{"type": "text", "text": prompt}]
        if rgb_image is not None:
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_encode_png_b64(rgb_image)}"}})

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.1,
        }
        req = urllib.request.Request(
            self.api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            raw = body["choices"][0]["message"]["content"].strip()
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            items = json.loads(raw)
            return [
                SkillCall(
                    skill=it["skill"],
                    target_id=it.get("target_id", ""),
                    compliance=it.get("compliance", "soft"),
                    reason=it.get("reason", ""),
                )
                for it in items
            ]
        except Exception:
            return self._fallback.plan(instruction, objects, holding)
