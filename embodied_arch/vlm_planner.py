"""
Scene-Agnostic Natural Language VLM Task Planner & Inner-Monologue Failure Replanner.

Powered by ``deepseek-v4.1-flash`` (via ``SemanticVLMPlanner`` and ``.env`` config):
  - Accepts arbitrary natural-language instructions in unknown, randomized environments.
  - Combines live RGB camera frames, online ``SemanticSceneGraph`` memory, and frontier
    exploration coordinates — zero hardcoded room names, zones, or object coordinates.
  - Compiles high-level skill plans into reactive Behavior Trees (``behavior_tree.py``).
  - Performs closed-loop Inner-Monologue failure diagnosis & BT replanning when a
    navigation stall, occlusion, force collision, or grasp miss occurs.
"""

from __future__ import annotations

import inspect
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from locomanip.semantic_vlm import SemanticVLMPlanner

from .behavior_tree import (
    Action,
    BTNode,
    BTRunner,
    Blackboard,
    Condition,
    Fallback,
    ReactiveSequence,
    RetryWithRecovery,
    Sequence,
    Status,
    Timeout,
)


SkillOp = Literal[
    "scan_find",
    "frontier_explore",
    "approach",
    "pick",
    "place",
    "push_door",
    "backup_recover",
    "re_scan",
]


@dataclass
class PlannedStep:
    op: str
    label: str
    prompt: str
    mode: str = "object"  # "object" | "surface" | "door"
    reason: str = ""


@dataclass
class TaskPlan:
    instruction: str
    reasoning: str
    steps: List[PlannedStep] = field(default_factory=list)
    latency_s: float = 0.0
    used_fallback: bool = False
    raw_content: str = ""


@dataclass
class ReplanDecision:
    strategy: str  # "retry_rescan" | "invalidate_and_explore" | "backup_and_reapproach" | "replace_steps" | "abort"
    diagnosis: str
    steps: List[PlannedStep] = field(default_factory=list)
    invalidate_label: str = ""
    latency_s: float = 0.0
    used_fallback: bool = False


PLAN_SYSTEM_PROMPT = """You are the high-level embodied task planner for a Unitree Go2 quadruped with a 6-DoF Z1 arm.
Your job is to translate ANY natural language instruction into a sequence of scene-agnostic robot skills,
given the current live camera RGB image, the online 3D SemanticSceneGraph (may be partial or empty),
unexplored ESDF frontier coordinates, and robot state (position, yaw, carrying_object).

Available primitive operations:
1. {"op": "find_and_pick", "label": "<snake_case_id>", "prompt": "<concise visual description for VLM grounder>", "mode": "object"}
   - Finds target (by scanning or exploring frontiers if unseen), navigates to an obstacle-free stance pose, and picks it using coupled Whole-Body Stance QP-WBC.
2. {"op": "find_and_place", "label": "<snake_case_id>", "prompt": "<concise visual description of dropoff surface/tray/table/bin>", "mode": "surface"}
   - Finds placement target (scanning/exploring if unseen), approaches safely, and gently places held object.
3. {"op": "open_door", "label": "<snake_case_id>", "prompt": "<concise visual description of door/hinge/handle>", "mode": "door"}
   - Finds door, approaches, and pushes door open so navigation paths clear.
4. {"op": "approach", "label": "<snake_case_id>", "prompt": "<visual description>", "mode": "object"}
   - Navigates safely to target without grasping.
5. {"op": "scan_find", "label": "<snake_case_id>", "prompt": "<visual description>", "mode": "object|surface|door"}
   - Actively rotates body & wrist camera to detect and localize target into SemanticSceneGraph.

Rules:
- NEVER assume fixed world coordinates or room names not present in SceneGraph.
- Keep "label" consistent across pick -> place steps if referencing the same landmark.
- Keep "prompt" rich in visual attributes from the user command (color, shape, size, type), e.g. "red box or parcel on floor".
- Output STRICT JSON ONLY:
{
  "reasoning": "<1-2 sentences explaining task decomposition>",
  "steps": [
    {"op": "...", "label": "...", "prompt": "...", "mode": "object|surface|door", "reason": "..."}
  ]
}"""


REPLAN_SYSTEM_PROMPT = """You are the Inner-Monologue Failure Replanner for a Unitree Go2 + Z1 mobile manipulator.
A skill in the Behavior Tree failed. Inspect the live RGB camera image, failure telemetry, remaining plan,
current SemanticSceneGraph, and unexplored frontiers to recover autonomously without getting stuck.

Failure codes you may see:
- TARGET_NOT_FOUND: Visual scan / frontier explore failed to find target yet.
- TARGET_MOVED_OR_MISSING: Depth-frustum carving proved the object is no longer at its old remembered location (moved or dropped).
- OBJECT_DROPPED: Proprioceptive gripper slip monitor confirmed the carried object slipped out during transit (see robot_state.last_drop_pos_m).
- APPROACH_STALLED / NO_PATH: Base navigation stalled or no A* path (closed door, narrow obstacle, or hallucinated ghost node behind wall).
- GRASP_MISSED / INSUFFICIENT_POINTS: Grasp didn't close onto physical object or depth cluster was poor.
- FORCE_COLLISION: Arm hit an unexpected obstacle via torque-residual sensing.
- TARGET_UNREACHABLE: Arm IK out of reach from current stance pose.

Choose ONE recovery strategy and emit strict JSON:
{
  "diagnosis": "<concise physical explanation of why failure occurred>",
  "strategy": "retry_rescan | invalidate_and_explore | backup_and_reapproach | replace_steps | abort",
  "invalidate_label": "<label to mark stale/evict in SceneGraph, or empty string>",
  "steps": [
    {"op": "find_and_pick|find_and_place|open_door|approach|scan_find|backup_recover", "label": "...", "prompt": "...", "mode": "object|surface|door", "reason": "..."}
  ]
}
Guidance:
- If OBJECT_DROPPED or NOT_HOLDING -> the carried object is NO LONGER at its original table! Set invalidate_label to the dropped object's label, strategy="invalidate_and_explore" (or "replace_steps"), and prepend find_and_pick for that dropped object BEFORE find_and_place.
- If TARGET_MOVED_OR_MISSING -> set strategy="invalidate_and_explore" and invalidate_label="<target_label>" so the robot searches fresh instead of revisiting the empty old spot.
- If APPROACH_STALLED / NO_PATH and a closed door appears in RGB -> emit open_door before retrying remaining steps.
- If location looked wrong / ghost behind wall -> set strategy="invalidate_and_explore" and invalidate_label="<target_label>".
- If close to obstacle / FORCE_COLLISION -> set strategy="backup_and_reapproach" so robot backs up and re-scans.
- Inspect previous replan history if provided: NEVER repeat the exact same failing strategy without invalidating stale memory or changing approach.
- Include the COMPLETE remaining task steps needed after recovery."""


class VLMTaskPlanner:
    """Natural language VLM task planner + Inner-Monologue replanner using deepseek-v4.1-flash."""

    def __init__(
        self,
        vlm_client: Optional[SemanticVLMPlanner] = None,
        enable_online_vlm: bool = True,
    ):
        self.vlm = vlm_client or SemanticVLMPlanner()
        self.enable_online_vlm = bool(enable_online_vlm) and bool(self.vlm.api_key)

    @staticmethod
    def _slug(text: str, default: str = "target") -> str:
        s = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
        return s[:28] if s else default

    def _heuristic_plan(self, instruction: str) -> TaskPlan:
        """Generic offline verb-noun parser fallback (no scene-specific priors)."""
        low = instruction.lower()
        steps: List[PlannedStep] = []

        # Door handling
        if any(k in low for k in ("open the door", "open door", "push door", "打开门", "推开门", "开门")):
            steps.append(PlannedStep("open_door", "door", "closed door panel", mode="door", reason="open door first"))

        # Generic pick-and-place pattern: "... pick/grab/fetch <obj> ... place/put/deliver ... on/to <dest>"
        m_en = re.search(
            r"(?:pick(?:\s+up)?|grab|fetch|bring|take|get|deliver)\s+(?:the\s+|a\s+|an\s+)?(.+?)"
            r"(?:\s+(?:and|then)\s+(?:put|place|drop|deliver|set)\s+(?:it\s+)?)?"
            r"(?:\s+(?:on|onto|to|at|into)\s+(?:the\s+|a\s+|an\s+)?(.+))?$",
            low,
        )
        m_zh = re.search(
            r"(?:抓取|拿起|捡起|拿取|把)(.+?)(?:放到|放在|送到|搬到|去)(.+)$",
            instruction.strip(),
        )

        if m_zh:
            obj_desc = m_zh.group(1).strip(" ，。")
            dst_desc = m_zh.group(2).strip(" ，。")
            steps.append(PlannedStep("find_and_pick", self._slug(obj_desc, "object"), obj_desc, mode="object"))
            steps.append(PlannedStep("find_and_place", self._slug(dst_desc, "dropoff"), dst_desc, mode="surface"))
        elif m_en and m_en.group(1):
            obj_desc = re.sub(
                r"\s+(?:and|then)\s+(?:put|place|drop|deliver|set)(?:\s+it)?$",
                "",
                m_en.group(1).strip(" .,!?"),
            ).strip(" .,!?")
            dst_desc = (m_en.group(2) or "").strip(" .,!?")
            if dst_desc:
                steps.append(PlannedStep("find_and_pick", self._slug(obj_desc, "object"), obj_desc, mode="object"))
                steps.append(PlannedStep("find_and_place", self._slug(dst_desc, "dropoff"), dst_desc, mode="surface"))
            elif "go to" in low or "navigate" in low or "approach" in low:
                steps.append(PlannedStep("approach", self._slug(obj_desc, "target"), obj_desc, mode="object"))
            else:
                steps.append(PlannedStep("find_and_pick", self._slug(obj_desc, "object"), obj_desc, mode="object"))
        elif any(k in low for k in ("go to", "navigate to", "approach", "移动到", "前往", "走到")):
            tgt = re.sub(r"^(?:go to|navigate to|approach|移动到|前往|走到)\s*", "", low).strip(" .,!?") or "target"
            steps.append(PlannedStep("approach", self._slug(tgt, "target"), tgt, mode="object"))

        if not steps:
            steps.append(PlannedStep("scan_find", "target", instruction.strip(), mode="object", reason="inspect environment"))

        return TaskPlan(
            instruction=instruction,
            reasoning="Offline structured heuristic decomposition",
            steps=steps,
            used_fallback=True,
        )

    @staticmethod
    def _parse_steps(raw_steps: Any) -> List[PlannedStep]:
        out: List[PlannedStep] = []
        if not isinstance(raw_steps, list):
            return out
        for it in raw_steps:
            if not isinstance(it, dict) or not it.get("op"):
                continue
            op = str(it["op"]).strip()
            lbl = VLMTaskPlanner._slug(str(it.get("label") or it.get("prompt") or "target"))
            prompt = str(it.get("prompt") or lbl.replace("_", " "))
            mode = str(it.get("mode") or ("surface" if "place" in op else ("door" if "door" in op else "object")))
            if mode not in ("object", "surface", "door"):
                mode = "object"
            out.append(PlannedStep(op=op, label=lbl, prompt=prompt, mode=mode, reason=str(it.get("reason", ""))))
        return out

    def plan_from_instruction(
        self,
        instruction: str,
        rgb_image: Optional[np.ndarray],
        scene_graph_json: str = "[]",
        frontiers_xy: Optional[Sequence[Tuple[float, float]]] = None,
        robot_state: Optional[Dict[str, Any]] = None,
    ) -> TaskPlan:
        if not self.enable_online_vlm:
            return self._heuristic_plan(instruction)

        frontiers_fmt = [[round(float(x), 2), round(float(y), 2)] for x, y in (frontiers_xy or [])[:8]]
        user_p = (
            f"User instruction: {instruction}\n"
            f"Robot state: {json.dumps(robot_state or {}, ensure_ascii=False)}\n"
            f"Current SemanticSceneGraph: {scene_graph_json}\n"
            f"Unexplored frontiers (m): {json.dumps(frontiers_fmt)}\n"
            "Generate the high-level task plan."
        )
        imgs = [rgb_image] if rgb_image is not None else None
        parsed, raw, dt = self.vlm.chat_json(PLAN_SYSTEM_PROMPT, user_p, rgb_images=imgs, max_tokens=1536, timeout_s=25.0)
        steps = self._parse_steps((parsed or {}).get("steps"))
        if not parsed or not steps:
            fb = self._heuristic_plan(instruction)
            fb.latency_s = dt
            fb.raw_content = raw
            return fb

        return TaskPlan(
            instruction=instruction,
            reasoning=str(parsed.get("reasoning", "")),
            steps=steps,
            latency_s=dt,
            used_fallback=False,
            raw_content=raw,
        )

    def replan_on_failure(
        self,
        instruction: str,
        remaining_steps: List[PlannedStep],
        failed_step: Optional[PlannedStep],
        failure_code: str,
        failure_reason: str,
        rgb_image: Optional[np.ndarray],
        scene_graph_json: str = "[]",
        frontiers_xy: Optional[Sequence[Tuple[float, float]]] = None,
        robot_state: Optional[Dict[str, Any]] = None,
        replan_history: Optional[List[Dict[str, Any]]] = None,
    ) -> ReplanDecision:
        if not self.enable_online_vlm:
            # Deterministic offline Inner-Monologue fallback
            lbl = failed_step.label if failed_step else ""
            if "OBJECT_DROPPED" in failure_code or "NOT_HOLDING" in failure_code:
                base_steps = self._heuristic_plan(instruction).steps
                pick_step = next((s for s in base_steps if s.op in ("find_and_pick", "pick")), None)
                new_steps = list(remaining_steps)
                inv_lbl = lbl
                if pick_step is not None and (not new_steps or new_steps[0].op not in ("find_and_pick", "pick")):
                    new_steps = [pick_step] + new_steps
                    inv_lbl = pick_step.label
                return ReplanDecision(
                    strategy="invalidate_and_explore",
                    diagnosis=f"Offline recovery: object dropped in transit ({failure_code}); evict stale '{inv_lbl}' and re-pick from drop zone.",
                    invalidate_label=inv_lbl,
                    steps=new_steps,
                    used_fallback=True,
                )
            if "NOT_FOUND" in failure_code or "MOVED_OR_MISSING" in failure_code or "INSUFFICIENT" in failure_code:
                return ReplanDecision(
                    strategy="invalidate_and_explore",
                    diagnosis=f"Offline recovery: evict stale '{lbl}' and re-explore.",
                    invalidate_label=lbl,
                    steps=list(remaining_steps),
                    used_fallback=True,
                )
            return ReplanDecision(
                strategy="backup_and_reapproach",
                diagnosis=f"Offline recovery after {failure_code}: back up and retry.",
                invalidate_label=lbl if ("NO_PATH" in failure_code or "GRASP_MISSED" in failure_code) else "",
                steps=list(remaining_steps),
                used_fallback=True,
            )

        rem_json = [{"op": s.op, "label": s.label, "prompt": s.prompt, "mode": s.mode} for s in remaining_steps]
        fail_json = (
            {"op": failed_step.op, "label": failed_step.label, "prompt": failed_step.prompt, "mode": failed_step.mode}
            if failed_step
            else {}
        )
        frontiers_fmt = [[round(float(x), 2), round(float(y), 2)] for x, y in (frontiers_xy or [])[:8]]
        hist_fmt = [
            {
                "strategy": h.get("strategy", ""),
                "invalidate": h.get("invalidate", ""),
                "diagnosis": str(h.get("diagnosis", ""))[:140],
            }
            for h in (replan_history or [])[-4:]
        ]
        user_p = (
            f"Mission instruction: {instruction}\n"
            f"Failed step: {json.dumps(fail_json, ensure_ascii=False)}\n"
            f"Failure code: {failure_code}\n"
            f"Failure reason: {failure_reason}\n"
            f"Remaining steps: {json.dumps(rem_json, ensure_ascii=False)}\n"
            f"Robot state: {json.dumps(robot_state or {}, ensure_ascii=False)}\n"
            f"SemanticSceneGraph: {scene_graph_json}\n"
            f"Unexplored frontiers (m): {json.dumps(frontiers_fmt)}\n"
            f"Previous replans: {json.dumps(hist_fmt, ensure_ascii=False)}\n"
            "Diagnose the failure and emit JSON recovery."
        )
        imgs = [rgb_image] if rgb_image is not None else None
        parsed, raw, dt = self.vlm.chat_json(
            REPLAN_SYSTEM_PROMPT,
            user_p,
            rgb_images=imgs,
            max_tokens=1536,
            timeout_s=25.0,
        )
        if not parsed:
            return ReplanDecision(
                strategy="backup_and_reapproach",
                diagnosis=f"VLM replan parse/API error ({raw[:120]})",
                steps=list(remaining_steps),
                latency_s=dt,
                used_fallback=True,
            )
        new_steps = self._parse_steps(parsed.get("steps")) or list(remaining_steps)
        return ReplanDecision(
            strategy=str(parsed.get("strategy", "retry_rescan")),
            diagnosis=str(parsed.get("diagnosis", "")),
            steps=new_steps,
            invalidate_label=str(parsed.get("invalidate_label", "")),
            latency_s=dt,
            used_fallback=False,
        )


def _skill_ok(res: Any) -> bool:
    if isinstance(res, tuple):
        return len(res) > 0 and res[0] == Status.SUCCESS
    if isinstance(res, Status):
        return res == Status.SUCCESS
    return bool(res)


def compile_step_to_bt(rt: Any, step: PlannedStep, step_idx: int = 0) -> BTNode:
    """
    Compile one high-level ``PlannedStep`` into a reactive, timeout-guarded BT subtree
    with automatic scene-graph invalidation on retry.
    """
    lbl = step.label
    prompt = step.prompt
    mode = step.mode

    def _find_subtree() -> Fallback:
        def _is_known(b: Blackboard, _l: str = lbl) -> Tuple[bool, str]:
            if hasattr(rt, "beliefs"):
                return (rt.beliefs.get_target(_l) is not None, f"belief({_l})")
            return (rt.scene_graph.query(_l) is not None, f"query({_l})")

        def _run_explore(b: Blackboard, _l: str = lbl, _p: str = prompt, _m: str = mode) -> Tuple[Status, str]:
            ok = _skill_ok(rt.skill_frontier_explore(_l, _p, mode=_m, max_frontiers=3))
            if not ok and hasattr(rt, "beliefs") and getattr(rt.beliefs.robot, "object_dropped", False):
                b.data["pending_failure_code"] = "OBJECT_DROPPED"
                return Status.FAILURE, f"object_dropped_during_explore({_l})"
            return (Status.SUCCESS if ok else Status.FAILURE), f"explore({_l})"

        return Fallback(
            f"Find_{lbl}_{step_idx}",
            [
                Condition(
                    f"Known_{lbl}",
                    _is_known,
                    failure_code="TARGET_NOT_IN_GRAPH",
                ),
                Action(
                    f"Scan_{lbl}",
                    lambda b, _l=lbl, _p=prompt, _m=mode: (
                        Status.SUCCESS if _skill_ok(rt.skill_scan_and_ground(_l, _p, mode=_m)) else Status.FAILURE,
                        f"scan({_l})",
                    ),
                ),
                Timeout(
                    f"ExploreTimeout_{lbl}",
                    Action(f"Explore_{lbl}", _run_explore),
                    timeout_s=35.0,
                ),
            ],
        )

    def _call_approach(standoff: float) -> Any:
        fn = rt.skill_approach
        params = inspect.signature(fn).parameters
        kwargs: Dict[str, Any] = {"standoff_m": standoff}
        if "prompt" in params:
            kwargs["prompt"] = prompt
        if "mode" in params:
            kwargs["mode"] = mode
        return fn(lbl, **kwargs)

    def _approach_node(standoff: float, name_prefix: str = "ApproachTimeout") -> BTNode:
        if hasattr(rt, "create_reactive_approach_node"):
            inner: BTNode = rt.create_reactive_approach_node(lbl, prompt=prompt, mode=mode, timeout_s=32.0)
        else:
            inner = Action(
                f"Approach_{lbl}",
                lambda b, _so=standoff: (
                    Status.SUCCESS if _skill_ok(_call_approach(_so)) else Status.FAILURE,
                    f"approach({_l_lbl})",
                ),
            )
        return Timeout(f"{name_prefix}_{lbl}", inner, timeout_s=32.0)

    def _pick_node() -> BTNode:
        if hasattr(rt, "create_reactive_pick_node"):
            return Timeout(f"PickTimeout_{lbl}", rt.create_reactive_pick_node(lbl, prompt), timeout_s=35.0)
        return Action(
            f"Pick_{lbl}",
            lambda b, _l=lbl, _p=prompt: (
                Status.SUCCESS if _skill_ok(rt.skill_pick(_l, _p)) else Status.FAILURE,
                f"pick({_l})",
            ),
        )

    def _place_node() -> BTNode:
        if hasattr(rt, "create_reactive_place_node"):
            return Timeout(f"PlaceTimeout_{lbl}", rt.create_reactive_place_node(lbl, prompt), timeout_s=35.0)
        return Action(
            f"Place_{lbl}",
            lambda b, _l=lbl, _p=prompt: (
                Status.SUCCESS if _skill_ok(rt.skill_place(_l, _p)) else Status.FAILURE,
                f"place({_l})",
            ),
        )

    def _push_door_node() -> BTNode:
        if hasattr(rt, "create_reactive_push_door_node"):
            return Timeout(f"DoorTimeout_{lbl}", rt.create_reactive_push_door_node(lbl, prompt), timeout_s=38.0)
        return Timeout(
            f"DoorTimeout_{lbl}",
            Action(
                f"PushDoor_{lbl}",
                lambda b, _l=lbl, _p=prompt: (
                    Status.SUCCESS if _skill_ok(rt.skill_push_door(_l, _p)) else Status.FAILURE,
                    f"push_door({_l})",
                ),
            ),
            timeout_s=38.0,
        )

    def _guard_upright(child: BTNode) -> BTNode:
        if hasattr(rt, "diag"):
            return ReactiveSequence(
                f"Guarded_{child.name}",
                [
                    Condition(
                        "RobotUpright",
                        lambda b: (not bool(getattr(rt.diag, "fallen", False)), "upright"),
                        failure_code="ROBOT_FALLEN",
                    ),
                    child,
                ],
            )
        return child

    _l_lbl = lbl

    def _invalidate_node(bb: Blackboard, _attempt: int) -> None:
        # Distinguish hard eviction (target proven missing/not found) from soft NEEDS_REVERIFY
        # (target likely still in place after grasp miss / approach stall -> look directly back
        # at last_known_pos instead of wiping memory and spinning 360 degrees!).
        code = bb.last_failure_code or ""
        hard_missing = ("NOT_FOUND" in code) or ("MOVED_OR_MISSING" in code)
        soft_reverify = (
            "Approach" in bb.last_failure_node
            or "NO_PATH" in code
            or "STALLED" in code
            or "GRASP_MISSED" in code
        )
        if hard_missing:
            if hasattr(rt, "beliefs"):
                rt.beliefs.mark_stale(lbl)
            else:
                rt.scene_graph.mark_stale(lbl)
        elif soft_reverify:
            if hasattr(rt, "beliefs") and hasattr(rt.beliefs, "mark_needs_reverify"):
                rt.beliefs.mark_needs_reverify(lbl)
            elif hasattr(rt, "beliefs"):
                rt.beliefs.mark_stale(lbl)
            else:
                rt.scene_graph.mark_stale(lbl)
        if hasattr(rt, "skill_backup_escape"):
            rt.skill_backup_escape(duration_s=0.6)

    if step.op == "scan_find":
        find_bt: BTNode = _find_subtree()
        if getattr(rt, "holding_object", False) and hasattr(rt, "beliefs") and hasattr(rt.beliefs, "robot"):
            return _guard_upright(
                ReactiveSequence(
                    f"TransitDropGuardScan_{lbl}_{step_idx}",
                    [
                        Condition(
                            "NoTransitDrop",
                            lambda b: (not bool(rt.beliefs.robot.object_dropped), "no_transit_drop"),
                            failure_code="OBJECT_DROPPED",
                        ),
                        find_bt,
                    ],
                )
            )
        return find_bt

    if step.op == "backup_recover":
        return Action(
            f"BackupRecover_{step_idx}",
            lambda b: (
                Status.SUCCESS if _skill_ok(getattr(rt, "skill_backup_escape", lambda **_: True)(duration_s=1.0)) else Status.FAILURE,
                "backup_escape",
            ),
        )

    if step.op == "approach":
        return _guard_upright(
            RetryWithRecovery(
                f"RetryApproach_{lbl}_{step_idx}",
                Sequence(
                    f"Step_Approach_{lbl}_{step_idx}",
                    [
                        _find_subtree(),
                        _approach_node(0.45),
                    ],
                ),
                max_attempts=2,
                on_retry=_invalidate_node,
                yield_between_attempts=False,
            )
        )

    if step.op == "open_door":
        return _guard_upright(
            RetryWithRecovery(
                f"RetryDoor_{lbl}_{step_idx}",
                Sequence(
                    f"Step_OpenDoor_{lbl}_{step_idx}",
                    [
                        _find_subtree(),
                        _push_door_node(),
                    ],
                ),
                max_attempts=2,
                on_retry=_invalidate_node,
                yield_between_attempts=False,
            )
        )

    if step.op == "find_and_pick" or step.op == "pick":
        standoff = 0.42 if mode == "object" else 0.44
        return _guard_upright(
            RetryWithRecovery(
                f"RetryPick_{lbl}_{step_idx}",
                Sequence(
                    f"Step_Pick_{lbl}_{step_idx}",
                    [
                        _find_subtree(),
                        _approach_node(standoff),
                        _pick_node(),
                    ],
                ),
                max_attempts=2,
                on_retry=_invalidate_node,
                yield_between_attempts=False,
            )
        )

    if step.op in ("find_and_place", "find_place", "place"):
        seq_children: List[BTNode] = []
        if hasattr(rt, "holding_object"):
            seq_children.append(
                Condition(
                    "HoldingBeforePlace",
                    lambda b: (bool(rt.holding_object), "holding"),
                    failure_code="NOT_HOLDING",
                )
            )
        seq_children.extend(
            [
                _find_subtree(),
                _approach_node(0.44, name_prefix="ApproachPlaceTimeout"),
                _place_node(),
            ]
        )
        place_seq = RetryWithRecovery(
            f"RetryPlace_{lbl}_{step_idx}",
            Sequence(
                f"Step_Place_{lbl}_{step_idx}",
                seq_children,
            ),
            max_attempts=2,
            on_retry=_invalidate_node,
            yield_between_attempts=False,
        )
        # Guard entire find_and_place against proprioceptively confirmed mid-transit drop
        # (distinguishes unexpected transit drop from intentional RELEASE on the tray).
        if hasattr(rt, "beliefs") and hasattr(rt.beliefs, "robot"):
            place_guarded: BTNode = ReactiveSequence(
                f"TransitDropGuard_{lbl}_{step_idx}",
                [
                    Condition(
                        "NoTransitDrop",
                        lambda b: (not bool(rt.beliefs.robot.object_dropped), "no_transit_drop"),
                        failure_code="OBJECT_DROPPED",
                    ),
                    place_seq,
                ],
            )
        else:
            place_guarded = place_seq
        return _guard_upright(place_guarded)

    return _find_subtree()


__all__ = [
    "PlannedStep",
    "TaskPlan",
    "ReplanDecision",
    "VLMTaskPlanner",
    "compile_step_to_bt",
]
