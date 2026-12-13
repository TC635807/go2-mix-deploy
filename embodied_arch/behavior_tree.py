"""
Reactive Behavior Tree Engine for Autonomous Locomotion & Manipulation.

Supports both:
  - Non-blocking reactive ticks (``Status.RUNNING``, ``initialise/update/terminate``,
    ``halt()`` preemption, ``ReactiveSequence``, ``ReactiveFallback``, ``Parallel``,
    ``Timeout``, ``RetryWithRecovery``).
  - Backward-compatible synchronous ``BTNode.tick(bb)`` callers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple


class Status(str, Enum):
    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"
    RUNNING = "RUNNING"


@dataclass
class BTTraceEvent:
    t_sim: float
    node: str
    status: str
    reason: str = ""
    failure_code: str = ""


@dataclass
class Blackboard:
    sim_time_fn: Callable[[], float]
    data: Dict[str, Any] = field(default_factory=dict)
    trace: List[BTTraceEvent] = field(default_factory=list)
    last_failure_node: str = ""
    last_failure_code: str = ""
    last_failure_reason: str = ""
    abort_requested: bool = False
    abort_reason: str = ""

    def log(
        self,
        node: str,
        status: Status,
        reason: str = "",
        failure_code: str = "",
    ) -> None:
        t_val = round(float(self.sim_time_fn()), 2)
        if status == Status.FAILURE:
            code = failure_code or "FAILURE"
            self.last_failure_node = node
            self.last_failure_code = code
            self.last_failure_reason = reason
            self.trace.append(BTTraceEvent(t_val, node, status.value, reason, code))
        else:
            self.trace.append(BTTraceEvent(t_val, node, status.value, reason, failure_code))

    def clear_failure(self) -> None:
        self.last_failure_node = ""
        self.last_failure_code = ""
        self.last_failure_reason = ""

    def request_abort(self, reason: str = "external_abort") -> None:
        self.abort_requested = True
        self.abort_reason = reason


class BTNode:
    def __init__(self, name: str):
        self.name = name
        self._active = False
        self.status = Status.FAILURE

    def initialise(self, bb: Blackboard) -> None:
        """Called once before the first ``update()`` of a fresh activation."""

    def update(self, bb: Blackboard) -> Status:
        """Override in subclasses for non-blocking reactive execution."""
        raise NotImplementedError

    def terminate(self, bb: Blackboard, new_status: Status) -> None:
        """Called when transitioning out of RUNNING or being preempted."""

    def halt(self, bb: Blackboard) -> None:
        """Preempt this node and reset internal memory."""
        if self._active:
            self.terminate(bb, Status.FAILURE)
            self._active = False

    def tick(self, bb: Blackboard) -> Status:
        if bb.abort_requested:
            self.halt(bb)
            self.status = Status.FAILURE
            bb.log(self.name, Status.FAILURE, bb.abort_reason, "ABORTED")
            return Status.FAILURE
        if not self._active:
            self.initialise(bb)
            self._active = True
        status = self.update(bb)
        self.status = status
        if status != Status.RUNNING:
            self.terminate(bb, status)
            self._active = False
        return status


class Condition(BTNode):
    def __init__(
        self,
        name: str,
        fn: Callable[[Blackboard], Tuple[bool, str]],
        failure_code: str = "CONDITION_FALSE",
    ):
        super().__init__(name)
        self.fn = fn
        self.failure_code = failure_code

    def update(self, bb: Blackboard) -> Status:
        ok, reason = self.fn(bb)
        st = Status.SUCCESS if ok else Status.FAILURE
        bb.log(self.name, st, reason, "" if ok else self.failure_code)
        return st


class Action(BTNode):
    def __init__(
        self,
        name: str,
        fn: Callable[[Blackboard], Tuple[Status, str]],
        on_terminate: Optional[Callable[[Blackboard, Status], None]] = None,
    ):
        super().__init__(name)
        self.fn = fn
        self.on_terminate = on_terminate

    def update(self, bb: Blackboard) -> Status:
        st, reason = self.fn(bb)
        code = ""
        if st == Status.FAILURE:
            code = str(bb.data.get("pending_failure_code", "") or f"{self.name}_FAILED")
            bb.data.pop("pending_failure_code", None)
        bb.log(self.name, st, reason, code)
        return st

    def terminate(self, bb: Blackboard, new_status: Status) -> None:
        if self.on_terminate is not None:
            self.on_terminate(bb, new_status)


class _Composite(BTNode):
    def __init__(self, name: str, children: List[BTNode]):
        super().__init__(name)
        self.children = list(children)

    def halt(self, bb: Blackboard) -> None:
        for ch in self.children:
            ch.halt(bb)
        super().halt(bb)


class Sequence(_Composite):
    """Sequence with memory by default (resumes RUNNING child across ticks)."""

    def __init__(self, name: str, children: List[BTNode], memory: bool = True):
        super().__init__(name, children)
        self.memory = memory
        self._idx = 0

    def initialise(self, bb: Blackboard) -> None:
        self._idx = 0

    def update(self, bb: Blackboard) -> Status:
        start = self._idx if self.memory else 0
        for idx in range(start, len(self.children)):
            st = self.children[idx].tick(bb)
            if st == Status.RUNNING:
                self._idx = idx
                return Status.RUNNING
            if st == Status.FAILURE:
                for rest in range(idx + 1, len(self.children)):
                    self.children[rest].halt(bb)
                self._idx = 0
                return Status.FAILURE
        self._idx = 0
        return Status.SUCCESS

    def terminate(self, bb: Blackboard, new_status: Status) -> None:
        for ch in self.children:
            ch.halt(bb)
        self._idx = 0


class ReactiveSequence(_Composite):
    """
    Re-evaluates every child from index 0 on every tick.
    If any guard condition becomes FAILURE while a later child is RUNNING,
    the running child is immediately halted (preempted).
    """

    def __init__(self, name: str, children: List[BTNode]):
        super().__init__(name, children)

    def update(self, bb: Blackboard) -> Status:
        for idx, ch in enumerate(self.children):
            st = ch.tick(bb)
            if st == Status.RUNNING:
                for later in self.children[idx + 1 :]:
                    later.halt(bb)
                return Status.RUNNING
            if st == Status.FAILURE:
                for later in self.children[idx + 1 :]:
                    later.halt(bb)
                return Status.FAILURE
        return Status.SUCCESS

    def terminate(self, bb: Blackboard, new_status: Status) -> None:
        for ch in self.children:
            ch.halt(bb)


class Fallback(_Composite):
    """Selector / Fallback with optional memory across RUNNING ticks."""

    def __init__(self, name: str, children: List[BTNode], memory: bool = True):
        super().__init__(name, children)
        self.memory = memory
        self._idx = 0

    def initialise(self, bb: Blackboard) -> None:
        self._idx = 0

    def update(self, bb: Blackboard) -> Status:
        start = self._idx if self.memory else 0
        for idx in range(start, len(self.children)):
            st = self.children[idx].tick(bb)
            if st == Status.RUNNING:
                self._idx = idx
                return Status.RUNNING
            if st == Status.SUCCESS:
                for rest in range(idx + 1, len(self.children)):
                    self.children[rest].halt(bb)
                self._idx = 0
                return Status.SUCCESS
        self._idx = 0
        return Status.FAILURE

    def terminate(self, bb: Blackboard, new_status: Status) -> None:
        for ch in self.children:
            ch.halt(bb)
        self._idx = 0


class ReactiveFallback(_Composite):
    """Re-checks highest priority branches every tick; preempts lower branches on recovery."""

    def __init__(self, name: str, children: List[BTNode]):
        super().__init__(name, children)

    def update(self, bb: Blackboard) -> Status:
        for idx, ch in enumerate(self.children):
            st = ch.tick(bb)
            if st == Status.RUNNING:
                for later in self.children[idx + 1 :]:
                    later.halt(bb)
                return Status.RUNNING
            if st == Status.SUCCESS:
                for later in self.children[idx + 1 :]:
                    later.halt(bb)
                return Status.SUCCESS
        return Status.FAILURE

    def terminate(self, bb: Blackboard, new_status: Status) -> None:
        for ch in self.children:
            ch.halt(bb)


class Parallel(_Composite):
    """Ticks all active children concurrently until ``success_threshold`` succeed."""

    def __init__(self, name: str, children: List[BTNode], success_threshold: Optional[int] = None):
        super().__init__(name, children)
        self.success_threshold = (
            len(children) if success_threshold is None else max(1, int(success_threshold))
        )
        self._results: List[Optional[Status]] = []

    def initialise(self, bb: Blackboard) -> None:
        self._results = [None] * len(self.children)

    def update(self, bb: Blackboard) -> Status:
        if len(self._results) != len(self.children):
            self._results = [None] * len(self.children)

        for idx, ch in enumerate(self.children):
            if self._results[idx] in (Status.SUCCESS, Status.FAILURE):
                continue
            st = ch.tick(bb)
            self._results[idx] = st if st != Status.RUNNING else None

        n_succ = sum(1 for r in self._results if r == Status.SUCCESS)
        n_fail = sum(1 for r in self._results if r == Status.FAILURE)
        if n_succ >= self.success_threshold:
            self.halt(bb)
            return Status.SUCCESS
        if len(self.children) - n_fail < self.success_threshold:
            self.halt(bb)
            return Status.FAILURE
        return Status.RUNNING

    def terminate(self, bb: Blackboard, new_status: Status) -> None:
        for ch in self.children:
            ch.halt(bb)
        self._results = [None] * len(self.children)


class Timeout(BTNode):
    """Fails child if it remains RUNNING beyond ``timeout_s`` or ``max_ticks``."""

    def __init__(
        self,
        name: str,
        child: BTNode,
        timeout_s: Optional[float] = None,
        max_ticks: Optional[int] = None,
    ):
        super().__init__(name)
        self.child = child
        self.timeout_s = timeout_s
        self.max_ticks = max_ticks
        self._start_t = 0.0
        self._ticks = 0

    def initialise(self, bb: Blackboard) -> None:
        self._start_t = float(bb.sim_time_fn())
        self._ticks = 0

    def update(self, bb: Blackboard) -> Status:
        self._ticks += 1
        if self.timeout_s is not None and (float(bb.sim_time_fn()) - self._start_t) > self.timeout_s:
            self.child.halt(bb)
            msg = f"timeout_s={self.timeout_s:.1f} exceeded"
            bb.log(self.name, Status.FAILURE, msg, "TIMEOUT")
            return Status.FAILURE
        if self.max_ticks is not None and self._ticks > self.max_ticks:
            self.child.halt(bb)
            msg = f"max_ticks={self.max_ticks} exceeded"
            bb.log(self.name, Status.FAILURE, msg, "TIMEOUT")
            return Status.FAILURE

        st = self.child.tick(bb)
        return st

    def terminate(self, bb: Blackboard, new_status: Status) -> None:
        self.child.halt(bb)


class Retry(BTNode):
    """Non-blocking retry decorator: supports both synchronous and RUNNING children."""

    def __init__(self, name: str, child: BTNode, max_attempts: int = 2):
        super().__init__(name)
        self.child = child
        self.max_attempts = max(1, int(max_attempts))
        self._attempt = 0

    def initialise(self, bb: Blackboard) -> None:
        self._attempt = 0

    def update(self, bb: Blackboard) -> Status:
        while self._attempt < self.max_attempts:
            st = self.child.tick(bb)
            if st == Status.RUNNING:
                return Status.RUNNING
            if st == Status.SUCCESS:
                self._attempt = 0
                return Status.SUCCESS
            self._attempt += 1
            self.child.halt(bb)
            bb.log(self.name, Status.RUNNING if self._attempt < self.max_attempts else Status.FAILURE,
                   f"attempt {self._attempt}/{self.max_attempts} failed",
                   "" if self._attempt < self.max_attempts else bb.last_failure_code)
            if self._attempt < self.max_attempts and self.memory_yield():
                return Status.RUNNING
        self._attempt = 0
        return Status.FAILURE

    @staticmethod
    def memory_yield() -> bool:
        return False

    def terminate(self, bb: Blackboard, new_status: Status) -> None:
        self.child.halt(bb)
        self._attempt = 0


class RetryWithRecovery(Retry):
    """
    Reactive retry decorator that invokes ``on_retry(bb, attempt)`` after each failed
    attempt (e.g., invalidating stale scene-graph nodes or backing up from an obstacle)
    and yields RUNNING between attempts when non-blocking stepping is used.
    """

    def __init__(
        self,
        name: str,
        child: BTNode,
        max_attempts: int = 3,
        on_retry: Optional[Callable[[Blackboard, int], None]] = None,
        yield_between_attempts: bool = True,
    ):
        super().__init__(name, child, max_attempts=max_attempts)
        self.on_retry = on_retry
        self.yield_between_attempts = yield_between_attempts

    def update(self, bb: Blackboard) -> Status:
        while self._attempt < self.max_attempts:
            st = self.child.tick(bb)
            if st == Status.RUNNING:
                return Status.RUNNING
            if st == Status.SUCCESS:
                self._attempt = 0
                return Status.SUCCESS
            self._attempt += 1
            self.child.halt(bb)
            if self._attempt >= self.max_attempts:
                bb.log(self.name, Status.FAILURE, f"exhausted {self.max_attempts} attempts", bb.last_failure_code)
                self._attempt = 0
                return Status.FAILURE
            if self.on_retry is not None:
                self.on_retry(bb, self._attempt)
            bb.log(self.name, Status.RUNNING, f"recovery before attempt {self._attempt + 1}/{self.max_attempts}")
            if self.yield_between_attempts:
                return Status.RUNNING
        self._attempt = 0
        return Status.FAILURE


@dataclass
class BTRunResult:
    status: Status
    ticks: int
    failure_node: str = ""
    failure_code: str = ""
    failure_reason: str = ""


class BTRunner:
    """Executes reactive or synchronous BTs up to tick/sim-time budget without deadlocking."""

    def __init__(self, tree: BTNode, bb: Blackboard):
        self.tree = tree
        self.bb = bb
        self.ticks = 0

    def step(self) -> Status:
        self.ticks += 1
        return self.tree.tick(self.bb)

    def run_until_done(
        self,
        max_ticks: int = 4000,
        timeout_s: Optional[float] = None,
        on_tick: Optional[Callable[[int, Status, Blackboard], None]] = None,
    ) -> BTRunResult:
        t0 = float(self.bb.sim_time_fn())
        st = Status.RUNNING
        while self.ticks < max_ticks:
            if timeout_s is not None and (float(self.bb.sim_time_fn()) - t0) > timeout_s:
                self.tree.halt(self.bb)
                self.bb.log(self.tree.name, Status.FAILURE, f"runner_timeout={timeout_s:.1f}s", "RUNNER_TIMEOUT")
                st = Status.FAILURE
                break
            st = self.step()
            if on_tick is not None:
                on_tick(self.ticks, st, self.bb)
            if st != Status.RUNNING:
                break
        if st == Status.RUNNING:
            self.tree.halt(self.bb)
            self.bb.log(self.tree.name, Status.FAILURE, f"max_ticks={max_ticks} exhausted", "MAX_TICKS")
            st = Status.FAILURE
        return BTRunResult(
            status=st,
            ticks=self.ticks,
            failure_node=self.bb.last_failure_node if st == Status.FAILURE else "",
            failure_code=self.bb.last_failure_code if st == Status.FAILURE else "",
            failure_reason=self.bb.last_failure_reason if st == Status.FAILURE else "",
        )


__all__ = [
    "Status",
    "BTTraceEvent",
    "Blackboard",
    "BTNode",
    "Condition",
    "Action",
    "Sequence",
    "ReactiveSequence",
    "Fallback",
    "ReactiveFallback",
    "Parallel",
    "Timeout",
    "Retry",
    "RetryWithRecovery",
    "BTRunResult",
    "BTRunner",
]
