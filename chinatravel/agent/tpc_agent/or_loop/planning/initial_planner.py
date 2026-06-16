"""Initial planning entrypoints for the V2 OR loop."""

from typing import Optional, Protocol

from ..core.ir import CandidatePlan, CandidatePool, TaskIR
from .legacy_initial_planner import FallbackInitialPlanner, LegacyInitialPlanner


class InitialPlanner(Protocol):
    def plan(self, task: TaskIR, pool: CandidatePool, deadline: Optional[float] = None) -> CandidatePlan:
        ...


def build_initial_plan(task: TaskIR, pool: CandidatePool, env_adapter=None, deadline: Optional[float] = None, lang: str = "en") -> CandidatePlan:
    try:
        return LegacyInitialPlanner(env_adapter=env_adapter, lang=lang).plan(task, pool, deadline=deadline)
    except Exception as exc:
        candidate = FallbackInitialPlanner().plan(task, pool, deadline=deadline)
        candidate.metadata["legacy_error"] = "{}: {}".format(type(exc).__name__, exc)
        return candidate


__all__ = ["InitialPlanner", "build_initial_plan"]
