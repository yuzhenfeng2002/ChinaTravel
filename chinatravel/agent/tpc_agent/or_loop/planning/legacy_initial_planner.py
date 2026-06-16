"""Initial planners for V2, including a lazy legacy OR-bridge wrapper."""

import time
from typing import Any, Optional

from ..core.ir import CandidatePlan, CandidatePool, TaskIR
from .plan_builder import build_plan_json, normalize_plan


class LegacyInitialPlanner:
    def __init__(self, env_adapter: Any = None, lang: str = "en"):
        self.env_adapter = env_adapter
        self.lang = lang

    def plan(self, task: TaskIR, pool: CandidatePool, deadline: Optional[float] = None) -> CandidatePlan:
        if deadline is not None and time.time() >= deadline:
            raise TimeoutError("initial planner deadline expired")
        from ...or_bridge.greedy_planner import GreedyPlanner
        from ...or_bridge.plan_builder import build_plan_json as legacy_build_plan_json
        from ...or_bridge.repair import RepairEngine

        legacy_adapter = getattr(self.env_adapter, "legacy", self.env_adapter)
        draft = GreedyPlanner().plan(task, pool)
        plan = legacy_build_plan_json(task, draft, env_adapter=legacy_adapter)
        repaired = RepairEngine(env_adapter=legacy_adapter, lang=self.lang).repair(plan, task, pool, max_rounds=1)
        repaired_plan = repaired.metadata.get("plan_json") if repaired.metadata else None
        if isinstance(repaired_plan, dict):
            plan = repaired_plan
        return CandidatePlan(
            label="initial_legacy",
            source="legacy_greedy_repair",
            plan=normalize_plan(plan, task, self.env_adapter, use_legacy_repair=False),
            metadata={
                "legacy_draft": draft.to_dict() if hasattr(draft, "to_dict") else {},
                "repair_report": repaired.to_dict() if hasattr(repaired, "to_dict") else {},
            },
        )


class FallbackInitialPlanner:
    def plan(self, task: TaskIR, pool: CandidatePool, deadline: Optional[float] = None) -> CandidatePlan:
        _ = deadline
        selected = {}
        outbound = _first(pool.intercity, "outbound") or _first(pool.intercity)
        inbound = _first(pool.intercity, "return")
        hotel = _first(pool.hotels)
        if outbound:
            selected["outbound_intercity"] = outbound
        if inbound:
            selected["return_intercity"] = inbound
        if hotel:
            selected["hotel"] = hotel
        plan = build_plan_json(task, selected)
        return CandidatePlan(
            label="initial_fallback",
            source="fallback_initial_planner",
            plan=plan,
            metadata={"selected": selected},
        )


def _first(records: Any, direction: Optional[str] = None) -> Optional[dict]:
    for record in records or []:
        if direction is None or record.get("direction") in (direction, "", None):
            return dict(record)
    return None


__all__ = ["FallbackInitialPlanner", "LegacyInitialPlanner"]
