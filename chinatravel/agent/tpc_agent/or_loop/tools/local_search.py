"""Local-search tool wrapper."""

import copy
import os
from typing import Optional

from ..core.ir import CandidatePlan, RepairIntent, ToolName, ToolResult
from .base import BaseTool, ToolContext


class LocalSearchTool(BaseTool):
    name = ToolName.LOCAL_SEARCH.value
    tool_name = ToolName.LOCAL_SEARCH.value

    def run(self, context: ToolContext, intent: Optional[RepairIntent] = None) -> ToolResult:
        state = context.state
        if state is None or state.best_plan is None:
            return ToolResult(self.tool_name, status="skipped", error="no incumbent")
        try:
            from ...or_bridge.local_search import LocalSearchEngine

            legacy_adapter = getattr(context.env_adapter, "legacy", context.env_adapter)
            delta = dict((intent.constraint_delta if intent else {}) or {})
            default_neighbors = 48 if intent and intent.action == "improve_dav_ddr" else 24
            max_neighbors = int(delta.get("max_neighbors") or os.environ.get("TPC_V2_LOCAL_SEARCH_MAX_NEIGHBORS", default_neighbors))
            max_starts = int(delta.get("max_start_candidates") or os.environ.get("TPC_V2_LOCAL_SEARCH_MAX_STARTS", 6))
            starts = _search_starts(state, max_starts=max_starts)
            result = LocalSearchEngine(env_adapter=legacy_adapter, lang=getattr(context.env_adapter, "lang", "en")).search(
                context.task.raw_query or {},
                starts or [{"label": state.best_plan.label, "plan": state.best_plan.plan_json}],
                context.task,
                context.pool,
                max_neighbors=max(1, max_neighbors),
                deadline=context.deadline,
            )
            candidate = CandidatePlan(
                label="local_search",
                plan=copy.deepcopy(dict(result.plan)),
                source=self.tool_name,
                metadata={
                    "legacy_local_search": result.to_dict() if hasattr(result, "to_dict") else {},
                },
            )
            return ToolResult(
                self.tool_name,
                status="ok",
                plan=candidate.plan,
                candidates=[candidate],
                logs={
                    "intent": intent.to_dict() if intent else None,
                    "max_neighbors": max_neighbors,
                    "max_start_candidates": max_starts,
                    "start_count": len(starts),
                    "result": result.to_dict() if hasattr(result, "to_dict") else {},
                },
            )
        except Exception as exc:
            return ToolResult(self.tool_name, status="skipped", error="{}: {}".format(type(exc).__name__, exc), logs={"reason": "legacy local search unavailable"})


def _search_starts(state, max_starts: int) -> list[dict]:
    starts = []
    seen = set()
    for candidate in [state.best_plan] + list(state.candidate_plans or [])[-max(1, max_starts):]:
        if candidate is None:
            continue
        key = id(candidate.plan_json)
        if key in seen:
            continue
        seen.add(key)
        starts.append({"label": candidate.label, "plan": candidate.plan_json})
        if len(starts) >= max(1, max_starts):
            break
    return starts


__all__ = ["LocalSearchTool"]
