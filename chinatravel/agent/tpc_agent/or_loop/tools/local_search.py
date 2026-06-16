"""Local-search tool wrapper."""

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
            starts = [{"label": candidate.label, "plan": candidate.plan_json} for candidate in state.candidate_plans[-4:]]
            result = LocalSearchEngine(env_adapter=legacy_adapter, lang=getattr(context.env_adapter, "lang", "en")).search(
                context.task.raw_query or {},
                starts or [{"label": state.best_plan.label, "plan": state.best_plan.plan_json}],
                context.task,
                context.pool,
                max_neighbors=6,
                deadline=context.deadline,
            )
            candidate = CandidatePlan(
                label="local_search",
                plan=dict(result.plan),
                source=self.tool_name,
                metadata={"legacy_local_search": result.to_dict() if hasattr(result, "to_dict") else {}},
            )
            return ToolResult(self.tool_name, status="ok", plan=candidate.plan, candidates=[candidate], logs={"intent": intent.to_dict() if intent else None})
        except Exception as exc:
            return ToolResult(self.tool_name, status="skipped", error="{}: {}".format(type(exc).__name__, exc), logs={"reason": "legacy local search unavailable"})


__all__ = ["LocalSearchTool"]
