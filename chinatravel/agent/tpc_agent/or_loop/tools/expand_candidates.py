"""Candidate expansion tool."""

from typing import Optional

from ..core.ir import RepairIntent, ToolName, ToolResult
from ..data.candidate_expander import CandidateExpander
from .base import BaseTool, ToolContext


class ExpandCandidatesTool(BaseTool):
    name = ToolName.EXPAND_CANDIDATES.value
    tool_name = ToolName.EXPAND_CANDIDATES.value

    def applicable(self, context: ToolContext, intent: Optional[RepairIntent] = None) -> bool:
        _ = context
        return intent is None or intent.tool_hint in ("", "none", self.tool_name) or intent.action == self.tool_name

    def run(self, context: ToolContext, intent: Optional[RepairIntent] = None) -> ToolResult:
        filters = dict((intent.candidate_filter if intent else {}) or {})
        target_type = (intent.target_type if intent else None)
        filter_domain = filters.pop("domain", None)
        if _needs_filter_domain(target_type):
            domain = filter_domain or "attraction"
        else:
            domain = target_type or filter_domain or "attraction"
        raw_top_k = filters.pop("top_k", 10) if "top_k" in filters else 10
        top_k = None if raw_top_k in {None, "", 0, "0", "full", "all"} else int(raw_top_k)
        expanded = CandidateExpander(context.env_adapter).expand(
            context.pool,
            context.task,
            domain=domain,
            filters=filters,
            top_k=top_k,
            reason=(intent.reason if intent else "initial expansion"),
        )
        logs = dict((expanded.metadata.get("expansion_logs") or [{}])[-1])
        logs["tool_requested_domain"] = domain
        logs["filter_domain"] = filter_domain
        logs["target_type"] = target_type
        logs["intent"] = intent.to_dict() if intent else None
        return ToolResult(
            tool_name=self.tool_name,
            status="ok",
            updated_pool=expanded,
            logs=logs,
        )


def _needs_filter_domain(target_type: Optional[str]) -> bool:
    return target_type in {None, "", "candidate_pool", "global", "unknown"}


__all__ = ["ExpandCandidatesTool"]
