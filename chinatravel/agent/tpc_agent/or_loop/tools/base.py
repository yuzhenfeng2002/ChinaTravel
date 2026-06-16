"""Base tool contracts for the V2 OR loop."""

from dataclasses import dataclass
from typing import Any, Optional

from ..core.ir import CandidatePool, LoopState, RepairIntent, TaskIR, ToolResult


@dataclass
class ToolContext:
    task: TaskIR
    pool: CandidatePool
    state: Optional[LoopState] = None
    env_adapter: Optional[Any] = None
    deadline: Optional[float] = None
    metadata: Optional[dict] = None


class BaseTool:
    name = "base"
    tool_name = "base"

    def applicable(self, context: ToolContext, intent: Optional[RepairIntent] = None) -> bool:
        _ = context, intent
        return True

    def run(self, context: ToolContext, intent: Optional[RepairIntent] = None) -> ToolResult:
        return ToolResult(
            tool_name=self.tool_name,
            status="noop",
            logs={"reason": "base tool scaffold", "intent": intent.to_dict() if intent else None},
        )

    def execute(self, context: ToolContext, intent: Optional[RepairIntent] = None) -> ToolResult:
        return self.run(context, intent)


__all__ = ["BaseTool", "ToolContext"]
