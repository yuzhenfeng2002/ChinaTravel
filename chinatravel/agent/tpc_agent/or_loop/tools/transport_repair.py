"""Transport repair tool."""

from typing import Optional

from ..core.ir import RepairIntent, ToolName, ToolResult
from .base import BaseTool, ToolContext
from .final_repair import FinalRepairTool


class TransportRepairTool(BaseTool):
    name = ToolName.TRANSPORT_REPAIR.value
    tool_name = ToolName.TRANSPORT_REPAIR.value

    def run(self, context: ToolContext, intent: Optional[RepairIntent] = None) -> ToolResult:
        result = FinalRepairTool().run(context, intent)
        result.tool_name = self.tool_name
        result.logs["transport_repair"] = "delegated_to_final_repair"
        return result


__all__ = ["TransportRepairTool"]
