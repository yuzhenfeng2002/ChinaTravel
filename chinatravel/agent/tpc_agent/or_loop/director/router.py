"""Route repair intents to tool names."""

from ..core.ir import ActionName, LoopState, RepairIntent, TOOL_NAMES, ToolName


_TOOL_NAMES = set(TOOL_NAMES)


class IntentRouter:
    def route(self, intent: RepairIntent, state: LoopState = None) -> str:
        if state and state.failure_vector.candidate_missing_count > 0 and intent.action == ActionName.USE_MILP_FOR_GLOBAL_RESELECTION.value:
            return ToolName.EXPAND_CANDIDATES.value
        action = intent.action
        if action == ActionName.REPLACE_ENTITY.value:
            return ToolName.REPLACE_ENTITY.value
        if action == ActionName.ADD_ACTIVITY.value:
            return ToolName.ADD_ACTIVITY.value
        if action == ActionName.REMOVE_ACTIVITY.value:
            return ToolName.ADD_REMOVE_ACTIVITY.value
        if action == ActionName.EXPAND_CANDIDATES.value:
            return ToolName.EXPAND_CANDIDATES.value
        if action in {
            ActionName.REPLACE_CLOSED_ATTRACTION.value,
            ActionName.FORCE_REQUIRED_ATTRACTION.value,
            ActionName.FORCE_REQUIRED_RESTAURANT.value,
            ActionName.REPLACE_HOTEL_FOR_REQUIREMENT.value,
        }:
            return ToolName.REPLACE_ENTITY.value
        if action in {
            ActionName.REMOVE_ACTIVITY.value,
            ActionName.REMOVE_DUPLICATE_ATTRACTION.value,
            ActionName.REMOVE_FORBIDDEN_ATTRACTION.value,
            ActionName.REMOVE_FORBIDDEN_RESTAURANT.value,
            ActionName.REMOVE_FORBIDDEN_HOTEL.value,
        }:
            return ToolName.ADD_REMOVE_ACTIVITY.value
        if action == ActionName.REPAIR_TRANSPORT_CHAIN.value:
            return ToolName.TRANSPORT_REPAIR.value
        if action == ActionName.FIX_INNERCITY_MODE.value:
            return ToolName.TRANSPORT_REPAIR.value
        if action == ActionName.ENFORCE_TIME_WINDOW.value:
            return ToolName.TIME_WINDOW_REPAIR.value
        if action in {
            ActionName.REDUCE_TOTAL_BUDGET.value,
            ActionName.REDUCE_INNERCITY_BUDGET.value,
            ActionName.FIX_INTERCITY_MODE_OR_BUDGET.value,
        }:
            return ToolName.BUDGET_REPAIR.value
        if action == ActionName.USE_MILP_FOR_GLOBAL_RESELECTION.value:
            return ToolName.MILP_OPTIMIZE.value
        if action == ActionName.USE_LOCAL_SEARCH_FOR_POINT_REPAIR.value:
            return ToolName.LOCAL_SEARCH.value
        if action == ActionName.IMPROVE_DAV_DDR.value:
            return ToolName.QUALITY_ENRICHMENT.value
        if intent.tool_hint and intent.tool_hint not in {"none", ""}:
            if intent.tool_hint == "milp":
                return ToolName.MILP_OPTIMIZE.value
            if intent.tool_hint in _TOOL_NAMES:
                return intent.tool_hint
        return ToolName.LOCAL_SEARCH.value

    def applicable(self, intent: RepairIntent, state: LoopState = None) -> bool:
        _ = state
        return intent.action not in {ActionName.NO_CHANGE.value, ActionName.UNCERTAIN.value}


__all__ = ["IntentRouter"]
