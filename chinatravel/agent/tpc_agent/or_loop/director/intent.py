"""Repair intent helpers and allowed action constants."""

from typing import Any, Dict, Optional

from ..core.ir import ACTION_NAMES, ActionName, RepairIntent


ALLOWED_ACTIONS = (
    ActionName.EXPAND_CANDIDATES.value,
    ActionName.REPLACE_CLOSED_ATTRACTION.value,
    ActionName.REMOVE_DUPLICATE_ATTRACTION.value,
    ActionName.REPAIR_TRANSPORT_CHAIN.value,
    ActionName.FORCE_REQUIRED_ATTRACTION.value,
    ActionName.FORCE_REQUIRED_RESTAURANT.value,
    ActionName.REMOVE_FORBIDDEN_ATTRACTION.value,
    ActionName.REMOVE_FORBIDDEN_RESTAURANT.value,
    ActionName.REMOVE_FORBIDDEN_HOTEL.value,
    ActionName.REPLACE_HOTEL_FOR_REQUIREMENT.value,
    ActionName.ENFORCE_TIME_WINDOW.value,
    ActionName.FIX_INNERCITY_MODE.value,
    ActionName.FIX_INTERCITY_MODE_OR_BUDGET.value,
    ActionName.REDUCE_TOTAL_BUDGET.value,
    ActionName.REDUCE_INNERCITY_BUDGET.value,
    ActionName.USE_LOCAL_SEARCH_FOR_POINT_REPAIR.value,
    ActionName.USE_MILP_FOR_GLOBAL_RESELECTION.value,
    ActionName.REPLACE_ENTITY.value,
    ActionName.ADD_ACTIVITY.value,
    ActionName.REMOVE_ACTIVITY.value,
    ActionName.NO_CHANGE.value,
    ActionName.UNCERTAIN.value,
)


def make_intent(
    action: str,
    target_type: Optional[str] = None,
    target_name: Optional[str] = None,
    reason: str = "",
    priority: int = 3,
    source: str = "",
    tool_hint: str = "none",
    candidate_filter: Optional[Dict[str, Any]] = None,
    local_edit: Optional[Dict[str, Any]] = None,
    constraint_delta: Optional[Dict[str, Any]] = None,
    **metadata: Any
) -> RepairIntent:
    return RepairIntent(
        action=action if action in ALLOWED_ACTIONS else ActionName.UNCERTAIN.value,
        target_type=target_type,
        target_name=target_name,
        reason=reason,
        priority=max(1, min(5, int(priority or 3))),
        source=source,
        tool_hint=tool_hint or "none",
        candidate_filter=dict(candidate_filter or {}),
        local_edit=dict(local_edit or {}),
        constraint_delta=dict(constraint_delta or {}),
        metadata=dict(metadata),
    )


def noop_intent(reason: str = "") -> RepairIntent:
    return make_intent(ActionName.NO_CHANGE.value, reason=reason, source="intent")


__all__ = ["ALLOWED_ACTIONS", "make_intent", "noop_intent"]
