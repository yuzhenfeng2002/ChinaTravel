"""Deterministic intent generation from score issues."""

from typing import List

from ..core.ir import ActionName, LoopState, RepairIntent, ScoreReport
from .intent import make_intent


class DeterministicDirector:
    def generate(self, state: LoopState, score_report: ScoreReport) -> List[RepairIntent]:
        intents: List[RepairIntent] = []
        vector = score_report.failure_vector
        for issue in score_report.issues or []:
            actions = list(issue.suggested_actions or [])
            if not actions:
                actions = [_action_for_issue(issue.code)]
            for action in actions[:2]:
                if action == "expand_candidates":
                    intents.append(
                        make_intent(
                            ActionName.EXPAND_CANDIDATES.value,
                            target_type=issue.entity_type or "candidate_pool",
                            target_name=issue.entity_name,
                            reason=issue.message,
                            priority=issue.severity,
                            source="deterministic_director",
                            tool_hint="expand_candidates",
                            candidate_filter=_candidate_filter(issue, state.task),
                            constraint_delta=_constraint_delta(issue, state.task),
                        )
                    )
                else:
                    intents.append(
                        make_intent(
                            action,
                            target_type=issue.entity_type,
                            target_name=issue.entity_name,
                            reason=issue.message,
                            priority=issue.severity,
                            source="deterministic_director",
                            tool_hint=_tool_hint_for_action(action),
                            candidate_filter=_candidate_filter(issue, state.task),
                            constraint_delta=_constraint_delta(issue, state.task),
                        )
                    )
            if issue.code == "commonsense_failed":
                intents.extend(_or_attraction_branch_intents(state))
        if vector and vector.candidate_missing_count > 0:
            intents.insert(
                0,
                make_intent(
                    ActionName.EXPAND_CANDIDATES.value,
                    target_type="candidate_pool",
                    reason="Candidate missing count is positive.",
                    priority=1,
                    source="deterministic_director",
                    tool_hint="expand_candidates",
                ),
            )
        if vector and _global_failure_count(vector) >= 3:
            intents.append(
                make_intent(
                    ActionName.USE_MILP_FOR_GLOBAL_RESELECTION.value,
                    target_type="global",
                    reason="Multiple interacting failures detected.",
                    priority=2,
                    source="deterministic_director",
                    tool_hint="milp",
                )
            )
        return _dedupe_intents(intents)


def _action_for_issue(code: str) -> str:
    if "transport" in code:
        return ActionName.REPAIR_TRANSPORT_CHAIN.value
    if "time" in code:
        return ActionName.ENFORCE_TIME_WINDOW.value
    if "innercity_budget" in code:
        return ActionName.REDUCE_INNERCITY_BUDGET.value
    if "budget" in code:
        return ActionName.REDUCE_TOTAL_BUDGET.value
    return ActionName.USE_LOCAL_SEARCH_FOR_POINT_REPAIR.value


def _tool_hint_for_action(action: str) -> str:
    if action == ActionName.REPAIR_TRANSPORT_CHAIN.value:
        return "transport_repair"
    if action == ActionName.ENFORCE_TIME_WINDOW.value:
        return "time_window_repair"
    if action in {ActionName.REDUCE_TOTAL_BUDGET.value, ActionName.REDUCE_INNERCITY_BUDGET.value, ActionName.FIX_INTERCITY_MODE_OR_BUDGET.value}:
        return "budget_repair"
    if action == ActionName.USE_MILP_FOR_GLOBAL_RESELECTION.value:
        return "milp"
    if action == ActionName.EXPAND_CANDIDATES.value:
        return "expand_candidates"
    if action in {
        ActionName.FORCE_REQUIRED_ATTRACTION.value,
        ActionName.FORCE_REQUIRED_RESTAURANT.value,
        ActionName.REPLACE_HOTEL_FOR_REQUIREMENT.value,
        ActionName.REPLACE_CLOSED_ATTRACTION.value,
    }:
        return "replace_entity"
    if action in {
        ActionName.REMOVE_ACTIVITY.value,
        ActionName.REMOVE_DUPLICATE_ATTRACTION.value,
        ActionName.REMOVE_FORBIDDEN_ATTRACTION.value,
        ActionName.REMOVE_FORBIDDEN_RESTAURANT.value,
        ActionName.REMOVE_FORBIDDEN_HOTEL.value,
    }:
        return "add_remove_activity"
    return "local_search"


def _candidate_filter(issue, task=None) -> dict:
    result = {}
    metadata = dict(getattr(issue, "metadata", None) or {})
    kind = metadata.get("constraint_kind")
    if kind in {"restaurant_cuisine", "attraction_type"} and issue.entity_name:
        result["type_or_cuisine"] = issue.entity_name
    elif kind == "hotel_feature" and issue.entity_name:
        result["feature"] = issue.entity_name
    elif kind == "hotel_near_poi" and isinstance(metadata.get("constraint_value"), dict):
        value = metadata["constraint_value"]
        if value.get("poi"):
            result["near_poi"] = value.get("poi")
        if value.get("distance") is not None:
            result["max_distance_km"] = value.get("distance")
    elif kind == "visit_duration" and isinstance(metadata.get("constraint_value"), dict):
        value = metadata["constraint_value"]
        if value.get("poi"):
            result["required_name"] = value.get("poi")
    elif issue.entity_name:
        result["required_name"] = issue.entity_name
    if issue.entity_type:
        result["domain"] = issue.entity_type
    if (issue.entity_type == "hotel" or kind in {"hotel_feature", "hotel_near_poi"}) and task is not None:
        features = _positive_hotel_features(task)
        near = _positive_hotel_near(task)
        if features and not result.get("feature") and "forbidden" not in str(issue.code or ""):
            result["feature"] = features[0]
        if near and not result.get("near_poi"):
            result["near_poi"] = near.get("poi")
            result["max_distance_km"] = near.get("distance")
    return result


def _constraint_delta(issue, task=None) -> dict:
    metadata = dict(getattr(issue, "metadata", None) or {})
    kind = metadata.get("constraint_kind")
    value = metadata.get("constraint_value", issue.entity_name)
    if value in (None, ""):
        return {}
    values = value if isinstance(value, list) else [value]
    code = str(issue.code or "")
    if "forbidden" in code and kind in {"attraction_type", "restaurant_cuisine", "hotel_feature"}:
        domain = {"attraction_type": "attraction", "restaurant_cuisine": "restaurant", "hotel_feature": "hotel"}[kind]
        return {"forbid_names": {domain: [issue.entity_name]}} if issue.entity_name else {}
    if kind == "attraction_type":
        return {"required_attraction_types": values}
    if kind == "restaurant_cuisine":
        return {"required_restaurant_cuisines": values}
    if kind == "hotel_feature":
        delta = {"hotel_features": values}
        near = _positive_hotel_near(task)
        if near:
            delta["hotel_near_poi"] = near
        return delta
    if kind == "hotel_near_poi" and isinstance(value, dict):
        delta = {"hotel_near_poi": value}
        features = _positive_hotel_features(task)
        if features:
            delta["hotel_features"] = features
        return delta
    if kind == "visit_time_window" and isinstance(value, dict):
        return {"visit_time_windows": [value]}
    if kind == "visit_duration" and isinstance(value, dict):
        return {"visit_durations": [value]}
    if kind == "innercity_mode":
        return {"required_modes": {"innercity": values}}
    if kind == "intercity_mode":
        return {"required_modes": {"intercity": values}, "intercity_modes": values}
    if "missing_required_attraction" in code:
        return {"force_names": {"attraction": values}}
    if "missing_required_restaurant" in code:
        return {"force_names": {"restaurant": values}}
    if "missing_required_hotel" in code:
        return {"force_names": {"hotel": values}}
    if "forbidden_attraction" in code:
        return {"forbid_names": {"attraction": values}}
    if "forbidden_restaurant" in code:
        return {"forbid_names": {"restaurant": values}}
    if "forbidden_hotel" in code:
        return {"forbid_names": {"hotel": values}}
    return {}


def _positive_hotel_features(task) -> list:
    values = []
    for constraint in getattr(task, "constraints", []) or []:
        if getattr(constraint, "kind", "") != "hotel_feature":
            continue
        if "forbid" in str(getattr(constraint, "operator", "") or ""):
            continue
        raw = getattr(constraint, "value", None)
        items = raw if isinstance(raw, list) else [raw]
        for item in items:
            text = str(item or "").strip()
            if text and text not in values:
                values.append(text)
    return values


def _positive_hotel_near(task) -> dict:
    for constraint in getattr(task, "constraints", []) or []:
        if getattr(constraint, "kind", "") != "hotel_near_poi":
            continue
        if "forbid" in str(getattr(constraint, "operator", "") or ""):
            continue
        value = getattr(constraint, "value", None)
        if isinstance(value, dict) and value.get("poi"):
            return dict(value)
    return {}


def _or_attraction_branch_intents(state: LoopState) -> List[RepairIntent]:
    intents: List[RepairIntent] = []
    for group in getattr(state.task, "or_groups", []) or []:
        for constraint in getattr(group, "constraints", []) or []:
            if getattr(constraint, "kind", "") != "attraction_name":
                continue
            if "forbid" in str(getattr(constraint, "operator", "") or ""):
                continue
            raw = getattr(constraint, "value", None)
            values = raw if isinstance(raw, list) else [raw]
            for value in values:
                name = str(value or "").strip()
                if not name:
                    continue
                intents.append(
                    make_intent(
                        ActionName.FORCE_REQUIRED_ATTRACTION.value,
                        target_type="attraction",
                        target_name=name,
                        reason="Try explicit OR attraction branch after commonsense failure.",
                        priority=1,
                        source="deterministic_director",
                        tool_hint="replace_entity",
                        candidate_filter={"domain": "attraction", "required_name": name},
                        constraint_delta={"force_names": {"attraction": [name]}},
                    )
                )
    return intents


def _global_failure_count(vector) -> int:
    return int(vector.hard_logic_failures + vector.missing_required_attractions + vector.missing_required_restaurants + vector.missing_required_hotels + vector.budget_failures)


def _dedupe_intents(intents: List[RepairIntent]) -> List[RepairIntent]:
    seen = set()
    result = []
    for intent in intents:
        key = (intent.action, intent.target_type, intent.target_name, intent.tool_hint)
        if key in seen:
            continue
        seen.add(key)
        result.append(intent)
    return result[:12]


__all__ = ["DeterministicDirector"]
