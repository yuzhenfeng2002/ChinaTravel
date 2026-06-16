"""Targeted budget repair tool."""

import copy
from typing import Any, Dict, List, Mapping, Optional

from ..core.ir import CandidatePlan, RepairIntent, ToolName, ToolResult
from .activity_utils import candidate_price, final_repair_candidates, make_activity, replace_or_append
from .base import BaseTool, ToolContext


class BudgetRepairTool(BaseTool):
    name = ToolName.BUDGET_REPAIR.value
    tool_name = ToolName.BUDGET_REPAIR.value

    def run(self, context: ToolContext, intent: Optional[RepairIntent] = None) -> ToolResult:
        incumbent = context.state.best_plan if context.state else None
        if incumbent is None:
            return ToolResult(self.tool_name, status="skipped", error="no incumbent")
        budget_kind = _budget_kind(context, intent)
        variants: List[CandidatePlan] = []
        if budget_kind in {"total", "hotel"}:
            variants.extend(_cheaper_hotel_variants(context, intent, incumbent))
        if budget_kind in {"total", "restaurant"}:
            variants.extend(_cheaper_restaurant_variants(context, intent, incumbent))
        if budget_kind in {"total", "intercity"}:
            variants.extend(_cheaper_intercity_variants(context, intent, incumbent))
        if budget_kind in {"total", "innercity"}:
            variants.extend(_cheaper_innercity_variants(context, intent, incumbent))
        if budget_kind in {"total", "innercity", "attraction"}:
            variants.extend(_remove_optional_attraction_variants(context, intent, incumbent))

        if not variants:
            return ToolResult(
                self.tool_name,
                status="skipped",
                intents=[_expand_for_budget(intent, budget_kind)],
                logs={"budget_kind": budget_kind, "generated": 0, "reason": "no_cheaper_variant"},
            )
        repaired = final_repair_candidates(context, variants[:8])
        return ToolResult(
            self.tool_name,
            status="ok" if repaired else "skipped",
            plan=repaired[0].plan if repaired else None,
            candidates=repaired,
            logs={"budget_kind": budget_kind, "generated": len(repaired), "final_repair": True},
        )


def _budget_kind(context: ToolContext, intent: Optional[RepairIntent]) -> str:
    text = " ".join(
        str(value or "")
        for value in (
            intent.target_name if intent else "",
            intent.reason if intent else "",
            (intent.constraint_delta if intent else {}) or {},
        )
    ).casefold()
    for kind in ("intercity", "hotel", "restaurant", "attraction", "innercity"):
        if kind in text:
            return kind
    vector = getattr(context.state, "failure_vector", None) if context.state else None
    if vector:
        excesses = {
            "intercity": getattr(vector, "intercity_budget_excess", 0.0),
            "innercity": getattr(vector, "innercity_budget_excess", 0.0),
            "hotel": getattr(vector, "hotel_budget_excess", 0.0),
            "restaurant": getattr(vector, "restaurant_budget_excess", 0.0),
            "attraction": getattr(vector, "attraction_budget_excess", 0.0),
            "total": getattr(vector, "total_budget_excess", 0.0),
        }
        best = max(excesses.items(), key=lambda item: float(item[1] or 0.0))
        if best[1]:
            return best[0]
    return "total"


def _cheaper_hotel_variants(context: ToolContext, intent: Optional[RepairIntent], incumbent: CandidatePlan) -> List[CandidatePlan]:
    current = _first_activity(incumbent.plan_json, {"accommodation"})
    required_hotels = {_norm(value) for value in _constraint_values(context.task, "hotel_name")}
    if current and _norm(current.get("position")) in required_hotels:
        return []
    current_cost = _activity_cost(current)
    records = sorted(context.pool.hotels, key=candidate_price)
    variants = []
    for record in records:
        if current_cost and candidate_price(record) >= current_cost:
            continue
        plan = copy.deepcopy(incumbent.plan_json)
        replace_or_append(plan, "hotel", current.get("position") if current else None, make_activity(record, "hotel", context.task))
        variants.append(_candidate("budget_cheaper_hotel", plan, intent, record, "hotel"))
        if len(variants) >= 3:
            break
    return variants


def _cheaper_restaurant_variants(context: ToolContext, intent: Optional[RepairIntent], incumbent: CandidatePlan) -> List[CandidatePlan]:
    meals = _activities(incumbent.plan_json, {"breakfast", "lunch", "dinner"})
    if not meals:
        return []
    required_restaurants = {_norm(value) for value in _constraint_values(context.task, "restaurant_name")}
    replaceable = [meal for meal in meals if _norm(meal.get("position")) not in required_restaurants]
    if not replaceable:
        return []
    current = max(replaceable, key=_activity_cost)
    current_cost = _activity_cost(current)
    records = sorted(context.pool.restaurants, key=candidate_price)
    variants = []
    for record in records:
        if current_cost and candidate_price(record) >= current_cost:
            continue
        plan = copy.deepcopy(incumbent.plan_json)
        activity = make_activity(record, "restaurant", context.task, slot=current.get("type"))
        replace_or_append(plan, "restaurant", current.get("position"), activity)
        variants.append(_candidate("budget_cheaper_restaurant", plan, intent, record, "restaurant"))
        if len(variants) >= 3:
            break
    return variants


def _cheaper_intercity_variants(context: ToolContext, intent: Optional[RepairIntent], incumbent: CandidatePlan) -> List[CandidatePlan]:
    intercity_activities = _activities(incumbent.plan_json, {"train", "airplane"})
    if not intercity_activities:
        return []
    current = max(intercity_activities, key=_activity_cost)
    current_cost = _activity_cost(current)
    records = sorted(context.pool.intercity, key=candidate_price)
    variants = []
    for record in records:
        if current_cost and candidate_price(record) >= current_cost:
            continue
        plan = copy.deepcopy(incumbent.plan_json)
        activity = make_activity(record, "intercity", context.task)
        replace_or_append(plan, "intercity", current.get("position"), activity)
        variants.append(_candidate("budget_cheaper_intercity", plan, intent, record, "intercity"))
        if len(variants) >= 3:
            break
    return variants


def _cheaper_innercity_variants(context: ToolContext, intent: Optional[RepairIntent], incumbent: CandidatePlan) -> List[CandidatePlan]:
    variants = []
    for mode in ("metro", "walk"):
        plan = copy.deepcopy(incumbent.plan_json)
        changed = 0
        for activity in _all_activity_dicts(plan):
            new_transports = []
            for segment in activity.get("transports", []) or []:
                if not isinstance(segment, Mapping):
                    new_transports.append(segment)
                    continue
                if str(segment.get("mode") or segment.get("type") or "").casefold() != "taxi":
                    new_transports.append(segment)
                    continue
                replacement = _route_with_mode(context, segment, mode)
                if not replacement:
                    new_transports.append(segment)
                    continue
                new_transports.extend(replacement)
                changed += 1
            activity["transports"] = new_transports
        if changed:
            _normalize_accommodation_facts_for_budget_candidate(plan, context)
            candidate = _candidate("budget_innercity_{}".format(mode), plan, intent, {"mode": mode, "changed": changed}, "innercity")
            candidate.metadata["skip_engine_final_repair"] = True
            variants.append(candidate)
    return variants


def _normalize_accommodation_facts_for_budget_candidate(plan: Mapping[str, Any], context: ToolContext) -> None:
    try:
        from .final_repair import _normalize_accommodation_facts

        _normalize_accommodation_facts(plan, context)
    except Exception:
        return


def _route_with_mode(context: ToolContext, segment: Mapping[str, Any], mode: str) -> List[Dict[str, Any]]:
    start = str(segment.get("start") or "").strip()
    end = str(segment.get("end") or "").strip()
    if not start or not end or _norm(start) == _norm(end):
        return []
    try:
        routes = context.env_adapter.goto(context.task.target_city, start, end, str(segment.get("start_time") or "08:00"), mode)
    except Exception:
        return []
    result = []
    people = max(1, int(getattr(context.task, "people_number", 1) or 1))
    cars = max(1, (people + 3) // 4)
    for route in routes or []:
        if not isinstance(route, Mapping):
            continue
        item = dict(route)
        item.setdefault("type", item.get("mode", mode))
        item.setdefault("mode", item.get("type", mode))
        if item.get("mode") == "taxi" or item.get("type") == "taxi":
            item["cars"] = cars
            price = float(item.get("price", item.get("cost", 0.0)) or 0.0)
            item["price"] = price
            item["cost"] = price * cars
        elif item.get("mode") == "metro" or item.get("type") == "metro":
            price = float(item.get("price", item.get("cost", 0.0)) or 0.0)
            item["tickets"] = people
            item["price"] = price
            item["cost"] = price * people
        elif item.get("mode") == "walk" or item.get("type") == "walk":
            item["price"] = 0.0
            item["cost"] = 0.0
        result.append(item)
    return result


def _remove_optional_attraction_variants(context: ToolContext, intent: Optional[RepairIntent], incumbent: CandidatePlan) -> List[CandidatePlan]:
    required = {_norm(value) for value in _constraint_values(context.task, "attraction_name")}
    variants = []
    for activity in _activities(incumbent.plan_json, {"attraction"}):
        if _norm(activity.get("position")) in required:
            continue
        plan = copy.deepcopy(incumbent.plan_json)
        if _remove_position(plan, activity.get("position")):
            variants.append(_candidate("budget_remove_attraction", plan, intent, {"name": activity.get("position")}, "attraction"))
        if len(variants) >= 3:
            break
    return variants


def _candidate(label: str, plan: Dict[str, Any], intent: Optional[RepairIntent], record: Mapping[str, Any], domain: str) -> CandidatePlan:
    return CandidatePlan(
        label=label,
        plan=plan,
        source=ToolName.BUDGET_REPAIR.value,
        metadata={"intent": intent.to_dict() if intent else None, "candidate": dict(record), "domain": domain},
    )


def _expand_for_budget(intent: Optional[RepairIntent], budget_kind: str) -> RepairIntent:
    domain = {"hotel": "hotel", "restaurant": "restaurant", "intercity": "intercity", "attraction": "attraction"}.get(budget_kind, "hotel")
    return RepairIntent(
        action="expand_candidates",
        target_type="candidate_pool",
        candidate_filter={"domain": domain},
        tool_hint=ToolName.EXPAND_CANDIDATES.value,
        reason="Budget repair needs cheaper {} candidates.".format(domain),
        priority=int((intent.priority if intent else 2) or 2),
        source="budget_repair",
    )


def _first_activity(plan: Mapping[str, Any], types: set[str]) -> Mapping[str, Any]:
    items = _activities(plan, types)
    return items[0] if items else {}


def _activities(plan: Mapping[str, Any], types: set[str]) -> List[Mapping[str, Any]]:
    return [activity for activity in _all_activity_dicts(plan) if activity.get("type") in types]


def _all_activity_dicts(plan: Mapping[str, Any]) -> List[Dict[str, Any]]:
    result = []
    for day in plan.get("itinerary", []) or []:
        for activity in day.get("activities", []) or []:
            if isinstance(activity, dict):
                result.append(activity)
    return result


def _activity_cost(activity: Mapping[str, Any]) -> float:
    return _money(activity.get("cost", activity.get("price", 0.0))) if isinstance(activity, Mapping) else 0.0


def _money(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _remove_position(plan: Dict[str, Any], position: Any) -> bool:
    needle = _norm(position)
    for day in plan.get("itinerary", []) or []:
        kept = []
        removed = False
        for activity in day.get("activities", []) or []:
            if not removed and _norm(activity.get("position")) == needle:
                removed = True
                continue
            kept.append(activity)
        day["activities"] = kept
        if removed:
            return True
    return False


def _constraint_values(task: Any, kind: str) -> List[str]:
    values = []
    constraints = list(getattr(task, "constraints", []) or [])
    for group in getattr(task, "or_groups", []) or []:
        constraints.extend(list(getattr(group, "constraints", []) or []))
    for constraint in constraints:
        if getattr(constraint, "kind", "") != kind or "forbid" in str(getattr(constraint, "operator", "")):
            continue
        raw = getattr(constraint, "value", None)
        if isinstance(raw, list):
            values.extend(str(item) for item in raw)
        elif raw:
            values.append(str(raw))
    return values


def _norm(value: Any) -> str:
    return "".join(ch for ch in str(value or "").casefold() if ch.isalnum())


__all__ = ["BudgetRepairTool"]
