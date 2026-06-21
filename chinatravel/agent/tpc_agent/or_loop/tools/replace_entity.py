"""Candidate-aware entity replacement tool."""

import copy
from typing import Any, Mapping
from typing import Optional

from ..core.ir import CandidatePlan, RepairIntent, ToolName, ToolResult
from .activity_utils import (
    candidate_name,
    candidates_for_intent,
    domain_for_intent,
    expand_intent_for_missing,
    final_repair_candidates,
    make_activity,
    replace_or_append,
)
from .base import BaseTool, ToolContext


_TRANSPORTATION_TOOLS = {}


class ReplaceEntityTool(BaseTool):
    name = ToolName.REPLACE_ENTITY.value
    tool_name = ToolName.REPLACE_ENTITY.value

    def run(self, context: ToolContext, intent: Optional[RepairIntent] = None) -> ToolResult:
        incumbent = context.state.best_plan if context.state else None
        if incumbent is None:
            return ToolResult(self.tool_name, status="skipped", error="no incumbent")
        domain = domain_for_intent(intent)
        domain = _best_domain_for_target(context, domain, intent.target_name if intent else None)
        records = candidates_for_intent(context.pool, intent, domain=domain, limit=6)
        if not records:
            return ToolResult(
                self.tool_name,
                status="skipped",
                intents=[expand_intent_for_missing(intent, domain, "Replacement candidate missing from pool.")],
                logs={"domain": domain, "generated": 0, "reason": "candidate_missing"},
            )

        result_plans = []
        lock_templates = []
        window = _window_for_target(intent)
        start, end = _window_bounds(window)
        for index, record in enumerate(records):
            plan = copy.deepcopy(incumbent.plan_json)
            activity = make_activity(record, domain, context.task, slot=_slot_for_window(domain, start, intent.slot if intent else None))
            if start:
                activity["start_time"] = start
                activity["end_time"] = end or start
            if start and intent and intent.target_name and not _activity_exists(plan, intent.target_name):
                replaced = _replace_nearest_slot(plan, domain, activity, start)
            else:
                replaced = replace_or_append(plan, domain, intent.target_name if intent else None, activity)
            lock_templates.append(_find_activity_copy(plan, intent.target_name if intent else None) or dict(activity))
            result_plans.append(
                CandidatePlan(
                    label="replace_entity_{}".format(index + 1),
                    plan=plan,
                    source=self.tool_name,
                    metadata={
                        "candidate": dict(record),
                        "domain": domain,
                        "replaced_existing": replaced,
                        "intent": intent.to_dict() if intent else None,
                    },
                )
            )
        repaired = final_repair_candidates(context, result_plans)
        if start and intent and intent.target_name:
            _lock_repaired_windows(context, repaired, intent.target_name, start, end or start, window, lock_templates)
        elif domain == "hotel":
            _lock_repaired_hotels(context, repaired, lock_templates)
        return ToolResult(
            self.tool_name,
            status="ok" if repaired else "skipped",
            candidates=repaired,
            plan=repaired[0].plan if repaired else None,
            logs={"generated": len(repaired), "domain": domain, "final_repair": True},
        )


def _window_for_target(intent: Optional[RepairIntent]) -> Mapping[str, Any]:
    if intent is None:
        return {}
    delta = dict(intent.constraint_delta or {})
    windows = delta.get("visit_time_windows") or delta.get("time_windows")
    if isinstance(windows, Mapping):
        windows = [windows]
    for window in windows or []:
        if not isinstance(window, Mapping):
            continue
        target = str(window.get("poi") or window.get("target") or window.get("name") or "")
        if not intent.target_name or _same_name(target, intent.target_name):
            return dict(window)
    return {}


def _window_bounds(window: Mapping[str, Any]) -> tuple[str, str]:
    if window.get("start") and window.get("end"):
        return str(window["start"]), str(window["end"])
    for event in ("arrive", "leave"):
        rule = window.get(event)
        if isinstance(rule, Mapping) and rule.get("time"):
            event_time = str(rule["time"])
            if event == "leave":
                return _shift_clock(event_time, -60), event_time
            return event_time, _shift_clock(event_time, 60)
    return "", ""


def _shift_clock(value: str, delta_minutes: int) -> str:
    total = max(0, min(23 * 60 + 59, _minutes(value) + int(delta_minutes or 0)))
    return "{:02d}:{:02d}".format(total // 60, total % 60)


def _slot_for_window(domain: str, start: str, requested_slot: Optional[str]) -> Optional[str]:
    if requested_slot and (str(domain or "").casefold() != "restaurant" or requested_slot in {"breakfast", "lunch", "dinner"}):
        return requested_slot
    if str(domain or "").casefold() != "restaurant" or not start:
        return requested_slot
    minute = _minutes(start)
    if minute < 10 * 60:
        return "breakfast"
    if minute < 16 * 60:
        return "lunch"
    return "dinner"


def _best_domain_for_target(context: ToolContext, preferred_domain: str, target: Optional[str]) -> str:
    if not target:
        return preferred_domain
    preferred_domain = str(preferred_domain or "").casefold()
    if preferred_domain not in {"attraction", "restaurant", "hotel"}:
        return preferred_domain
    exact_domains = []
    fuzzy_domains = []
    for domain in ("restaurant", "attraction", "hotel"):
        for record in context.pool.records_for_domain(domain):
            name = candidate_name(record)
            if _norm_name(name) == _norm_name(target):
                exact_domains.append(domain)
                break
            if _same_name(name, target):
                fuzzy_domains.append(domain)
                break
    if exact_domains:
        if preferred_domain in exact_domains:
            return preferred_domain
        return exact_domains[0]
    if preferred_domain in fuzzy_domains:
        return preferred_domain
    return fuzzy_domains[0] if fuzzy_domains else preferred_domain


def _lock_repaired_windows(context: ToolContext, candidates, target: str, start: str, end: str, window: Mapping[str, Any], templates=None) -> None:
    templates = list(templates or [])
    for index, candidate in enumerate(candidates or []):
        if not _move_activity(context, candidate.plan, target, start, end):
            template = dict(templates[index] if index < len(templates) else {})
            if template:
                template["start_time"] = start
                template["end_time"] = end
                _append_activity(candidate.plan, template)
                _move_activity(context, candidate.plan, target, start, end)
        _repair_adjacent_transports(context, candidate.plan, target)
        candidate.metadata.setdefault("locked_time_windows", []).append(dict(window))


def _lock_repaired_hotels(context: ToolContext, candidates, templates=None) -> None:
    templates = list(templates or [])
    for index, candidate in enumerate(candidates or []):
        template = dict(templates[index] if index < len(templates) else {})
        if not template:
            continue
        changed_days = _replace_all_hotels(candidate.plan, template)
        for changed_day in changed_days:
            _repair_day_transports(context, changed_day)
        candidate.metadata.setdefault("locked_entities", []).append({"domain": "hotel", "position": template.get("position")})


def _replace_all_hotels(plan: Mapping[str, Any], template: Mapping[str, Any]) -> list:
    changed_days = []
    for day in plan.get("itinerary", []) or []:
        activities = day.get("activities", []) or []
        for index, activity in enumerate(activities):
            if activity.get("type") != "accommodation":
                continue
            replacement = dict(template)
            replacement["transports"] = activity.get("transports", [])
            replacement.setdefault("start_time", activity.get("start_time", "20:30"))
            replacement.setdefault("end_time", activity.get("end_time", "23:00"))
            activities[index] = replacement
            if day not in changed_days:
                changed_days.append(day)
    if changed_days:
        return changed_days
    itinerary = plan.setdefault("itinerary", [{"day": 1, "activities": []}])
    if not itinerary:
        itinerary.append({"day": 1, "activities": []})
    itinerary[-1].setdefault("activities", []).append(dict(template))
    _sort_day(itinerary[-1])
    return [itinerary[-1]]


def _move_activity(context: ToolContext, plan: Mapping[str, Any], target: str, start: str, end: str) -> bool:
    for day in plan.get("itinerary", []) or []:
        for activity in day.get("activities", []) or []:
            if _same_name(activity.get("position"), target):
                activity["start_time"] = start
                activity["end_time"] = end
                _prune_overlaps(day, activity)
                _prune_late_optionals(day, activity, _required_names(context.task, extra={target}))
                _sort_day(day)
                _repair_day_transports(context, day)
                _prune_unreachable_neighbors(context, day, activity, _required_names(context.task, extra={target}))
                _sort_day(day)
                _repair_day_transports(context, day)
                return True
    return False


def _activity_exists(plan: Mapping[str, Any], target: str) -> bool:
    for day in plan.get("itinerary", []) or []:
        for activity in day.get("activities", []) or []:
            if _same_name(activity.get("position"), target):
                return True
    return False


def _find_activity_copy(plan: Mapping[str, Any], target: Optional[str]) -> Optional[dict]:
    if not target:
        return None
    for day in plan.get("itinerary", []) or []:
        for activity in day.get("activities", []) or []:
            if _same_name(activity.get("position"), target):
                return copy.deepcopy(dict(activity))
    return None


def _replace_nearest_slot(plan: Mapping[str, Any], domain: str, activity: Mapping[str, Any], start: str) -> bool:
    wanted = _minutes(start)
    allowed = {
        "attraction": {"attraction"},
        "restaurant": {"breakfast", "lunch", "dinner"},
        "hotel": {"accommodation"},
    }.get(str(domain or ""), {str(domain or "")})
    best = None
    for day in plan.get("itinerary", []) or []:
        for index, existing in enumerate(day.get("activities", []) or []):
            if existing.get("type") not in allowed:
                continue
            distance = abs(_minutes(existing.get("start_time")) - wanted)
            if best is None or distance < best[0]:
                best = (distance, day, index, existing)
    if best is None:
        _append_activity(plan, activity)
        return False
    _, day, index, existing = best
    replacement = dict(activity)
    replacement["transports"] = existing.get("transports", [])
    day["activities"][index] = replacement
    _prune_overlaps(day, replacement)
    _sort_day(day)
    return True


def _prune_overlaps(day: Mapping[str, Any], locked_activity: Mapping[str, Any]) -> None:
    locked_name = locked_activity.get("position")
    locked_start = _minutes(locked_activity.get("start_time"))
    locked_end = _minutes(locked_activity.get("end_time"))
    kept = []
    for activity in day.get("activities", []) or []:
        if activity is locked_activity or _same_name(activity.get("position"), locked_name):
            kept.append(activity)
            continue
        if activity.get("type") not in {"attraction", "breakfast", "lunch", "dinner"}:
            kept.append(activity)
            continue
        start = _minutes(activity.get("start_time"))
        end = _minutes(activity.get("end_time"))
        if start < locked_end and end > locked_start:
            continue
        kept.append(activity)
    day["activities"] = kept


def _prune_late_optionals(day: Mapping[str, Any], locked_activity: Mapping[str, Any], required_names: set[str]) -> None:
    """Drop optional late attractions made infeasible by a locked insertion."""

    locked_end = _minutes(locked_activity.get("end_time"))
    dinner_start = min(
        [
            _minutes(activity.get("start_time"))
            for activity in day.get("activities", []) or []
            if activity.get("type") == "dinner"
        ]
        or [19 * 60]
    )
    cutoff = min(dinner_start, max(locked_end + 90, 19 * 60))
    kept = []
    for activity in day.get("activities", []) or []:
        if activity is locked_activity:
            kept.append(activity)
            continue
        if activity.get("type") != "attraction":
            kept.append(activity)
            continue
        if _norm_name(activity.get("position")) in required_names:
            kept.append(activity)
            continue
        if _minutes(activity.get("start_time")) >= cutoff:
            continue
        kept.append(activity)
    day["activities"] = kept


def _prune_unreachable_neighbors(context: ToolContext, day: Mapping[str, Any], locked_activity: Mapping[str, Any], required_names: set[str]) -> None:
    for _ in range(len(day.get("activities", []) or [])):
        activities = day.get("activities", []) or []
        index = _identity_index(activities, locked_activity)
        if index is None:
            return
        changed = False
        if index > 0 and _incoming_arrives_late(locked_activity, locked_activity.get("start_time")):
            previous = activities[index - 1]
            if _prunable_activity(previous, required_names):
                del activities[index - 1]
                changed = True
        if not changed:
            index = _identity_index(activities, locked_activity)
            if index is not None and index + 1 < len(activities):
                next_activity = activities[index + 1]
                if _incoming_arrives_late(next_activity, next_activity.get("start_time")) and _prunable_activity(next_activity, required_names):
                    del activities[index + 1]
                    changed = True
        if not changed:
            return
        _sort_day(day)
        _repair_day_transports(context, day)


def _identity_index(activities, target: Mapping[str, Any]):
    for index, activity in enumerate(activities or []):
        if activity is target:
            return index
    target_name = target.get("position")
    for index, activity in enumerate(activities or []):
        if _same_name(activity.get("position"), target_name) and activity.get("start_time") == target.get("start_time"):
            return index
    return None


def _incoming_arrives_late(activity: Mapping[str, Any], start_time: Any) -> bool:
    transports = activity.get("transports") or []
    if not transports:
        return False
    last = transports[-1]
    if not isinstance(last, Mapping):
        return False
    return _minutes(last.get("end_time")) > _minutes(start_time)


def _prunable_activity(activity: Mapping[str, Any], required_names: set[str]) -> bool:
    if not isinstance(activity, Mapping) or _is_intercity_anchor(activity):
        return False
    if activity.get("type") not in {"attraction", "breakfast", "lunch", "dinner"}:
        return False
    return _norm_name(activity.get("position")) not in required_names


def _sort_day(day: Mapping[str, Any]) -> None:
    activities = list(day.get("activities", []) or [])
    prefix = []
    suffix = []
    local = []
    seen_local = False
    for activity in activities:
        if _is_intercity_anchor(activity):
            if not seen_local and _looks_like_inbound_anchor(activity):
                prefix.append(activity)
            else:
                suffix.append(activity)
            continue
        seen_local = True
        local.append(activity)
    day["activities"] = prefix + sorted(local, key=lambda activity: _minutes(activity.get("start_time"))) + suffix


def _append_activity(plan: Mapping[str, Any], activity: Mapping[str, Any]) -> None:
    itinerary = plan.setdefault("itinerary", [{"day": 1, "activities": []}])
    if not itinerary:
        itinerary.append({"day": 1, "activities": []})
    itinerary[0].setdefault("activities", []).append(dict(activity))


def _repair_adjacent_transports(context: ToolContext, plan: Mapping[str, Any], target: str) -> None:
    for day in plan.get("itinerary", []) or []:
        activities = day.get("activities", []) or []
        for activity in activities:
            if not _same_name(activity.get("position"), target):
                continue
            _repair_day_transports(context, day)
            return


def _repair_day_transports(context: ToolContext, day: Mapping[str, Any]) -> None:
    activities = day.get("activities", []) or []
    previous = None
    for activity in activities:
        current_location = _activity_location(activity, context)
        if not current_location:
            if _is_intercity_anchor(activity):
                previous = activity
            continue
        previous_location = _activity_location(previous, context) if previous else ""
        if previous_location and not _same_name(previous_location, current_location):
            start_time = previous.get("end_time") if isinstance(previous, Mapping) else activity.get("start_time")
            activity["transports"] = _goto(context, previous_location, current_location, start_time or activity.get("start_time"))
        elif not activity.get("transports"):
            activity["transports"] = []
        previous = activity


def _goto(context: ToolContext, start: str, end: str, start_time: Any) -> list:
    if not start or not end or _same_name(start, end):
        return []
    best_result = []
    best_cost = None
    preferred_modes = _preferred_innercity_modes(context)
    for mode in preferred_modes:
        try:
            segments = _raw_goto(context, start, end, start_time, mode)
        except Exception:
            segments = []
        result = _canonicalize_innercity_segments(context, segments, mode)
        if not result:
            continue
        if _route_has_unrealistic_walk(result, requested_mode=mode, allow_long_metro_access=_has_transport_cost_pressure(context) and mode == "metro"):
            continue
        cost = sum(float(item.get("cost", 0.0) or 0.0) for item in result)
        if best_cost is None or cost < best_cost:
            best_cost = cost
            best_result = result
        if _has_transport_cost_pressure(context):
            continue
        return result
    if best_result:
        return best_result
    # Some official route data has unavoidable short access legs even when the
    # textual constraint forbids "walking" as a travel mode. A blank route fails
    # commonsense outright, so use a physical connectivity fallback only after
    # all preferred modes fail.
    for mode in ("metro", "walk", "taxi"):
        if mode in preferred_modes:
            continue
        try:
            segments = _raw_goto(context, start, end, start_time, mode)
        except Exception:
            segments = []
        result = _canonicalize_innercity_segments(context, segments, mode)
        if not result:
            continue
        if _route_has_unrealistic_walk(result, requested_mode=mode, allow_long_metro_access=_has_transport_cost_pressure(context) and mode == "metro"):
            continue
        return result
    return best_result


def _raw_goto(context: ToolContext, start: str, end: str, start_time: Any, mode: str) -> list:
    try:
        lang = getattr(context.env_adapter, "lang", "en")
        key = str(lang or "en")
        if key not in _TRANSPORTATION_TOOLS:
            from chinatravel.environment.tools.transportation.apis import Transportation

            _TRANSPORTATION_TOOLS[key] = Transportation(lang=lang)
        result = _TRANSPORTATION_TOOLS[key].goto(context.task.target_city, start, end, str(start_time or "00:00"), mode)
        return result if isinstance(result, list) else []
    except Exception:
        try:
            result = context.env_adapter.goto(context.task.target_city, start, end, str(start_time or "00:00"), mode)
            return result if isinstance(result, list) else []
        except Exception:
            return []


def _canonicalize_innercity_segments(context: ToolContext, segments: Any, mode: str) -> list:
    result = []
    cars = max(1, (int(getattr(context.task, "people_number", 1) or 1) + 3) // 4)
    for segment in segments or []:
        if not isinstance(segment, Mapping):
            continue
        item = dict(segment)
        item.setdefault("mode", item.get("type", mode))
        item.setdefault("type", item.get("mode", mode))
        if item.get("mode") == "taxi" or item.get("type") == "taxi":
            item["cars"] = cars
            if "price" in item and "cost" not in item:
                item["cost"] = float(item["price"]) * cars
            elif "cost" in item:
                item["price"] = float(item["cost"])
                item["cost"] = float(item["cost"]) * cars
        else:
            if "price" in item and "cost" not in item:
                item["cost"] = float(item["price"])
            elif "cost" in item and "price" not in item:
                item["price"] = float(item["cost"])
            if item.get("mode") == "metro" or item.get("type") == "metro":
                tickets = max(1, int(getattr(context.task, "people_number", 1) or 1))
                item["tickets"] = tickets
                price = float(item.get("price", item.get("cost", 0.0)) or 0.0)
                item["price"] = price
                item["cost"] = price * tickets
        result.append(item)
    return result


def _route_has_unrealistic_walk(route: list, requested_mode: str, allow_long_metro_access: bool = False) -> bool:
    max_walk_km = 4.0 if allow_long_metro_access and requested_mode == "metro" else 2.0
    return any(
        isinstance(segment, Mapping)
        and str(segment.get("mode") or segment.get("type") or "").casefold() == "walk"
        and float(segment.get("distance") or 0.0) > max_walk_km
        for segment in route
    )


def _preferred_innercity_modes(context: ToolContext) -> list[str]:
    forbidden = set()
    required = []
    for constraint in getattr(context.task, "constraints", []) or []:
        if getattr(constraint, "kind", "") != "innercity_mode":
            continue
        values = _as_list(getattr(constraint, "value", None))
        modes = {str(value or "").strip().casefold() for value in values if str(value or "").strip()}
        operator = str(getattr(constraint, "operator", "") or "")
        if "forbid" in operator:
            forbidden.update(modes)
        elif modes:
            required.extend(sorted(modes))
    fallback = ["metro", "walk", "taxi"] if _has_transport_cost_pressure(context) else ["taxi", "metro", "walk"]
    result = []
    for mode in required + fallback:
        canonical = "walk" if mode in {"walking"} else mode
        if canonical in {"taxi", "metro", "walk"} and canonical not in forbidden:
            if canonical not in result:
                result.append(canonical)
    return result or ["taxi"]


def _has_innercity_budget(context: ToolContext) -> bool:
    for constraint in getattr(context.task, "constraints", []) or []:
        if getattr(constraint, "kind", "") != "innercity_budget":
            continue
        if str(getattr(constraint, "operator", "") or "") == "leq":
            return True
    return False


def _has_transport_cost_pressure(context: ToolContext) -> bool:
    for constraint in getattr(context.task, "constraints", []) or []:
        kind = str(getattr(constraint, "kind", "") or "")
        if kind not in {"innercity_budget", "budget_total"}:
            continue
        if str(getattr(constraint, "operator", "") or "") == "leq":
            return True
    return False


def _as_list(value: Any) -> list:
    if value in (None, ""):
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, set):
        return list(value)
    return [value]


def _activity_location(activity: Mapping[str, Any], context: Optional[ToolContext] = None) -> str:
    if not isinstance(activity, Mapping):
        return ""
    if _is_intercity_anchor(activity):
        if context is not None:
            endpoint = _target_city_endpoint(activity, context)
            if endpoint:
                return endpoint
        if _looks_like_inbound_anchor(activity):
            return str(activity.get("end") or "").strip()
        return str(activity.get("start") or "").strip()
    return str(activity.get("position") or activity.get("end") or activity.get("name") or "").strip()


def _target_city_endpoint(activity: Mapping[str, Any], context: ToolContext) -> str:
    start = str(activity.get("start") or "").strip()
    end = str(activity.get("end") or "").strip()
    target_city = str(getattr(context.task, "target_city", "") or "").casefold()
    start_city = str(getattr(context.task, "start_city", "") or "").casefold()
    if not target_city:
        return ""
    start_mentions_target = target_city in start.casefold()
    end_mentions_target = target_city in end.casefold()
    start_mentions_origin = bool(start_city and start_city in start.casefold())
    end_mentions_origin = bool(start_city and start_city in end.casefold())
    direction = str(activity.get("direction") or "").casefold()
    if direction in {"outbound", "arrival", "arrive", "to_target"}:
        return end or start
    if direction in {"return", "inbound", "departure", "leave"}:
        return start or end
    if end_mentions_target and not start_mentions_target:
        return end
    if start_mentions_target and not end_mentions_target:
        return start
    if start_mentions_origin and not end_mentions_origin:
        return end
    if end_mentions_origin and not start_mentions_origin:
        return start
    return ""


def _is_intercity_anchor(activity: Mapping[str, Any]) -> bool:
    if not isinstance(activity, Mapping):
        return False
    activity_type = str(activity.get("type") or "").casefold()
    return activity_type in {"train", "airplane", "flight"} and not activity.get("position")


def _looks_like_inbound_anchor(activity: Mapping[str, Any]) -> bool:
    direction = str((activity or {}).get("direction") or "").casefold()
    if direction in {"outbound", "arrival", "arrive", "to_target"}:
        return True
    if direction in {"return", "inbound", "departure", "leave"}:
        return False
    start = _minutes((activity or {}).get("start_time"))
    end = _minutes((activity or {}).get("end_time"))
    return end < start or end <= 6 * 60


def _required_names(task: Any, extra: Optional[set[str]] = None) -> set[str]:
    names = {_norm_name(name) for name in (extra or set()) if _norm_name(name)}
    for constraint in getattr(task, "constraints", []) or []:
        value = getattr(constraint, "value", None)
        kind = str(getattr(constraint, "kind", "") or "").casefold()
        if "forbid" in str(getattr(constraint, "operator", "") or ""):
            continue
        metadata = getattr(constraint, "metadata", {}) or {}
        if isinstance(value, str):
            if "name" in kind or metadata.get("name") or metadata.get("entity_name"):
                names.add(_norm_name(value))
        elif isinstance(value, (list, tuple, set)):
            for item in value:
                if isinstance(item, str):
                    names.add(_norm_name(item))
        elif isinstance(value, Mapping) and kind in {"visit_time_window", "visit_duration"}:
            for key in ("poi", "target", "name"):
                if value.get(key):
                    names.add(_norm_name(value.get(key)))
    for group in getattr(task, "or_groups", []) or []:
        for constraint in getattr(group, "constraints", []) or []:
            if "forbid" in str(getattr(constraint, "operator", "") or ""):
                continue
            value = getattr(constraint, "value", None)
            kind = str(getattr(constraint, "kind", "") or "").casefold()
            if isinstance(value, str):
                names.add(_norm_name(value))
            elif isinstance(value, (list, tuple, set)):
                for item in value:
                    if isinstance(item, str):
                        names.add(_norm_name(item))
            elif isinstance(value, Mapping) and kind in {"visit_time_window", "visit_duration"}:
                for key in ("poi", "target", "name"):
                    if value.get(key):
                        names.add(_norm_name(value.get(key)))
    return {name for name in names if name}


def _norm_name(value: Any) -> str:
    return "".join(ch for ch in str(value or "").casefold() if ch.isalnum())


def _same_name(left: Any, right: Any) -> bool:
    l_norm = _norm_name(left)
    r_norm = _norm_name(right)
    if not l_norm or not r_norm:
        return False
    if l_norm == r_norm or _token_signature(left) == _token_signature(right):
        return True
    shorter = min(len(l_norm), len(r_norm))
    longer = max(len(l_norm), len(r_norm))
    return shorter >= 10 and (l_norm in r_norm or r_norm in l_norm) and (shorter / float(longer)) >= 0.85


def _token_signature(value: Any) -> tuple:
    tokens = []
    current = []
    for char in str(value or "").casefold():
        if char.isalnum():
            current.append(char)
        elif current:
            tokens.append("".join(current))
            current = []
    if current:
        tokens.append("".join(current))
    return tuple(sorted(token for token in tokens if len(token) > 1))


def _minutes(value: Any) -> int:
    try:
        hour, minute = str(value or "00:00").split(":", 1)
        return int(hour) * 60 + int(minute)
    except Exception:
        return 0


__all__ = ["ReplaceEntityTool"]
