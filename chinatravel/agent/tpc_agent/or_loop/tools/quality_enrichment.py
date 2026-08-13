"""Safe post-pass enrichment for DAV/DDR quality."""

import copy
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..core.ir import CandidatePlan, RepairIntent, ToolName, ToolResult
from .activity_utils import (
    candidate_name,
    candidate_price,
    final_repair_candidates,
    make_activity,
    opening_feasible,
)
from .base import BaseTool, ToolContext


MEAL_SLOTS = (
    ("breakfast", "07:00", "07:45"),
    ("breakfast", "07:30", "08:15"),
    ("breakfast", "08:30", "09:15"),
    ("breakfast", "09:15", "10:00"),
    ("lunch", "11:30", "12:15"),
    ("lunch", "12:00", "13:00"),
    ("lunch", "12:30", "13:15"),
    ("lunch", "13:00", "14:00"),
    ("lunch", "13:30", "14:15"),
    ("dinner", "17:30", "18:15"),
    ("dinner", "18:00", "19:00"),
    ("dinner", "18:30", "19:15"),
    ("dinner", "19:00", "20:00"),
    ("dinner", "20:00", "20:45"),
)

ATTRACTION_SLOTS = (
    ("09:00", "10:00"),
    ("10:30", "11:30"),
    ("14:00", "15:00"),
    ("15:30", "16:30"),
    ("17:00", "18:00"),
)

KNOWN_CITY_NAMES = (
    "Beijing",
    "Shanghai",
    "Nanjing",
    "Suzhou",
    "Hangzhou",
    "Shenzhen",
    "Chengdu",
    "Wuhan",
    "Guangzhou",
    "Chongqing",
)


class QualityEnrichmentTool(BaseTool):
    """Generate denser valid-plan candidates without changing hard constraints."""

    name = ToolName.QUALITY_ENRICHMENT.value
    tool_name = ToolName.QUALITY_ENRICHMENT.value

    def run(self, context: ToolContext, intent: Optional[RepairIntent] = None) -> ToolResult:
        incumbent = context.state.best_plan if context.state else None
        if incumbent is None:
            return ToolResult(self.tool_name, status="skipped", error="no incumbent")

        delta = dict((intent.constraint_delta if intent else {}) or {})
        target_meals = max(0, int(delta.get("target_meals_per_day") or 3))
        target_attractions = max(0, int(delta.get("target_attractions_per_day") or 3))
        before = _quality_counts(incumbent.plan_json)

        modes = [
            ("meals", target_meals, 0),
            ("attractions_light", 0, min(2, target_attractions)),
            ("balanced_light", target_meals, min(2, target_attractions)),
            ("balanced", target_meals, target_attractions),
        ]
        candidates: List[CandidatePlan] = []
        generation_logs = []
        for label, meal_target, attraction_target in modes:
            if _expired(context.deadline, margin=1.0):
                break
            plan = copy.deepcopy(incumbent.plan_json)
            changes = _enrich_plan(
                plan,
                context,
                target_meals_per_day=meal_target,
                target_attractions_per_day=attraction_target,
            )
            if not changes:
                continue
            candidate = CandidatePlan(
                label="quality_enrichment_{}".format(label),
                plan=plan,
                source=self.tool_name,
                metadata={
                    "base_label": incumbent.label,
                    "changes": changes,
                    "quality_before": before,
                    "quality_after_draft": _quality_counts(plan),
                },
            )
            candidates.append(candidate)
            generation_logs.append({"mode": label, "changes": changes, "draft_counts": _quality_counts(plan)})

        repaired = final_repair_candidates(context, candidates)
        for candidate in repaired:
            candidate.metadata["skip_engine_final_repair"] = True
            candidate.metadata["quality_after_final_repair"] = _quality_counts(candidate.plan_json)
        return ToolResult(
            self.tool_name,
            status="ok" if repaired else "skipped",
            plan=repaired[0].plan if repaired else None,
            candidates=repaired,
            logs={
                "intent": intent.to_dict() if intent else None,
                "before": before,
                "generated": len(candidates),
                "repaired": len(repaired),
                "generation": generation_logs,
            },
        )


def _enrich_plan(
    plan: Dict[str, Any],
    context: ToolContext,
    target_meals_per_day: int,
    target_attractions_per_day: int,
) -> List[Dict[str, Any]]:
    itinerary = plan.setdefault("itinerary", [])
    if not itinerary:
        itinerary.append({"day": 1, "activities": []})
    used_names = _used_names(plan)
    changes: List[Dict[str, Any]] = []
    restaurant_records = _rank_records(context.pool.records_for_domain("restaurant"), "restaurant")
    attraction_records = _rank_records(context.pool.records_for_domain("attraction"), "attraction")
    day_count = len(itinerary)

    for day_index, day in enumerate(itinerary):
        if not isinstance(day, dict):
            continue
        activities = day.setdefault("activities", [])
        if target_meals_per_day:
            changes.extend(
                _fill_meals(
                    day,
                    day_index,
                    day_count,
                    context,
                    restaurant_records,
                    used_names,
                    target_meals_per_day,
                )
            )
        if target_attractions_per_day:
            changes.extend(
                _fill_attractions(
                    day,
                    day_index,
                    day_count,
                    context,
                    attraction_records,
                    used_names,
                    target_attractions_per_day,
                )
            )
        if activities:
            _sort_day(day)
    return changes


def _fill_meals(
    day: Dict[str, Any],
    day_index: int,
    day_count: int,
    context: ToolContext,
    records: Sequence[Mapping[str, Any]],
    used_names: set,
    target_per_day: int,
) -> List[Dict[str, Any]]:
    changes: List[Dict[str, Any]] = []
    present = {activity.get("type") for activity in day.get("activities", []) or [] if isinstance(activity, Mapping)}
    meal_count = sum(1 for item in present if item in {"breakfast", "lunch", "dinner"})
    if meal_count >= target_per_day:
        return changes
    for meal, start, end in MEAL_SLOTS:
        if meal in present or meal_count >= target_per_day:
            continue
        if not _slot_allowed_by_day_anchors(day, start, end, day_index, day_count):
            continue
        if not _slot_available(day, start, end):
            continue
        activity = _hotel_breakfast_activity(day_index, context, start, end) if meal == "breakfast" else None
        record = None if activity is not None else _pick_record(records, "restaurant", context, used_names, start, end, day)
        if record is not None:
            activity = make_activity(record, "restaurant", context.task, slot=meal)
        if activity is None:
            continue
        activity["start_time"] = start
        activity["end_time"] = end
        activity["transports"] = []
        day.setdefault("activities", []).append(activity)
        if record is not None:
            used_names.add(_norm(candidate_name(record)))
        present.add(meal)
        meal_count += 1
        changes.append({"domain": "restaurant", "meal": meal, "day": day.get("day"), "position": activity.get("position")})
    return changes


def _hotel_breakfast_activity(day_index: int, context: ToolContext, start: str, end: str) -> Optional[Dict[str, Any]]:
    if day_index <= 0 or context.state is None or context.state.best_plan is None:
        return None
    itinerary = context.state.best_plan.plan_json.get("itinerary") or []
    if day_index > len(itinerary) - 1:
        return None
    previous_hotel = _last_accommodation(itinerary[day_index - 1])
    if not previous_hotel:
        return None
    hotel_name = str(previous_hotel.get("position") or "").strip()
    if not hotel_name:
        return None
    people = max(1, int(getattr(context.task, "people_number", 1) or 1))
    return {
        "type": "breakfast",
        "position": hotel_name,
        "start_time": start,
        "end_time": end,
        "price": 0.0,
        "cost": 0.0,
        "tickets": people,
        "transports": [],
    }


def _last_accommodation(day: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
    for activity in reversed(day.get("activities", []) or []):
        if isinstance(activity, Mapping) and activity.get("type") == "accommodation":
            return activity
    return None


def _fill_attractions(
    day: Dict[str, Any],
    day_index: int,
    day_count: int,
    context: ToolContext,
    records: Sequence[Mapping[str, Any]],
    used_names: set,
    target_per_day: int,
) -> List[Dict[str, Any]]:
    changes: List[Dict[str, Any]] = []
    attraction_count = sum(1 for activity in day.get("activities", []) or [] if isinstance(activity, Mapping) and activity.get("type") == "attraction")
    if attraction_count >= target_per_day:
        return changes
    for start, end in ATTRACTION_SLOTS:
        if attraction_count >= target_per_day:
            break
        if _expired(context.deadline, margin=1.0):
            break
        if not _slot_allowed_by_day_anchors(day, start, end, day_index, day_count):
            continue
        if not _slot_available(day, start, end):
            continue
        record = _pick_record(records, "attraction", context, used_names, start, end, day)
        if record is None:
            continue
        activity = make_activity(record, "attraction", context.task)
        activity["start_time"] = start
        activity["end_time"] = end
        activity["transports"] = []
        day.setdefault("activities", []).append(activity)
        used_names.add(_norm(candidate_name(record)))
        attraction_count += 1
        changes.append({"domain": "attraction", "day": day.get("day"), "position": activity.get("position"), "start_time": start})
    return changes


def _pick_record(
    records: Sequence[Mapping[str, Any]],
    domain: str,
    context: ToolContext,
    used_names: set,
    start: str,
    end: str,
    day: Optional[Mapping[str, Any]] = None,
) -> Optional[Mapping[str, Any]]:
    ranked: List[Tuple[Tuple[float, float, float, float, str], Mapping[str, Any]]] = []
    scan_limit = 90 if domain == "restaurant" else 50
    for record in records[:scan_limit]:
        name = candidate_name(record)
        if not name or _norm(name) in used_names:
            continue
        if not _record_allowed(record, domain, context.task):
            continue
        if not opening_feasible(record, start, end):
            continue
        ranked.append((_slot_route_score(day, record, context, start, end), record))
    if not ranked:
        return None
    return sorted(ranked, key=lambda item: item[0])[0][1]


def _slot_route_score(
    day: Optional[Mapping[str, Any]],
    record: Mapping[str, Any],
    context: ToolContext,
    start: str,
    end: str,
) -> Tuple[float, float, float, float, str]:
    name = candidate_name(record)
    price = candidate_price(record)
    if not day:
        return (0.0, price, 0.0, price, name)
    previous, next_activity = _slot_neighbors(day, start, end)
    start_min = _minutes(start)
    end_min = _minutes(end)
    in_penalty, in_cost, in_time = _route_fit_score(context, _activity_destination(previous), name, _activity_end(previous), start_min)
    out_penalty, out_cost, out_time = _route_fit_score(context, name, _activity_origin(next_activity), end, _minutes(next_activity.get("start_time")) if next_activity else None)
    penalty = in_penalty + out_penalty
    route_cost = in_cost + out_cost
    route_time = in_time + out_time
    if _has_budget_pressure(context):
        return (penalty, route_cost, route_time, price, name)
    return (penalty, route_time, route_cost, price, name)


def _slot_neighbors(day: Mapping[str, Any], start: str, end: str) -> Tuple[Optional[Mapping[str, Any]], Optional[Mapping[str, Any]]]:
    start_min = _minutes(start)
    end_min = _minutes(end)
    previous: Optional[Mapping[str, Any]] = None
    next_activity: Optional[Mapping[str, Any]] = None
    for activity in day.get("activities", []) or []:
        if not isinstance(activity, Mapping):
            continue
        if _is_intercity(activity):
            direction = str(activity.get("direction") or "").strip().casefold()
            if direction == "outbound":
                activity_end = _minutes(activity.get("end_time"))
                if activity_end <= start_min and (previous is None or activity_end > _minutes(previous.get("end_time"))):
                    previous = activity
            elif direction == "return":
                activity_start = _minutes(activity.get("start_time"))
                if activity_start >= end_min and (next_activity is None or activity_start < _minutes(next_activity.get("start_time"))):
                    next_activity = activity
            continue
        activity_end = _minutes(activity.get("end_time"))
        activity_start = _minutes(activity.get("start_time"))
        if activity_end <= start_min and (previous is None or activity_end > _minutes(previous.get("end_time"))):
            previous = activity
        if activity_start >= end_min and (next_activity is None or activity_start < _minutes(next_activity.get("start_time"))):
            next_activity = activity
    return previous, next_activity


def _activity_origin(activity: Optional[Mapping[str, Any]]) -> str:
    if not isinstance(activity, Mapping):
        return ""
    if _is_intercity(activity):
        return str(activity.get("start") or activity.get("position") or "").strip()
    return str(activity.get("position") or activity.get("start") or activity.get("name") or "").strip()


def _activity_destination(activity: Optional[Mapping[str, Any]]) -> str:
    if not isinstance(activity, Mapping):
        return ""
    if _is_intercity(activity):
        return str(activity.get("end") or activity.get("position") or "").strip()
    return str(activity.get("position") or activity.get("end") or activity.get("name") or "").strip()


def _activity_end(activity: Optional[Mapping[str, Any]]) -> str:
    if not isinstance(activity, Mapping):
        return ""
    return str(activity.get("end_time") or "")


def _route_fit_score(
    context: ToolContext,
    start: str,
    end: str,
    leave_time: Any,
    latest_arrival: Optional[int],
) -> Tuple[float, float, float]:
    if not start or not end or _norm(start) == _norm(end):
        return (0.0, 0.0, 0.0)
    best: Optional[Tuple[float, float, float]] = None
    for mode in _quality_route_modes(context):
        try:
            route = context.env_adapter.goto(context.task.target_city, start, end, str(leave_time or "00:00"), mode)
        except Exception:
            route = []
        if not isinstance(route, list) or not route:
            continue
        if mode == "walk" and any(float(segment.get("distance") or 0.0) > 2.0 for segment in route if isinstance(segment, Mapping)):
            continue
        cost = sum(float(segment.get("cost") or 0.0) for segment in route if isinstance(segment, Mapping))
        travel_time = sum(max(0, _minutes(segment.get("end_time")) - _minutes(segment.get("start_time"))) for segment in route if isinstance(segment, Mapping))
        arrival = _minutes(route[-1].get("end_time")) if isinstance(route[-1], Mapping) else 0
        late = max(0, arrival - latest_arrival) if latest_arrival is not None else 0
        score = (float(late * 100), cost, float(travel_time))
        if best is None or score < best:
            best = score
    return best or (100000.0, 100000.0, 100000.0)


def _quality_route_modes(context: ToolContext) -> List[str]:
    base = ["metro", "walk", "taxi"] if _has_budget_pressure(context) else ["taxi", "metro", "walk"]
    forbidden = set()
    required = []
    for constraint in getattr(context.task, "constraints", []) or []:
        if str(getattr(constraint, "kind", "") or "") != "innercity_mode":
            continue
        values = {_norm_mode(value) for value in _as_list(getattr(constraint, "value", None)) if _norm_mode(value)}
        operator = str(getattr(constraint, "operator", "") or "")
        if "forbid" in operator:
            forbidden.update(values)
        elif values:
            required.extend(sorted(values))
    modes = []
    for mode in required + base:
        if mode in {"metro", "walk", "taxi"} and mode not in forbidden and mode not in modes:
            modes.append(mode)
    return modes or base


def _has_budget_pressure(context: ToolContext) -> bool:
    for constraint in getattr(context.task, "constraints", []) or []:
        if str(getattr(constraint, "kind", "") or "") in {"innercity_budget", "budget_total"} and str(getattr(constraint, "operator", "") or "") == "leq":
            return True
    return False


def _norm_mode(value: Any) -> str:
    text = str(value or "").strip().casefold()
    if text in {"walking", "on foot"}:
        return "walk"
    if text in {"subway", "underground"}:
        return "metro"
    if text == "cab":
        return "taxi"
    return text


def _record_allowed(record: Mapping[str, Any], domain: str, task: Any) -> bool:
    if not _record_in_target_city(record, task):
        return False
    name = candidate_name(record)
    if _matches_any(name, _constraint_values(task, _name_kind(domain), forbid=True)):
        return False
    prop_kind = _property_kind(domain)
    prop = _record_property(record, domain)
    if prop_kind and _matches_any(prop, _constraint_values(task, prop_kind, forbid=True)):
        return False
    required_props = _constraint_values(task, prop_kind, forbid=False) if prop_kind else []
    if required_props and not _matches_any(prop, required_props):
        return False
    return True


def _record_in_target_city(record: Mapping[str, Any], task: Any) -> bool:
    target_city = _norm(getattr(task, "target_city", ""))
    if not target_city:
        return True
    record_city = _norm(
        _record_get(record, "city")
        or _record_get(record, "target_city")
        or _record_get(record, "destination_city")
        or _record_get(record, "City")
    )
    if record_city and record_city != target_city:
        return False
    name = _norm(candidate_name(record))
    for city in KNOWN_CITY_NAMES:
        city_token = _norm(city)
        if city_token and city_token != target_city and name.startswith(city_token):
            return False
    return True


def _constraint_values(task: Any, kind: str, forbid: bool) -> List[Any]:
    result: List[Any] = []
    for constraint in getattr(task, "constraints", []) or []:
        if str(getattr(constraint, "kind", "") or "") != kind:
            continue
        operator = str(getattr(constraint, "operator", "") or "")
        is_forbid = "forbid" in operator
        if is_forbid != forbid:
            continue
        result.extend(_as_list(getattr(constraint, "value", None)))
    return result


def _name_kind(domain: str) -> str:
    if domain == "restaurant":
        return "restaurant_name"
    if domain == "hotel":
        return "hotel_name"
    return "attraction_name"


def _property_kind(domain: str) -> str:
    if domain == "restaurant":
        return "restaurant_cuisine"
    if domain == "attraction":
        return "attraction_type"
    return ""


def _record_property(record: Mapping[str, Any], domain: str) -> Any:
    keys = ("cuisine", "type", "restaurant_type") if domain == "restaurant" else ("type", "attraction_type", "category")
    for key in keys:
        value = _record_get(record, key)
        if value not in (None, ""):
            return value
    return ""


def _record_get(record: Mapping[str, Any], key: str) -> Any:
    if key in record and record[key] not in (None, ""):
        return record[key]
    raw = record.get("raw")
    if isinstance(raw, Mapping):
        return raw.get(key)
    return None


def _rank_records(records: Sequence[Mapping[str, Any]], domain: str) -> List[Mapping[str, Any]]:
    return sorted(
        [dict(record) for record in records if isinstance(record, Mapping) and candidate_name(record)],
        key=lambda record: (
            0 if candidate_price(record) <= 0 else 1,
            candidate_price(record),
            _norm(_record_property(record, domain)),
            candidate_name(record),
        ),
    )


def _quality_counts(plan: Mapping[str, Any]) -> Dict[str, Any]:
    itinerary = list((plan or {}).get("itinerary") or [])
    day_count = max(1, len(itinerary))
    attractions = 0
    meals = 0
    for day in itinerary:
        if not isinstance(day, Mapping):
            continue
        for activity in day.get("activities", []) or []:
            if not isinstance(activity, Mapping):
                continue
            if activity.get("type") == "attraction":
                attractions += 1
            elif activity.get("type") in {"breakfast", "lunch", "dinner"}:
                meals += 1
    return {
        "days": day_count,
        "attractions": attractions,
        "meals": meals,
        "avg_attractions_per_day": attractions / float(day_count),
        "avg_meals_per_day": meals / float(day_count),
    }


def _used_names(plan: Mapping[str, Any]) -> set:
    names = set()
    for day in (plan or {}).get("itinerary") or []:
        if not isinstance(day, Mapping):
            continue
        for activity in day.get("activities", []) or []:
            if not isinstance(activity, Mapping):
                continue
            name = activity.get("position") or activity.get("name") or activity.get("end")
            norm = _norm(name)
            if norm:
                names.add(norm)
    return names


def _slot_allowed_by_day_anchors(day: Mapping[str, Any], start: str, end: str, day_index: int, day_count: int) -> bool:
    start_min = _minutes(start)
    end_min = _minutes(end)
    if day_index == 0:
        outbound = _first_intercity(day, prefer_first=True)
        if outbound and start_min < _minutes(outbound.get("end_time")) + 30:
            return False
    if day_index == day_count - 1:
        returned = _first_intercity(day, prefer_first=False)
        if returned and end_min > _minutes(returned.get("start_time")) - 45:
            return False
    return True


def _slot_available(day: Mapping[str, Any], start: str, end: str) -> bool:
    start_min = _minutes(start)
    end_min = _minutes(end)
    for existing in day.get("activities", []) or []:
        if not isinstance(existing, Mapping) or _is_intercity(existing):
            continue
        buffer = 15 if existing.get("type") == "accommodation" else 30
        existing_start = _minutes(existing.get("start_time"))
        existing_end = _minutes(existing.get("end_time"))
        if start_min < existing_end + buffer and end_min > existing_start - buffer:
            return False
    return True


def _first_intercity(day: Mapping[str, Any], prefer_first: bool) -> Optional[Mapping[str, Any]]:
    activities = [activity for activity in day.get("activities", []) or [] if isinstance(activity, Mapping) and _is_intercity(activity)]
    if not activities:
        return None
    return activities[0] if prefer_first else activities[-1]


def _sort_day(day: Dict[str, Any]) -> None:
    day["activities"] = sorted(day.get("activities", []) or [], key=lambda activity: (_minutes(activity.get("start_time")), _minutes(activity.get("end_time"))))


def _is_intercity(activity: Mapping[str, Any]) -> bool:
    return activity.get("type") in {"train", "airplane"}


def _minutes(value: Any) -> int:
    text = str(value or "")
    if ":" not in text:
        return 0
    try:
        hour, minute = text.split(":", 1)
        return int(hour) * 60 + int(minute)
    except (TypeError, ValueError):
        return 0


def _matches_any(value: Any, values: Sequence[Any]) -> bool:
    needle = _norm(value)
    if not needle:
        return False
    for item in values:
        item_norm = _norm(item)
        if item_norm and (needle == item_norm or needle in item_norm or item_norm in needle):
            return True
    return False


def _as_list(value: Any) -> List[Any]:
    if value in (None, ""):
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, set):
        return list(value)
    return [value]


def _norm(value: Any) -> str:
    return "".join(ch for ch in str(value or "").casefold() if ch.isalnum())


def _expired(deadline: Optional[float], margin: float = 0.0) -> bool:
    return deadline is not None and time.time() >= deadline - float(margin or 0.0)


__all__ = ["QualityEnrichmentTool"]
