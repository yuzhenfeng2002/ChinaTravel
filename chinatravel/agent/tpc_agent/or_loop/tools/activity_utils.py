"""Shared helpers for candidate-aware plan edits."""

import copy
import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from ..core.ir import CandidatePlan, CandidatePool, RepairIntent, ToolName, ToolResult
from .base import ToolContext


ENTITY_DOMAINS = {"attraction", "restaurant", "hotel", "intercity", "innercity"}


def domain_for_intent(intent: Optional[RepairIntent], default: str = "attraction") -> str:
    target_type = str((intent.target_type if intent else "") or "").strip().casefold()
    if target_type in {"accommodation"}:
        return "hotel"
    if target_type in ENTITY_DOMAINS:
        return target_type
    filters = dict((intent.candidate_filter if intent else {}) or {})
    domain = str(filters.get("domain") or default).strip().casefold()
    if domain in {"accommodation", "accommodations", "hotels"}:
        return "hotel"
    if domain in {"restaurants", "meal", "meals"}:
        return "restaurant"
    if domain in {"attractions"}:
        return "attraction"
    if domain in ENTITY_DOMAINS:
        return domain
    return default


def candidates_for_intent(
    pool: CandidatePool,
    intent: Optional[RepairIntent],
    domain: Optional[str] = None,
    limit: int = 5,
) -> List[Dict[str, Any]]:
    domain_key = domain or domain_for_intent(intent)
    filters = _normalise_activity_filters(dict((intent.candidate_filter if intent else {}) or {}))
    filters.pop("domain", None)
    if intent and intent.target_name and not any(key in filters for key in ("required_name", "name_contains", "type_or_cuisine", "feature")):
        filters["required_name"] = intent.target_name
    records = pool.filtered(domain_key, filters)
    required_name = filters.get("required_name")
    if required_name:
        strict_records = [dict(record) for record in records if _strict_name_match(candidate_name(record), required_name)]
        if strict_records:
            records = strict_records
    if not records and intent and intent.target_name:
        records = [
            dict(record)
            for record in pool.records_for_domain(domain_key)
            if _strict_name_match(candidate_name(record), intent.target_name)
        ]
    return records[: max(0, int(limit or 0))]


def expand_intent_for_missing(intent: Optional[RepairIntent], domain: str, reason: str = "candidate missing") -> RepairIntent:
    filters = _normalise_activity_filters(dict((intent.candidate_filter if intent else {}) or {}))
    filters["domain"] = domain
    target_name = intent.target_name if intent else None
    if target_name and domain in {"attraction", "restaurant", "hotel"}:
        filters.setdefault("required_name", target_name)
    return RepairIntent(
        action="expand_candidates",
        target_type="candidate_pool",
        target_name=target_name,
        candidate_filter=filters,
        constraint_delta=dict((intent.constraint_delta if intent else {}) or {}),
        tool_hint=ToolName.EXPAND_CANDIDATES.value,
        reason=reason,
        priority=int((intent.priority if intent else 1) or 1),
        confidence=float((intent.confidence if intent else 0.0) or 0.0),
        source="candidate_aware_tool",
    )


def _normalise_activity_filters(filters: Dict[str, Any]) -> Dict[str, Any]:
    type_value = filters.pop("type", None)
    if type_value and not filters.get("type_or_cuisine"):
        filters["type_or_cuisine"] = type_value
    required_name = filters.get("required_name")
    type_or_cuisine = filters.get("type_or_cuisine")
    if required_name and type_or_cuisine and _norm(required_name) == _norm(type_or_cuisine):
        filters.pop("required_name", None)
    return filters


def candidate_name(record: Mapping[str, Any]) -> str:
    raw = record.get("raw")
    if isinstance(raw, Mapping):
        for key in ("name", "hotelname_en", "hotelName", "restaurant_name", "attraction_name"):
            value = raw.get(key)
            if value not in (None, ""):
                return str(value).strip()
    for key in ("name", "position", "hotelname_en", "hotelName", "restaurant_name", "attraction_name"):
        value = record.get(key)
        if value not in (None, ""):
            return str(value).strip()
    return ""


def candidate_price(record: Mapping[str, Any]) -> float:
    for key in ("price", "cost", "avg_price", "Price", "Cost"):
        value = _record_get(record, key)
        try:
            price = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(price):
            return price
    return 0.0


def make_activity(record: Mapping[str, Any], domain: str, task: Any, slot: Optional[str] = None) -> Dict[str, Any]:
    domain_key = domain_for_value(domain)
    people = max(1, int(getattr(task, "people_number", 1) or 1))
    name = candidate_name(record)
    price = candidate_price(record)
    if domain_key == "hotel":
        room_type = _int_value(_first_record(record, ("room_type", "numbed", "numBed", "roomtype")), 1)
        rooms = max(1, _int_value(_first_record(record, ("rooms",)), people))
        return {
            "type": "accommodation",
            "position": name,
            "room_type": room_type,
            "rooms": rooms,
            "start_time": "20:30",
            "end_time": "23:00",
            "price": price,
            "cost": price * rooms,
            "transports": [],
        }
    if domain_key == "restaurant":
        meal = slot if slot in {"breakfast", "lunch", "dinner"} else _meal_from_record(record)
        return {
            "type": meal,
            "position": name,
            "start_time": {"breakfast": "07:30", "lunch": "12:00", "dinner": "18:00"}[meal],
            "end_time": {"breakfast": "08:15", "lunch": "13:00", "dinner": "19:00"}[meal],
            "price": price,
            "cost": price * people,
            "tickets": people,
            "transports": [],
        }
    if domain_key == "intercity":
        mode = str(record.get("mode") or record.get("type") or "train").casefold()
        activity_type = "airplane" if mode in {"airplane", "flight", "plane"} else "train"
        activity = {
            "type": activity_type,
            "start_time": _clock(_first_record(record, ("begin_time", "start_time", "BeginTime")), "08:00"),
            "end_time": _clock(_first_record(record, ("end_time", "EndTime")), "10:00"),
            "start": str(_first_record(record, ("from_station", "start", "from", "From")) or getattr(task, "start_city", "")),
            "end": str(_first_record(record, ("to_station", "end", "to", "To")) or getattr(task, "target_city", "")),
            "price": price,
            "cost": price * people,
            "tickets": people,
            "transports": [],
            "FlightID" if activity_type == "airplane" else "TrainID": str(record.get("id") or record.get("FlightID") or record.get("TrainID") or ""),
        }
        direction = _first_record(record, ("direction",))
        if direction not in (None, ""):
            activity["direction"] = str(direction)
        return activity
    return {
        "type": "attraction",
        "position": name,
        "start_time": "10:00",
        "end_time": "11:00",
        "price": price,
        "cost": price * people,
        "tickets": people,
        "transports": [],
    }


def opening_feasible(record: Mapping[str, Any], start: Optional[str], end: Optional[str]) -> bool:
    if not start or not end:
        return True
    open_time = _clock(_first_record(record, ("open_time", "opentime", "start_time")), "")
    close_time = _clock(_first_record(record, ("end_time", "endtime", "close_time")), "")
    if not open_time or not close_time:
        return True
    return _minutes(open_time) <= _minutes(start) and _minutes(close_time) >= _minutes(end)


def replace_or_append(plan: Dict[str, Any], domain: str, target_name: Optional[str], activity: Mapping[str, Any]) -> bool:
    domain_key = domain_for_value(domain)
    type_set = {
        "hotel": {"accommodation"},
        "restaurant": {"breakfast", "lunch", "dinner"},
        "attraction": {"attraction"},
        "intercity": {"train", "airplane"},
    }.get(domain_key, {domain_key})
    needle = _norm(target_name)
    first_domain_match = None
    for day in plan.get("itinerary", []) or []:
        for index, existing in enumerate(day.get("activities", []) or []):
            if existing.get("type") not in type_set:
                continue
            if first_domain_match is None:
                first_domain_match = (day, index, existing)
            if needle and _norm(existing.get("position") or existing.get("name")) != needle:
                continue
            replacement = dict(activity)
            replacement["transports"] = existing.get("transports", [])
            day["activities"][index] = replacement
            return True
    if domain_key == "hotel" and first_domain_match is not None:
        day, index, existing = first_domain_match
        replacement = dict(activity)
        replacement["transports"] = existing.get("transports", [])
        day["activities"][index] = replacement
        return True
    append_activity(plan, activity)
    return False


def append_activity(plan: Dict[str, Any], activity: Mapping[str, Any], day_index: int = 0) -> None:
    itinerary = plan.setdefault("itinerary", [{"day": 1, "activities": []}])
    if not itinerary:
        itinerary.append({"day": 1, "activities": []})
    index = max(0, min(int(day_index or 0), len(itinerary) - 1))
    itinerary[index].setdefault("activities", []).append(dict(activity))


def remove_named_activity(plan: Dict[str, Any], target_name: str) -> int:
    removed = 0
    needle = _norm(target_name)
    for day in plan.get("itinerary", []) or []:
        kept = []
        for activity in day.get("activities", []) or []:
            if _norm(activity.get("position") or activity.get("name")) == needle:
                removed += 1
                continue
            kept.append(activity)
        day["activities"] = kept
    return removed


def clone_plan(context: ToolContext, label: str, source: str, intent: Optional[RepairIntent]) -> Optional[CandidatePlan]:
    incumbent = context.state.best_plan if context.state else None
    if incumbent is None:
        return None
    return CandidatePlan(
        label=label,
        plan=copy.deepcopy(incumbent.plan_json),
        source=source,
        metadata={"intent": intent.to_dict() if intent else None},
    )


def final_repair_candidates(context: ToolContext, candidates: Sequence[CandidatePlan]) -> List[CandidatePlan]:
    repaired = []
    if not candidates:
        return repaired
    from ..core.ir import LoopState
    from .base import ToolContext as RepairContext
    from .final_repair import FinalRepairTool

    for candidate in candidates:
        if candidate.metadata.get("skip_engine_final_repair"):
            repaired.append(candidate)
            continue
        temp_state = LoopState(
            task=context.task,
            candidate_pool=context.pool,
            best_plan=candidate,
            deadline=context.deadline,
        )
        repair_context = RepairContext(
            task=context.task,
            pool=context.pool,
            state=temp_state,
            env_adapter=context.env_adapter,
            deadline=context.deadline,
        )
        result = FinalRepairTool().run(repair_context)
        if result.candidates:
            fixed = result.candidates[0]
            fixed.label = candidate.label + "_final_repair"
            fixed.source = candidate.source
            fixed.metadata.update(candidate.metadata)
            repaired.append(fixed)
        else:
            repaired.append(candidate)
    return repaired


def domain_for_value(value: Any) -> str:
    text = str(value or "").strip().casefold()
    if text in {"hotel", "hotels", "accommodation", "accommodations"}:
        return "hotel"
    if text in {"restaurant", "restaurants", "meal", "meals"}:
        return "restaurant"
    if text in {"intercity", "train", "airplane", "flight"}:
        return "intercity"
    return "attraction" if text in {"attraction", "attractions", ""} else text


def _meal_from_record(record: Mapping[str, Any]) -> str:
    tags = [str(tag).casefold() for tag in _as_list(record.get("meal_tags")) + _as_list(record.get("tags"))]
    for meal in ("breakfast", "lunch", "dinner"):
        if meal in tags:
            return meal
    return "lunch"


def _contains(value: Any, target: Any) -> bool:
    haystack = _norm(value)
    needle = _norm(target)
    return bool(needle and (needle in haystack or haystack in needle))


def _strict_name_match(value: Any, target: Any) -> bool:
    haystack = _norm(value)
    needle = _norm(target)
    if not haystack or not needle:
        return False
    if haystack == needle:
        return True
    if _token_signature(value) == _token_signature(target):
        return True
    shorter = min(len(haystack), len(needle))
    longer = max(len(haystack), len(needle))
    return shorter >= 10 and (needle in haystack or haystack in needle) and (shorter / float(longer)) >= 0.85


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


def _record_get(record: Mapping[str, Any], key: str) -> Any:
    if key in record and record[key] not in (None, ""):
        return record[key]
    raw = record.get("raw")
    if isinstance(raw, Mapping):
        return raw.get(key)
    return None


def _first_record(record: Mapping[str, Any], keys: Iterable[str]) -> Any:
    for key in keys:
        value = _record_get(record, key)
        if value not in (None, ""):
            return value
    return None


def _int_value(value: Any, default: int) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return int(default)


def _clock(value: Any, default: str = "00:00") -> str:
    text = str(value or "").strip()
    if not text:
        return default
    parts = text.split(":")
    if len(parts) < 2:
        return default
    try:
        return "{:02d}:{:02d}".format(int(parts[0]), int(parts[1]))
    except (TypeError, ValueError):
        return default


def _minutes(value: str) -> int:
    try:
        hour, minute = value.split(":", 1)
        return int(hour) * 60 + int(minute)
    except Exception:
        return 0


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


__all__ = [
    "append_activity",
    "candidate_name",
    "candidate_price",
    "candidates_for_intent",
    "clone_plan",
    "domain_for_intent",
    "expand_intent_for_missing",
    "final_repair_candidates",
    "make_activity",
    "opening_feasible",
    "remove_named_activity",
    "replace_or_append",
]
