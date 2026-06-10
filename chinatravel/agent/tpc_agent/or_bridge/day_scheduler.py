"""Anchor-based day repairs for hard time-window constraints."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .entity_resolver import EntityResolver, ResolvedEntity
from .ir import CandidatePool, ConstraintKind, Operator, TaskIR
from .plan_builder import add_minutes, parse_time
from .utils import clean_text, normalize_token


@dataclass
class TimeWindowTarget:
    requested_name: str
    matched_name: str
    entity_type: str
    earliest_start: str
    latest_end: str
    window_type: str
    resolution: Optional[ResolvedEntity] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "requested_name": self.requested_name,
            "matched_name": self.matched_name,
            "entity_type": self.entity_type,
            "earliest_start": self.earliest_start,
            "latest_end": self.latest_end,
            "window_type": self.window_type,
            "resolution": self.resolution.to_dict() if self.resolution else None,
        }


class DayScheduleRepair:
    def repair_time_windows(
        self,
        plan: Mapping[str, Any],
        task: TaskIR,
        pool: CandidatePool,
        env_adapter: Any,
        deadline: Optional[float],
        query: Optional[Mapping[str, Any]] = None,
        lang: str = "en",
        max_candidates: int = 4,
    ) -> List[Any]:
        targets = self._targets(task, pool)
        if not targets:
            return []

        from .refinement import _repair_evaluate_candidate

        results = []
        seen = set()
        attempts = []
        for target in targets:
            if _expired(deadline) or len(results) >= max_candidates:
                break
            variants = self._variants_for_target(plan, task, pool, target)
            attempts.extend(detail for _, _, detail in variants)
            if not variants:
                attempts.append({"target": target.to_dict(), "infeasible_reason": "target_unresolved_or_no_activity_candidate"})
                continue
            for operator, neighbor, detail in variants:
                if _expired(deadline) or len(results) >= max_candidates:
                    break
                _clear_transports(neighbor)
                fingerprint = _fingerprint(neighbor)
                if fingerprint in seen:
                    continue
                seen.add(fingerprint)
                candidate = _repair_evaluate_candidate(
                    query or (task.raw_query or {}),
                    task,
                    pool,
                    neighbor,
                    env_adapter,
                    lang,
                    "day_schedule_{}_{}".format(operator, len(results)),
                    "day_schedule_repair",
                    {
                        "operator": operator,
                        "time_window_targets": [item.to_dict() for item in targets],
                        "anchor_schedule_attempts": attempts[-8:],
                        "detail": detail,
                    },
                )
                if candidate is not None:
                    results.append(candidate)
        return sorted(results, key=lambda item: tuple(item.score or ()), reverse=True)[:max_candidates]

    def _targets(self, task: TaskIR, pool: CandidatePool) -> List[TimeWindowTarget]:
        resolver = EntityResolver(task, pool)
        targets: List[TimeWindowTarget] = []
        for constraint in task.constraints:
            if constraint.kind != ConstraintKind.VISIT_TIME_WINDOW.value or not isinstance(constraint.value, Mapping):
                continue
            raw = dict(constraint.value)
            requested = clean_text(raw.get("poi") or raw.get("name") or raw.get("target"))
            if not requested:
                continue
            resolution = resolver.resolve_attraction_name(requested)
            entity_type = "attraction"
            if resolution.match_type == "unresolved":
                restaurant_resolution = resolver.resolve_restaurant_name(requested)
                if restaurant_resolution.match_type != "unresolved":
                    resolution = restaurant_resolution
                    entity_type = "restaurant"
            start, end = _window_bounds(raw)
            targets.append(
                TimeWindowTarget(
                    requested_name=requested,
                    matched_name=resolution.matched_name or requested,
                    entity_type=entity_type,
                    earliest_start=start,
                    latest_end=end,
                    window_type=_window_type(raw),
                    resolution=resolution,
                )
            )
        return targets

    def _variants_for_target(
        self,
        plan: Mapping[str, Any],
        task: TaskIR,
        pool: CandidatePool,
        target: TimeWindowTarget,
    ) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
        if target.resolution and target.resolution.match_type == "unresolved":
            return []
        result: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
        base = copy.deepcopy(dict(plan))
        ref = _find_activity_ref(base, target.matched_name) or _find_activity_ref(base, target.requested_name)
        inserted = False
        if ref is None:
            inserted = self._insert_or_replace_anchor(base, task, pool, target)
            ref = _find_activity_ref(base, target.matched_name)
        if ref is None:
            return []
        day_index, activity_index, activity = ref
        candidate = None
        if target.entity_type == "attraction":
            candidate = _candidate_by_name(pool.attraction_options, target.matched_name)
        elif target.entity_type == "restaurant":
            candidate = _candidate_by_name(pool.restaurant_options, target.matched_name)
        anchored = copy.deepcopy(activity)
        anchor_time = _anchored_times(anchored, candidate, target)
        if not anchor_time:
            result.append(
                (
                    "time_window_infeasible_opening",
                    dict(plan),
                    {
                        "target": target.to_dict(),
                        "infeasible_reason": "no_feasible_opening_hour_intersection",
                    },
                )
            )
            return result
        anchored["start_time"], anchored["end_time"] = anchor_time
        anchored["transports"] = []
        base["itinerary"][day_index]["activities"][activity_index] = anchored
        dropped = _reschedule_day(base, task, pool, day_index, activity_index)
        result.append(
            (
                "anchor_reschedule",
                base,
                {
                    "target": target.to_dict(),
                    "inserted": inserted,
                    "dropped_soft_activities": dropped,
                },
            )
        )
        return result

    def _insert_or_replace_anchor(
        self,
        plan: Dict[str, Any],
        task: TaskIR,
        pool: CandidatePool,
        target: TimeWindowTarget,
    ) -> bool:
        record = None
        if target.entity_type == "restaurant":
            record = target.resolution.candidate_object if target.resolution else _candidate_by_name(pool.restaurant_options, target.matched_name)
            if not record:
                return False
            activity = _restaurant_activity(record, task, target)
            activity_types = {"breakfast", "lunch", "dinner"}
        else:
            record = target.resolution.candidate_object if target.resolution else _candidate_by_name(pool.attraction_options, target.matched_name)
            if not record:
                return False
            activity = _attraction_activity(record, task, target)
            activity_types = {"attraction"}

        day_index, activity_index = _best_soft_slot(plan, task, activity_types)
        if day_index is not None and activity_index is not None:
            plan["itinerary"][day_index]["activities"][activity_index] = activity
            return True
        itinerary = plan.setdefault("itinerary", [])
        if not itinerary:
            itinerary.append({"day": 1, "activities": []})
        itinerary[0].setdefault("activities", []).append(activity)
        return True


def _anchored_times(
    activity: Mapping[str, Any],
    candidate: Optional[Mapping[str, Any]],
    target: TimeWindowTarget,
) -> Optional[Tuple[str, str]]:
    duration = max(30, parse_time(activity.get("end_time")) - parse_time(activity.get("start_time")))
    if duration <= 30:
        duration = 60
    earliest = parse_time(target.earliest_start or "00:00")
    latest = parse_time(target.latest_end or "23:59")
    open_start, open_end = _opening_bounds(candidate)
    earliest = max(earliest, open_start)
    latest = min(latest, open_end)
    if target.window_type == "arrive_no_later" and target.latest_end:
        start = min(parse_time(activity.get("start_time") or "09:00"), latest)
        start = max(start, earliest)
    elif target.window_type == "leave_no_earlier" and target.earliest_start:
        start = max(parse_time(activity.get("start_time") or "09:00"), earliest)
    else:
        start = earliest
    if target.latest_end and start + duration > latest:
        start = latest - duration
    if start < earliest or start + duration > latest:
        return None
    return _clock(start), _clock(start + duration)


def _reschedule_day(plan: Dict[str, Any], task: TaskIR, pool: CandidatePool, day_index: int, anchor_index: int) -> List[dict]:
    activities = plan["itinerary"][day_index].setdefault("activities", [])
    if not (0 <= anchor_index < len(activities)):
        return []
    required_names = _required_position_tokens(task, pool)
    anchor = activities[anchor_index]
    anchor_start = parse_time(anchor.get("start_time"))
    anchor_end = parse_time(anchor.get("end_time"))
    dropped: List[dict] = []

    keep_before = []
    cursor = anchor_start - 15
    for index in range(anchor_index - 1, -1, -1):
        activity = copy.deepcopy(activities[index])
        if activity.get("type") in {"train", "airplane"}:
            keep_before.append(activity)
            cursor = min(cursor, parse_time(activity.get("start_time")) - 15)
            continue
        duration = max(30, parse_time(activity.get("end_time")) - parse_time(activity.get("start_time")))
        end = cursor
        start = end - duration
        start, end = _clamp_activity_window(activity, start, end)
        if start < 6 * 60 and _soft_activity(activity, required_names):
            dropped.append({"name": activity.get("position"), "reason": "before_anchor_no_room"})
            continue
        activity["start_time"] = _clock(start)
        activity["end_time"] = _clock(end)
        activity["transports"] = []
        keep_before.append(activity)
        cursor = start - 15
    keep_before.reverse()

    keep_after = []
    cursor = anchor_end + 15
    for activity in [copy.deepcopy(item) for item in activities[anchor_index + 1:]]:
        if activity.get("type") in {"train", "airplane"}:
            if cursor > parse_time(activity.get("start_time")) and _soft_activity(activity, required_names):
                dropped.append({"name": activity.get("start") or activity.get("position"), "reason": "return_intercity_conflict"})
            keep_after.append(activity)
            cursor = parse_time(activity.get("end_time")) + 15
            continue
        duration = max(30, parse_time(activity.get("end_time")) - parse_time(activity.get("start_time")))
        start = cursor
        end = start + duration
        start, end = _clamp_activity_window(activity, start, end)
        if end > 23 * 60 + 30 and _soft_activity(activity, required_names):
            dropped.append({"name": activity.get("position"), "reason": "after_anchor_no_room"})
            continue
        activity["start_time"] = _clock(start)
        activity["end_time"] = _clock(end)
        activity["transports"] = []
        keep_after.append(activity)
        cursor = end + 15

    anchor["transports"] = []
    activities[:] = keep_before + [anchor] + keep_after
    return dropped


def _clamp_activity_window(activity: Mapping[str, Any], start: int, end: int) -> Tuple[int, int]:
    activity_type = clean_text(activity.get("type"))
    duration = max(30, end - start)
    bounds = {
        "breakfast": (6 * 60, 9 * 60),
        "lunch": (11 * 60, 14 * 60),
        "dinner": (17 * 60, 20 * 60),
        "accommodation": (20 * 60, 24 * 60 - 1),
    }.get(activity_type)
    if bounds:
        low, high = bounds
        start = max(start, low)
        if start + duration > high:
            start = high - duration
        start = max(start, low)
        end = start + duration
    return start, end


def _window_bounds(value: Mapping[str, Any]) -> Tuple[str, str]:
    start = clean_text(value.get("start") or value.get("begin") or value.get("from") or value.get("earliest"))
    end = clean_text(value.get("end") or value.get("until") or value.get("latest"))
    if not start and isinstance(value.get("arrive"), Mapping):
        end = clean_text(value["arrive"].get("time"))
    if not end and isinstance(value.get("leave"), Mapping):
        start = clean_text(value["leave"].get("time"))
    return start, end


def _window_type(value: Mapping[str, Any]) -> str:
    if isinstance(value.get("arrive"), Mapping):
        return "arrive_no_later"
    if isinstance(value.get("leave"), Mapping):
        return "leave_no_earlier"
    return "visit_between"


def _opening_bounds(candidate: Optional[Mapping[str, Any]]) -> Tuple[int, int]:
    if not candidate:
        return 0, 23 * 60 + 59
    open_time = clean_text(_candidate_get(candidate, "open_time", "opentime"))
    close_time = clean_text(_candidate_get(candidate, "end_time", "endtime", "close_time"))
    if not open_time or not close_time:
        return 0, 23 * 60 + 59
    start = parse_time(open_time)
    end = parse_time(close_time)
    if end <= start:
        end += 24 * 60
    return start, end


def _find_activity_ref(plan: Mapping[str, Any], name: Any) -> Optional[Tuple[int, int, Dict[str, Any]]]:
    target = normalize_token(name)
    for day_index, day in enumerate(plan.get("itinerary", []) or []):
        if not isinstance(day, Mapping):
            continue
        for activity_index, activity in enumerate(day.get("activities", []) or []):
            if isinstance(activity, dict) and normalize_token(activity.get("position")) == target:
                return day_index, activity_index, activity
    return None


def _best_soft_slot(plan: Mapping[str, Any], task: TaskIR, activity_types: set) -> Tuple[Optional[int], Optional[int]]:
    required = _required_position_tokens(task)
    for day_index, day in enumerate(plan.get("itinerary", []) or []):
        if not isinstance(day, Mapping):
            continue
        for activity_index, activity in enumerate(day.get("activities", []) or []):
            if not isinstance(activity, dict):
                continue
            if activity.get("type") not in activity_types:
                continue
            if _soft_activity(activity, required):
                return day_index, activity_index
    return None, None


def _required_position_tokens(task: TaskIR, pool: Optional[CandidatePool] = None) -> set:
    values = []
    for constraint in task.constraints:
        if constraint.kind in {
            ConstraintKind.ATTRACTION_NAME.value,
            ConstraintKind.RESTAURANT_NAME.value,
            ConstraintKind.HOTEL_NAME.value,
        } and constraint.operator != Operator.FORBID_ANY.value:
            values.extend(_flatten(constraint.value))
    tokens = {normalize_token(item) for item in values if clean_text(item)}
    if pool is not None:
        try:
            resolved = EntityResolver(task, pool).resolve_many_required(task)
            for items in resolved.values():
                for entity in items:
                    if entity.matched_name:
                        tokens.add(normalize_token(entity.matched_name))
        except Exception:
            pass
    return tokens


def _soft_activity(activity: Mapping[str, Any], required_tokens: set) -> bool:
    if activity.get("type") in {"train", "airplane"}:
        return False
    name = normalize_token(activity.get("position"))
    return not name or name not in required_tokens


def _attraction_activity(candidate: Mapping[str, Any], task: TaskIR, target: TimeWindowTarget) -> Dict[str, Any]:
    price = _candidate_price(candidate)
    people = max(1, int(task.people_number or 1))
    start = target.earliest_start or _candidate_get(candidate, "open_time", "opentime") or "09:30"
    return {
        "type": "attraction",
        "position": _candidate_name(candidate),
        "start_time": start,
        "end_time": add_minutes(start, 60),
        "price": price,
        "cost": price * people,
        "tickets": people,
        "transports": [],
    }


def _restaurant_activity(candidate: Mapping[str, Any], task: TaskIR, target: TimeWindowTarget) -> Dict[str, Any]:
    start = target.earliest_start or "12:00"
    minute = parse_time(start)
    if minute < 10 * 60:
        meal = "breakfast"
        end = "08:15"
    elif minute >= 16 * 60:
        meal = "dinner"
        end = "19:00"
    else:
        meal = "lunch"
        end = "13:00"
    price = _candidate_price(candidate)
    people = max(1, int(task.people_number or 1))
    return {
        "type": meal,
        "position": _candidate_name(candidate),
        "start_time": start,
        "end_time": target.latest_end or end,
        "price": price,
        "cost": price * people,
        "tickets": people,
        "transports": [],
    }


def _candidate_by_name(records: Sequence[Mapping[str, Any]], name: Any) -> Optional[Mapping[str, Any]]:
    target = normalize_token(name)
    for record in records:
        if normalize_token(_candidate_name(record)) == target:
            return record
    return None


def _candidate_name(record: Mapping[str, Any]) -> str:
    return clean_text(_candidate_get(record, "name", "position"))


def _candidate_get(record: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if record.get(key) not in (None, ""):
            return record.get(key)
    raw = record.get("raw")
    if isinstance(raw, Mapping):
        for key in keys:
            if raw.get(key) not in (None, ""):
                return raw.get(key)
    return ""


def _candidate_price(record: Mapping[str, Any]) -> float:
    try:
        return float(_candidate_get(record, "price", "Price", "cost", "Cost", "avg_price") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _flatten(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, Mapping):
        return [value]
    if isinstance(value, (list, tuple, set)):
        result = []
        for item in value:
            result.extend(_flatten(item))
        return result
    return [value]


def _clear_transports(plan: Dict[str, Any]) -> None:
    for day in plan.get("itinerary", []) or []:
        if not isinstance(day, Mapping):
            continue
        for activity in day.get("activities", []) or []:
            if isinstance(activity, dict) and activity.get("type") not in {"train", "airplane"}:
                activity["transports"] = []


def _clock(minutes: int) -> str:
    minutes = max(0, int(minutes)) % (24 * 60)
    return "{:02d}:{:02d}".format(minutes // 60, minutes % 60)


def _fingerprint(plan: Mapping[str, Any]) -> str:
    import json

    try:
        return json.dumps(plan, ensure_ascii=False, sort_keys=True)
    except Exception:
        return repr(plan)


def _expired(deadline: Optional[float]) -> bool:
    return deadline is not None and time.time() >= deadline
