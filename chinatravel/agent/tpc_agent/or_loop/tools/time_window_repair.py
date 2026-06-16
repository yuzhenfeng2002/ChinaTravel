"""Candidate-aware time-window repair tool."""

from typing import Any, Dict, Mapping, Optional

from ..core.ir import CandidatePlan, RepairIntent, ToolName, ToolResult
from .activity_utils import (
    append_activity as _append_activity,
    candidates_for_intent,
    clone_plan,
    domain_for_intent,
    expand_intent_for_missing,
    final_repair_candidates,
    make_activity,
    opening_feasible,
    replace_or_append,
)
from .base import BaseTool, ToolContext
from .replace_entity import (
    _is_intercity_anchor,
    _minutes,
    _norm_name,
    _prune_late_optionals,
    _prune_overlaps,
    _repair_day_transports,
    _required_names,
    _sort_day,
)


class TimeWindowRepairTool(BaseTool):
    name = ToolName.TIME_WINDOW_REPAIR.value
    tool_name = ToolName.TIME_WINDOW_REPAIR.value

    def run(self, context: ToolContext, intent: Optional[RepairIntent] = None) -> ToolResult:
        window = _window_from_intent_or_task(context, intent)
        if not window:
            duration = _duration_from_intent_or_task(context, intent)
            if duration:
                return _repair_duration(context, intent, duration, self.tool_name)
        if not window:
            return ToolResult(self.tool_name, status="skipped", error="no time window")
        target = _target_name(intent, window)
        start, end = _window_bounds(window)
        if not target or not start:
            return ToolResult(self.tool_name, status="skipped", error="incomplete time window", logs={"window": window})

        moved = clone_plan(context, "time_window_move", self.tool_name, intent)
        if moved is None:
            return ToolResult(self.tool_name, status="skipped", error="no incumbent")
        if _move_activity(moved.plan, target, start, end, context=context):
            repaired = final_repair_candidates(context, [moved])
            _lock_repaired_windows(context, repaired, target, start, end, window)
            return ToolResult(
                self.tool_name,
                status="ok" if repaired else "skipped",
                plan=repaired[0].plan if repaired else None,
                candidates=repaired,
                logs={"changed": 1, "target": target, "window": window, "strategy": "move_existing", "final_repair": True},
            )

        domain = _domain_for_target(context, intent, target, window)
        filters = dict((intent.candidate_filter if intent else {}) or {})
        filters.setdefault("domain", domain)
        if target:
            filters.setdefault("required_name", target)
        repair_intent = RepairIntent(
            action=(intent.action if intent else "enforce_time_window"),
            target_type=domain,
            target_name=target,
            slot=(intent.slot if intent else None),
            candidate_filter=filters,
            constraint_delta=dict((intent.constraint_delta if intent else {}) or {}),
            tool_hint=self.tool_name,
            reason=(intent.reason if intent else "time window repair"),
            priority=int((intent.priority if intent else 1) or 1),
        )
        records = [
            record
            for record in candidates_for_intent(context.pool, repair_intent, domain=domain, limit=6)
            if opening_feasible(record, start, end or start)
        ]
        if not records:
            return ToolResult(
                self.tool_name,
                status="skipped",
                intents=[expand_intent_for_missing(repair_intent, domain, "No candidate open in requested time window.")],
                logs={"target": target, "domain": domain, "window": window, "reason": "candidate_missing_or_closed"},
            )

        candidates = []
        templates = []
        for index, record in enumerate(records):
            candidate = clone_plan(context, "time_window_replace_{}".format(index + 1), self.tool_name, intent)
            if candidate is None:
                continue
            activity = make_activity(record, domain, context.task, slot=(intent.slot if intent else None))
            if domain == "restaurant":
                activity["type"] = _meal_for_start(start)
            activity["start_time"] = start
            activity["end_time"] = end or start
            replace_or_append(candidate.plan, domain, target, activity)
            templates.append(dict(activity))
            candidate.metadata.update({"candidate": dict(record), "domain": domain, "window": window})
            candidates.append(candidate)
        repaired = final_repair_candidates(context, candidates)
        _lock_repaired_windows(context, repaired, target, start, end, window, templates)
        return ToolResult(
            self.tool_name,
            status="ok" if repaired else "skipped",
            plan=repaired[0].plan if repaired else None,
            candidates=repaired,
            logs={"changed": len(repaired), "target": target, "domain": domain, "window": window, "strategy": "replace", "final_repair": True},
        )


def _repair_duration(context: ToolContext, intent: Optional[RepairIntent], duration: Mapping[str, Any], tool_name: str) -> ToolResult:
    target = _target_name(intent, duration)
    required_minutes = _duration_minutes(duration)
    if not target or required_minutes <= 0:
        return ToolResult(tool_name, status="skipped", error="incomplete duration", logs={"duration": dict(duration)})

    moved = clone_plan(context, "duration_extend", tool_name, intent)
    if moved is None:
        return ToolResult(tool_name, status="skipped", error="no incumbent")
    if _extend_activity_duration(moved.plan, target, required_minutes, context=context):
        repaired = final_repair_candidates(context, [moved])
        _lock_repaired_duration(context, repaired, target, required_minutes, duration)
        return ToolResult(
            tool_name,
            status="ok" if repaired else "skipped",
            plan=repaired[0].plan if repaired else None,
            candidates=repaired,
            logs={"changed": 1, "target": target, "duration": dict(duration), "strategy": "extend_existing", "final_repair": True},
        )

    domain = _domain_for_target(context, intent, target, duration)
    filters = dict((intent.candidate_filter if intent else {}) or {})
    filters.setdefault("domain", domain)
    filters.setdefault("required_name", target)
    repair_intent = RepairIntent(
        action=(intent.action if intent else "enforce_time_window"),
        target_type=domain,
        target_name=target,
        slot=(intent.slot if intent else None),
        candidate_filter=filters,
        constraint_delta=dict((intent.constraint_delta if intent else {}) or {}),
        tool_hint=tool_name,
        reason=(intent.reason if intent else "duration repair"),
        priority=int((intent.priority if intent else 1) or 1),
    )
    records = candidates_for_intent(context.pool, repair_intent, domain=domain, limit=6)
    if not records:
        return ToolResult(
            tool_name,
            status="skipped",
            intents=[expand_intent_for_missing(repair_intent, domain, "No candidate found for duration target.")],
            logs={"target": target, "domain": domain, "duration": dict(duration), "reason": "candidate_missing"},
        )

    candidates = []
    for index, record in enumerate(records):
        candidate = clone_plan(context, "duration_insert_{}".format(index + 1), tool_name, intent)
        if candidate is None:
            continue
        activity = make_activity(record, domain, context.task, slot=(intent.slot if intent else None))
        if domain == "restaurant":
            activity["type"] = _meal_for_start(activity.get("start_time") or "12:00")
        activity["end_time"] = _shift_clock(activity.get("start_time") or "10:00", required_minutes)
        replace_or_append(candidate.plan, domain, target, activity)
        candidate.metadata.update({"candidate": dict(record), "domain": domain, "duration": dict(duration)})
        candidates.append(candidate)
    repaired = final_repair_candidates(context, candidates)
    _lock_repaired_duration(context, repaired, target, required_minutes, duration)
    return ToolResult(
        tool_name,
        status="ok" if repaired else "skipped",
        plan=repaired[0].plan if repaired else None,
        candidates=repaired,
        logs={"changed": len(repaired), "target": target, "domain": domain, "duration": dict(duration), "strategy": "insert_or_replace", "final_repair": True},
    )


def _duration_from_intent_or_task(context: ToolContext, intent: Optional[RepairIntent]) -> Dict[str, Any]:
    delta = dict((intent.constraint_delta if intent else {}) or {})
    durations = delta.get("visit_durations") or delta.get("durations")
    if isinstance(durations, list) and durations:
        return dict(durations[0])
    if isinstance(durations, Mapping):
        return dict(durations)
    target = _target_name(intent, {})
    for constraint in context.task.constraints or []:
        if constraint.kind != "visit_duration" or not isinstance(constraint.value, Mapping):
            continue
        value = dict(constraint.value)
        if not target or _same_name(target, value.get("poi") or value.get("target") or value.get("name")):
            return value
    return {}


def _duration_minutes(duration: Mapping[str, Any]) -> int:
    raw = duration.get("minutes") or duration.get("duration") or duration.get("min_minutes")
    try:
        return int(round(float(raw)))
    except (TypeError, ValueError):
        return 0


def _extend_activity_duration(plan: Dict[str, Any], target: str, required_minutes: int, context: Optional[ToolContext] = None) -> bool:
    for day in plan.get("itinerary", []) or []:
        for activity in day.get("activities", []) or []:
            if not _same_name(activity.get("position"), target):
                continue
            if activity.get("type") not in {"attraction", "breakfast", "lunch", "dinner"}:
                continue
            start = activity.get("start_time") or "10:00"
            current_end = _minutes(activity.get("end_time"))
            desired_end = _minutes(start) + required_minutes
            if current_end < desired_end:
                activity["end_time"] = _shift_clock(start, required_minutes)
            if context is not None:
                _prune_overlaps(day, activity)
                _prune_late_optionals(day, activity, _required_names(context.task, extra={target}))
                _sort_day(day)
                _repair_day_transports(context, day)
                _prune_unreachable_neighbors(context, day, activity, _required_names(context.task, extra={target}))
                _sort_day(day)
                _repair_day_transports(context, day)
            return True
    return False


def _lock_repaired_duration(context: ToolContext, candidates, target: str, required_minutes: int, duration: Mapping[str, Any]) -> None:
    for candidate in candidates or []:
        _extend_activity_duration(candidate.plan, target, required_minutes, context=context)
        candidate.metadata.setdefault("locked_durations", []).append(dict(duration))


def _window_from_intent_or_task(context: ToolContext, intent: Optional[RepairIntent]) -> Dict[str, Any]:
    delta = dict((intent.constraint_delta if intent else {}) or {})
    for key in ("visit_time_windows", "time_windows"):
        windows = delta.get(key)
        if isinstance(windows, list) and windows:
            return dict(windows[0])
        if isinstance(windows, Mapping):
            return dict(windows)
    target = _target_name(intent, {})
    for constraint in context.task.constraints or []:
        if constraint.kind != "visit_time_window" or not isinstance(constraint.value, Mapping):
            continue
        value = dict(constraint.value)
        if not target or _same_name(target, value.get("poi") or value.get("target") or value.get("name")):
            return value
    return {}


def _target_name(intent: Optional[RepairIntent], window: Mapping[str, Any]) -> str:
    return str(
        (intent.target_name if intent else None)
        or window.get("poi")
        or window.get("target")
        or window.get("name")
        or ""
    ).strip()


def _window_bounds(window: Mapping[str, Any]) -> tuple[str, str]:
    if window.get("start") and window.get("end"):
        return str(window["start"]), str(window["end"])
    if window.get("start") and not window.get("end"):
        event_time = str(window["start"])
        return _shift_clock(event_time, -60), event_time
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


def _move_activity(plan: Dict[str, Any], target: str, start: str, end: str, context: Optional[ToolContext] = None) -> bool:
    for day in plan.get("itinerary", []) or []:
        for activity in day.get("activities", []) or []:
            if not _same_name(activity.get("position"), target):
                continue
            if activity.get("type") not in {"attraction", "breakfast", "lunch", "dinner"}:
                continue
            if activity.get("type") in {"breakfast", "lunch", "dinner"}:
                activity["type"] = _meal_for_start(start)
            activity["start_time"] = start
            activity["end_time"] = end or start
            if context is not None:
                _prune_overlaps(day, activity)
                _prune_late_optionals(day, activity, _required_names(context.task, extra={target}))
                _sort_day(day)
                _repair_day_transports(context, day)
                _prune_unreachable_neighbors(context, day, activity, _required_names(context.task, extra={target}))
                _sort_day(day)
                _repair_day_transports(context, day)
            return True
    return False


def _lock_repaired_windows(context: ToolContext, candidates, target: str, start: str, end: str, window: Mapping[str, Any], templates=None) -> None:
    templates = list(templates or [])
    for index, candidate in enumerate(candidates or []):
        if not _move_activity(candidate.plan, target, start, end, context=context):
            template = dict(templates[index] if index < len(templates) else {})
            if template:
                template["start_time"] = start
                template["end_time"] = end
                _append_activity(candidate.plan, template)
                _move_activity(candidate.plan, target, start, end, context=context)
        candidate.metadata.setdefault("locked_time_windows", []).append(dict(window))


def _domain_from_window(window: Mapping[str, Any]) -> str:
    text = str(window.get("target_type") or window.get("type") or "").casefold()
    if text in {"restaurant", "breakfast", "lunch", "dinner"}:
        return "restaurant"
    return "attraction"


def _domain_for_target(context: ToolContext, intent: Optional[RepairIntent], target: str, window: Mapping[str, Any]) -> str:
    domain = domain_for_intent(intent, default=_domain_from_window(window))
    if domain not in {"attraction", "restaurant", "hotel", "intercity"}:
        domain = _domain_from_window(window)
    if target and domain == "attraction":
        inferred = _domain_from_pool(context, target)
        if inferred:
            return inferred
    return domain


def _domain_from_pool(context: ToolContext, target: str) -> str:
    for domain in ("restaurant", "attraction", "hotel"):
        for record in context.pool.records_for_domain(domain):
            if _same_name(record.get("name") or record.get("position"), target):
                return domain
    return ""


def _same_name(left: Any, right: Any) -> bool:
    l_norm = "".join(ch for ch in str(left or "").casefold() if ch.isalnum())
    r_norm = "".join(ch for ch in str(right or "").casefold() if ch.isalnum())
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


def _meal_for_start(start: str) -> str:
    minute = _minutes(start)
    if minute < 10 * 60:
        return "breakfast"
    if minute < 16 * 60:
        return "lunch"
    return "dinner"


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


__all__ = ["TimeWindowRepairTool"]
