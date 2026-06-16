"""Candidate-aware activity insertion/removal tools."""

from collections import Counter
from typing import Any, Mapping, Optional

from ..core.ir import CandidatePlan, RepairIntent, ToolName, ToolResult
from .activity_utils import (
    append_activity,
    candidate_name,
    candidates_for_intent,
    clone_plan,
    domain_for_intent,
    expand_intent_for_missing,
    final_repair_candidates,
    make_activity,
    remove_named_activity,
)
from .base import BaseTool, ToolContext


class AddActivityTool(BaseTool):
    name = ToolName.ADD_ACTIVITY.value
    tool_name = ToolName.ADD_ACTIVITY.value

    def run(self, context: ToolContext, intent: Optional[RepairIntent] = None) -> ToolResult:
        incumbent = context.state.best_plan if context.state else None
        if incumbent is None:
            return ToolResult(self.tool_name, status="skipped", error="no incumbent")
        domain = domain_for_intent(intent, default="attraction")
        if domain not in {"attraction", "restaurant"}:
            domain = "attraction"
        records = candidates_for_intent(context.pool, intent, domain=domain, limit=6)
        if not records:
            return ToolResult(
                self.tool_name,
                status="skipped",
                intents=[expand_intent_for_missing(intent, domain, "Activity candidate missing from pool.")],
                logs={"domain": domain, "generated": 0, "reason": "candidate_missing"},
            )

        candidates = []
        if _is_property_requirement(intent, domain):
            candidates.extend(_replacement_candidates(context, incumbent, records, domain, intent))
        for index, record in enumerate(records):
            candidate = clone_plan(context, "add_activity_{}".format(index + 1), self.tool_name, intent)
            if candidate is None:
                continue
            append_activity(candidate.plan, make_activity(record, domain, context.task, slot=(intent.slot if intent else None)))
            candidate.metadata.update({"candidate": dict(record), "domain": domain})
            candidates.append(candidate)
        repaired = final_repair_candidates(context, candidates)
        return ToolResult(
            self.tool_name,
            status="ok" if repaired else "skipped",
            plan=repaired[0].plan if repaired else None,
            candidates=repaired,
            logs={"domain": domain, "generated": len(repaired), "final_repair": True},
        )


def _is_property_requirement(intent: Optional[RepairIntent], domain: str) -> bool:
    delta = dict((intent.constraint_delta if intent else {}) or {})
    filters = dict((intent.candidate_filter if intent else {}) or {})
    if domain in {"attraction", "restaurant"} and filters.get("type_or_cuisine"):
        return True
    if domain == "attraction" and delta.get("required_attraction_types"):
        return True
    if domain == "restaurant" and delta.get("required_restaurant_cuisines"):
        return True
    return False


def _replacement_candidates(context: ToolContext, incumbent: CandidatePlan, records, domain: str, intent: Optional[RepairIntent]):
    candidates = []
    slots = _replaceable_slots(context, incumbent.plan_json, domain)
    if not slots:
        return candidates
    sequence = 1
    for record in records:
        for day_index, activity_index, existing in slots[:3]:
            candidate = clone_plan(context, "add_activity_replace_{}".format(sequence), AddActivityTool.tool_name, intent)
            sequence += 1
            if candidate is None:
                continue
            replacement = make_activity(record, domain, context.task, slot=_slot_from_existing(existing, intent))
            replacement["start_time"] = existing.get("start_time", replacement.get("start_time"))
            replacement["end_time"] = existing.get("end_time", replacement.get("end_time"))
            replacement["transports"] = existing.get("transports", [])
            candidate.plan["itinerary"][day_index]["activities"][activity_index] = replacement
            candidate.metadata.update(
                {
                    "candidate": dict(record),
                    "domain": domain,
                    "replaced_activity": existing.get("position"),
                    "replacement_mode": "property_slot",
                }
            )
            candidates.append(candidate)
            if len(candidates) >= 6:
                return candidates
    return candidates


def _replaceable_slots(context: ToolContext, plan: Mapping[str, Any], domain: str):
    allowed = {"attraction": {"attraction"}, "restaurant": {"breakfast", "lunch", "dinner"}}.get(domain, set())
    if not allowed:
        return []
    required_names = _required_names(context.task)
    required_properties = {_norm_prop(value) for value in _required_properties(context.task, domain)}
    property_counts = Counter()
    activities = []
    for day_index, day in enumerate(plan.get("itinerary", []) or []):
        for activity_index, activity in enumerate(day.get("activities", []) or []):
            if activity.get("type") not in allowed:
                continue
            prop = _activity_property(context, domain, activity)
            property_counts[_norm_prop(prop)] += 1
            activities.append((day_index, activity_index, activity, prop))

    slots = []
    for day_index, activity_index, activity, prop in activities:
        name = activity.get("position") or activity.get("name")
        if _norm_name(name) in required_names:
            continue
        prop_norm = _norm_prop(prop)
        if prop_norm in required_properties and property_counts[prop_norm] <= 1:
            continue
        slots.append((day_index, activity_index, activity))
    return slots


def _required_properties(task: Any, domain: str):
    kind = "attraction_type" if domain == "attraction" else "restaurant_cuisine"
    values = []
    for constraint in getattr(task, "constraints", []) or []:
        if getattr(constraint, "kind", "") != kind:
            continue
        if "forbid" in str(getattr(constraint, "operator", "") or ""):
            continue
        values.extend(_as_list(getattr(constraint, "value", None)))
    return values


def _activity_property(context: ToolContext, domain: str, activity: Mapping[str, Any]) -> str:
    name = activity.get("position") or activity.get("name")
    for record in context.pool.records_for_domain(domain):
        if _same_name(candidate_name(record), name):
            for key in _property_keys(domain):
                value = _record_get(record, key)
                if value not in (None, ""):
                    return str(value)
    return ""


def _property_keys(domain: str):
    if domain == "restaurant":
        return ("cuisine", "type", "restaurant_type")
    return ("type", "category", "attraction_type")


def _slot_from_existing(existing: Mapping[str, Any], intent: Optional[RepairIntent]) -> Optional[str]:
    activity_type = existing.get("type")
    if activity_type in {"breakfast", "lunch", "dinner"}:
        return activity_type
    return intent.slot if intent else None


def _required_names(task: Any) -> set[str]:
    names = set()
    for constraint in getattr(task, "constraints", []) or []:
        if "forbid" in str(getattr(constraint, "operator", "") or ""):
            continue
        kind = str(getattr(constraint, "kind", "") or "")
        value = getattr(constraint, "value", None)
        if "name" in kind:
            names.update(_norm_name(item) for item in _as_list(value))
        if kind == "visit_time_window" and isinstance(value, Mapping):
            names.add(_norm_name(value.get("poi") or value.get("target") or value.get("name")))
    return {name for name in names if name}


def _record_get(record: Mapping[str, Any], key: str) -> Any:
    if key in record and record[key] not in (None, ""):
        return record[key]
    raw = record.get("raw")
    if isinstance(raw, Mapping):
        return raw.get(key)
    return None


def _same_name(left: Any, right: Any) -> bool:
    left_norm = _norm_name(left)
    right_norm = _norm_name(right)
    if not left_norm or not right_norm:
        return False
    if left_norm == right_norm:
        return True
    shorter = min(len(left_norm), len(right_norm))
    longer = max(len(left_norm), len(right_norm))
    return shorter >= 10 and (left_norm in right_norm or right_norm in left_norm) and (shorter / float(longer)) >= 0.85


def _norm_name(value: Any) -> str:
    return "".join(ch for ch in str(value or "").casefold() if ch.isalnum())


def _norm_prop(value: Any) -> str:
    return " ".join(str(value or "").casefold().replace("/", " ").split())


def _as_list(value: Any):
    if value in (None, ""):
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, set):
        return list(value)
    return [value]


class RemoveActivityTool(BaseTool):
    name = ToolName.REMOVE_ACTIVITY.value
    tool_name = ToolName.REMOVE_ACTIVITY.value

    def run(self, context: ToolContext, intent: Optional[RepairIntent] = None) -> ToolResult:
        candidate = clone_plan(context, "remove_activity_variant", self.tool_name, intent)
        if candidate is None:
            return ToolResult(self.tool_name, status="skipped", error="no incumbent")
        removed = 0
        if intent and intent.target_name:
            removed = remove_named_activity(candidate.plan, intent.target_name)
        if not removed:
            return ToolResult(self.tool_name, status="skipped", candidates=[], logs={"removed": 0, "reason": "target_not_found"})
        repaired = final_repair_candidates(context, [candidate])
        return ToolResult(
            self.tool_name,
            status="ok" if repaired else "skipped",
            plan=repaired[0].plan if repaired else None,
            candidates=repaired,
            logs={"removed": removed, "final_repair": True, "intent": intent.to_dict() if intent else None},
        )


class AddRemoveActivityTool(BaseTool):
    name = ToolName.ADD_REMOVE_ACTIVITY.value
    tool_name = ToolName.ADD_REMOVE_ACTIVITY.value

    def run(self, context: ToolContext, intent: Optional[RepairIntent] = None) -> ToolResult:
        if intent and str(intent.action).startswith("remove_"):
            return RemoveActivityTool().run(context, intent)
        return AddActivityTool().run(context, intent)


__all__ = ["AddActivityTool", "AddRemoveActivityTool", "RemoveActivityTool"]
