"""Final repair tool."""

import copy
import math
import os
import re
from typing import Any, Dict, List, Mapping, Optional

from ..core.ir import CandidatePlan, RepairIntent, ToolName, ToolResult
from ..planning.plan_builder import normalize_plan
from .activity_utils import make_activity
from .base import BaseTool, ToolContext
from .replace_entity import _activity_location, _canonicalize_innercity_segments, _goto, _minutes, _norm_name, _raw_goto, _repair_day_transports, _required_names, _route_has_unrealistic_walk, _same_name, _sort_day


class FinalRepairTool(BaseTool):
    name = ToolName.FINAL_REPAIR.value
    tool_name = ToolName.FINAL_REPAIR.value

    def run(self, context: ToolContext, intent: Optional[RepairIntent] = None) -> ToolResult:
        incumbent = context.state.best_plan if context.state else None
        plan = incumbent.plan_json if incumbent else None
        if plan is None:
            return ToolResult(self.tool_name, status="skipped", error="no incumbent")
        repaired_plan = None
        logs = {"intent": intent.to_dict() if intent else None}
        cleanup_context = _context_with_task(context, copy.deepcopy(context.task))
        try:
            from ...or_bridge.repair import RepairEngine

            legacy_adapter = getattr(context.env_adapter, "legacy", context.env_adapter)
            report = RepairEngine(env_adapter=legacy_adapter, lang=getattr(context.env_adapter, "lang", "en")).repair(
                plan,
                context.task,
                context.pool,
                max_rounds=3,
            )
            repaired_plan = report.metadata.get("plan_json") if report.metadata else None
            logs["legacy_repair"] = report.to_dict() if hasattr(report, "to_dict") else {}
        except Exception as exc:
            logs["legacy_error"] = "{}: {}".format(type(exc).__name__, exc)
        if not isinstance(repaired_plan, dict):
            repaired_plan = normalize_plan(plan, context.task, context.env_adapter, use_legacy_repair=False)
        locked = _restore_locked_entities(repaired_plan, plan, dict(getattr(incumbent, "metadata", {}) or {}))
        if locked:
            logs["restored_locked_entities"] = locked
        restored = _restore_required_restaurants_from_source(repaired_plan, plan, context)
        if restored:
            logs["restored_required_restaurants"] = restored
        cleanup_log = _cleanup_plan_after_repair(repaired_plan, cleanup_context)
        if locked:
            for day in repaired_plan.get("itinerary", []) or []:
                _sort_day(day)
                _repair_day_transports(cleanup_context, day)
            cleanup_log["normalized_transports"] += _repair_cross_day_start_transports(repaired_plan, cleanup_context)
            cleanup_log["normalized_transports"] += _enforce_innercity_mode_transports(repaired_plan, cleanup_context)
            cleanup_log["normalized_transports"] += _normalize_innercity_transport_costs(repaired_plan, cleanup_context)
        if (
            cleanup_log["removed"]
            or cleanup_log["normalized_transports"]
            or cleanup_log["normalized_accommodations"]
            or cleanup_log["normalized_chronology"]
            or cleanup_log["normalized_meals"]
            or cleanup_log["normalized_durations"]
            or cleanup_log["normalized_names"]
        ):
            logs["post_repair_cleanup"] = cleanup_log
        candidate = CandidatePlan(
            label=(incumbent.label + "_final_repair") if incumbent else "final_repair",
            plan=repaired_plan,
            source=self.tool_name,
            metadata={"base_label": incumbent.label if incumbent else None},
        )
        return ToolResult(self.tool_name, status="ok", plan=repaired_plan, candidates=[candidate], logs=logs)

    def execute_legacy_bridge(self, plan: Any, task: Any, pool: Any, env_adapter: Any = None, lang: str = "en") -> Any:
        from ...or_bridge.repair import RepairEngine

        return RepairEngine(env_adapter=env_adapter, lang=lang).repair(plan, task, pool, max_rounds=3)


def _context_with_task(context: ToolContext, task: Any) -> ToolContext:
    return ToolContext(
        task=task,
        pool=context.pool,
        state=context.state,
        env_adapter=context.env_adapter,
        deadline=context.deadline,
        metadata=context.metadata,
    )


def _cleanup_plan_after_repair(plan: dict, context: ToolContext) -> dict:
    cleanup = {
        "removed": [],
        "normalized_chronology": [],
        "normalized_meals": [],
        "normalized_durations": [],
        "normalized_names": [],
        "normalized_transports": 0,
        "normalized_accommodations": [],
    }
    cleanup["normalized_names"].extend(_canonicalize_activity_names(plan, context))
    cleanup["normalized_accommodations"].extend(_normalize_accommodation_facts(plan, context))
    cleanup["normalized_chronology"].extend(_ensure_intercity_anchors(plan, context))
    cleanup["normalized_chronology"].extend(_normalize_intercity_anchors(plan, context))
    cleanup["normalized_chronology"].extend(_enforce_intercity_mode_constraints(plan, context))
    cleanup["normalized_names"].extend(_ensure_required_named_entities(plan, context))
    cleanup["normalized_names"].extend(_ensure_required_property_entities(plan, context))
    cleanup["removed"].extend(_remove_forbidden_property_entities(plan, context))
    cleanup["normalized_accommodations"].extend(_ensure_required_hotel_near_poi(plan, context))
    # Required-name/feature/near-POI repairs can replace the accommodation
    # after the first facts pass.  Re-read the canonical database row so the
    # final price, bed capacity, room count, and cost match the new hotel.
    cleanup["normalized_accommodations"].extend(_normalize_accommodation_facts(plan, context))
    cleanup["removed"].extend(_dedupe_attractions(plan, context)["removed"])
    cleanup["removed"].extend(_dedupe_restaurants(plan)["removed"])
    cleanup["normalized_chronology"].extend(_reschedule_required_attractions(plan, context))
    cleanup["normalized_chronology"].extend(_ensure_required_visit_order(plan, context))
    cleanup["normalized_meals"].extend(_normalize_required_restaurant_meals(plan, context))
    cleanup["normalized_chronology"].extend(_enforce_required_time_windows(plan, context))
    cleanup["removed"].extend(_dedupe_meal_types(plan, context))
    cleanup["normalized_durations"].extend(_enforce_required_durations(plan, context))
    cleanup["normalized_chronology"].extend(_reschedule_closed_local_activities(plan, context))
    cleanup["removed"].extend(_prune_closed_optional_activities(plan, context)["removed"])
    cleanup["normalized_chronology"].extend(_shift_required_late_arrivals(plan, context))
    cleanup["removed"].extend(_prune_chronology_blockers(plan, context)["removed"])
    cleanup["removed"].extend(_prune_missing_transport_optionals(plan, context)["removed"])
    cleanup["removed"].extend(_prune_return_departure_conflicts(plan, context)["removed"])
    cleanup["normalized_transports"] = _normalize_innercity_transport_costs(plan, context)
    cleanup["normalized_chronology"].extend(_satisfy_or_attraction_budget_branches(plan, context))
    cleanup["removed"].extend(_dedupe_attractions(plan, context)["removed"])
    cleanup["removed"].extend(_dedupe_restaurants(plan)["removed"])
    pruned = _prune_unreachable_optional_attractions(plan, context)
    cleanup["removed"].extend(pruned["removed"])
    cleanup["normalized_accommodations"].extend(_normalize_late_accommodations(plan))
    early_shifted = _shift_late_arrivals_after_transport(plan, context)
    if early_shifted:
        cleanup["normalized_chronology"].extend(early_shifted)
        for day in plan.get("itinerary", []) or []:
            _sort_day(day)
            _repair_day_transports(context, day)
        cleanup["normalized_transports"] += _repair_cross_day_start_transports(plan, context)
        cleanup["normalized_transports"] += _repair_space_chain_transports(plan, context)
        cleanup["normalized_transports"] += _normalize_innercity_transport_costs(plan, context)
    cleanup["removed"].extend(_prune_accommodation_arrival_conflicts(plan, context)["removed"])
    cleanup["removed"].extend(_prune_backward_optional_attractions(plan, context)["removed"])
    budget_pruned = _prune_optional_for_innercity_budget(plan, context)
    if budget_pruned["removed"]:
        cleanup["removed"].extend(budget_pruned["removed"])
        cleanup["normalized_transports"] += budget_pruned["normalized_transports"]
    if cleanup["removed"] or cleanup["normalized_accommodations"] or cleanup["normalized_chronology"] or cleanup["normalized_meals"] or cleanup["normalized_durations"] or cleanup["normalized_names"]:
        for day in plan.get("itinerary", []) or []:
            _sort_day(day)
            _repair_day_transports(context, day)
        cleanup["normalized_transports"] += _repair_cross_day_start_transports(plan, context)
        cleanup["normalized_transports"] += _normalize_innercity_transport_costs(plan, context)
        return_route_fixed = _repair_return_transport_arrival_conflicts(plan, context)
        if return_route_fixed:
            cleanup["normalized_chronology"].extend(return_route_fixed)
            for day in plan.get("itinerary", []) or []:
                _sort_day(day)
                _repair_day_transports(context, day)
            cleanup["normalized_transports"] += _normalize_innercity_transport_costs(plan, context)
        late_arrivals = _shift_late_arrivals_after_transport(plan, context)
        if late_arrivals:
            cleanup["normalized_chronology"].extend(late_arrivals)
            for day in plan.get("itinerary", []) or []:
                _sort_day(day)
                _repair_day_transports(context, day)
            cleanup["normalized_transports"] += _repair_cross_day_start_transports(plan, context)
            cleanup["normalized_transports"] += _repair_space_chain_transports(plan, context)
            cleanup["normalized_transports"] += _normalize_innercity_transport_costs(plan, context)
        post_route_pruned = _prune_accommodation_arrival_conflicts(plan, context)
        if post_route_pruned["removed"]:
            cleanup["removed"].extend(post_route_pruned["removed"])
            for day in plan.get("itinerary", []) or []:
                _repair_day_transports(context, day)
            cleanup["normalized_transports"] += _normalize_innercity_transport_costs(plan, context)
        blocker_pruned = _prune_chronology_blockers(plan, context)
        if blocker_pruned["removed"]:
            cleanup["removed"].extend(blocker_pruned["removed"])
            for day in plan.get("itinerary", []) or []:
                _repair_day_transports(context, day)
            cleanup["normalized_transports"] += _normalize_innercity_transport_costs(plan, context)
        return_pruned = _prune_return_departure_conflicts(plan, context)
        if return_pruned["removed"]:
            cleanup["removed"].extend(return_pruned["removed"])
            for day in plan.get("itinerary", []) or []:
                _repair_day_transports(context, day)
            cleanup["normalized_transports"] += _normalize_innercity_transport_costs(plan, context)
        missing_transport_pruned = _prune_missing_transport_optionals(plan, context)
        if missing_transport_pruned["removed"]:
            cleanup["removed"].extend(missing_transport_pruned["removed"])
            for day in plan.get("itinerary", []) or []:
                _repair_day_transports(context, day)
            cleanup["normalized_transports"] += _normalize_innercity_transport_costs(plan, context)
        shifted = _shift_required_late_arrivals(plan, context)
        if shifted:
            cleanup["normalized_chronology"].extend(shifted)
            for day in plan.get("itinerary", []) or []:
                _repair_day_transports(context, day)
            cleanup["normalized_transports"] += _normalize_innercity_transport_costs(plan, context)
        return_route_fixed = _repair_return_transport_arrival_conflicts(plan, context)
        if return_route_fixed:
            cleanup["normalized_chronology"].extend(return_route_fixed)
            for day in plan.get("itinerary", []) or []:
                _sort_day(day)
                _repair_day_transports(context, day)
            cleanup["normalized_transports"] += _normalize_innercity_transport_costs(plan, context)
        budget_pruned = _prune_optional_for_innercity_budget(plan, context)
        if budget_pruned["removed"]:
            cleanup["removed"].extend(budget_pruned["removed"])
            cleanup["normalized_transports"] += budget_pruned["normalized_transports"]
    hotel_budget_fixed = _replace_hotel_for_innercity_budget(plan, context)
    if hotel_budget_fixed:
        cleanup["normalized_accommodations"].extend(hotel_budget_fixed)
    intercity_budget_fixed = _replace_intercity_for_innercity_budget(plan, context)
    if intercity_budget_fixed:
        cleanup["normalized_chronology"].extend(intercity_budget_fixed)
    _repair_route_timing_closure(plan, context, cleanup)
    post_route_budget = _repair_innercity_budget_after_route_cleanup(plan, context)
    if post_route_budget:
        cleanup["removed"].extend(post_route_budget.get("removed") or [])
        cleanup["normalized_accommodations"].extend(post_route_budget.get("accommodations") or [])
        cleanup["normalized_chronology"].extend(post_route_budget.get("chronology") or [])
        cleanup["normalized_transports"] += int(post_route_budget.get("normalized_transports") or 0)
        _repair_route_timing_closure(plan, context, cleanup, passes=2)
    final_windows = _enforce_required_time_windows(plan, context)
    final_hotel_near = _ensure_required_hotel_near_poi(plan, context)
    if final_windows or final_hotel_near:
        cleanup["normalized_chronology"].extend(final_windows)
        cleanup["normalized_accommodations"].extend(final_hotel_near)
        for day in plan.get("itinerary", []) or []:
            _sort_day(day)
            _repair_day_transports(context, day)
        cleanup["normalized_transports"] += _repair_cross_day_start_transports(plan, context)
        cleanup["normalized_transports"] += _repair_space_chain_transports(plan, context)
        cleanup["normalized_transports"] += _normalize_innercity_transport_costs(plan, context)
    final_meal_duplicates = _dedupe_meal_types(plan, context)
    if final_meal_duplicates:
        cleanup["removed"].extend(final_meal_duplicates)
        for day in plan.get("itinerary", []) or []:
            _sort_day(day)
            _repair_day_transports(context, day)
        cleanup["normalized_transports"] += _repair_cross_day_start_transports(plan, context)
        cleanup["normalized_transports"] += _repair_space_chain_transports(plan, context)
    cleanup["normalized_transports"] += _enforce_innercity_mode_transports(plan, context)
    cleanup["normalized_transports"] += _normalize_innercity_transport_costs(plan, context)
    return cleanup


def _enforce_innercity_mode_transports(plan: dict, context: ToolContext) -> int:
    constrained, allowed_modes, required_modes = _allowed_innercity_modes_for_repair(context)
    if not constrained or not allowed_modes:
        return 0
    changed = 0
    # The official spatial validator treats the itinerary as one continuous
    # chain, including the transition from a day's final accommodation to the
    # next day's first activity. Preserve that predecessor across day bounds;
    # resetting it here could erase a valid cross-day route when its mode was
    # being repaired, leaving an empty transport list between different POIs.
    previous = None
    previous_day = None
    for day in plan.get("itinerary", []) or []:
        for activity in day.get("activities", []) or []:
            if not isinstance(activity, dict):
                continue
            current_location = _activity_location(activity, context)
            if not current_location:
                if _is_intercity(activity):
                    previous = activity
                continue
            previous_location = _activity_location(previous, context) if previous else ""
            route = activity.get("transports") if isinstance(activity.get("transports"), list) else []
            needs_repair = not _route_satisfies_innercity_modes(route, allowed_modes, required_modes)
            if previous_location and not _same_name(previous_location, current_location) and needs_repair:
                if previous_day is day and isinstance(previous, Mapping):
                    start_time = previous.get("end_time") or activity.get("start_time")
                else:
                    # Overnight travel is represented on the next day's first
                    # activity. Do not reuse the previous accommodation's
                    # evening end time as a next-morning departure.
                    start_time = _format_minutes(
                        max(0, _minutes(activity.get("start_time")) - 90)
                    )
                replacement = _strict_innercity_route(
                    context,
                    previous_location,
                    current_location,
                    start_time or activity.get("start_time"),
                    allowed_modes,
                    required_modes,
                )
                if replacement:
                    activity["transports"] = replacement
                    changed += 1
            elif not previous_location and route and needs_repair:
                activity["transports"] = []
                changed += 1
            previous = activity
            previous_day = day
    return changed


def _allowed_innercity_modes_for_repair(context: ToolContext) -> tuple[bool, List[str], set[str]]:
    allowed = {"taxi", "metro", "walk"}
    required: set[str] = set()
    constrained = False
    for constraint in getattr(context.task, "constraints", []) or []:
        if str(getattr(constraint, "kind", "") or "") != "innercity_mode":
            continue
        modes = {
            _canonical_innercity_mode(value)
            for value in _innercity_mode_values(getattr(constraint, "value", None))
            if _canonical_innercity_mode(value) in {"taxi", "metro", "walk"}
        }
        if not modes:
            continue
        constrained = True
        operator = str(getattr(constraint, "operator", "") or "")
        if "forbid" in operator:
            allowed -= modes
        else:
            required |= modes
    if required:
        allowed &= required
    ordered = [mode for mode in _preferred_innercity_mode_order(context, required) if mode in allowed]
    return constrained, ordered, required


def _innercity_mode_values(value: Any) -> List[Any]:
    if isinstance(value, Mapping):
        values: List[Any] = []
        for key in ("mode", "transport", "transportation", "innercity", "any", "value"):
            if key in value:
                values.extend(_innercity_mode_values(value.get(key)))
        if values:
            return values
    result: List[Any] = []
    for item in _as_list(value):
        if isinstance(item, Mapping):
            result.extend(_innercity_mode_values(item))
        else:
            result.append(item)
    return result


def _preferred_innercity_mode_order(context: ToolContext, required: set[str]) -> List[str]:
    budget_pressure = _innercity_budget_limit(context) is not None
    base = ["metro", "walk", "taxi"] if budget_pressure else ["taxi", "metro", "walk"]
    if not required:
        return base
    return [mode for mode in base if mode in required] + [mode for mode in base if mode not in required]


def _route_satisfies_innercity_modes(route: Any, allowed_modes: List[str], required_modes: set[str]) -> bool:
    if not isinstance(route, list):
        return not required_modes
    mode = _activity_innercity_mode(route)
    if required_modes and mode not in required_modes:
        return False
    if mode and mode not in set(allowed_modes):
        return False
    return True


def _strict_innercity_route(
    context: ToolContext,
    start: str,
    end: str,
    start_time: Any,
    allowed_modes: List[str],
    required_modes: set[str],
) -> list:
    best_route: list = []
    best_cost: Optional[float] = None
    cost_pressure = _innercity_budget_limit(context) is not None
    forced_metro = (
        set(allowed_modes) == {"metro"}
        or "metro" in required_modes
        or ("taxi" not in allowed_modes and "metro" in allowed_modes)
    )
    for mode in allowed_modes:
        try:
            raw = _raw_goto(context, start, end, start_time, mode)
        except Exception:
            raw = []
        route = _canonicalize_innercity_segments(context, raw, mode)
        if not route:
            continue
        if _route_has_unrealistic_walk(route, requested_mode=mode, allow_long_metro_access=mode == "metro" and (cost_pressure or forced_metro)):
            continue
        if not _route_satisfies_innercity_modes(route, allowed_modes, required_modes):
            continue
        cost = sum(_float_value(item.get("cost"), 0.0) for item in route if isinstance(item, Mapping))
        if best_cost is None or cost < best_cost:
            best_cost = cost
            best_route = route
        if not cost_pressure:
            return route
    return best_route


def _repair_innercity_budget_after_route_cleanup(plan: dict, context: ToolContext) -> dict:
    limit = _innercity_budget_limit(context)
    if limit is None or _innercity_transport_cost(plan) <= limit + 1e-6:
        return {}
    result = {"removed": [], "accommodations": [], "chronology": [], "normalized_transports": 0}
    pruned = _prune_optional_for_innercity_budget(plan, context, limit_override=limit)
    if pruned.get("removed"):
        result["removed"].extend(pruned.get("removed") or [])
        result["normalized_transports"] += int(pruned.get("normalized_transports") or 0)
    hotel_budget_fixed = _replace_hotel_for_innercity_budget(plan, context, limit_override=limit)
    if hotel_budget_fixed:
        result["accommodations"].extend(hotel_budget_fixed)
    intercity_budget_fixed = _replace_intercity_for_innercity_budget(plan, context)
    if intercity_budget_fixed:
        result["chronology"].extend(intercity_budget_fixed)
    if not any(result.values()):
        return {}
    return result


def _repair_route_timing_closure(plan: dict, context: ToolContext, cleanup: dict, passes: int = 3) -> None:
    for _ in range(max(1, passes)):
        changed = 0
        for day in plan.get("itinerary", []) or []:
            _sort_day(day)
            _repair_day_transports(context, day)
        changed += _repair_cross_day_start_transports(plan, context)
        changed += _repair_space_chain_transports(plan, context)
        changed += _normalize_innercity_transport_costs(plan, context)

        shifted_accommodations = _shift_accommodations_after_arrival(plan)
        if shifted_accommodations:
            cleanup["normalized_accommodations"].extend(shifted_accommodations)
            changed += len(shifted_accommodations)

        shifted = _shift_late_arrivals_after_transport(plan, context)
        if shifted:
            cleanup["normalized_chronology"].extend(shifted)
            changed += len(shifted)
            for day in plan.get("itinerary", []) or []:
                _sort_day(day)
                _repair_day_transports(context, day)
            changed += _repair_cross_day_start_transports(plan, context)
            changed += _repair_space_chain_transports(plan, context)
            changed += _normalize_innercity_transport_costs(plan, context)

        return_route_fixed = _repair_return_transport_arrival_conflicts(plan, context)
        if return_route_fixed:
            cleanup["normalized_chronology"].extend(return_route_fixed)
            changed += len(return_route_fixed)
            for day in plan.get("itinerary", []) or []:
                _sort_day(day)
                _repair_day_transports(context, day)
            changed += _repair_cross_day_start_transports(plan, context)
            changed += _repair_space_chain_transports(plan, context)
            changed += _normalize_innercity_transport_costs(plan, context)

        for pruner in (_prune_return_departure_conflicts, _prune_missing_transport_optionals, _prune_chronology_blockers):
            pruned = pruner(plan, context)
            if pruned.get("removed"):
                cleanup["removed"].extend(pruned["removed"])
                changed += len(pruned["removed"])
                for day in plan.get("itinerary", []) or []:
                    _sort_day(day)
                    _repair_day_transports(context, day)
                changed += _repair_cross_day_start_transports(plan, context)
                changed += _repair_space_chain_transports(plan, context)
                changed += _normalize_innercity_transport_costs(plan, context)

        cleanup["normalized_transports"] += changed
        if not changed:
            break


def _canonicalize_activity_names(plan: dict, context: ToolContext) -> List[dict]:
    records_by_domain = {
        "accommodation": list(context.pool.records_for_domain("hotel")),
        "attraction": list(context.pool.records_for_domain("attraction")),
        "breakfast": list(context.pool.records_for_domain("restaurant")),
        "lunch": list(context.pool.records_for_domain("restaurant")),
        "dinner": list(context.pool.records_for_domain("restaurant")),
    }
    env_record_cache: Dict[str, List[Mapping[str, Any]]] = {}
    changes: List[dict] = []
    for day in plan.get("itinerary", []) or []:
        for activity in day.get("activities", []) or []:
            if not isinstance(activity, dict):
                continue
            if (
                activity.get("type") == "breakfast"
                and _find_exact_named_record(context, "hotel", str(activity.get("position") or ""))
                and not _find_exact_named_record(context, "restaurant", str(activity.get("position") or ""))
            ):
                continue
            records = list(records_by_domain.get(activity.get("type")) or [])
            records.extend(_environment_records_for_activity_type(context, activity.get("type"), env_record_cache))
            if not records:
                continue
            current = str(activity.get("position") or "").strip()
            if not current:
                continue
            replacement = _canonical_pool_name(records, current)
            if not replacement or replacement == current:
                continue
            activity["position"] = replacement
            changes.append({"day": day.get("day"), "old": current, "new": replacement, "type": activity.get("type")})
    return changes


def _environment_records_for_activity_type(
    context: ToolContext,
    activity_type: Any,
    cache: Dict[str, List[Mapping[str, Any]]],
) -> List[Mapping[str, Any]]:
    domain = {
        "accommodation": "hotel",
        "attraction": "attraction",
        "breakfast": "restaurant",
        "lunch": "restaurant",
        "dinner": "restaurant",
    }.get(str(activity_type or ""))
    if not domain:
        return []
    if domain in cache:
        return cache[domain]
    adapter = context.env_adapter
    city = str(getattr(context.task, "target_city", "") or "").strip()
    if adapter is None or not city:
        cache[domain] = []
        return []
    try:
        if domain == "hotel":
            value = adapter.accommodations(city)
        elif domain == "restaurant":
            value = adapter.restaurants(city)
        elif domain == "attraction":
            value = adapter.attractions(city)
        else:
            value = []
        cache[domain] = _records_from_table(value)
    except Exception:
        cache[domain] = []
    return cache[domain]


def _records_from_table(value: Any) -> List[Mapping[str, Any]]:
    if value is None:
        return []
    if hasattr(value, "to_dict"):
        try:
            return [dict(item) for item in value.to_dict("records")]
        except TypeError:
            return []
    if isinstance(value, list):
        return [dict(item) for item in value if isinstance(item, Mapping)]
    if isinstance(value, Mapping):
        return [dict(value)]
    return []


def _canonical_pool_name(records: List[Mapping[str, Any]], name: str) -> str:
    needle = _norm_name(name)
    if not needle:
        return ""
    for record in records:
        candidate = _candidate_name(record)
        if _norm_name(candidate) == needle:
            return candidate
    for record in records:
        candidate = _candidate_name(record)
        cand_norm = _norm_name(candidate)
        if cand_norm and (cand_norm in needle or needle in cand_norm):
            return candidate
    return ""


def _normalize_accommodation_facts(plan: dict, context: ToolContext) -> List[dict]:
    # Prefer raw environment rows: candidate-pool projections may contain
    # derived ``room_type`` values that are useful for search but are not the
    # canonical ``numbed`` fact checked by the official evaluator.
    records = list(_environment_records_for_activity_type(context, "accommodation", {}))
    records.extend(context.pool.records_for_domain("hotel"))
    changes: List[dict] = []
    people = max(1, int(getattr(context.task, "people_number", 1) or 1))
    required_rooms = _required_room_count(context)
    for day in plan.get("itinerary", []) or []:
        for activity in day.get("activities", []) or []:
            if not isinstance(activity, dict) or activity.get("type") != "accommodation":
                continue
            record = _find_record_by_activity_name(records, activity)
            if not record:
                continue
            canonical_name = _candidate_name(record)
            room_type = _int_value(_record_value(record, ("room_type", "numbed", "numBed")), None)
            price = _float_value(_record_value(record, ("price", "Price")), None)
            if room_type is None or room_type <= 0 or price is None:
                continue
            rooms = required_rooms or max(1, int((people + room_type - 1) // room_type))
            old = {
                "position": activity.get("position"),
                "room_type": activity.get("room_type"),
                "price": activity.get("price"),
                "rooms": activity.get("rooms"),
                "cost": activity.get("cost"),
            }
            activity["position"] = canonical_name or activity.get("position")
            activity["room_type"] = int(room_type)
            activity["price"] = float(price)
            activity["rooms"] = rooms
            activity["cost"] = round(float(price) * rooms, 2)
            new = {
                "position": activity.get("position"),
                "room_type": activity.get("room_type"),
                "price": activity.get("price"),
                "rooms": activity.get("rooms"),
                "cost": activity.get("cost"),
            }
            if old != new:
                changes.append({"day": day.get("day"), "old": old, "new": new, "reason": "official_accommodation_facts"})
    return changes


def _required_room_count(context: ToolContext) -> Optional[int]:
    for constraint in getattr(context.task, "constraints", []) or []:
        if str(getattr(constraint, "kind", "") or "") != "room_count":
            continue
        if str(getattr(constraint, "operator", "") or "") not in {"eq", "require_all"}:
            continue
        try:
            value = int(getattr(constraint, "value", 0) or 0)
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value
    return None


def _find_record_by_activity_name(records: List[Mapping[str, Any]], activity: Mapping[str, Any]) -> Mapping[str, Any]:
    needle = _norm_name(activity.get("position") or activity.get("name"))
    if not needle:
        return {}
    for record in records:
        if _norm_name(_candidate_name(record)) == needle:
            return record
    for record in records:
        candidate = _candidate_name(record)
        candidate_norm = _norm_name(candidate)
        if candidate_norm and (candidate_norm in needle or needle in candidate_norm):
            return record
    return {}


def _satisfy_or_attraction_budget_branches(plan: dict, context: ToolContext) -> List[dict]:
    changes: List[dict] = []
    for group in getattr(context.task, "or_groups", []) or []:
        branches = _or_group_branches(group)
        if not branches or any(_branch_satisfied(plan, branch, context) for branch in branches):
            continue
        trials = []
        for branch in branches:
            trial_plan = copy.deepcopy(plan)
            branch_changes = _apply_or_branch_repair(trial_plan, context, branch)
            if _branch_satisfied(trial_plan, branch, context):
                trials.append((_or_branch_repair_score(trial_plan, branch, branch_changes), trial_plan, branch, branch_changes))
        if not trials:
            continue
        _score, selected_plan, selected_branch, selected_changes = sorted(trials, key=lambda item: item[0])[0]
        if not selected_changes:
            continue
        plan.clear()
        plan.update(selected_plan)
        changes.append(
            {
                "or_group_id": getattr(group, "id", ""),
                "reason": "satisfy_or_branch",
                "branch": [_constraint_log_item(constraint) for constraint in selected_branch],
                "added": selected_changes,
            }
        )
    return changes


def _or_group_branches(group: Any) -> List[List[Any]]:
    return _constraints_to_or_branches(list(getattr(group, "constraints", []) or []))


def _constraints_to_or_branches(constraints: List[Any]) -> List[List[Any]]:
    indexed: Dict[str, List[Any]] = {}
    unindexed: List[List[Any]] = []
    for constraint in constraints:
        metadata = getattr(constraint, "metadata", {}) or {}
        index = metadata.get("or_index")
        if index in (None, ""):
            unindexed.append([constraint])
            continue
        indexed.setdefault(str(index), []).append(constraint)
    branches = [indexed[key] for key in sorted(indexed, key=lambda value: (len(str(value)), str(value)))]
    branches.extend(unindexed)
    return branches


def _apply_or_branch_repair(plan: dict, context: ToolContext, branch: List[Any]) -> List[dict]:
    changes: List[dict] = []
    for constraint in sorted(branch, key=_or_repair_priority):
        if _constraint_satisfied(plan, constraint, context):
            continue
        operator = str(getattr(constraint, "operator", "") or "")
        kind = str(getattr(constraint, "kind", "") or "")
        raw_value = getattr(constraint, "value", None)
        values = [str(value).strip() for value in _as_list(raw_value) if str(value).strip()]
        strict = _hard_logic_exact_constraint(constraint)
        if "forbid" in operator:
            domain = {"attraction_name": "attraction", "restaurant_name": "restaurant", "hotel_name": "hotel"}.get(kind)
            if domain:
                for name in values:
                    changes.extend(_remove_named_entities(plan, domain, name))
            continue
        if kind == "visit_time_window" and isinstance(raw_value, Mapping):
            change = _ensure_or_time_window(plan, context, dict(raw_value), strict=strict)
            if change:
                changes.append(change)
            continue
        if kind == "hotel_near_poi" and isinstance(raw_value, Mapping):
            change = _ensure_hotel_near_poi(plan, context, dict(raw_value))
            if change:
                changes.append(change)
            continue
        if kind in {"attraction_name", "restaurant_name", "hotel_name"}:
            domain = {"attraction_name": "attraction", "restaurant_name": "restaurant", "hotel_name": "hotel"}[kind]
            branch_values = values if operator == "require_all" else values[:1]
            for name in branch_values:
                change = _ensure_named_entity(plan, context, domain, name, strict=strict)
                if change:
                    changes.append(change)
            continue
        if kind in {"restaurant_cuisine", "attraction_type", "hotel_feature"}:
            domain = {"restaurant_cuisine": "restaurant", "attraction_type": "attraction", "hotel_feature": "hotel"}[kind]
            selected_value = _best_property_value(context, domain, values) or (values[0] if values else "")
            if not selected_value:
                continue
            record = _find_property_record(context, domain, selected_value)
            if record:
                change = _insert_record_entity(plan, context, domain, record, property_value=selected_value)
                if change:
                    changes.append(change)
            else:
                changes.append({"domain": domain, "property": selected_value, "missing_candidate": True})
            continue
        if kind == "room_type":
            change = _ensure_room_type(plan, context, values)
            if change:
                changes.append(change)
            continue
        if kind in {"budget_total", "budget_intercity", "innercity_budget", "budget_hotel", "budget_restaurant", "budget_attraction"}:
            change = _repair_budget_constraint(plan, context, kind, raw_value)
            if change:
                changes.append(change)
    return changes


def _or_branch_repair_score(plan: Mapping[str, Any], branch: List[Any], changes: List[dict]) -> tuple:
    missing = sum(1 for change in changes if change.get("missing_candidate"))
    edit_count = max(1, sum(1 for change in changes if not change.get("missing_candidate")))
    risk = sum(_constraint_repair_risk(constraint) for constraint in branch)
    return (missing, risk, edit_count, _total_plan_cost(plan))


def _constraint_repair_risk(constraint: Any) -> float:
    kind = str(getattr(constraint, "kind", "") or "")
    operator = str(getattr(constraint, "operator", "") or "")
    if "forbid" in operator:
        return 0.1
    if kind == "hotel_name":
        return 3.0
    if kind == "hotel_near_poi":
        return 1.4
    if kind in {"restaurant_name", "attraction_name"}:
        return 1.0
    if kind in {"hotel_feature", "room_type"}:
        return 1.5
    return 1.0


def _constraint_log_item(constraint: Any) -> dict:
    return {
        "kind": str(getattr(constraint, "kind", "") or ""),
        "operator": str(getattr(constraint, "operator", "") or ""),
        "value": getattr(constraint, "value", None),
    }


def _or_repair_priority(constraint: Any) -> int:
    kind = str(getattr(constraint, "kind", "") or "")
    operator = str(getattr(constraint, "operator", "") or "")
    if "forbid" in operator:
        return 0
    if kind == "visit_time_window":
        return 1
    if kind == "hotel_near_poi":
        return 2
    if kind in {"restaurant_cuisine", "attraction_type", "hotel_feature"}:
        return 2
    if kind in {"attraction_name", "restaurant_name", "hotel_name"}:
        return 3
    if kind in {"innercity_budget", "budget_total", "budget_intercity", "budget_hotel", "budget_restaurant", "budget_attraction"}:
        return 4
    return 5


def _ensure_or_time_window(plan: dict, context: ToolContext, window: Mapping[str, Any], strict: bool = False) -> Optional[dict]:
    target = str(window.get("poi") or window.get("target") or window.get("name") or "").strip()
    start, end = _time_window_bounds(window)
    if not target or not start or not end:
        return None
    inserted = None
    located = _find_activity_day(plan, target, exact=strict)
    if not located:
        domain = _domain_for_required_target(context, target)
        inserted = _ensure_named_entity(plan, context, domain, target, strict=strict)
        located = _find_activity_day(plan, target, exact=strict)
        if not located:
            return inserted or {"domain": domain, "name": target, "missing_candidate": True, "constraint_kind": "visit_time_window"}
    day, activity = located
    old = {
        "day": day.get("day"),
        "type": activity.get("type"),
        "start_time": activity.get("start_time"),
        "end_time": activity.get("end_time"),
    }
    if activity.get("type") in {"breakfast", "lunch", "dinner"}:
        activity["type"] = _meal_type_for_start(start)
    scheduled_start, scheduled_end = _clip_window_to_opening_hours(context, activity, start, end)
    activity["start_time"] = scheduled_start
    activity["end_time"] = scheduled_end
    activity["transports"] = []
    _prune_optional_overlaps(day, activity, context)
    _sort_day(day)
    _repair_day_transports(context, day)
    _align_window_activity_after_transport(activity)
    return {
        "domain": _domain_for_required_target(context, target),
        "name": activity.get("position") or target,
        "day": day.get("day"),
        "old": old,
        "new": {"type": activity.get("type"), "start_time": scheduled_start, "end_time": scheduled_end},
        "inserted": inserted,
        "constraint_kind": "visit_time_window",
    }


def _ensure_hotel_near_poi(plan: dict, context: ToolContext, value: Mapping[str, Any]) -> Optional[dict]:
    if _hotel_near_poi_satisfied(plan, context, value):
        return None
    poi = str(value.get("poi") or value.get("target") or value.get("name") or "").strip()
    limit = _float_value(value.get("distance"), math.nan)
    if not poi or not math.isfinite(limit):
        return None
    record = _find_hotel_near_poi_record(context, poi, limit)
    if not record:
        return {"domain": "hotel", "poi": poi, "distance": limit, "missing_candidate": True, "constraint_kind": "hotel_near_poi"}
    old = [
        activity.get("position")
        for day in plan.get("itinerary", []) or []
        for activity in day.get("activities", []) or []
        if isinstance(activity, Mapping) and activity.get("type") == "accommodation"
    ]
    changed_days = _replace_hotels_with_record(plan, context, record)
    for day in plan.get("itinerary", []) or []:
        _sort_day(day)
        _repair_day_transports(context, day)
    _repair_cross_day_start_transports(plan, context)
    _repair_space_chain_transports(plan, context)
    _normalize_innercity_transport_costs(plan, context)
    return {
        "domain": "hotel",
        "old": old,
        "new": _candidate_name(record),
        "days": changed_days,
        "poi": poi,
        "distance": _hotel_distance_to_poi(context, _candidate_name(record), poi),
        "limit": limit,
        "constraint_kind": "hotel_near_poi",
    }


def _find_hotel_near_poi_record(context: ToolContext, poi: str, limit: float) -> Optional[Mapping[str, Any]]:
    candidates = []
    for record in _hotel_budget_candidates(context):
        name = _candidate_name(record)
        if not name:
            continue
        distance = _hotel_distance_to_poi(context, name, poi)
        if distance is None or distance > limit + 1e-6:
            continue
        candidates.append((distance, _hotel_record_price(record), name, record))
    if not candidates:
        return None
    return sorted(candidates, key=lambda item: (item[0], item[1], item[2]))[0][3]


def _hotel_distance_to_poi(context: ToolContext, hotel_name: str, poi: str) -> Optional[float]:
    city = str(getattr(context.task, "target_city", "") or "").strip()
    if not city or not hotel_name or not poi:
        return None
    adapter = getattr(context, "env_adapter", None)
    if adapter is None:
        return None
    for left, right in ((poi, hotel_name), (hotel_name, poi)):
        try:
            distance = adapter.poi_distance(city, left, right)
        except Exception:
            distance = None
        parsed = _float_value(distance, math.nan)
        if math.isfinite(parsed):
            return parsed
    legacy = getattr(adapter, "legacy", None)
    if legacy is not None and legacy is not adapter:
        for left, right in ((poi, hotel_name), (hotel_name, poi)):
            try:
                distance = legacy.poi_distance(city, left, right)
            except Exception:
                distance = None
            parsed = _float_value(distance, math.nan)
            if math.isfinite(parsed):
                return parsed
    return None


def _repair_budget_constraint(plan: dict, context: ToolContext, kind: str, raw_value: Any) -> Optional[dict]:
    limit = _float_value(raw_value, math.nan)
    if not math.isfinite(limit):
        return None
    before = _plan_cost_for_budget_kind(plan, kind)
    if before <= limit + 1e-6:
        return None
    changes: List[dict] = []
    if kind == "innercity_budget":
        pruned = _prune_optional_for_innercity_budget(plan, context, limit_override=limit)
        changes.extend(pruned.get("removed") or [])
        hotel_changes = _replace_hotel_for_innercity_budget(plan, context, limit_override=limit)
        changes.extend(hotel_changes)
    elif kind in {"budget_attraction", "budget_restaurant"}:
        changes.extend(_prune_optional_for_category_budget(plan, context, kind, limit))
    elif kind == "budget_hotel":
        change = _replace_hotel_for_budget(plan, context, limit)
        if change:
            changes.append(change)
    elif kind == "budget_intercity":
        changes.extend(_replace_intercity_for_budget(plan, context, limit))
    elif kind == "budget_total":
        for budget_kind in ("budget_attraction", "budget_restaurant"):
            if _plan_cost_for_budget_kind(plan, kind) <= limit + 1e-6:
                break
            changes.extend(_prune_optional_for_category_budget(plan, context, budget_kind, max(0.0, _plan_cost_for_budget_kind(plan, budget_kind) - (_plan_cost_for_budget_kind(plan, kind) - limit))))
        if _plan_cost_for_budget_kind(plan, kind) > limit + 1e-6:
            hotel_change = _replace_hotel_for_budget(plan, context, max(0.0, _plan_cost_for_budget_kind(plan, "budget_hotel") - (_plan_cost_for_budget_kind(plan, kind) - limit)))
            if hotel_change:
                changes.append(hotel_change)
        if _plan_cost_for_budget_kind(plan, kind) > limit + 1e-6:
            changes.extend(_replace_intercity_for_budget(plan, context, max(0.0, _plan_cost_for_budget_kind(plan, "budget_intercity") - (_plan_cost_for_budget_kind(plan, kind) - limit))))
    for day in plan.get("itinerary", []) or []:
        _sort_day(day)
        _repair_day_transports(context, day)
    _repair_cross_day_start_transports(plan, context)
    _repair_space_chain_transports(plan, context)
    _normalize_innercity_transport_costs(plan, context)
    after = _plan_cost_for_budget_kind(plan, kind)
    if not changes and after > limit + 1e-6:
        return None
    return {"constraint_kind": kind, "before": before, "after": after, "limit": limit, "changes": changes}


def _known_or_branch_satisfied(plan: Mapping[str, Any], constraints: List[Any], context: Optional[ToolContext] = None) -> bool:
    branches = _constraints_to_or_branches(list(constraints or []))
    return any(_branch_satisfied(plan, branch, context) for branch in branches)


def _branch_satisfied(plan: Mapping[str, Any], constraints: List[Any], context: Optional[ToolContext] = None) -> bool:
    constraints = [constraint for constraint in constraints or [] if constraint is not None]
    if not constraints:
        return False
    return all(_constraint_satisfied(plan, constraint, context) for constraint in constraints)


def _hard_logic_exact_constraint(constraint: Any) -> bool:
    metadata = getattr(constraint, "metadata", {}) or {}
    if metadata.get("exact_hard_logic"):
        return True
    return str(getattr(constraint, "source", "") or "") == "hard_logic_py"


def _constraint_satisfied(plan: Mapping[str, Any], constraint: Any, context: Optional[ToolContext] = None) -> bool:
    attraction_names = {
        _norm_name(activity.get("position"))
        for day in plan.get("itinerary", []) or []
        for activity in day.get("activities", []) or []
        if isinstance(activity, Mapping) and activity.get("type") == "attraction"
    }
    restaurant_names = {
        _norm_name(activity.get("position"))
        for day in plan.get("itinerary", []) or []
        for activity in day.get("activities", []) or []
        if isinstance(activity, Mapping) and activity.get("type") in {"breakfast", "lunch", "dinner"}
    }
    hotel_names = {
        _norm_name(activity.get("position"))
        for day in plan.get("itinerary", []) or []
        for activity in day.get("activities", []) or []
        if isinstance(activity, Mapping) and activity.get("type") == "accommodation"
    }
    kind = str(getattr(constraint, "kind", "") or "")
    operator = str(getattr(constraint, "operator", "") or "")
    value = getattr(constraint, "value", None)
    if kind in {"attraction_name", "restaurant_name", "hotel_name"}:
        present = {
            "attraction_name": attraction_names,
            "restaurant_name": restaurant_names,
            "hotel_name": hotel_names,
        }[kind]
        names = [_norm_name(item) for item in _as_list(value) if _norm_name(item)]
        if not names:
            return False
        if "forbid" in operator:
            return all(name not in present for name in names)
        if operator == "require_any":
            return any(name in present for name in names)
        return all(name in present for name in names)
    if kind in {"restaurant_cuisine", "attraction_type", "hotel_feature"}:
        if context is None:
            return False
        domain = {"restaurant_cuisine": "restaurant", "attraction_type": "attraction", "hotel_feature": "hotel"}[kind]
        values = [item for item in _as_list(value) if str(item).strip()]
        if not values:
            return False
        present = [_property_present(plan, context, domain, item) for item in values]
        if "forbid" in operator:
            return not any(present)
        if operator == "require_all":
            return all(present)
        return any(present)
    if kind == "room_type":
        return _room_type_constraint_satisfied(plan, value, operator)
    if kind == "innercity_mode":
        modes = {_canonical_innercity_mode(item) for item in _as_list(value) if _canonical_innercity_mode(item)}
        present = _plan_innercity_modes(plan)
        if not modes:
            return False
        if "forbid" in operator:
            return not bool(present & modes)
        if operator == "require_all":
            return modes <= present
        return bool(present & modes)
    if kind == "visit_time_window" and isinstance(value, Mapping) and "forbid" not in operator:
        return _visit_time_window_satisfied(plan, value, exact=_hard_logic_exact_constraint(constraint))
    if kind == "hotel_near_poi" and isinstance(value, Mapping):
        return _hotel_near_poi_satisfied(plan, context, value)
    if kind in {"budget_total", "budget_intercity", "innercity_budget", "budget_hotel", "budget_restaurant", "budget_attraction"}:
        try:
            return _plan_cost_for_budget_kind(plan, kind) <= float(value) + 1e-6
        except (TypeError, ValueError):
            return False
    return False


def _plan_cost_for_budget_kind(plan: Mapping[str, Any], kind: str) -> float:
    if kind == "budget_total":
        return _total_plan_cost(plan)
    if kind == "innercity_budget":
        return _innercity_transport_cost(plan)
    type_map = {
        "budget_intercity": {"train", "airplane", "flight"},
        "budget_hotel": {"accommodation"},
        "budget_restaurant": {"breakfast", "lunch", "dinner"},
        "budget_attraction": {"attraction"},
    }
    allowed = type_map.get(kind)
    if not allowed:
        return math.inf
    total = 0.0
    for day in plan.get("itinerary", []) or []:
        for activity in day.get("activities", []) or []:
            if isinstance(activity, Mapping) and str(activity.get("type") or "").casefold() in allowed:
                total += _float_value(activity.get("cost"), 0.0)
    return round(total, 2)


def _hotel_near_poi_satisfied(plan: Mapping[str, Any], context: Optional[ToolContext], value: Mapping[str, Any]) -> bool:
    if context is None:
        return False
    poi = str(value.get("poi") or value.get("target") or value.get("name") or "").strip()
    limit = _float_value(value.get("distance"), math.nan)
    if not poi or not math.isfinite(limit):
        return False
    accommodations = [
        activity
        for day in plan.get("itinerary", []) or []
        for activity in day.get("activities", []) or []
        if isinstance(activity, Mapping) and activity.get("type") == "accommodation"
    ]
    if not accommodations:
        return False
    for activity in accommodations:
        distance = _hotel_distance_to_poi(context, str(activity.get("position") or ""), poi)
        if distance is None or distance > limit + 1e-6:
            return False
    return True


def _room_type_constraint_satisfied(plan: Mapping[str, Any], value: Any, operator: str) -> bool:
    accommodations = [
        activity
        for day in plan.get("itinerary", []) or []
        for activity in day.get("activities", []) or []
        if isinstance(activity, Mapping) and activity.get("type") == "accommodation"
    ]
    wanted = {_room_type_code(item) for item in _as_list(value) if _room_type_code(item)}
    if not accommodations or not wanted:
        return False
    present = [_room_type_code(activity.get("room_type")) in wanted for activity in accommodations]
    if "forbid" in str(operator or ""):
        return not any(present)
    if str(operator or "") == "require_any":
        return any(present)
    return all(present)


def _plan_innercity_modes(plan: Mapping[str, Any]) -> set[str]:
    modes: set[str] = set()
    for day in plan.get("itinerary", []) or []:
        for activity in day.get("activities", []) or []:
            if not isinstance(activity, Mapping):
                continue
            mode = _activity_innercity_mode(activity.get("transports", []))
            if mode:
                modes.add(mode)
    return modes


def _activity_innercity_mode(transports: Any) -> str:
    modes = [
        _canonical_innercity_mode(transport.get("mode") or transport.get("type") or transport.get("position"))
        for transport in transports or []
        if isinstance(transport, Mapping)
    ]
    if not modes:
        return ""
    if "taxi" in modes:
        return "taxi"
    if "metro" in modes:
        return "metro"
    if "bus" in modes:
        return "bus"
    if "walk" in modes:
        distance = sum(
            _float_value(transport.get("distance"), 0.0)
            for transport in transports or []
            if isinstance(transport, Mapping) and _canonical_innercity_mode(transport.get("mode") or transport.get("type") or transport.get("position")) == "walk"
        )
        if distance <= 2.0:
            return ""
        return "walk"
    return modes[0]


def _canonical_innercity_mode(value: Any) -> str:
    text = str(value or "").strip().casefold()
    if text in {"subway", "metro rail", "underground"}:
        return "metro"
    if text in {"walking", "on foot"}:
        return "walk"
    if text in {"cab"}:
        return "taxi"
    return text


def _visit_time_window_satisfied(plan: Mapping[str, Any], window: Mapping[str, Any], exact: bool = False) -> bool:
    target = str(window.get("poi") or window.get("target") or window.get("name") or "").strip()
    if not target:
        return False
    located = _find_activity_day_for_domain(
        plan,
        target,
        str(window.get("activity_domain") or ""),
        exact=exact,
    )
    if not located:
        return False
    _, activity = located
    start = _minutes(activity.get("start_time"))
    end = _minutes(activity.get("end_time"))
    if window.get("start") and window.get("end"):
        if window.get("window_semantics") == "activity_covers":
            return start <= _minutes(window.get("start")) and end >= _minutes(window.get("end"))
        return start >= _minutes(window.get("start")) and end <= _minutes(window.get("end"))
    for event in ("arrive", "leave"):
        rule = window.get(event)
        if not isinstance(rule, Mapping):
            continue
        relation = str(rule.get("relation") or "")
        expected = _minutes(rule.get("time"))
        observed = start if event == "arrive" else end
        if relation == "no_later_than" and observed > expected:
            return False
        if relation == "no_earlier_than" and observed < expected:
            return False
    return True


def _dedupe_restaurants(plan: dict) -> dict:
    seen: set[str] = set()
    removed: List[dict] = []
    for day in plan.get("itinerary", []) or []:
        kept = []
        for activity in day.get("activities", []) or []:
            if not isinstance(activity, dict) or activity.get("type") not in {"breakfast", "lunch", "dinner"}:
                kept.append(activity)
                continue
            key = _norm_name(activity.get("position") or activity.get("name"))
            if key and key in seen:
                removed.append(
                    {
                        "day": day.get("day"),
                        "position": activity.get("position"),
                        "type": activity.get("type"),
                        "reason": "duplicate_restaurant",
                    }
                )
                continue
            if key:
                seen.add(key)
            kept.append(activity)
        day["activities"] = kept
    return {"removed": removed}


def _dedupe_attractions(plan: dict, context: ToolContext) -> dict:
    required = _required_activity_names(plan, context)
    seen: set[str] = set()
    removed: List[dict] = []
    for day in plan.get("itinerary", []) or []:
        kept = []
        for activity in day.get("activities", []) or []:
            if not isinstance(activity, dict) or activity.get("type") != "attraction":
                kept.append(activity)
                continue
            key = _norm_name(activity.get("position") or activity.get("name"))
            if key and key in seen:
                removed.append(
                    {
                        "day": day.get("day"),
                        "position": activity.get("position"),
                        "type": activity.get("type"),
                        "reason": "duplicate_attraction",
                    }
                )
                continue
            if key:
                seen.add(key)
            kept.append(activity)
        day["activities"] = kept
    if not removed:
        return {"removed": removed}
    for name in required:
        if _find_activity_day(plan, name):
            continue
        # If a required duplicate was pruned, keep exactly one occurrence by
        # restoring the earliest removed matching activity.
        wanted = _norm_name(name)
        restored = None
        for item in removed:
            if _norm_name(item.get("position")) == wanted:
                restored = item
                break
        if restored:
            day = _day_by_number(plan, restored.get("day"))
            if day is not None:
                record = _find_attraction_record(context, str(restored.get("position") or name))
                if record:
                    activity = make_activity(record, "attraction", context.task)
                    activity["position"] = _candidate_name(record) or str(restored.get("position") or name)
                    activity["start_time"] = "14:00"
                    activity["end_time"] = "15:00"
                    activity["transports"] = []
                    day.setdefault("activities", []).append(activity)
                    _sort_day(day)
    return {"removed": removed}


def _find_attraction_record(context: ToolContext, name: str) -> Optional[Mapping[str, Any]]:
    records = _canonical_domain_records(context, "attraction")
    needle = _norm_name(name)
    if not needle:
        return None
    for record in records:
        if _norm_name(_candidate_name(record)) == needle:
            return record
    for record in records:
        candidate = _norm_name(_candidate_name(record))
        if min(len(candidate), len(needle)) >= 8 and (candidate in needle or needle in candidate):
            return record
    return None


def _ensure_required_named_entities(plan: dict, context: ToolContext) -> List[dict]:
    changes: List[dict] = []
    for constraint in _all_constraints(context.task, include_or_groups=False):
        if "forbid" in str(getattr(constraint, "operator", "") or ""):
            continue
        kind = str(getattr(constraint, "kind", "") or "")
        domain = {"attraction_name": "attraction", "restaurant_name": "restaurant", "hotel_name": "hotel"}.get(kind)
        if not domain:
            continue
        values = [str(value).strip() for value in _as_list(getattr(constraint, "value", None)) if str(value).strip()]
        strict = _hard_logic_exact_constraint(constraint)
        if str(getattr(constraint, "operator", "") or "") == "require_any" and len(values) > 1:
            if any(_find_activity_day_for_domain(plan, value, domain, exact=strict) for value in values):
                continue
            values = values[:1]
        for name in values:
            change = _ensure_named_entity(plan, context, domain, name, strict=strict)
            if change:
                change["constraint_kind"] = kind
                changes.append(change)
    for constraint in _all_constraints(context.task, include_or_groups=False):
        kind = str(getattr(constraint, "kind", "") or "")
        if kind not in {"visit_time_window", "visit_duration"} or not isinstance(getattr(constraint, "value", None), Mapping):
            continue
        value = dict(getattr(constraint, "value", {}) or {})
        target = str(value.get("poi") or value.get("target") or value.get("name") or "").strip()
        strict = _hard_logic_exact_constraint(constraint)
        domain = str(
            value.get("activity_domain")
            or (getattr(constraint, "metadata", {}) or {}).get("activity_domain")
            or _domain_for_required_target(context, target)
        )
        if not target or _find_activity_day_for_domain(plan, target, domain, exact=strict):
            continue
        change = _ensure_named_entity(plan, context, domain, target, strict=strict)
        if change:
            change["constraint_kind"] = kind
            changes.append(change)
    return changes


def _ensure_required_property_entities(plan: dict, context: ToolContext) -> List[dict]:
    changes: List[dict] = []
    for constraint in _all_constraints(context.task, include_or_groups=False):
        if "forbid" in str(getattr(constraint, "operator", "") or ""):
            continue
        kind = str(getattr(constraint, "kind", "") or "")
        domain = {"restaurant_cuisine": "restaurant", "attraction_type": "attraction", "hotel_feature": "hotel"}.get(kind)
        if not domain:
            continue
        values = [str(value).strip() for value in _as_list(getattr(constraint, "value", None)) if str(value).strip()]
        if not values:
            continue
        operator = str(getattr(constraint, "operator", "") or "")
        if operator == "require_any":
            if any(_property_present(plan, context, domain, value) for value in values):
                continue
            selected_value = _best_property_value(context, domain, values)
            values = [selected_value] if selected_value else values[:1]
        for value in values:
            if _property_present(plan, context, domain, value):
                continue
            record = _find_property_record(context, domain, value)
            if not record:
                changes.append({"domain": domain, "property": value, "missing_candidate": True, "constraint_kind": kind})
                continue
            change = _insert_record_entity(plan, context, domain, record, property_value=value)
            if change:
                change["constraint_kind"] = kind
                changes.append(change)
    return changes


def _remove_forbidden_property_entities(plan: dict, context: ToolContext) -> List[dict]:
    removed: List[dict] = []
    for constraint in _all_constraints(context.task, include_or_groups=False):
        operator = str(getattr(constraint, "operator", "") or "")
        if "forbid" not in operator:
            continue
        kind = str(getattr(constraint, "kind", "") or "")
        domain = {"restaurant_cuisine": "restaurant", "attraction_type": "attraction", "hotel_feature": "hotel"}.get(kind)
        if not domain:
            continue
        for value in [str(item).strip() for item in _as_list(getattr(constraint, "value", None)) if str(item).strip()]:
            removed.extend(_remove_property_entities(plan, context, domain, value, kind))
    return removed


def _remove_property_entities(plan: dict, context: ToolContext, domain: str, value: str, kind: str) -> List[dict]:
    wanted_type = {
        "restaurant": {"breakfast", "lunch", "dinner"},
        "attraction": {"attraction"},
        "hotel": {"accommodation"},
    }.get(domain, set())
    keys = {
        "restaurant": ("cuisine", "type", "restaurant_type"),
        "attraction": ("type", "attraction_type", "category"),
        "hotel": ("feature", "featurehoteltype", "featureHotelType", "hotel_type"),
    }.get(domain, ())
    removed: List[dict] = []
    cache: Dict[str, List[Mapping[str, Any]]] = {}
    required = _required_activity_names(plan, context)
    for day in plan.get("itinerary", []) or []:
        kept = []
        before_count = len(day.get("activities", []) or [])
        for activity in day.get("activities", []) or []:
            if not isinstance(activity, dict) or activity.get("type") not in wanted_type:
                kept.append(activity)
                continue
            name_key = _norm_name(activity.get("position") or activity.get("name"))
            if name_key in required:
                kept.append(activity)
                continue
            record = _record_for_activity(context, activity, cache)
            if not record or not _record_property_matches(record, value, keys):
                kept.append(activity)
                continue
            removed.append(
                {
                    "day": day.get("day"),
                    "position": activity.get("position") or activity.get("name"),
                    "type": activity.get("type"),
                    "property": value,
                    "constraint_kind": kind,
                    "reason": "forbidden_property",
                }
            )
        day["activities"] = kept
        if len(kept) != before_count:
            _sort_day(day)
            _repair_day_transports(context, day)
    return removed


def _ensure_required_hotel_near_poi(plan: dict, context: ToolContext) -> List[dict]:
    changes: List[dict] = []
    for constraint in _all_constraints(context.task, include_or_groups=False):
        if str(getattr(constraint, "kind", "") or "") != "hotel_near_poi":
            continue
        value = getattr(constraint, "value", None)
        if not isinstance(value, Mapping):
            continue
        change = _ensure_hotel_near_poi(plan, context, dict(value))
        if change:
            changes.append(change)
    return changes


def _reschedule_required_attractions(plan: dict, context: ToolContext) -> List[dict]:
    required = _required_activity_names(plan, context)
    changes: List[dict] = []
    for day in list(plan.get("itinerary", []) or []):
        for activity in list(day.get("activities", []) or []):
            if not isinstance(activity, dict) or activity.get("type") != "attraction":
                continue
            if _norm_name(activity.get("position")) not in required:
                continue
            day_index = _day_index(plan, day)
            day_count = len(plan.get("itinerary", []) or [])
            if not _required_attraction_slot_invalid(day, activity, day_index, day_count):
                continue
            old = {
                "day": day.get("day"),
                "start_time": activity.get("start_time"),
                "end_time": activity.get("end_time"),
            }
            _remove_activity_instance(plan, activity)
            target_day, start, end = _best_required_attraction_slot(plan, context, activity)
            activity["start_time"] = start
            activity["end_time"] = end
            activity["transports"] = []
            target_day.setdefault("activities", []).append(activity)
            _prune_optional_overlaps(target_day, activity, context)
            _sort_day(target_day)
            _repair_day_transports(context, target_day)
            if target_day is not day:
                _sort_day(day)
                _repair_day_transports(context, day)
            changes.append(
                {
                    "position": activity.get("position"),
                    "old": old,
                    "new": {"day": target_day.get("day"), "start_time": start, "end_time": end},
                    "reason": "required_attraction_reschedule",
                }
            )
    return changes


def _required_attraction_slot_invalid(
    day: Mapping[str, Any],
    activity: Mapping[str, Any],
    day_index: int,
    day_count: int,
) -> bool:
    start = str(activity.get("start_time") or "")
    end = str(activity.get("end_time") or "")
    if not start or not end:
        return True
    start_min = _minutes(start)
    end_min = _minutes(end)
    if end_min <= start_min:
        return True
    if not _slot_allowed_by_day_anchors(day, start, end, day_index, day_count):
        return True
    accommodation = _first_activity_of_type(day, "accommodation")
    if accommodation and start_min >= _minutes(accommodation.get("start_time")):
        return True
    return False


def _day_index(plan: Mapping[str, Any], day: Mapping[str, Any]) -> int:
    for index, item in enumerate(plan.get("itinerary", []) or []):
        if item is day:
            return index
    return 0


def _day_by_number(plan: Mapping[str, Any], day_number: Any) -> Optional[dict]:
    for day in plan.get("itinerary", []) or []:
        if isinstance(day, dict) and day.get("day") == day_number:
            return day
    return None


def _ensure_required_visit_order(plan: dict, context: ToolContext) -> List[dict]:
    changes: List[dict] = []
    for constraint in _all_constraints(context.task, include_or_groups=False):
        if str(getattr(constraint, "kind", "") or "") != "visit_order":
            continue
        value = getattr(constraint, "value", None)
        if not isinstance(value, Mapping):
            continue
        before = str(value.get("before") or "").strip()
        after = str(value.get("after") or "").strip()
        if not before or not after:
            continue
        for name in (before, after):
            change = _ensure_named_entity(plan, context, _domain_for_order_name(context, name), name)
            if change:
                change["constraint_kind"] = "visit_order"
                changes.append(change)
        if _global_activity_index(plan, before) < _global_activity_index(plan, after):
            continue
        itinerary = plan.setdefault("itinerary", [{"day": 1, "activities": []}])
        if not itinerary:
            itinerary.append({"day": 1, "activities": []})
        day = itinerary[0]
        before_activity = _activity_for_name(plan, before)
        after_activity = _activity_for_name(plan, after)
        if before_activity is None or after_activity is None:
            continue
        old = {
            before: {"start_time": before_activity.get("start_time"), "end_time": before_activity.get("end_time")},
            after: {"start_time": after_activity.get("start_time"), "end_time": after_activity.get("end_time")},
        }
        _remove_activity_instance(plan, before_activity)
        _remove_activity_instance(plan, after_activity)
        before_activity["start_time"], before_activity["end_time"] = "10:00", "11:00"
        after_activity["start_time"], after_activity["end_time"] = "11:30", "12:30"
        before_activity["transports"] = []
        after_activity["transports"] = []
        day.setdefault("activities", []).extend([before_activity, after_activity])
        _prune_optional_overlaps(day, before_activity, context)
        _prune_optional_overlaps(day, after_activity, context)
        _sort_day(day)
        _repair_day_transports(context, day)
        changes.append({"constraint_kind": "visit_order", "before": before, "after": after, "old": old, "reason": "required_visit_order"})
    return changes


def _ensure_named_entity(plan: dict, context: ToolContext, domain: str, name: str, strict: bool = False) -> Optional[dict]:
    if _find_activity_day_for_domain(plan, name, domain, exact=strict):
        return None
    finder = {
        "attraction": _find_attraction_record,
        "restaurant": _find_restaurant_record,
        "hotel": _find_hotel_record,
    }.get(domain)
    record = _find_exact_named_record(context, domain, name) if strict else (finder(context, name) if finder else None)
    if not record and domain == "restaurant":
        hotel_record = _find_exact_named_record(context, "hotel", name)
        if hotel_record:
            return _insert_hotel_breakfast_entity(plan, context, hotel_record, requested_name=name)
    if not record:
        return {"domain": domain, "name": name, "missing_candidate": True, "strict_hard_logic_name": bool(strict)}
    return _insert_record_entity(plan, context, domain, record, requested_name=name)


def _domain_for_order_name(context: ToolContext, name: str) -> str:
    for domain in ("restaurant", "attraction", "hotel"):
        if _find_exact_named_record(context, domain, name):
            return domain
    for domain, finder in (
        ("restaurant", _find_restaurant_record),
        ("attraction", _find_attraction_record),
        ("hotel", _find_hotel_record),
    ):
        if finder(context, name):
            return domain
    return "attraction"


def _remove_named_entities(plan: dict, domain: str, name: str) -> List[dict]:
    wanted_type = {
        "attraction": {"attraction"},
        "restaurant": {"breakfast", "lunch", "dinner"},
        "hotel": {"accommodation"},
    }.get(domain, set())
    needle = _norm_name(name)
    if not needle:
        return []
    removed: List[dict] = []
    for day in plan.get("itinerary", []) or []:
        kept = []
        for activity in day.get("activities", []) or []:
            if (
                isinstance(activity, dict)
                and activity.get("type") in wanted_type
                and _norm_name(activity.get("position") or activity.get("name")) == needle
            ):
                removed.append({"domain": domain, "name": activity.get("position"), "day": day.get("day"), "reason": "satisfy_or_forbid_branch"})
                continue
            kept.append(activity)
        day["activities"] = kept
    return removed


def _ensure_room_type(plan: dict, context: ToolContext, values: List[str]) -> Optional[dict]:
    wanted = {_room_type_code(value) for value in values if _room_type_code(value)}
    if not wanted or _room_type_constraint_satisfied(plan, values, "eq"):
        return None
    record = _find_hotel_room_type_record(context, wanted)
    if not record:
        return {"domain": "hotel", "room_type": sorted(wanted), "missing_candidate": True}
    changed_days = _replace_hotels_with_record(plan, context, record)
    return {"domain": "hotel", "name": _candidate_name(record), "room_type": sorted(wanted), "days": changed_days}


def _insert_record_entity(
    plan: dict,
    context: ToolContext,
    domain: str,
    record: Mapping[str, Any],
    requested_name: str = "",
    property_value: str = "",
) -> Optional[dict]:
    activity = make_activity(record, domain, context.task)
    activity["position"] = _candidate_name(record) or requested_name or activity.get("position")
    if domain == "attraction":
        day, start, end = _best_required_attraction_slot(plan, context, activity)
        activity["start_time"] = start
        activity["end_time"] = end
        activity["transports"] = []
        day.setdefault("activities", []).append(activity)
        _prune_optional_overlaps(day, activity, context)
        _sort_day(day)
        _repair_day_transports(context, day)
        return {"domain": domain, "name": activity.get("position"), "day": day.get("day"), "start_time": start, "end_time": end, "property": property_value}
    if domain == "restaurant":
        day, meal, start, end = _best_required_restaurant_slot(plan)
        activity["type"] = meal
        activity["start_time"] = start
        activity["end_time"] = end
        activity["transports"] = []
        day.setdefault("activities", []).append(activity)
        _prune_optional_overlaps(day, activity, context)
        _sort_day(day)
        _repair_day_transports(context, day)
        return {"domain": domain, "name": activity.get("position"), "day": day.get("day"), "meal": meal, "property": property_value}
    if domain == "hotel":
        changed_days = _replace_hotels_with_record(plan, context, record)
        return {"domain": domain, "name": activity.get("position"), "days": changed_days, "property": property_value}
    return None


def _insert_hotel_breakfast_entity(
    plan: dict,
    context: ToolContext,
    record: Mapping[str, Any],
    requested_name: str = "",
) -> Optional[dict]:
    slots = [slot for slot in _available_meal_slots(plan) if slot[1] == "breakfast"]
    if not slots:
        required = {_norm_name(name) for name in _required_restaurant_names(context.task)}
        for day in plan.get("itinerary", []) or []:
            activities = day.get("activities", []) or []
            removable = next(
                (
                    activity
                    for activity in activities
                    if isinstance(activity, Mapping)
                    and activity.get("type") == "breakfast"
                    and _norm_name(activity.get("position")) not in required
                ),
                None,
            )
            if removable is None:
                continue
            day["activities"] = [activity for activity in activities if activity is not removable]
            slots = [slot for slot in _available_meal_slots(plan) if slot[1] == "breakfast"]
            if slots:
                break
    if not slots:
        return {
            "domain": "restaurant",
            "name": requested_name or _candidate_name(record),
            "missing_candidate": True,
            "hotel_breakfast": True,
        }
    day, meal, start, end = slots[0]
    people = max(1, int(getattr(context.task, "people_number", 1) or 1))
    activity = {
        "type": meal,
        "position": _candidate_name(record) or requested_name,
        "start_time": start,
        "end_time": end,
        "price": 0.0,
        "cost": 0.0,
        "tickets": people,
        "transports": [],
    }
    day.setdefault("activities", []).append(activity)
    _sort_day(day)
    _repair_day_transports(context, day)
    return {
        "domain": "restaurant",
        "name": activity["position"],
        "day": day.get("day"),
        "meal": meal,
        "hotel_breakfast": True,
    }


def _best_required_restaurant_slot(plan: dict) -> tuple[dict, str, str, str]:
    slots = _available_meal_slots(plan)
    for day, meal, start, end in slots:
        if _slot_available(day, start, end):
            return day, meal, start, end
    itinerary = plan.setdefault("itinerary", [{"day": 1, "activities": []}])
    if not itinerary:
        itinerary.append({"day": 1, "activities": []})
    dynamic = _dynamic_required_meal_slots(itinerary)
    for day, meal, start, end in dynamic:
        if _slot_available(day, start, end):
            return day, meal, start, end
    if dynamic:
        return dynamic[0]
    day = min(itinerary, key=lambda item: sum(1 for activity in item.get("activities", []) or [] if isinstance(activity, Mapping) and activity.get("type") in {"breakfast", "lunch", "dinner"}))
    meal_count = sum(1 for activity in day.get("activities", []) or [] if isinstance(activity, Mapping) and activity.get("type") in {"breakfast", "lunch", "dinner"})
    meal, start, end = [("breakfast", "07:30", "08:15"), ("lunch", "12:00", "13:00"), ("dinner", "18:00", "19:00")][meal_count % 3]
    return day, meal, start, end


def _dynamic_required_meal_slots(itinerary: List[Mapping[str, Any]]) -> List[tuple[dict, str, str, str]]:
    options: List[tuple[int, int, dict, str, str, str]] = []
    for day_index, day in enumerate(itinerary):
        earliest, latest = _local_day_bounds(day, day_index, len(itinerary))
        meal_count = sum(1 for activity in day.get("activities", []) or [] if isinstance(activity, Mapping) and activity.get("type") in {"breakfast", "lunch", "dinner"})
        for meal, nominal_start, nominal_end in (
            ("dinner", 18 * 60, 19 * 60),
            ("lunch", 12 * 60, 13 * 60),
            ("breakfast", 7 * 60 + 30, 8 * 60 + 15),
        ):
            duration = nominal_end - nominal_start
            start_min = max(earliest, nominal_start)
            end_min = start_min + duration
            if end_min > latest:
                continue
            options.append((meal_count, day_index, day, meal, _format_minutes(start_min), _format_minutes(end_min)))
            break
    return [(day, meal, start, end) for _, _, day, meal, start, end in sorted(options, key=lambda item: (item[0], item[1]))]


def _local_day_bounds(day: Mapping[str, Any], day_index: int, day_count: int) -> tuple[int, int]:
    earliest = 7 * 60
    latest = 21 * 60
    if day_index == 0:
        outbound = _first_intercity(day, "outbound")
        if outbound:
            earliest = max(earliest, _minutes(outbound.get("end_time")) + 45)
    if day_index == day_count - 1:
        returned = _first_intercity(day, "return")
        if returned:
            latest = min(latest, _minutes(returned.get("start_time")) - 45)
    accommodation = _first_activity_of_type(day, "accommodation")
    if accommodation:
        latest = min(latest, _minutes(accommodation.get("start_time")) - 30)
    return earliest, latest


def _replace_hotels_with_record(plan: dict, context: ToolContext, record: Mapping[str, Any]) -> List[Any]:
    activity = make_activity(record, "hotel", context.task)
    activity["position"] = _candidate_name(record) or activity.get("position")
    changed = []
    for day in plan.get("itinerary", []) or []:
        for index, existing in enumerate(day.get("activities", []) or []):
            if not isinstance(existing, dict) or existing.get("type") != "accommodation":
                continue
            replacement = dict(activity)
            replacement["start_time"] = existing.get("start_time", replacement.get("start_time", "20:30"))
            replacement["end_time"] = existing.get("end_time", replacement.get("end_time", "23:00"))
            replacement["transports"] = existing.get("transports", [])
            day["activities"][index] = replacement
            changed.append(day.get("day"))
    if changed:
        return changed
    itinerary = plan.setdefault("itinerary", [{"day": 1, "activities": []}])
    if not itinerary:
        itinerary.append({"day": 1, "activities": []})
    itinerary[-1].setdefault("activities", []).append(activity)
    _sort_day(itinerary[-1])
    _repair_day_transports(context, itinerary[-1])
    return [itinerary[-1].get("day")]


def _find_restaurant_record(context: ToolContext, name: str) -> Optional[Mapping[str, Any]]:
    return _find_named_record(context, "restaurant", name)


def _find_hotel_record(context: ToolContext, name: str) -> Optional[Mapping[str, Any]]:
    return _find_named_record(context, "hotel", name)


def _find_exact_named_record(context: ToolContext, domain: str, name: str) -> Optional[Mapping[str, Any]]:
    records = _canonical_domain_records(context, domain)
    needle = _norm_name(name)
    if not needle:
        return None
    for record in records:
        if _norm_name(_candidate_name(record)) == needle:
            return record
    return None


def _find_hotel_room_type_record(context: ToolContext, wanted: set[str]) -> Optional[Mapping[str, Any]]:
    records = list(context.pool.records_for_domain("hotel"))
    records.extend(_environment_records_for_activity_type(context, "accommodation", {}))
    matches = [record for record in records if _room_type_code(_record_value(record, ("room_type", "numbed", "numBed"))) in wanted]
    if not matches:
        return None
    return sorted(matches, key=lambda record: _float_value(_record_value(record, ("price", "Price", "cost")), 10**9))[0]


def _find_named_record(context: ToolContext, domain: str, name: str) -> Optional[Mapping[str, Any]]:
    records = _canonical_domain_records(context, domain)
    needle = _norm_name(name)
    if not needle:
        return None
    for record in records:
        if _norm_name(_candidate_name(record)) == needle:
            return record
    for record in records:
        candidate = _candidate_name(record)
        cand_norm = _norm_name(candidate)
        if min(len(cand_norm), len(needle)) >= 8 and (cand_norm in needle or needle in cand_norm):
            return record
    return None


def _canonical_domain_records(context: ToolContext, domain: str) -> List[Mapping[str, Any]]:
    activity_type = {
        "restaurant": "lunch",
        "hotel": "accommodation",
        "attraction": "attraction",
    }.get(domain, domain)
    environment_records = _environment_records_for_activity_type(context, activity_type, {})
    if environment_records:
        return list(environment_records)
    return list(context.pool.records_for_domain(domain))


def _find_property_record(context: ToolContext, domain: str, value: str) -> Optional[Mapping[str, Any]]:
    activity_type = {"restaurant": "lunch", "hotel": "accommodation", "attraction": "attraction"}.get(domain, domain)
    records = list(context.pool.records_for_domain(domain))
    records.extend(_environment_records_for_activity_type(context, activity_type, {}))
    keys = {
        "restaurant": ("cuisine", "type", "restaurant_type"),
        "attraction": ("type", "attraction_type", "category"),
        "hotel": ("feature", "featurehoteltype", "featureHotelType"),
    }.get(domain, ())
    matches = [record for record in records if _record_property_matches(record, value, keys)]
    if not matches:
        return None
    return sorted(matches, key=lambda record: _float_value(_record_value(record, ("price", "Price", "cost")), 10**9))[0]


def _property_present(plan: Mapping[str, Any], context: ToolContext, domain: str, value: str) -> bool:
    cache: Dict[str, List[Mapping[str, Any]]] = {}
    keys = {
        "restaurant": ("cuisine", "type", "restaurant_type"),
        "attraction": ("type", "attraction_type", "category"),
        "hotel": ("feature", "featurehoteltype", "featureHotelType"),
    }.get(domain, ())
    wanted_type = {
        "restaurant": {"breakfast", "lunch", "dinner"},
        "attraction": {"attraction"},
        "hotel": {"accommodation"},
    }.get(domain, set())
    for day in plan.get("itinerary", []) or []:
        for activity in day.get("activities", []) or []:
            if not isinstance(activity, Mapping) or activity.get("type") not in wanted_type:
                continue
            record = _record_for_activity(context, activity, cache) if domain != "hotel" else _find_record_by_activity_name(
                list(context.pool.records_for_domain("hotel")) + _environment_records_for_activity_type(context, "accommodation", cache),
                activity,
            )
            if record and _record_property_matches(record, value, keys):
                return True
    return False


def _record_property_matches(record: Mapping[str, Any], value: str, keys: tuple[str, ...]) -> bool:
    needle = _canonical_property_value(value)
    if not needle:
        return False
    for key in keys:
        prop = _record_value(record, (key,))
        prop_norm = _canonical_property_value(prop)
        if prop_norm and prop_norm == needle:
            return True
    return False


def _best_property_value(context: ToolContext, domain: str, values: List[str]) -> str:
    candidates = []
    for value in values:
        record = _find_property_record(context, domain, value)
        if record:
            candidates.append((_float_value(_record_value(record, ("price", "Price", "cost")), 10**9), value))
    if candidates:
        return sorted(candidates, key=lambda item: item[0])[0][1]
    return values[0] if values else ""


def _canonical_property_value(value: Any) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    key = text.casefold()
    aliases = {
        "asian": "asian cuisine",
        "beijing": "beijing cuisine",
        "cantonese": "cantonese cuisine",
        "cafe": "coffee shop",
        "coffee shop": "coffee shop",
        "fujian": "fujian cuisine",
        "hainan": "hainan cuisine",
        "hakka": "hakka cuisine",
        "halal": "halal cuisine",
        "hot pot": "hot pot",
        "hubei": "hubei cuisine",
        "huizhou": "huizhou cuisine",
        "hunan": "hunan cuisine",
        "japanese": "japanese cuisine",
        "korean": "korean cuisine",
        "sichuan": "sichuan cuisine",
        "western": "western cuisine",
        "cultural attractions": "cultural landscape",
        "natural scenery": "natural scenery",
        "natural sceneries": "natural scenery",
        "parking lot": "parking lot",
        "free parking": "free parking",
        "swimming pool": "swimming pool",
        "pool": "swimming pool",
        "bed and breakfast": "homestay",
        "bed and breakfast hotel": "homestay",
        "family room": "family room",
        "family rooms": "family room",
        "multifunction hall": "multifunction hall",
        "homestay": "homestay",
    }
    return aliases.get(key, key)


def _room_type_code(value: Any) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip().casefold()
    if text in {"1", "1.0", "single", "single room", "single bed", "singlebed", "singleroom"}:
        return "1"
    if text in {"2", "2.0", "twin", "twin room", "twin bed", "double", "twinbed", "twinroom"}:
        return "2"
    if text in {"3", "3.0", "family", "family room", "family rooms", "familyroom"}:
        return "3"
    return text


def _domain_for_required_target(context: ToolContext, target: str) -> str:
    for domain in ("restaurant", "attraction", "hotel"):
        if _find_named_record(context, domain, target):
            return domain
    return "attraction"


def _all_constraints(task: Any, include_or_groups: bool = True) -> List[Any]:
    constraints = list(getattr(task, "constraints", []) or [])
    if include_or_groups:
        for group in getattr(task, "or_groups", []) or []:
            constraints.extend(list(getattr(group, "constraints", []) or []))
    return constraints


def _required_activity_names(plan: Mapping[str, Any], context: ToolContext) -> set[str]:
    required = set(_required_names(context.task))
    cache: Dict[str, List[Mapping[str, Any]]] = {}
    domain_types = {
        "attraction": {"attraction"},
        "restaurant": {"breakfast", "lunch", "dinner"},
        "hotel": {"accommodation"},
    }
    property_keys = {
        "attraction": ("type", "attraction_type", "category"),
        "restaurant": ("cuisine", "type", "restaurant_type"),
        "hotel": ("feature", "featurehoteltype", "featureHotelType"),
    }
    for constraint in _all_constraints(context.task, include_or_groups=False):
        if "forbid" in str(getattr(constraint, "operator", "") or ""):
            continue
        kind = str(getattr(constraint, "kind", "") or "")
        domain = {"restaurant_cuisine": "restaurant", "attraction_type": "attraction", "hotel_feature": "hotel"}.get(kind)
        if not domain:
            continue
        values = [str(value).strip() for value in _as_list(getattr(constraint, "value", None)) if str(value).strip()]
        for value in values:
            found = False
            for day in plan.get("itinerary", []) or []:
                for activity in day.get("activities", []) or []:
                    if not isinstance(activity, Mapping) or activity.get("type") not in domain_types[domain]:
                        continue
                    record = _record_for_activity(context, activity, cache)
                    if not record or not _record_property_matches(record, value, property_keys[domain]):
                        continue
                    name = _norm_name(activity.get("position") or activity.get("name"))
                    if name:
                        required.add(name)
                    found = True
                    break
                if found:
                    break
    return required


def _global_activity_index(plan: Mapping[str, Any], name: str) -> int:
    needle = _norm_name(name)
    index = 0
    for day in plan.get("itinerary", []) or []:
        for activity in day.get("activities", []) or []:
            if isinstance(activity, Mapping) and _norm_name(activity.get("position") or activity.get("name")) == needle:
                return index
            index += 1
    return 10**9


def _activity_for_name(plan: Mapping[str, Any], name: str) -> Optional[dict]:
    needle = _norm_name(name)
    for day in plan.get("itinerary", []) or []:
        for activity in day.get("activities", []) or []:
            if isinstance(activity, dict) and _norm_name(activity.get("position") or activity.get("name")) == needle:
                return activity
    return None


def _remove_activity_instance(plan: dict, target: Mapping[str, Any]) -> None:
    for day in plan.get("itinerary", []) or []:
        activities = day.get("activities", []) or []
        for index, activity in enumerate(list(activities)):
            if activity is target:
                del activities[index]
                return


def _best_required_attraction_slot(plan: Mapping[str, Any], context: ToolContext, activity: Mapping[str, Any]) -> tuple[dict, str, str]:
    itinerary = list(plan.get("itinerary", []) or [])
    if not itinerary:
        itinerary = [{"day": 1, "activities": []}]
        plan["itinerary"] = itinerary
    slot_starts = ("09:30", "14:00", "10:45", "15:30", "16:45")
    options = []
    for day_index, day in enumerate(itinerary):
        for start in slot_starts:
            end = _format_minutes(_minutes(start) + 60)
            if not _slot_allowed_by_day_anchors(day, start, end, day_index, len(itinerary)):
                continue
            if not _slot_available(day, start, end):
                continue
            options.append((_day_pressure(day), day_index, _minutes(start), day, start, end))
    if options:
        _, _, _, day, start, end = sorted(options, key=lambda item: (item[0], item[1], item[2]))[0]
        return day, start, end
    optional_slot = _best_optional_attraction_replacement_slot(itinerary, context)
    if optional_slot:
        return optional_slot
    day = min(itinerary, key=_day_pressure)
    offset = 90 * sum(1 for item in day.get("activities", []) or [] if isinstance(item, Mapping) and item.get("type") == "attraction")
    start = _format_minutes(min(18 * 60, 9 * 60 + 30 + offset))
    end = _format_minutes(min(23 * 60, _minutes(start) + 60))
    return day, start, end


def _best_optional_attraction_replacement_slot(
    itinerary: List[Mapping[str, Any]],
    context: ToolContext,
) -> Optional[tuple[dict, str, str]]:
    required = _required_names(context.task)
    options = []
    day_count = len(itinerary)
    for day_index, day in enumerate(itinerary):
        for activity in day.get("activities", []) or []:
            if not isinstance(activity, Mapping) or activity.get("type") != "attraction":
                continue
            if _norm_name(activity.get("position")) in required:
                continue
            start = str(activity.get("start_time") or "")
            end = str(activity.get("end_time") or "")
            if not start or not end:
                continue
            if not _slot_allowed_by_day_anchors(day, start, end, day_index, day_count):
                continue
            end_min = _minutes(end)
            accommodation = _first_activity_of_type(day, "accommodation")
            if accommodation and end_min > _minutes(accommodation.get("start_time")) - 15:
                continue
            pressure = _day_pressure(day)
            options.append((pressure, day_index, _minutes(start), day, start, end))
    if not options:
        return None
    _, _, _, day, start, end = sorted(options, key=lambda item: (item[0], item[1], item[2]))[0]
    return day, start, end


def _first_activity_of_type(day: Mapping[str, Any], activity_type: str) -> Optional[Mapping[str, Any]]:
    for activity in day.get("activities", []) or []:
        if isinstance(activity, Mapping) and activity.get("type") == activity_type:
            return activity
    return None


def _slot_allowed_by_day_anchors(day: Mapping[str, Any], start: str, end: str, day_index: int, day_count: int) -> bool:
    start_min = _minutes(start)
    end_min = _minutes(end)
    if day_index == 0:
        outbound = _first_intercity(day, "outbound")
        if outbound and start_min < _minutes(outbound.get("end_time")) + 45:
            return False
    if day_index == day_count - 1:
        returned = _first_intercity(day, "return")
        if returned and end_min > _minutes(returned.get("start_time")) - 45:
            return False
    return True


def _slot_available(day: Mapping[str, Any], start: str, end: str) -> bool:
    start_min = _minutes(start)
    end_min = _minutes(end)
    for existing in day.get("activities", []) or []:
        if not isinstance(existing, Mapping) or _is_intercity(existing):
            continue
        if existing.get("type") == "accommodation":
            buffer = 15
        else:
            buffer = 30
        existing_start = _minutes(existing.get("start_time"))
        existing_end = _minutes(existing.get("end_time"))
        if start_min < existing_end + buffer and end_min > existing_start - buffer:
            return False
    return True


def _day_pressure(day: Mapping[str, Any]) -> int:
    pressure = 0
    for activity in day.get("activities", []) or []:
        if not isinstance(activity, Mapping) or _is_intercity(activity):
            continue
        if activity.get("type") == "accommodation":
            continue
        pressure += 1
    return pressure


def _innercity_transport_cost(plan: Mapping[str, Any]) -> float:
    total = 0.0
    for day in plan.get("itinerary", []) or []:
        for activity in day.get("activities", []) or []:
            if not isinstance(activity, Mapping):
                continue
            for transport in activity.get("transports", []) or []:
                if isinstance(transport, Mapping):
                    total += _float_value(transport.get("cost"), 0.0)
    return total


def _prune_optional_for_innercity_budget(plan: dict, context: ToolContext, limit_override: Optional[float] = None) -> dict:
    limit = limit_override if limit_override is not None else _innercity_budget_limit(context)
    if limit is None:
        return {"removed": [], "normalized_transports": 0}
    removed: List[dict] = []
    normalized_transports = 0
    required = _required_activity_names(plan, context)
    while _innercity_transport_cost(plan) > limit + 1e-6:
        candidate = _largest_optional_transport_activity(plan, required)
        if candidate is None:
            break
        day, index, activity, transport_cost = candidate
        day.setdefault("activities", []).pop(index)
        removed.append(
            {
                "day": day.get("day"),
                "position": activity.get("position") or activity.get("end"),
                "type": activity.get("type"),
                "transport_cost": transport_cost,
                "reason": "innercity_budget_optional_prune",
            }
        )
        for repair_day in plan.get("itinerary", []) or []:
            _sort_day(repair_day)
            _repair_day_transports(context, repair_day)
        normalized_transports += _repair_cross_day_start_transports(plan, context)
        normalized_transports += _normalize_innercity_transport_costs(plan, context)
    return {"removed": removed, "normalized_transports": normalized_transports}


def _replace_hotel_for_innercity_budget(plan: dict, context: ToolContext, limit_override: Optional[float] = None) -> List[dict]:
    limit = limit_override if limit_override is not None else _innercity_budget_limit(context)
    if limit is None or _innercity_transport_cost(plan) <= limit + 1e-6:
        return []
    if _required_hotel_names(context.task):
        return []
    accommodations = [
        activity
        for day in plan.get("itinerary", []) or []
        for activity in day.get("activities", []) or []
        if isinstance(activity, Mapping) and activity.get("type") == "accommodation"
    ]
    if not accommodations:
        return []
    records = _innercity_budget_hotel_candidates(plan, context)
    if not records:
        return []
    best: Optional[tuple[tuple[float, float, float], dict, Mapping[str, Any]]] = None
    current_names = {_norm_name(activity.get("position")) for activity in accommodations}
    for record in records:
        name = _candidate_name(record)
        if not name or _norm_name(name) in current_names:
            continue
        trial = copy.deepcopy(plan)
        _replace_hotels_with_record(trial, context, record)
        for day in trial.get("itinerary", []) or []:
            _sort_day(day)
            _repair_day_transports(context, day)
        _repair_cross_day_start_transports(trial, context)
        _repair_space_chain_transports(trial, context)
        _normalize_innercity_transport_costs(trial, context)
        route_cost = _innercity_transport_cost(trial)
        if route_cost > limit + 1e-6:
            continue
        score = (route_cost, _total_plan_cost(trial), _hotel_record_price(record))
        if best is None or score < best[0]:
            best = (score, trial, record)
    if best is None:
        return []
    _, selected, record = best
    old = [activity.get("position") for activity in accommodations]
    plan.clear()
    plan.update(selected)
    return [
        {
            "old": old,
            "new": _candidate_name(record),
            "reason": "innercity_budget_hotel_replacement",
            "innercity_cost": _innercity_transport_cost(plan),
            "limit": limit,
        }
    ]


def _innercity_budget_hotel_candidates(plan: Mapping[str, Any], context: ToolContext) -> List[Mapping[str, Any]]:
    records = _hotel_budget_candidates(context)
    if not records:
        return []
    try:
        limit = max(30, int(os.getenv("TPC_V2_INNERCITY_HOTEL_SEARCH_LIMIT", "60")))
    except ValueError:
        limit = 60
    anchors = _innercity_budget_anchor_names(plan, context)[:3]
    if not anchors:
        return records[:limit]
    scored: List[tuple[float, float, str, Mapping[str, Any]]] = []
    for record in records:
        name = _candidate_name(record)
        if not name:
            continue
        distances = []
        for anchor in anchors:
            distance = _hotel_distance_to_poi(context, name, anchor)
            if distance is not None and math.isfinite(distance):
                distances.append(distance)
        best_distance = min(distances) if distances else math.inf
        scored.append((best_distance, _hotel_record_price(record), name, record))
    nearest = [item[3] for item in sorted(scored, key=lambda item: item[:3])[:limit]]
    cheap = records[: min(20, len(records))]
    combined: List[Mapping[str, Any]] = []
    seen: set[str] = set()
    for record in nearest + cheap:
        key = _norm_name(_candidate_name(record))
        if not key or key in seen:
            continue
        seen.add(key)
        combined.append(record)
    return combined


def _innercity_budget_anchor_names(plan: Mapping[str, Any], context: ToolContext) -> List[str]:
    anchors: List[str] = []
    for constraint in _all_constraints(context.task, include_or_groups=False):
        kind = str(getattr(constraint, "kind", "") or "")
        value = getattr(constraint, "value", None)
        if kind in {"visit_time_window", "visit_duration", "hotel_near_poi"} and isinstance(value, Mapping):
            target = str(value.get("poi") or value.get("target") or value.get("name") or "").strip()
            if target:
                anchors.append(target)
        elif kind in {"attraction_name", "restaurant_name"}:
            anchors.extend(str(item).strip() for item in _as_list(value) if str(item).strip())
    for day in plan.get("itinerary", []) or []:
        for activity in day.get("activities", []) or []:
            if not isinstance(activity, Mapping):
                continue
            if activity.get("type") in {"attraction", "breakfast", "lunch", "dinner"}:
                name = str(activity.get("position") or activity.get("name") or "").strip()
                if name:
                    anchors.append(name)
            if _is_intercity(activity):
                end = str(activity.get("end") or "").strip()
                start = str(activity.get("start") or "").strip()
                direction = str(activity.get("direction") or "")
                if direction == "outbound" and end:
                    anchors.append(end)
                elif direction == "return" and start:
                    anchors.append(start)
    deduped: List[str] = []
    seen: set[str] = set()
    for anchor in anchors:
        key = _norm_name(anchor)
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(anchor)
    return deduped


def _replace_intercity_for_innercity_budget(plan: dict, context: ToolContext) -> List[dict]:
    limit = _innercity_budget_limit(context)
    if limit is None or _innercity_transport_cost(plan) <= limit + 1e-6:
        return []
    itinerary = plan.get("itinerary", []) or []
    if not itinerary:
        return []
    outbound = _first_intercity(itinerary[0], "outbound")
    returned = _first_intercity(itinerary[-1], "return")
    if not outbound and not returned:
        return []

    outbound_options = _innercity_budget_intercity_candidates(plan, context, "outbound") if outbound else [None]
    return_options = _innercity_budget_intercity_candidates(plan, context, "return") if returned else [None]
    if not outbound_options and outbound:
        outbound_options = [None]
    if not return_options and returned:
        return_options = [None]

    best: Optional[tuple[tuple[float, float], dict, List[dict]]] = None
    best_over_limit: Optional[tuple[tuple[float, float], dict, List[dict]]] = None
    for outbound_record in outbound_options[:3]:
        for return_record in return_options[:3]:
            if outbound_record is None and return_record is None:
                continue
            trial = copy.deepcopy(plan)
            changes: List[dict] = []
            if outbound_record is not None and _replace_intercity_anchor_with_record(trial, context, "outbound", outbound_record):
                changes.append(_intercity_change_log("outbound", outbound, outbound_record))
            if return_record is not None and _replace_intercity_anchor_with_record(trial, context, "return", return_record):
                changes.append(_intercity_change_log("return", returned, return_record))
            if not changes:
                continue
            for day in trial.get("itinerary", []) or []:
                _sort_day(day)
                _repair_day_transports(context, day)
            _repair_cross_day_start_transports(trial, context)
            _repair_space_chain_transports(trial, context)
            _normalize_innercity_transport_costs(trial, context)
            pruned = _prune_optional_for_innercity_budget(trial, context, limit_override=limit)
            if pruned.get("removed"):
                changes.append({"reason": "innercity_budget_after_intercity_prune", "removed": pruned.get("removed")})
            route_cost = _innercity_transport_cost(trial)
            total_cost = _total_plan_cost(trial)
            score = (route_cost, total_cost)
            if route_cost > limit + 1e-6:
                if best_over_limit is None or score < best_over_limit[0]:
                    best_over_limit = (score, trial, changes)
                continue
            if best is None or score < best[0]:
                best = (score, trial, changes)
    if best is None and best_over_limit is not None:
        _score, trial, changes = best_over_limit
        hotel_changes = _replace_hotel_for_innercity_budget(trial, context, limit_override=limit)
        if hotel_changes:
            changes.extend(hotel_changes)
        route_cost = _innercity_transport_cost(trial)
        if route_cost <= limit + 1e-6:
            best = ((route_cost, _total_plan_cost(trial)), trial, changes)
    if best is None:
        return []
    _, selected, changes = best
    plan.clear()
    plan.update(selected)
    return changes


def _innercity_budget_intercity_candidates(plan: Mapping[str, Any], context: ToolContext, direction: str) -> List[Mapping[str, Any]]:
    allowed_modes = _allowed_intercity_modes(context, direction)
    earliest_begin = _return_earliest_begin(plan) if direction == "return" else None
    latest_end = _outbound_latest_end(plan) if direction == "outbound" else None
    records = []
    records.extend(list(context.pool.intercity or []))
    records.extend(_fetch_intercity_records(context, direction, allowed_modes, earliest_begin))
    anchors = _innercity_budget_local_anchor_names(plan, context)[:4]
    seen: set[tuple[str, str]] = set()
    scored: List[tuple[float, float, int, Mapping[str, Any]]] = []
    for record in records:
        if str(record.get("direction") or "").casefold() != direction:
            continue
        mode = _canonical_intercity_mode(record.get("mode") or record.get("type") or "")
        if mode and mode not in allowed_modes:
            continue
        begin = _minutes(record.get("begin_time") or record.get("start_time") or record.get("BeginTime") or _record_raw(record, "BeginTime"))
        end = _minutes(record.get("end_time") or record.get("EndTime") or _record_raw(record, "EndTime"))
        if latest_end is not None and end > latest_end:
            continue
        if earliest_begin is not None and begin < earliest_begin:
            continue
        record_id = str(record.get("id") or record.get("TrainID") or record.get("FlightID") or "")
        key = (direction, record_id or "{}-{}-{}".format(mode, begin, end))
        if key in seen:
            continue
        seen.add(key)
        endpoint = _intercity_local_endpoint(record, direction)
        endpoint_score = _endpoint_distance_score(context, endpoint, anchors)
        scored.append((endpoint_score, _intercity_record_cost(record), begin, record))
    return [item[3] for item in sorted(scored, key=lambda item: item[:3])[:8]]


def _innercity_budget_local_anchor_names(plan: Mapping[str, Any], context: ToolContext) -> List[str]:
    anchors = []
    for name in _innercity_budget_anchor_names(plan, context):
        if _looks_like_intercity_terminal(name):
            continue
        anchors.append(name)
    if anchors:
        return anchors
    return [
        str(activity.get("position") or "").strip()
        for day in plan.get("itinerary", []) or []
        for activity in day.get("activities", []) or []
        if isinstance(activity, Mapping) and activity.get("type") == "accommodation" and str(activity.get("position") or "").strip()
    ]


def _looks_like_intercity_terminal(name: str) -> bool:
    text = str(name or "").casefold()
    return any(token in text for token in ("airport", "railway station", "station"))


def _outbound_latest_end(plan: Mapping[str, Any]) -> Optional[int]:
    itinerary = plan.get("itinerary", []) or []
    if not itinerary:
        return None
    starts = [
        _minutes(activity.get("start_time"))
        for activity in itinerary[0].get("activities", []) or []
        if isinstance(activity, Mapping) and not _is_intercity(activity) and activity.get("type") != "accommodation"
    ]
    return min(starts) - 45 if starts else None


def _return_earliest_begin(plan: Mapping[str, Any]) -> Optional[int]:
    itinerary = plan.get("itinerary", []) or []
    if not itinerary:
        return None
    ends = [
        _minutes(activity.get("end_time"))
        for activity in itinerary[-1].get("activities", []) or []
        if isinstance(activity, Mapping) and not _is_intercity(activity) and activity.get("type") != "accommodation"
    ]
    return max(ends) + 45 if ends else None


def _intercity_local_endpoint(record: Mapping[str, Any], direction: str) -> str:
    if direction == "outbound":
        return str(record.get("end") or record.get("to") or record.get("To") or _record_raw(record, "To") or "").strip()
    return str(record.get("start") or record.get("from") or record.get("From") or _record_raw(record, "From") or "").strip()


def _endpoint_distance_score(context: ToolContext, endpoint: str, anchors: List[str]) -> float:
    if not endpoint:
        return math.inf
    distances = []
    for anchor in anchors:
        if _norm_name(anchor) == _norm_name(endpoint):
            distances.append(0.0)
            continue
        distance = _hotel_distance_to_poi(context, endpoint, anchor)
        if distance is not None and math.isfinite(distance):
            distances.append(distance)
    return min(distances) if distances else math.inf


def _replace_intercity_anchor_with_record(plan: dict, context: ToolContext, direction: str, record: Mapping[str, Any]) -> bool:
    itinerary = plan.get("itinerary", []) or []
    if not itinerary:
        return False
    day = itinerary[0] if direction == "outbound" else itinerary[-1]
    anchor = _first_intercity(day, direction)
    if not anchor:
        return False
    replacement = _intercity_activity(record, context, direction)
    anchor.clear()
    anchor.update(replacement)
    return True


def _intercity_change_log(direction: str, old: Optional[Mapping[str, Any]], record: Mapping[str, Any]) -> dict:
    return {
        "direction": direction,
        "old": (old or {}).get("FlightID") or (old or {}).get("TrainID") or (old or {}).get("id"),
        "new": record.get("FlightID") or record.get("TrainID") or record.get("id"),
        "endpoint": _intercity_local_endpoint(record, direction),
        "reason": "innercity_budget_intercity_replacement",
    }


def _prune_optional_for_category_budget(plan: dict, context: ToolContext, kind: str, limit: float) -> List[dict]:
    type_map = {
        "budget_attraction": {"attraction"},
        "budget_restaurant": {"breakfast", "lunch", "dinner"},
    }
    allowed = type_map.get(kind)
    if not allowed:
        return []
    required = _required_activity_names(plan, context)
    removed: List[dict] = []
    while _plan_cost_for_budget_kind(plan, kind) > limit + 1e-6:
        candidate = _largest_optional_cost_activity(plan, allowed, required)
        if candidate is None:
            break
        day, index, activity, activity_cost = candidate
        day.setdefault("activities", []).pop(index)
        removed.append(
            {
                "day": day.get("day"),
                "position": activity.get("position") or activity.get("name"),
                "type": activity.get("type"),
                "cost": activity_cost,
                "reason": "{}_optional_prune".format(kind),
            }
        )
        _sort_day(day)
        _repair_day_transports(context, day)
    return removed


def _largest_optional_cost_activity(
    plan: Mapping[str, Any],
    allowed_types: set[str],
    required: set[str],
) -> Optional[tuple[dict, int, Mapping[str, Any], float]]:
    best = None
    best_rank = None
    for day in plan.get("itinerary", []) or []:
        for index, activity in enumerate(day.get("activities", []) or []):
            if not isinstance(activity, Mapping):
                continue
            if str(activity.get("type") or "").casefold() not in allowed_types:
                continue
            if _norm_name(activity.get("position") or activity.get("name")) in required:
                continue
            cost = _float_value(activity.get("cost"), 0.0)
            rank = (cost, -index)
            if best is None or rank > best_rank:
                best = (day, index, activity, cost)
                best_rank = rank
    return best


def _replace_hotel_for_budget(plan: dict, context: ToolContext, limit: float) -> Optional[dict]:
    if _required_hotel_names(context.task):
        return None
    current = _plan_cost_for_budget_kind(plan, "budget_hotel")
    if current <= limit + 1e-6:
        return None
    old = [
        activity.get("position")
        for day in plan.get("itinerary", []) or []
        for activity in day.get("activities", []) or []
        if isinstance(activity, Mapping) and activity.get("type") == "accommodation"
    ]
    best: Optional[tuple[tuple[float, float], dict, Mapping[str, Any]]] = None
    for record in _hotel_budget_candidates(context)[:120]:
        trial = copy.deepcopy(plan)
        _replace_hotels_with_record(trial, context, record)
        for day in trial.get("itinerary", []) or []:
            _sort_day(day)
            _repair_day_transports(context, day)
        _repair_cross_day_start_transports(trial, context)
        _repair_space_chain_transports(trial, context)
        _normalize_innercity_transport_costs(trial, context)
        hotel_cost = _plan_cost_for_budget_kind(trial, "budget_hotel")
        if hotel_cost > limit + 1e-6:
            continue
        score = (hotel_cost, _total_plan_cost(trial))
        if best is None or score < best[0]:
            best = (score, trial, record)
    if best is None:
        return None
    _, selected, record = best
    plan.clear()
    plan.update(selected)
    return {
        "old": old,
        "new": _candidate_name(record),
        "reason": "hotel_budget_replacement",
        "hotel_cost": _plan_cost_for_budget_kind(plan, "budget_hotel"),
        "limit": limit,
    }


def _replace_intercity_for_budget(plan: dict, context: ToolContext, limit: float) -> List[dict]:
    if _plan_cost_for_budget_kind(plan, "budget_intercity") <= limit + 1e-6:
        return []
    itinerary = plan.get("itinerary", []) or []
    if not itinerary:
        return []
    changes: List[dict] = []
    for direction, day in (("outbound", itinerary[0]), ("return", itinerary[-1])):
        anchor = _first_intercity(day, direction)
        if not anchor:
            continue
        if direction == "outbound":
            local_starts = [
                _minutes(activity.get("start_time"))
                for activity in day.get("activities", []) or []
                if isinstance(activity, Mapping) and not _is_intercity(activity)
            ]
            latest_end = min(local_starts) - 45 if local_starts else None
            record = _best_intercity_record(context, direction, latest_end=latest_end, allowed_modes=_allowed_intercity_modes(context, direction))
        else:
            local_ends = [
                _minutes(activity.get("end_time"))
                for activity in day.get("activities", []) or []
                if isinstance(activity, Mapping) and not _is_intercity(activity)
            ]
            earliest_begin = max(local_ends) + 45 if local_ends else None
            record = _best_intercity_record(context, direction, earliest_begin=earliest_begin, allowed_modes=_allowed_intercity_modes(context, direction))
        if not record:
            record = _best_intercity_record(context, direction, allowed_modes=_allowed_intercity_modes(context, direction))
        if not record:
            continue
        old = anchor.get("FlightID") or anchor.get("TrainID") or anchor.get("id")
        old_cost = _float_value(anchor.get("cost"), math.inf)
        new_cost = _intercity_record_cost(record)
        if new_cost >= old_cost:
            continue
        old_transports = list(anchor.get("transports") or [])
        anchor.clear()
        anchor.update(_intercity_activity(record, context, direction))
        if direction == "return":
            anchor["transports"] = old_transports
        changes.append({"direction": direction, "old": old, "new": record.get("id"), "old_cost": old_cost, "new_cost": new_cost, "reason": "intercity_budget_replacement"})
        if _plan_cost_for_budget_kind(plan, "budget_intercity") <= limit + 1e-6:
            break
    return changes


def _hotel_budget_candidates(context: ToolContext) -> List[Mapping[str, Any]]:
    records = list(context.pool.records_for_domain("hotel"))
    records.extend(_environment_records_for_activity_type(context, "accommodation", {}))
    deduped: List[Mapping[str, Any]] = []
    seen: set[str] = set()
    for record in records:
        name = _candidate_name(record)
        key = _norm_name(name)
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(record)
    return sorted(deduped, key=lambda record: (_hotel_record_price(record), _candidate_name(record)))


def _hotel_record_price(record: Mapping[str, Any]) -> float:
    for key in ("cost", "price", "rate", "lowestprice", "hotelPrice"):
        value = _record_value(record, (key,))
        price = _float_value(value, math.inf)
        if math.isfinite(price):
            return price
    return 0.0


def _required_hotel_names(task: Any) -> set[str]:
    required: set[str] = set()
    for constraint in _all_constraints(task, include_or_groups=True):
        if str(getattr(constraint, "kind", "") or "") != "hotel_name":
            continue
        operator = str(getattr(constraint, "operator", "") or "")
        if "forbid" in operator:
            continue
        for value in _as_list(getattr(constraint, "value", None)):
            name = str(value or "").strip()
            if name:
                required.add(_norm_name(name))
    return required


def _largest_optional_transport_activity(plan: Mapping[str, Any], required: set[str]) -> Optional[tuple[dict, int, Mapping[str, Any], float]]:
    best: Optional[tuple[dict, int, Mapping[str, Any], float]] = None
    type_rank = {"attraction": 0, "dinner": 1, "lunch": 2, "breakfast": 3}
    for day in plan.get("itinerary", []) or []:
        activities = day.get("activities", []) or []
        for index, activity in enumerate(activities):
            if not _can_prune_for_chronology(activity, required):
                continue
            transport_cost = sum(
                _float_value(transport.get("cost"), 0.0)
                for transport in activity.get("transports", []) or []
                if isinstance(transport, Mapping)
            )
            rank = (transport_cost, -type_rank.get(str(activity.get("type") or ""), 9), -index)
            if best is None:
                best = (day, index, activity, transport_cost)
                best_rank = rank
                continue
            if rank > best_rank:
                best = (day, index, activity, transport_cost)
                best_rank = rank
    return best


def _innercity_budget_limit(context: ToolContext) -> Optional[float]:
    limits: List[float] = []
    for constraint in getattr(context.task, "constraints", []) or []:
        if str(getattr(constraint, "kind", "") or "") != "innercity_budget":
            continue
        operator = str(getattr(constraint, "operator", "") or "")
        if operator not in {"leq", "<=", "less_equal"}:
            continue
        value = _float_value(getattr(constraint, "value", None), math.nan)
        if math.isfinite(value):
            limits.append(value)
    return min(limits) if limits else None


def _total_plan_cost(plan: Mapping[str, Any]) -> float:
    total = _innercity_transport_cost(plan)
    for day in plan.get("itinerary", []) or []:
        for activity in day.get("activities", []) or []:
            if isinstance(activity, Mapping):
                total += _float_value(activity.get("cost"), 0.0)
    return total


def _candidate_name(record: Mapping[str, Any]) -> str:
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


def _restore_locked_entities(plan: dict, source_plan: Mapping[str, Any], metadata: Mapping[str, Any]) -> List[dict]:
    restored: List[dict] = []
    for lock in metadata.get("locked_entities") or []:
        if not isinstance(lock, Mapping):
            continue
        if str(lock.get("domain") or "").casefold() != "hotel":
            continue
        target = str(lock.get("position") or "").strip()
        template = _find_source_activity(source_plan, "accommodation", target)
        if not template:
            continue
        for day in plan.get("itinerary", []) or []:
            for activity in day.get("activities", []) or []:
                if not isinstance(activity, dict) or activity.get("type") != "accommodation":
                    continue
                old = activity.get("position")
                replacement = dict(template)
                replacement["start_time"] = activity.get("start_time", replacement.get("start_time", "20:30"))
                replacement["end_time"] = activity.get("end_time", replacement.get("end_time", "23:00"))
                replacement["transports"] = activity.get("transports", [])
                activity.clear()
                activity.update(replacement)
                if old != target:
                    restored.append({"day": day.get("day"), "old": old, "new": target, "domain": "hotel"})
    for key in ("locked_time_windows", "locked_durations"):
        for lock in metadata.get(key) or []:
            if not isinstance(lock, Mapping):
                continue
            target = str(lock.get("poi") or lock.get("target") or lock.get("name") or "").strip()
            template = _find_source_activity_any(source_plan, target)
            if not template:
                continue
            changed = _upsert_locked_activity(plan, template)
            if changed:
                restored.append({"day": changed.get("day"), "new": template.get("position"), "domain": template.get("type"), "lock": key})
    return restored


def _find_source_activity(plan: Mapping[str, Any], activity_type: str, target: str) -> Optional[dict]:
    target_norm = _norm_name(target)
    fallback = None
    for day in plan.get("itinerary", []) or []:
        for activity in day.get("activities", []) or []:
            if not isinstance(activity, Mapping) or activity.get("type") != activity_type:
                continue
            if fallback is None:
                fallback = dict(activity)
            if target_norm and _norm_name(activity.get("position")) == target_norm:
                return dict(activity)
    return fallback


def _find_source_activity_any(plan: Mapping[str, Any], target: str) -> Optional[dict]:
    target_norm = _norm_name(target)
    if not target_norm:
        return None
    for day in plan.get("itinerary", []) or []:
        for activity in day.get("activities", []) or []:
            if not isinstance(activity, Mapping):
                continue
            if _norm_name(activity.get("position")) == target_norm:
                clone = dict(activity)
                clone["_locked_source_day"] = day.get("day")
                return clone
    return None


def _upsert_locked_activity(plan: dict, template: Mapping[str, Any]) -> Optional[dict]:
    target_norm = _norm_name(template.get("position"))
    if not target_norm:
        return None
    for day in plan.get("itinerary", []) or []:
        activities = day.get("activities", []) or []
        for index, activity in enumerate(activities):
            if isinstance(activity, Mapping) and _norm_name(activity.get("position")) == target_norm:
                replacement = dict(template)
                replacement.pop("_locked_source_day", None)
                replacement["transports"] = activity.get("transports", [])
                activities[index] = replacement
                return day
    itinerary = plan.setdefault("itinerary", [{"day": 1, "activities": []}])
    source_day = template.get("_locked_source_day")
    target_day = None
    for day in itinerary:
        if source_day and day.get("day") == source_day:
            target_day = day
            break
    if target_day is None:
        target_day = itinerary[0]
    replacement = dict(template)
    replacement.pop("_locked_source_day", None)
    replacement["transports"] = []
    target_day.setdefault("activities", []).append(replacement)
    return target_day


def _ensure_intercity_anchors(plan: dict, context: ToolContext) -> List[dict]:
    itinerary = plan.setdefault("itinerary", [])
    if not itinerary:
        itinerary.append({"day": 1, "activities": []})
    while len(itinerary) < max(1, int(getattr(context.task, "days", 1) or 1)):
        itinerary.append({"day": len(itinerary) + 1, "activities": []})
    changes: List[dict] = []
    first_day = itinerary[0]
    last_day = itinerary[-1]
    if not _first_intercity(first_day, "outbound"):
        first_local_start = min(
            [
                _minutes(activity.get("start_time"))
                for activity in first_day.get("activities", []) or []
                if isinstance(activity, Mapping) and not _is_intercity(activity)
            ]
            or [10 * 60]
        )
        record = _best_intercity_record(
            context,
            "outbound",
            latest_end=max(5 * 60, first_local_start - 45),
            allowed_modes=_allowed_intercity_modes(context, "outbound"),
        ) or _best_intercity_record(context, "outbound", allowed_modes=_allowed_intercity_modes(context, "outbound"))
        if record:
            first_day.setdefault("activities", []).insert(0, _intercity_activity(record, context, "outbound"))
            changes.append({"direction": "outbound", "new": record.get("id"), "reason": "missing_intercity_anchor"})
    if not _first_intercity(last_day, "return"):
        latest_local_end = max(
            [
                _minutes(activity.get("end_time"))
                for activity in last_day.get("activities", []) or []
                if isinstance(activity, Mapping) and not _is_intercity(activity)
            ]
            or [17 * 60]
        )
        record = _best_intercity_record(
            context,
            "return",
            earliest_begin=min(23 * 60, latest_local_end + 45),
            allowed_modes=_allowed_intercity_modes(context, "return"),
        ) or _best_intercity_record(context, "return", allowed_modes=_allowed_intercity_modes(context, "return"))
        if record:
            last_day.setdefault("activities", []).append(_intercity_activity(record, context, "return"))
            changes.append({"direction": "return", "new": record.get("id"), "reason": "missing_intercity_anchor"})
    return changes


def _allowed_intercity_modes(context: ToolContext, direction: str) -> set[str]:
    allowed = {"train", "airplane"}
    required: set[str] = set()
    constraints = list(getattr(context.task, "constraints", []) or [])
    for group in getattr(context.task, "or_groups", []) or []:
        constraints.extend(list(getattr(group, "constraints", []) or []))
    has_directional = any(
        getattr(constraint, "kind", "") == "intercity_mode" and _constraint_applies_to_direction(constraint, direction)
        for constraint in constraints
    )
    for constraint in constraints:
        if getattr(constraint, "kind", "") != "intercity_mode":
            continue
        if not _constraint_applies_to_direction(constraint, direction):
            if has_directional and (getattr(constraint, "metadata", {}) or {}).get("source_detail") == "nature_language_llm":
                continue
            if has_directional and not isinstance(getattr(constraint, "value", None), Mapping):
                continue
        modes = {_canonical_intercity_mode(value) for value in _intercity_constraint_values(constraint, direction)}
        modes = {mode for mode in modes if mode in {"train", "airplane"}}
        if not modes:
            continue
        operator = str(getattr(constraint, "operator", "") or "")
        if "forbid" in operator:
            allowed -= modes
        elif operator in {"eq", "require_any", "require_all"}:
            required.update(modes)
    if required:
        allowed &= required
    return allowed or {"train", "airplane"}


def _constraint_applies_to_direction(constraint: Any, direction: str) -> bool:
    value = getattr(constraint, "value", None)
    if isinstance(value, Mapping):
        return direction in value
    metadata = getattr(constraint, "metadata", {}) or {}
    applies = str(metadata.get("llm_applies_to") or metadata.get("applies_to") or "").casefold()
    if not applies:
        return False
    if direction == "outbound":
        return any(token in applies for token in ("destination", "outbound", "go", "to"))
    return any(token in applies for token in ("return", "back", "inbound"))


def _intercity_constraint_values(constraint: Any, direction: str) -> List[Any]:
    value = getattr(constraint, "value", None)
    if isinstance(value, Mapping):
        return _as_list(value.get(direction))
    return _as_list(value)


def _canonical_intercity_mode(value: Any) -> str:
    text = str(value or "").strip().casefold()
    if text in {"flight", "plane", "air", "aircraft"}:
        return "airplane"
    return text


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


def _reschedule_closed_local_activities(plan: dict, context: ToolContext) -> List[dict]:
    changes: List[dict] = []
    cache: Dict[str, List[Mapping[str, Any]]] = {}
    for day in plan.get("itinerary", []) or []:
        for activity in day.get("activities", []) or []:
            if not isinstance(activity, dict) or activity.get("type") not in {"attraction", "breakfast", "lunch", "dinner"}:
                continue
            record = _record_for_activity(context, activity, cache)
            open_time, close_time = _opening_window(record)
            if not open_time or not close_time:
                continue
            start = str(activity.get("start_time") or "")
            end = str(activity.get("end_time") or "")
            if _within_window(start, end, open_time, close_time):
                continue
            duration = max(45, min(180, _minutes(end) - _minutes(start) if end and start else 60))
            replacement = _best_open_slot(activity, open_time, close_time, duration)
            if not replacement:
                continue
            old = {"start_time": activity.get("start_time"), "end_time": activity.get("end_time"), "type": activity.get("type")}
            new_start, new_end, new_type = replacement
            activity["start_time"] = new_start
            activity["end_time"] = new_end
            if new_type:
                activity["type"] = new_type
            activity["transports"] = []
            _prune_optional_overlaps(day, activity, context)
            changes.append({"day": day.get("day"), "position": activity.get("position"), "old": old, "new": {"start_time": new_start, "end_time": new_end, "type": activity.get("type")}})
    return changes


def _prune_closed_optional_activities(plan: dict, context: ToolContext) -> dict:
    required = _required_activity_names(plan, context)
    removed: List[dict] = []
    cache: Dict[str, List[Mapping[str, Any]]] = {}
    for day in plan.get("itinerary", []) or []:
        kept = []
        for activity in day.get("activities", []) or []:
            if not isinstance(activity, dict) or activity.get("type") not in {"attraction", "breakfast", "lunch", "dinner"}:
                kept.append(activity)
                continue
            name_key = _norm_name(activity.get("position") or activity.get("name"))
            if name_key in required:
                kept.append(activity)
                continue
            record = _record_for_activity(context, activity, cache)
            open_time, close_time = _opening_window(record)
            if not open_time or not close_time or _within_window(str(activity.get("start_time") or ""), str(activity.get("end_time") or ""), open_time, close_time):
                kept.append(activity)
                continue
            removed.append(
                {
                    "day": day.get("day"),
                    "position": activity.get("position"),
                    "type": activity.get("type"),
                    "start_time": activity.get("start_time"),
                    "end_time": activity.get("end_time"),
                    "reason": "closed_optional_activity",
                }
            )
        day["activities"] = kept
    return {"removed": removed}


def _record_for_activity(context: ToolContext, activity: Mapping[str, Any], cache: Dict[str, List[Mapping[str, Any]]]) -> Mapping[str, Any]:
    activity_type = activity.get("type")
    name = str(activity.get("position") or "").strip()
    if not name:
        return {}
    domain = "restaurant" if activity_type in {"breakfast", "lunch", "dinner"} else "attraction"
    if domain == "restaurant":
        exact_restaurant = _find_exact_named_record(context, "restaurant", name)
        if _find_exact_named_record(context, "hotel", name) and not exact_restaurant:
            # Some released constraints intentionally use a hotel name as a
            # zero-cost breakfast.  Do not fuzzily bind that name to an
            # unrelated restaurant and reschedule it as lunch or dinner.
            return {}
    records = list(context.pool.records_for_domain(domain))
    records.extend(_environment_records_for_activity_type(context, activity_type, cache))
    needle = _norm_name(name)
    for record in records:
        if _norm_name(_candidate_name(record)) == needle:
            return record
    for record in records:
        candidate = _candidate_name(record)
        cand_norm = _norm_name(candidate)
        if cand_norm and (cand_norm in needle or needle in cand_norm):
            return record
    return {}


def _opening_window(record: Mapping[str, Any]) -> tuple[str, str]:
    if not record:
        return "", ""
    open_time = _clock_value(_record_value(record, ("open_time", "opentime", "OpenTime", "start_time")))
    close_time = _clock_value(_record_value(record, ("close_time", "endtime", "EndTime", "end_time")))
    return open_time, close_time


def _record_value(record: Mapping[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        value = record.get(key)
        if value not in (None, ""):
            return value
    raw = record.get("raw")
    if isinstance(raw, Mapping):
        for key in keys:
            value = raw.get(key)
            if value not in (None, ""):
                return value
    return None


def _clock_value(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    match = re.search(r"([0-2]?\d):([0-5]\d)", text)
    if not match:
        return ""
    return "{:02d}:{:02d}".format(int(match.group(1)), int(match.group(2)))


def _within_window(start: str, end: str, open_time: str, close_time: str) -> bool:
    return _minutes(open_time) <= _minutes(start) and _minutes(end) <= _minutes(close_time)


def _best_open_slot(activity: Mapping[str, Any], open_time: str, close_time: str, duration: int) -> Optional[tuple[str, str, Optional[str]]]:
    activity_type = str(activity.get("type") or "")
    if activity_type in {"breakfast", "lunch", "dinner"}:
        meal_windows = {
            "breakfast": ("06:00", "09:00", "07:30"),
            "lunch": ("11:00", "14:00", "12:00"),
            "dinner": ("17:00", "20:00", "18:00"),
        }
        meal_order = [activity_type] + [
            meal for meal in ("breakfast", "lunch", "dinner") if meal != activity_type
        ]
        for meal in meal_order:
            lower, upper, nominal = meal_windows[meal]
            lower_min = max(_minutes(open_time), _minutes(lower))
            upper_min = min(_minutes(close_time), _minutes(upper))
            slot_duration = min(duration, upper_min - lower_min)
            if slot_duration < 15:
                continue
            start_min = min(
                max(lower_min, _minutes(nominal)),
                upper_min - slot_duration,
            )
            return _format_minutes(start_min), _format_minutes(start_min + slot_duration), meal
        return None
    else:
        slots = [(None, activity.get("start_time") or ""), (None, "09:30"), (None, "10:00"), (None, "14:00"), (None, open_time)]
    for slot_type, start in slots:
        start_min = max(_minutes(open_time), _minutes(start))
        end_min = start_min + duration
        if end_min <= _minutes(close_time):
            return _format_minutes(start_min), _format_minutes(end_min), slot_type
    start_min = _minutes(open_time)
    end_min = min(_minutes(close_time), start_min + max(45, min(60, duration)))
    if end_min > start_min:
        return _format_minutes(start_min), _format_minutes(end_min), "lunch" if activity_type in {"breakfast", "lunch", "dinner"} else None
    return None


def _prune_chronology_blockers(plan: dict, context: ToolContext) -> dict:
    required = _required_activity_names(plan, context)
    removed = []
    for day in plan.get("itinerary", []) or []:
        activities = list(day.get("activities", []) or [])
        changed = True
        while changed:
            changed = False
            for index, activity in enumerate(list(activities)):
                if not isinstance(activity, dict) or _is_intercity(activity):
                    continue
                start = _minutes(activity.get("start_time"))
                incoming_end = _incoming_transport_end(activity)
                previous_end = _minutes(activities[index - 1].get("end_time")) if index > 0 and isinstance(activities[index - 1], Mapping) else -1
                if max(incoming_end, previous_end) <= start:
                    continue
                previous = activities[index - 1] if index > 0 else None
                drop_index = None
                if _can_prune_for_chronology(previous, required):
                    drop_index = index - 1
                elif _can_prune_for_chronology(activity, required):
                    drop_index = index
                if drop_index is None:
                    continue
                dropped = activities.pop(drop_index)
                removed.append(
                    {
                        "day": day.get("day"),
                        "position": dropped.get("position") or dropped.get("end"),
                        "type": dropped.get("type"),
                        "reason": "chronology_blocker",
                    }
                )
                changed = True
                break
        if len(activities) != len(day.get("activities", []) or []):
            day["activities"] = activities
    return {"removed": removed}


def _shift_required_late_arrivals(plan: dict, context: ToolContext) -> List[dict]:
    required = _required_activity_names(plan, context)
    time_window_targets = _time_window_target_names(context.task)
    changes: List[dict] = []
    for day in plan.get("itinerary", []) or []:
        for activity in day.get("activities", []) or []:
            if not isinstance(activity, dict) or _is_intercity(activity):
                continue
            activity_key = _norm_name(activity.get("position"))
            if activity_key not in required:
                continue
            if activity_key in time_window_targets:
                continue
            start = _minutes(activity.get("start_time"))
            end = _minutes(activity.get("end_time"))
            incoming_end = _incoming_transport_end(activity)
            if incoming_end <= start:
                continue
            if incoming_end - start > 45 and activity_key in time_window_targets:
                continue
            duration = max(30, end - start)
            old = {"start_time": activity.get("start_time"), "end_time": activity.get("end_time")}
            activity["start_time"] = _format_minutes(incoming_end)
            activity["end_time"] = _format_minutes(min(23 * 60 + 59, incoming_end + duration))
            _prune_optional_overlaps(day, activity, context)
            changes.append({"day": day.get("day"), "position": activity.get("position"), "old": old, "new": {"start_time": activity.get("start_time"), "end_time": activity.get("end_time")}, "reason": "late_required_arrival"})
    return changes


def _shift_late_arrivals_after_transport(plan: dict, context: ToolContext) -> List[dict]:
    time_window_targets = _time_window_target_names(context.task)
    changes: List[dict] = []
    for day in plan.get("itinerary", []) or []:
        for activity in day.get("activities", []) or []:
            if not isinstance(activity, dict) or _is_intercity(activity):
                continue
            if _norm_name(activity.get("position")) in time_window_targets:
                continue
            start = _minutes(activity.get("start_time"))
            end = _minutes(activity.get("end_time"))
            incoming_end = _incoming_transport_end(activity)
            if incoming_end < 0 or incoming_end <= start:
                continue
            duration = max(30, end - start)
            old = {"start_time": activity.get("start_time"), "end_time": activity.get("end_time")}
            activity["start_time"] = _format_minutes(min(incoming_end, 23 * 60 + 30))
            activity["end_time"] = _format_minutes(min(23 * 60 + 59, _minutes(activity["start_time"]) + duration))
            changes.append(
                {
                    "day": day.get("day"),
                    "position": activity.get("position"),
                    "old": old,
                    "new": {"start_time": activity.get("start_time"), "end_time": activity.get("end_time")},
                    "reason": "late_transport_arrival",
                }
            )
    return changes


def _prune_return_departure_conflicts(plan: dict, context: ToolContext) -> dict:
    required = _required_activity_names(plan, context)
    removed = []
    for day in plan.get("itinerary", []) or []:
        returned = _first_intercity(day, "return")
        if not returned:
            continue
        depart = _minutes(returned.get("start_time"))
        kept = []
        for activity in day.get("activities", []) or []:
            if activity is returned or not isinstance(activity, Mapping) or _is_intercity(activity):
                kept.append(activity)
                continue
            if _minutes(activity.get("end_time")) > depart and _can_prune_for_chronology(activity, required):
                removed.append(
                    {
                        "day": day.get("day"),
                        "position": activity.get("position"),
                        "type": activity.get("type"),
                        "reason": "return_departure_conflict",
                    }
                )
                continue
            kept.append(activity)
        if len(kept) != len(day.get("activities", []) or []):
            day["activities"] = kept
    return {"removed": removed}


def _repair_return_transport_arrival_conflicts(plan: dict, context: ToolContext) -> List[dict]:
    changes: List[dict] = []
    required = _required_activity_names(plan, context)
    for day in plan.get("itinerary", []) or []:
        activities = list(day.get("activities", []) or [])
        for index, activity in enumerate(list(activities)):
            if not isinstance(activity, dict) or not _is_intercity(activity):
                continue
            if str(activity.get("direction") or "").casefold() != "return":
                continue
            depart = _minutes(activity.get("start_time"))
            incoming_end = _incoming_transport_end(activity)
            if incoming_end < 0 or incoming_end <= depart:
                continue
            replacement = _best_intercity_record(
                context,
                "return",
                earliest_begin=incoming_end,
                allowed_modes=_allowed_intercity_modes(context, "return"),
            )
            old_id = _intercity_id(activity)
            if replacement and str(replacement.get("id") or "") != old_id:
                activity.clear()
                activity.update(_intercity_activity(replacement, context, "return"))
                activity["transports"] = []
                changes.append(
                    {
                        "day": day.get("day"),
                        "old": old_id,
                        "new": replacement.get("id"),
                        "incoming_end": _format_minutes(incoming_end),
                        "reason": "return_transport_arrival_conflict",
                    }
                )
                continue
            drop_index = _drop_before_return_conflict_index(activities, index, required)
            if drop_index is None:
                continue
            dropped = activities.pop(drop_index)
            day["activities"] = activities
            changes.append(
                {
                    "day": day.get("day"),
                    "position": dropped.get("position") or dropped.get("end"),
                    "type": dropped.get("type"),
                    "incoming_end": _format_minutes(incoming_end),
                    "return_start": activity.get("start_time"),
                    "reason": "drop_optional_before_return_transport_conflict",
                }
            )
            break
    return changes


def _drop_before_return_conflict_index(activities: list, return_index: int, required: set[str]) -> Optional[int]:
    for preferred_type in ("attraction", "dinner", "lunch", "breakfast"):
        for index in range(return_index - 1, -1, -1):
            activity = activities[index]
            if not isinstance(activity, dict) or activity.get("type") != preferred_type:
                continue
            if _norm_name(activity.get("position")) in required:
                continue
            return index
    return None


def _intercity_id(activity: Mapping[str, Any]) -> str:
    return str(activity.get("FlightID") or activity.get("TrainID") or activity.get("id") or "").strip()


def _prune_missing_transport_optionals(plan: dict, context: ToolContext) -> dict:
    required = _required_activity_names(plan, context)
    removed = []
    for day in plan.get("itinerary", []) or []:
        activities = list(day.get("activities", []) or [])
        kept = []
        previous_location = ""
        for activity in activities:
            if not isinstance(activity, Mapping):
                kept.append(activity)
                continue
            current_location = _transport_origin(activity)
            if (
                previous_location
                and current_location
                and not _same_place(previous_location, current_location)
                and not activity.get("transports")
                and _can_prune_for_chronology(activity, required)
            ):
                removed.append(
                    {
                        "day": day.get("day"),
                        "position": activity.get("position") or activity.get("end"),
                        "type": activity.get("type"),
                        "reason": "missing_transport_optional",
                    }
                )
                continue
            kept.append(activity)
            previous_location = _transport_destination(activity) or previous_location
        if len(kept) != len(activities):
            day["activities"] = kept
    return {"removed": removed}


def _can_prune_for_chronology(activity: Any, required: set[str]) -> bool:
    if not isinstance(activity, Mapping) or _is_intercity(activity):
        return False
    if activity.get("type") not in {"attraction", "breakfast", "lunch", "dinner"}:
        return False
    return _norm_name(activity.get("position")) not in required


def _repair_cross_day_start_transports(plan: Mapping[str, Any], context: ToolContext) -> int:
    itinerary = plan.get("itinerary", []) or []
    changed = 0
    previous_location = ""
    for day in itinerary:
        activities = [activity for activity in day.get("activities", []) or [] if isinstance(activity, dict)]
        if not activities:
            continue
        first = activities[0]
        current_location = _transport_origin(first)
        if previous_location and current_location and not _same_place(previous_location, current_location):
            transports = first.get("transports") or []
            valid = (
                bool(transports)
                and transports[0].get("start") == previous_location
                and transports[-1].get("end") == current_location
                and not _route_has_unrealistic_walk(transports, requested_mode="")
                and _route_matches_current_goto(context, transports)
            )
            if not valid:
                departure = _format_minutes(max(0, _minutes(first.get("start_time")) - 90))
                first["transports"] = _goto(context, previous_location, current_location, departure)
                changed += 1
        previous_location = _transport_destination(activities[-1]) or previous_location
    return changed


def _repair_space_chain_transports(plan: Mapping[str, Any], context: ToolContext) -> int:
    changed = 0
    previous_location = ""
    for day in plan.get("itinerary", []) or []:
        previous_end_time = ""
        for activity_index, activity in enumerate(day.get("activities", []) or []):
            if not isinstance(activity, dict):
                continue
            current_location = _transport_origin(activity)
            if previous_location and current_location and not _same_place(previous_location, current_location):
                transports = activity.get("transports") or []
                valid = (
                    bool(transports)
                    and transports[0].get("start") == previous_location
                    and transports[-1].get("end") == current_location
                    and not _route_has_unrealistic_walk(transports, requested_mode="")
                    and _route_matches_current_goto(context, transports)
                )
                if not valid:
                    departure = previous_end_time
                    if not departure and activity_index == 0:
                        departure = _format_minutes(max(0, _minutes(activity.get("start_time")) - 90))
                    activity["transports"] = _goto(
                        context,
                        previous_location,
                        current_location,
                        departure or activity.get("start_time"),
                    )
                    changed += 1
            previous_location = _transport_destination(activity) or current_location or previous_location
            previous_end_time = str(activity.get("end_time") or previous_end_time or "")
    return changed


def _route_matches_current_goto(context: ToolContext, transports: Any) -> bool:
    if not isinstance(transports, list) or not transports:
        return False
    first = transports[0] if isinstance(transports[0], Mapping) else {}
    last = transports[-1] if isinstance(transports[-1], Mapping) else {}
    start = str(first.get("start") or "").strip()
    end = str(last.get("end") or "").strip()
    start_time = str(first.get("start_time") or "00:00")
    if not start or not end:
        return False
    mode = ""
    if len(transports) == 3:
        mode = "metro"
    elif len(transports) == 1:
        mode = str(first.get("mode") or first.get("type") or "").strip().casefold()
        if mode not in {"walk", "taxi"}:
            return False
    else:
        return False
    try:
        expected = _raw_goto(context, start, end, start_time, mode)
    except Exception:
        return False
    expected = _canonicalize_innercity_segments(context, expected, mode)
    if len(expected) != len(transports):
        return False
    for actual, wanted in zip(transports, expected):
        if not isinstance(actual, Mapping) or not isinstance(wanted, Mapping):
            return False
        for key in ("start", "end", "start_time", "end_time", "mode"):
            if str(actual.get(key) or "") != str(wanted.get(key) or ""):
                return False
        if abs(_float_value(actual.get("price"), 0.0) - _float_value(wanted.get("price"), _float_value(wanted.get("cost"), 0.0))) > 0.1:
            return False
        if abs(_float_value(actual.get("distance"), 0.0) - _float_value(wanted.get("distance"), 0.0)) > 0.1:
            return False
    return True


def _transport_destination(activity: Mapping[str, Any]) -> str:
    if not isinstance(activity, Mapping):
        return ""
    if _is_intercity(activity):
        return str(activity.get("end") or activity.get("position") or "").strip()
    return str(activity.get("position") or activity.get("end") or activity.get("name") or "").strip()


def _transport_origin(activity: Mapping[str, Any]) -> str:
    if not isinstance(activity, Mapping):
        return ""
    if _is_intercity(activity):
        return str(activity.get("start") or activity.get("position") or "").strip()
    return str(activity.get("position") or activity.get("start") or activity.get("name") or "").strip()


def _same_place(left: Any, right: Any) -> bool:
    return _norm_name(left) == _norm_name(right)


def _normalize_intercity_anchors(plan: dict, context: ToolContext) -> List[dict]:
    changes: List[dict] = []
    itinerary = plan.get("itinerary", []) or []
    if not itinerary:
        return changes
    first_day = itinerary[0]
    last_day = itinerary[-1]
    outbound = _first_intercity(first_day, "outbound")
    if outbound:
        local_starts = [
            _minutes(activity.get("start_time"))
            for activity in first_day.get("activities", []) or []
            if isinstance(activity, dict) and not _is_intercity(activity)
        ]
        required_count = len(_required_restaurant_names(context.task))
        current_arrival = _minutes(outbound.get("end_time"))
        needs_earlier = any(start < current_arrival for start in local_starts) or (required_count >= 2 and current_arrival > 11 * 60)
        if needs_earlier:
            latest_arrival = min([10 * 60 + 30] + [max(5 * 60, start - 30) for start in local_starts])
            replacement = _best_intercity_record(context, "outbound", latest_end=latest_arrival, earliest_begin=5 * 60)
            if replacement:
                old_id = outbound.get("FlightID") or outbound.get("TrainID")
                outbound.clear()
                outbound.update(_intercity_activity(replacement, context, "outbound"))
                changes.append({"direction": "outbound", "old": old_id, "new": replacement.get("id"), "reason": "earlier_arrival"})
    returned = _first_intercity(last_day, "return")
    if returned:
        return_start = _minutes(returned.get("start_time"))
        local_ends = [
            _minutes(activity.get("end_time"))
            for activity in last_day.get("activities", []) or []
            if isinstance(activity, dict) and not _is_intercity(activity)
        ]
        latest_local_end = max(local_ends or [-1])
        if latest_local_end >= 0 and latest_local_end > return_start:
            replacement = _best_intercity_record(context, "return", earliest_begin=min(23 * 60, latest_local_end + 45))
            if replacement:
                old_id = returned.get("FlightID") or returned.get("TrainID")
                old_transports = list(returned.get("transports") or [])
                returned.clear()
                returned.update(_intercity_activity(replacement, context, "return"))
                returned["transports"] = old_transports
                changes.append({"direction": "return", "old": old_id, "new": replacement.get("id"), "reason": "return_after_local_activity"})
    return changes


def _enforce_intercity_mode_constraints(plan: dict, context: ToolContext) -> List[dict]:
    itinerary = plan.get("itinerary", []) or []
    if not itinerary:
        return []
    changes: List[dict] = []
    global_required = _required_global_intercity_modes(context)
    if len(global_required) > 1:
        anchors = {
            "outbound": (itinerary[0], _first_intercity(itinerary[0], "outbound")),
            "return": (itinerary[-1], _first_intercity(itinerary[-1], "return")),
        }
        mode_counts: Dict[str, int] = {}
        for _direction, (_day, anchor) in anchors.items():
            if anchor:
                mode = _canonical_intercity_mode(anchor.get("type") or anchor.get("mode") or "")
                mode_counts[mode] = mode_counts.get(mode, 0) + 1
        for missing_mode in sorted(global_required - set(mode_counts)):
            replacement_choice = None
            for direction, (day, anchor) in anchors.items():
                if not anchor:
                    continue
                current_mode = _canonical_intercity_mode(anchor.get("type") or anchor.get("mode") or "")
                if current_mode in global_required and mode_counts.get(current_mode, 0) <= 1:
                    continue
                if direction == "outbound":
                    local_starts = [
                        _minutes(activity.get("start_time"))
                        for activity in day.get("activities", []) or []
                        if isinstance(activity, dict) and not _is_intercity(activity)
                    ]
                    record = _best_intercity_record(
                        context,
                        direction,
                        latest_end=(min(local_starts) - 45 if local_starts else None),
                        allowed_modes={missing_mode},
                    )
                else:
                    local_ends = [
                        _minutes(activity.get("end_time"))
                        for activity in day.get("activities", []) or []
                        if isinstance(activity, dict) and not _is_intercity(activity)
                    ]
                    record = _best_intercity_record(
                        context,
                        direction,
                        earliest_begin=(max(local_ends) + 45 if local_ends else None),
                        allowed_modes={missing_mode},
                    )
                if record:
                    replacement_choice = (direction, anchor, current_mode, record)
                    break
            if replacement_choice is None:
                continue
            direction, anchor, old_mode, record = replacement_choice
            old = anchor.get("FlightID") or anchor.get("TrainID") or anchor.get("id")
            old_transports = list(anchor.get("transports") or [])
            anchor.clear()
            anchor.update(_intercity_activity(record, context, direction))
            if direction == "return":
                anchor["transports"] = old_transports
            mode_counts[old_mode] = max(0, mode_counts.get(old_mode, 1) - 1)
            mode_counts[missing_mode] = mode_counts.get(missing_mode, 0) + 1
            changes.append(
                {
                    "direction": direction,
                    "old": old,
                    "old_mode": old_mode,
                    "new": record.get("id"),
                    "new_mode": missing_mode,
                    "reason": "global_intercity_mode_coverage",
                }
            )
    for direction, day in (("outbound", itinerary[0]), ("return", itinerary[-1])):
        anchor = _first_intercity(day, direction)
        if not anchor:
            continue
        allowed = _allowed_intercity_modes(context, direction)
        current_mode = _canonical_intercity_mode(anchor.get("type") or anchor.get("mode") or "")
        if current_mode in allowed:
            continue
        if direction == "outbound":
            local_starts = [
                _minutes(activity.get("start_time"))
                for activity in day.get("activities", []) or []
                if isinstance(activity, dict) and not _is_intercity(activity)
            ]
            latest_end = min(local_starts) - 45 if local_starts else None
            record = _best_intercity_record(context, direction, latest_end=latest_end, allowed_modes=allowed) or _best_intercity_record(context, direction, allowed_modes=allowed)
        else:
            local_ends = [
                _minutes(activity.get("end_time"))
                for activity in day.get("activities", []) or []
                if isinstance(activity, dict) and not _is_intercity(activity)
            ]
            earliest_begin = max(local_ends) + 45 if local_ends else None
            record = _best_intercity_record(context, direction, earliest_begin=earliest_begin, allowed_modes=allowed) or _best_intercity_record(context, direction, allowed_modes=allowed)
        if not record:
            continue
        old = anchor.get("FlightID") or anchor.get("TrainID") or anchor.get("id")
        old_mode = anchor.get("type") or anchor.get("mode")
        old_transports = list(anchor.get("transports") or [])
        anchor.clear()
        anchor.update(_intercity_activity(record, context, direction))
        if direction == "return":
            anchor["transports"] = old_transports
        changes.append({"direction": direction, "old": old, "old_mode": old_mode, "new": record.get("id"), "new_mode": record.get("mode") or record.get("type"), "reason": "intercity_mode_constraint"})
    return changes


def _required_global_intercity_modes(context: ToolContext) -> set[str]:
    required: set[str] = set()
    for constraint in _all_constraints(context.task):
        if str(getattr(constraint, "kind", "") or "") != "intercity_mode":
            continue
        if str(getattr(constraint, "operator", "") or "") != "require_all":
            continue
        value = getattr(constraint, "value", None)
        if isinstance(value, Mapping):
            continue
        required.update(
            mode
            for mode in (_canonical_intercity_mode(item) for item in _as_list(value))
            if mode in {"train", "airplane"}
        )
    return required


def _normalize_required_restaurant_meals(plan: dict, context: ToolContext) -> List[dict]:
    protected = _restaurant_time_window_target_names(context.task)
    required = [name for name in _required_restaurant_names(context.task) if _norm_name(name) not in protected]
    if not required:
        return []
    required_set = {_norm_name(name) for name in required}
    itinerary = plan.get("itinerary", []) or []
    found: Dict[str, dict] = {}
    found_days: Dict[str, dict] = {}
    for day in itinerary:
        kept = []
        for activity in day.get("activities", []) or []:
            if (
                isinstance(activity, dict)
                and activity.get("type") in {"breakfast", "lunch", "dinner"}
                and _norm_name(activity.get("position")) in required_set
            ):
                key = _norm_name(activity.get("position"))
                found.setdefault(key, dict(activity))
                found_days.setdefault(key, day)
                continue
            kept.append(activity)
        day["activities"] = kept
    for name in required:
        key = _norm_name(name)
        if key in found:
            continue
        record = _find_exact_named_record(context, "restaurant", name)
        if record:
            activity = make_activity(record, "restaurant", context.task)
            activity["position"] = _candidate_name(record) or name
            found[key] = activity
            continue
        hotel_record = _find_exact_named_record(context, "hotel", name)
        if hotel_record:
            found[key] = {
                "type": "breakfast",
                "position": _candidate_name(hotel_record) or name,
                "start_time": "07:30",
                "end_time": "08:15",
                "price": 0.0,
                "cost": 0.0,
                "tickets": max(1, int(getattr(context.task, "people_number", 1) or 1)),
                "transports": [],
            }
    if not found:
        return []
    slots = _available_meal_slots(plan)
    changes: List[dict] = []
    required_items = [(name, found[_norm_name(name)]) for name in required if _norm_name(name) in found]
    assignment = _required_meal_slot_assignment(context, required_items, slots)
    if assignment is None:
        all_required = {_norm_name(name) for name in _required_restaurant_names(context.task)}
        optional_meals = [
            (day, activity)
            for day in itinerary
            for activity in day.get("activities", []) or []
            if isinstance(activity, dict)
            and activity.get("type") in {"breakfast", "lunch", "dinner"}
            and _norm_name(activity.get("position")) not in all_required
        ]
        removed_optional = []
        for day, activity in optional_meals:
            day["activities"] = [item for item in day.get("activities", []) or [] if item is not activity]
            removed_optional.append((day, activity))
            slots = _available_meal_slots(plan)
            assignment = _required_meal_slot_assignment(context, required_items, slots)
            if assignment is not None:
                changes.extend(
                    {
                        "position": removed.get("position"),
                        "old": {"type": removed.get("type"), "start_time": removed.get("start_time"), "end_time": removed.get("end_time")},
                        "new": None,
                        "reason": "make_room_for_required_restaurant",
                    }
                    for _, removed in removed_optional
                )
                break
        if assignment is None:
            for day, activity in removed_optional:
                day.setdefault("activities", []).append(activity)
            assignment = _required_meal_slot_assignment(context, required_items, _available_meal_slots(plan), allow_partial=True)
    assigned = set()
    for name, activity, slot in assignment or []:
        day, meal_type, start, end = slot
        old = {"type": activity.get("type"), "start_time": activity.get("start_time"), "end_time": activity.get("end_time")}
        activity["type"] = meal_type
        activity["start_time"] = start
        activity["end_time"] = end
        if not _find_exact_named_record(context, "restaurant", str(activity.get("position") or "")):
            activity["price"] = 0.0
            activity["cost"] = 0.0
        activity["transports"] = []
        day.setdefault("activities", []).append(activity)
        assigned.add(_norm_name(name))
        changes.append({"position": activity.get("position"), "old": old, "new": {"type": meal_type, "start_time": start, "end_time": end}})
    # A failed/partial slot assignment must never silently delete a mandatory
    # restaurant. Restore its original grounded activity and make room by
    # pruning only overlapping optional activities; later chronology repair
    # will rebuild its incoming route.
    for name, activity in required_items:
        key = _norm_name(name)
        if key in assigned:
            continue
        day = found_days.get(key) or _best_day_for_restaurant(plan)
        day.setdefault("activities", []).append(activity)
        _prune_optional_overlaps(day, activity, context)
        changes.append(
            {
                "position": activity.get("position"),
                "old": None,
                "new": {
                    "type": activity.get("type"),
                    "start_time": activity.get("start_time"),
                    "end_time": activity.get("end_time"),
                },
                "reason": "restore_unassigned_required_restaurant",
            }
        )
    for day in itinerary:
        _sort_day(day)
    return changes


def _required_meal_slot_assignment(
    context: ToolContext,
    required_items: List[tuple[str, dict]],
    slots: List[tuple],
    allow_partial: bool = False,
) -> Optional[List[tuple[str, dict, tuple]]]:
    ordered = sorted(
        required_items,
        key=lambda item: sum(
            1
            for _, _, start, end in slots
            if _meal_slot_matches_opening_hours(context, item[1], start, end)
        ),
    )

    def search(index: int, remaining: List[tuple]) -> Optional[List[tuple[str, dict, tuple]]]:
        if index >= len(ordered):
            return []
        name, activity = ordered[index]
        for slot_index, slot in enumerate(remaining):
            _, _, start, end = slot
            if not _meal_slot_matches_opening_hours(context, activity, start, end):
                continue
            tail = search(index + 1, remaining[:slot_index] + remaining[slot_index + 1 :])
            if tail is not None:
                return [(name, activity, slot)] + tail
        if allow_partial:
            return search(index + 1, remaining)
        return None

    return search(0, list(slots))


def _dedupe_meal_types(plan: dict, context: ToolContext) -> List[dict]:
    required = {_norm_name(name) for name in _required_restaurant_names(context.task)}
    window_targets = _time_window_target_names(context.task)
    removed: List[dict] = []
    for day in plan.get("itinerary", []) or []:
        by_type: Dict[str, List[dict]] = {}
        for activity in day.get("activities", []) or []:
            if isinstance(activity, dict) and activity.get("type") in {"breakfast", "lunch", "dinner"}:
                by_type.setdefault(str(activity["type"]), []).append(activity)
        drop_ids = set()
        for meal_type, activities in by_type.items():
            if len(activities) <= 1:
                continue
            ranked = sorted(
                activities,
                key=lambda activity: (
                    0 if _norm_name(activity.get("position")) in window_targets else 1,
                    0 if _norm_name(activity.get("position")) in required else 1,
                    _minutes(activity.get("start_time")),
                ),
            )
            for activity in ranked[1:]:
                drop_ids.add(id(activity))
                removed.append(
                    {
                        "day": day.get("day"),
                        "position": activity.get("position"),
                        "type": meal_type,
                        "reason": "duplicate_meal_type",
                    }
                )
        if drop_ids:
            day["activities"] = [
                activity
                for activity in day.get("activities", []) or []
                if id(activity) not in drop_ids
            ]
    return removed


def _meal_slot_matches_opening_hours(
    context: ToolContext,
    activity: Mapping[str, Any],
    start: str,
    end: str,
) -> bool:
    name = str(activity.get("position") or "")
    exact_restaurant = _find_exact_named_record(context, "restaurant", name)
    if _find_exact_named_record(context, "hotel", name) and not exact_restaurant:
        return _minutes(start) >= 6 * 60 and _minutes(end) <= 9 * 60
    record = exact_restaurant or _find_restaurant_record(context, name)
    open_time, close_time = _opening_window(record)
    return not open_time or not close_time or _within_window(start, end, open_time, close_time)


def _enforce_required_time_windows(plan: dict, context: ToolContext) -> List[dict]:
    changes: List[dict] = []
    for target, start, end, strict, domain in _required_time_windows(context.task):
        resolved_domain = str(domain or "").casefold() or _domain_for_required_target(context, target)
        located = _find_activity_day_for_domain(plan, target, resolved_domain, exact=True)
        canonical_exists = bool(_find_exact_named_record(context, resolved_domain, target))
        if resolved_domain == "restaurant" and not canonical_exists:
            canonical_exists = bool(_find_exact_named_record(context, "hotel", target))
        if not located and canonical_exists:
            inserted = _ensure_named_entity(plan, context, resolved_domain, target, strict=True)
            if inserted:
                inserted["reason"] = "exact_time_window_target"
                changes.append(inserted)
            located = _find_activity_day_for_domain(plan, target, resolved_domain, exact=True)
        if not located and not strict:
            located = _find_activity_day_for_domain(plan, target, resolved_domain, exact=False)
        if not located:
            continue
        original_day, activity = located
        if activity.get("type") not in {"accommodation", "attraction", "breakfast", "lunch", "dinner"}:
            continue
        old = {"type": activity.get("type"), "start_time": activity.get("start_time"), "end_time": activity.get("end_time")}
        old["day"] = original_day.get("day")
        if activity.get("type") in {"breakfast", "lunch", "dinner"}:
            activity["type"] = _meal_type_for_start(start)
        scheduled_start, scheduled_end = _clip_window_to_opening_hours(
            context,
            activity,
            start,
            end or start,
        )
        activity["start_time"] = scheduled_start
        activity["end_time"] = scheduled_end
        activity["transports"] = []
        if activity.get("type") == "accommodation":
            if _minutes(activity.get("end_time")) > 20 * 60 + 30:
                activity["start_time"] = _format_minutes(
                    max(_minutes(activity.get("start_time")), 20 * 60 + 30)
                )
            _sort_day(original_day)
            _repair_day_transports(context, original_day)
            _align_window_activity_after_transport(activity)
            changes.append(
                {
                    "position": activity.get("position"),
                    "old": old,
                    "new": {
                        "day": original_day.get("day"),
                        "type": activity.get("type"),
                        "start_time": activity.get("start_time"),
                        "end_time": activity.get("end_time"),
                    },
                    "reason": "required_time_window",
                }
            )
            continue
        _remove_activity_instance(plan, activity)
        target_day = _best_required_window_day(
            plan,
            context,
            activity,
            scheduled_start,
            scheduled_end,
            preferred=original_day,
        )
        target_day.setdefault("activities", []).append(activity)
        _shift_overlapping_required_after_window(target_day, activity, context)
        _prune_optional_overlaps(target_day, activity, context)
        _sort_day(target_day)
        _repair_day_transports(context, target_day)
        _align_window_activity_after_transport(activity)
        if target_day is not original_day:
            _sort_day(original_day)
            _repair_day_transports(context, original_day)
        changes.append({"position": activity.get("position"), "old": old, "new": {"day": target_day.get("day"), "type": activity.get("type"), "start_time": activity.get("start_time"), "end_time": activity.get("end_time")}, "reason": "required_time_window"})
    return changes


def _clip_window_to_opening_hours(
    context: ToolContext,
    activity: Mapping[str, Any],
    start: str,
    end: str,
) -> tuple[str, str]:
    record = _record_for_activity(context, activity, {})
    open_time, close_time = _opening_window(record)
    if not open_time or not close_time:
        return start, end
    clipped_start = max(_minutes(start), _minutes(open_time))
    clipped_end = min(_minutes(end), _minutes(close_time))
    if clipped_end <= clipped_start:
        return start, end
    return _format_minutes(clipped_start), _format_minutes(clipped_end)


def _align_window_activity_after_transport(activity: dict) -> bool:
    arrival = _incoming_transport_end(activity)
    start = _minutes(activity.get("start_time"))
    end = _minutes(activity.get("end_time"))
    if arrival <= start or arrival >= end:
        return False
    activity["start_time"] = _format_minutes(arrival)
    return True


def _shift_overlapping_required_after_window(
    day: dict,
    window_activity: Mapping[str, Any],
    context: ToolContext,
) -> List[dict]:
    required = _required_activity_names({"itinerary": [day]}, context)
    window_targets = _time_window_target_names(context.task)
    window_end = _minutes(window_activity.get("end_time"))
    changes: List[dict] = []
    for activity in day.get("activities", []) or []:
        if (
            not isinstance(activity, dict)
            or activity is window_activity
            or activity.get("type") != "attraction"
        ):
            continue
        name = _norm_name(activity.get("position"))
        if name not in required or name in window_targets:
            continue
        start = _minutes(activity.get("start_time"))
        end = _minutes(activity.get("end_time"))
        if start >= window_end or end <= _minutes(window_activity.get("start_time")):
            continue
        record = _record_for_activity(context, activity, {})
        _, close_time = _opening_window(record)
        latest_end = _minutes(close_time) if close_time else min(23 * 60 + 59, window_end + max(30, end - start))
        new_start = window_end + 5
        new_end = min(latest_end, new_start + max(30, end - start))
        if new_end - new_start < 15:
            continue
        old = {"start_time": activity.get("start_time"), "end_time": activity.get("end_time")}
        activity["start_time"] = _format_minutes(new_start)
        activity["end_time"] = _format_minutes(new_end)
        activity["transports"] = []
        changes.append(
            {
                "position": activity.get("position"),
                "old": old,
                "new": {"start_time": activity["start_time"], "end_time": activity["end_time"]},
                "reason": "required_window_overlap",
            }
        )
    return changes


def _best_required_window_day(
    plan: Mapping[str, Any],
    context: ToolContext,
    activity: Mapping[str, Any],
    start: str,
    end: str,
    preferred: Optional[Mapping[str, Any]] = None,
) -> dict:
    itinerary = [day for day in plan.get("itinerary", []) or [] if isinstance(day, dict)]
    if not itinerary:
        day = {"day": 1, "activities": []}
        plan["itinerary"] = [day]
        return day
    required = _required_activity_names(plan, context)
    options = []
    for index, day in enumerate(itinerary):
        if not _slot_allowed_by_day_anchors(day, start, end, index, len(itinerary)):
            continue
        required_overlap = _required_window_overlap_count(day, activity, start, end, required)
        transport_conflict = _required_window_transport_conflict_count(
            day,
            context,
            activity,
            start,
            end,
            required,
        )
        options.append(
            (
                required_overlap + transport_conflict,
                required_overlap,
                transport_conflict,
                _day_pressure(day),
                0 if day is preferred else 1,
                index,
                day,
            )
        )
    if not options:
        return preferred if isinstance(preferred, dict) else itinerary[0]
    return min(options, key=lambda item: item[:6])[-1]


def _required_window_overlap_count(
    day: Mapping[str, Any],
    moving: Mapping[str, Any],
    start: str,
    end: str,
    required: set[str],
) -> int:
    start_min = _minutes(start)
    end_min = _minutes(end)
    count = 0
    for existing in day.get("activities", []) or []:
        if not isinstance(existing, Mapping) or existing is moving or _is_intercity(existing):
            continue
        if existing.get("type") == "accommodation":
            continue
        name = _norm_name(existing.get("position") or existing.get("name"))
        if name not in required:
            continue
        existing_start = _minutes(existing.get("start_time"))
        existing_end = _minutes(existing.get("end_time"))
        if start_min < existing_end and end_min > existing_start:
            count += 1
    return count


def _required_window_transport_conflict_count(
    day: Mapping[str, Any],
    context: ToolContext,
    moving: Mapping[str, Any],
    start: str,
    end: str,
    required: set[str],
) -> int:
    """Count required activities that cannot be reached around this window."""

    moving_start = _minutes(start)
    moving_end = _minutes(end)
    moving_location = _activity_location(moving, context)
    if not moving_location:
        return 0
    count = 0
    for existing in day.get("activities", []) or []:
        if not isinstance(existing, Mapping) or existing is moving or _is_intercity(existing):
            continue
        name = _norm_name(existing.get("position") or existing.get("name"))
        if name not in required:
            continue
        existing_location = _activity_location(existing, context)
        if not existing_location or _same_name(existing_location, moving_location):
            continue
        existing_start = _minutes(existing.get("start_time"))
        existing_end = _minutes(existing.get("end_time"))
        if existing_end <= moving_start:
            route = _goto(context, existing_location, moving_location, existing.get("end_time"))
            if route and _minutes(route[-1].get("end_time")) > moving_start:
                count += 1
        elif moving_end <= existing_start:
            route = _goto(context, moving_location, existing_location, end)
            if route and _minutes(route[-1].get("end_time")) > existing_start:
                count += 1
    return count


def _required_time_windows(task: Any) -> List[tuple[str, str, str, bool, str]]:
    windows: List[tuple[str, str, str, bool, str]] = []
    for constraint in list(getattr(task, "constraints", []) or []):
        if getattr(constraint, "kind", "") != "visit_time_window" or not isinstance(getattr(constraint, "value", None), Mapping):
            continue
        value = dict(constraint.value)
        target = str(value.get("poi") or value.get("target") or value.get("name") or "").strip()
        start, end = _time_window_bounds(value)
        domain = str(
            value.get("activity_domain")
            or (getattr(constraint, "metadata", {}) or {}).get("activity_domain")
            or ""
        )
        if target and start:
            windows.append((target, start, end, _hard_logic_exact_constraint(constraint), domain))
    return windows


def _time_window_target_names(task: Any) -> set[str]:
    return {
        _norm_name(target)
        for target, _, _, _, _ in _required_time_windows(task)
        if _norm_name(target)
    }


def _time_window_bounds(window: Mapping[str, Any]) -> tuple[str, str]:
    if window.get("start") and window.get("end"):
        return str(window["start"]), str(window["end"])
    if window.get("start") and not window.get("end"):
        event_time = str(window["start"])
        return _format_minutes(max(0, _minutes(event_time) - 60)), event_time
    for event in ("arrive", "leave"):
        rule = window.get(event)
        if isinstance(rule, Mapping) and rule.get("time"):
            event_time = str(rule["time"])
            if event == "leave":
                return _format_minutes(max(0, _minutes(event_time) - 60)), event_time
            return event_time, _format_minutes(min(23 * 60 + 59, _minutes(event_time) + 60))
    return "", ""


def _meal_type_for_start(start: str) -> str:
    minute = _minutes(start)
    if minute < 10 * 60 + 30:
        return "breakfast"
    if minute < 16 * 60 + 30:
        return "lunch"
    return "dinner"


def _enforce_required_durations(plan: dict, context: ToolContext) -> List[dict]:
    changes: List[dict] = []
    for constraint in list(getattr(context.task, "constraints", []) or []):
        if getattr(constraint, "kind", "") != "visit_duration" or not isinstance(getattr(constraint, "value", None), Mapping):
            continue
        value = dict(constraint.value)
        target = str(value.get("poi") or value.get("target") or value.get("name") or "").strip()
        required = _duration_minutes(value)
        if not target or required <= 0:
            continue
        located = _find_activity_day(plan, target, exact=_hard_logic_exact_constraint(constraint))
        if not located:
            continue
        day, activity = located
        start = _minutes(activity.get("start_time"))
        end = _minutes(activity.get("end_time"))
        if end - start >= required:
            continue
        old = {"start_time": activity.get("start_time"), "end_time": activity.get("end_time")}
        activity["end_time"] = _format_minutes(min(23 * 60 + 59, start + required))
        _prune_optional_overlaps(day, activity, context)
        changes.append({"position": activity.get("position"), "old": old, "new": {"start_time": activity.get("start_time"), "end_time": activity.get("end_time")}})
    return changes


def _duration_minutes(value: Mapping[str, Any]) -> int:
    try:
        return int(round(float(value.get("minutes") or value.get("duration") or value.get("min_minutes"))))
    except (TypeError, ValueError):
        return 0


def _find_activity_day(plan: Mapping[str, Any], target: str, exact: bool = False) -> Optional[tuple]:
    needle = _norm_name(target)
    if not needle:
        return None
    for day in plan.get("itinerary", []) or []:
        for activity in day.get("activities", []) or []:
            if not isinstance(activity, dict):
                continue
            if _norm_name(activity.get("position") or activity.get("name")) == needle:
                return day, activity
    if exact:
        return None
    if len(needle) >= 6:
        for day in plan.get("itinerary", []) or []:
            for activity in day.get("activities", []) or []:
                if not isinstance(activity, dict):
                    continue
                name = _norm_name(activity.get("position") or activity.get("name"))
                if name and (needle in name or name in needle):
                    return day, activity
    return None


def _find_activity_day_for_domain(
    plan: Mapping[str, Any],
    target: str,
    domain: str,
    exact: bool = False,
) -> Optional[tuple]:
    allowed_types = {
        "attraction": {"attraction"},
        "restaurant": {"breakfast", "lunch", "dinner"},
        "hotel": {"accommodation"},
    }.get(str(domain or "").casefold())
    if not allowed_types:
        return _find_activity_day(plan, target, exact=exact)
    filtered = {
        **dict(plan),
        "itinerary": [
            {
                **dict(day),
                "activities": [
                    activity
                    for activity in day.get("activities", []) or []
                    if isinstance(activity, dict) and activity.get("type") in allowed_types
                ],
            }
            for day in plan.get("itinerary", []) or []
            if isinstance(day, Mapping)
        ],
    }
    located = _find_activity_day(filtered, target, exact=exact)
    if not located:
        return None
    filtered_day, activity = located
    day_number = filtered_day.get("day")
    for original_day in plan.get("itinerary", []) or []:
        if original_day.get("day") == day_number and activity in (original_day.get("activities", []) or []):
            return original_day, activity
    return None


def _prune_optional_overlaps(day: Mapping[str, Any], locked: Mapping[str, Any], context: ToolContext) -> None:
    required = _required_names(context.task, extra={locked.get("position")})
    locked_start = _minutes(locked.get("start_time"))
    locked_end = _minutes(locked.get("end_time"))
    kept = []
    for activity in day.get("activities", []) or []:
        if activity is locked:
            kept.append(activity)
            continue
        if not isinstance(activity, dict) or activity.get("type") not in {"attraction", "breakfast", "lunch", "dinner"}:
            kept.append(activity)
            continue
        name = activity.get("position")
        if _norm_name(name) in required:
            kept.append(activity)
            continue
        start = _minutes(activity.get("start_time"))
        end = _minutes(activity.get("end_time"))
        if start < locked_end and end > locked_start:
            continue
        kept.append(activity)
    day["activities"] = kept


def _restore_required_restaurants_from_source(plan: dict, source_plan: Mapping[str, Any], context: ToolContext) -> List[dict]:
    required = {_norm_name(name) for name in _required_restaurant_names(context.task)}
    if not required:
        return []
    present = {
        _norm_name(activity.get("position"))
        for day in plan.get("itinerary", []) or []
        for activity in day.get("activities", []) or []
        if isinstance(activity, dict) and activity.get("type") in {"breakfast", "lunch", "dinner"}
    }
    restored = []
    for day in source_plan.get("itinerary", []) or []:
        for activity in day.get("activities", []) or []:
            if not isinstance(activity, Mapping) or activity.get("type") not in {"breakfast", "lunch", "dinner"}:
                continue
            key = _norm_name(activity.get("position"))
            if key not in required or key in present:
                continue
            # Candidate generation may project a query name into the restaurant
            # pool even when the canonical database only contains a hotel/POI
            # with that name.  Restoring such an activity creates an unverifiable
            # zero-price restaurant and damages otherwise valid plans.
            name = str(activity.get("position") or "")
            if not (
                _find_exact_named_record(context, "restaurant", name)
                or _find_exact_named_record(context, "hotel", name)
            ):
                continue
            target_day = _best_day_for_restaurant(plan)
            clone = dict(activity)
            clone["transports"] = []
            target_day.setdefault("activities", []).append(clone)
            present.add(key)
            restored.append({"position": activity.get("position"), "day": target_day.get("day")})
    return restored


def _best_day_for_restaurant(plan: dict) -> dict:
    itinerary = plan.setdefault("itinerary", [{"day": 1, "activities": []}])
    if not itinerary:
        itinerary.append({"day": 1, "activities": []})
    return min(itinerary, key=lambda day: sum(1 for activity in day.get("activities", []) or [] if isinstance(activity, dict) and activity.get("type") in {"breakfast", "lunch", "dinner"}))


def _available_meal_slots(plan: Mapping[str, Any]) -> List[tuple]:
    slots = []
    itinerary = plan.get("itinerary", []) or []
    for index, day in enumerate(itinerary):
        earliest = 7 * 60
        latest = 21 * 60
        if index == 0:
            outbound = _first_intercity(day, "outbound")
            if outbound:
                earliest = max(earliest, _minutes(outbound.get("end_time")) + 45)
        if index == len(itinerary) - 1:
            returned = _first_intercity(day, "return")
            if returned:
                latest = min(latest, _minutes(returned.get("start_time")) - 45)
        occupied_types = {
            str(activity.get("type") or "")
            for activity in day.get("activities", []) or []
            if isinstance(activity, Mapping)
            and activity.get("type") in {"breakfast", "lunch", "dinner"}
        }
        for meal_type, start, end in (
            ("lunch", "12:00", "13:00"),
            ("dinner", "18:00", "19:00"),
            ("breakfast", "07:30", "08:15"),
        ):
            if (
                meal_type not in occupied_types
                and _minutes(start) >= earliest
                and _minutes(end) <= latest
                and _slot_available(day, start, end)
            ):
                slots.append((day, meal_type, start, end))
    return slots


def _required_restaurant_names(task: Any) -> List[str]:
    names: List[str] = []
    constraints = list(getattr(task, "constraints", []) or [])
    for group in getattr(task, "or_groups", []) or []:
        constraints.extend(list(getattr(group, "constraints", []) or []))
    for constraint in constraints:
        if "forbid" in str(getattr(constraint, "operator", "")):
            continue
        kind = getattr(constraint, "kind", "")
        if kind not in {"restaurant_name", "visit_duration", "visit_time_window"}:
            continue
        raw = getattr(constraint, "value", None)
        if kind in {"visit_duration", "visit_time_window"} and isinstance(raw, Mapping):
            domain = str(
                raw.get("activity_domain")
                or (getattr(constraint, "metadata", {}) or {}).get("activity_domain")
                or ""
            ).casefold()
            if domain and domain != "restaurant":
                continue
        if isinstance(raw, Mapping):
            values = [raw.get("poi") or raw.get("target") or raw.get("name")]
        else:
            values = raw if isinstance(raw, list) else [raw]
        for value in values:
            text = str(value or "").strip()
            if text and _norm_name(text) not in {_norm_name(existing) for existing in names}:
                names.append(text)
    return names


def _restaurant_time_window_target_names(task: Any) -> set[str]:
    return {
        _norm_name(target)
        for target, _, _, _, domain in _required_time_windows(task)
        if _norm_name(target) and str(domain or "").casefold() == "restaurant"
    }


def _first_intercity(day: Mapping[str, Any], direction: str) -> Optional[dict]:
    for activity in day.get("activities", []) or []:
        if not isinstance(activity, dict) or not _is_intercity(activity):
            continue
        if str(activity.get("direction") or "").casefold() == direction:
            return activity
    return None


def _is_intercity(activity: Mapping[str, Any]) -> bool:
    return str(activity.get("type") or "").casefold() in {"airplane", "train", "flight"}


def _best_intercity_record(
    context: ToolContext,
    direction: str,
    latest_end: Optional[int] = None,
    earliest_begin: Optional[int] = None,
    allowed_modes: Optional[set[str]] = None,
) -> Optional[Mapping[str, Any]]:
    records = []
    allowed_modes = allowed_modes or {"train", "airplane"}
    intercity_records = list(context.pool.intercity or [])
    intercity_records.extend(_fetch_intercity_records(context, direction, allowed_modes, earliest_begin))
    seen: set[tuple[str, str, str]] = set()
    for record in intercity_records:
        if str(record.get("direction") or "").casefold() != direction:
            continue
        mode = _canonical_intercity_mode(record.get("mode") or record.get("type") or "")
        if mode and mode not in allowed_modes:
            continue
        cost = _intercity_record_cost(record)
        if not math.isfinite(cost):
            continue
        begin = _minutes(record.get("begin_time") or record.get("start_time") or record.get("BeginTime") or _record_raw(record, "BeginTime"))
        end = _minutes(record.get("end_time") or record.get("EndTime") or _record_raw(record, "EndTime"))
        if latest_end is not None and end > latest_end:
            continue
        if earliest_begin is not None and begin < earliest_begin:
            continue
        record_id = str(record.get("id") or record.get("TrainID") or record.get("FlightID") or "")
        key = (direction, mode, record_id or "{}-{}".format(begin, end))
        if key in seen:
            continue
        seen.add(key)
        effective_end = end if end >= begin else end + 24 * 60
        records.append((cost, begin, effective_end, record))
    if not records:
        return None
    return sorted(records, key=lambda item: (item[0], item[1]))[0][3]


def _fetch_intercity_records(
    context: ToolContext,
    direction: str,
    allowed_modes: set[str],
    earliest_begin: Optional[int],
) -> List[Mapping[str, Any]]:
    adapter = getattr(context, "env_adapter", None)
    if adapter is None:
        return []
    if direction == "return":
        start_city = getattr(context.task, "target_city", "")
        end_city = getattr(context.task, "start_city", "")
    else:
        start_city = getattr(context.task, "start_city", "")
        end_city = getattr(context.task, "target_city", "")
    if not start_city or not end_city:
        return []
    earliest = _format_minutes(max(0, min(23 * 60 + 59, int(earliest_begin)))) if earliest_begin is not None else "00:00"
    records: List[Mapping[str, Any]] = []
    for mode in sorted(allowed_modes or {"train", "airplane"}):
        try:
            raw = adapter.intercity(start_city, end_city, mode, earliest_leave_time=earliest)
        except Exception:
            raw = []
        for item in _records_from_table(raw):
            item = dict(item)
            item.setdefault("direction", direction)
            item.setdefault("mode", mode)
            records.append(item)
    return records


def _records_from_table(value: Any) -> List[dict]:
    if value is None:
        return []
    if hasattr(value, "to_dict"):
        try:
            return [dict(item) for item in value.to_dict("records")]
        except TypeError:
            return []
    if isinstance(value, list):
        return [dict(item) for item in value if isinstance(item, Mapping)]
    if isinstance(value, Mapping):
        return [dict(value)]
    return []


def _intercity_record_cost(record: Mapping[str, Any]) -> float:
    for value in (record.get("cost"), record.get("price"), record.get("Cost"), record.get("Price"), _record_raw(record, "Cost")):
        cost = _float_value(value, math.inf)
        if math.isfinite(cost):
            return cost
    return math.inf


def _intercity_activity(record: Mapping[str, Any], context: ToolContext, direction: str) -> dict:
    activity = make_activity(record, "intercity", context.task)
    activity["direction"] = direction
    return activity


def _record_raw(record: Mapping[str, Any], key: str) -> Any:
    raw = record.get("raw")
    if isinstance(raw, Mapping):
        return raw.get(key)
    return None


def _normalize_innercity_transport_costs(plan: dict, context: ToolContext) -> int:
    people = max(1, int(getattr(context.task, "people_number", 1) or 1))
    changed = 0
    for day in plan.get("itinerary", []) or []:
        for activity in day.get("activities", []) or []:
            for transport in activity.get("transports", []) or []:
                mode = str(transport.get("mode") or transport.get("type") or "").casefold()
                if mode == "walk":
                    if transport.get("price") not in (0, 0.0) or transport.get("cost") not in (0, 0.0):
                        changed += 1
                    transport["price"] = 0.0
                    transport["cost"] = 0.0
                    continue
                if mode != "metro":
                    continue
                tickets = max(1, int(transport.get("tickets") or people))
                price = _float_value(transport.get("price"), None)
                cost = _float_value(transport.get("cost"), 0.0)
                if price is None:
                    price = cost / tickets if tickets else cost
                expected = float(price) * tickets
                if transport.get("tickets") != tickets or transport.get("price") != float(price) or abs(float(cost or 0.0) - expected) > 1e-6:
                    changed += 1
                transport["tickets"] = tickets
                transport["price"] = float(price)
                transport["cost"] = expected
    return changed


def _prune_unreachable_optional_attractions(plan: dict, context: ToolContext) -> dict:
    required = _required_activity_names(plan, context)
    removed = []
    for day in plan.get("itinerary", []) or []:
        activities = day.get("activities", []) or []
        kept = []
        for activity in activities:
            name = activity.get("position")
            start = _minutes(activity.get("start_time"))
            end = _minutes(activity.get("end_time"))
            incoming_end = _incoming_transport_end(activity)
            if (
                activity.get("type") == "attraction"
                and _norm_name(name) not in required
                and (incoming_end > start or start > 23 * 60 + 30 or end > 24 * 60)
            ):
                removed.append(
                    {
                        "day": day.get("day"),
                        "position": name,
                        "start_time": activity.get("start_time"),
                        "end_time": activity.get("end_time"),
                        "incoming_end": _format_minutes(incoming_end) if incoming_end >= 0 else None,
                    }
                )
                continue
            kept.append(activity)
        if len(kept) != len(activities):
            day["activities"] = kept
    return {"removed": removed}


def _normalize_late_accommodations(plan: dict) -> list:
    normalized = []
    for day in plan.get("itinerary", []) or []:
        for activity in day.get("activities", []) or []:
            if activity.get("type") != "accommodation":
                continue
            if _minutes(activity.get("start_time")) <= 23 * 60 + 30:
                continue
            normalized.append(
                {
                    "day": day.get("day"),
                    "position": activity.get("position"),
                    "old_start_time": activity.get("start_time"),
                    "old_end_time": activity.get("end_time"),
                }
            )
            activity["start_time"] = "20:30"
            activity["end_time"] = "23:00"
    return normalized


def _shift_accommodations_after_arrival(plan: dict) -> list:
    shifted = []
    for day in plan.get("itinerary", []) or []:
        activities = day.get("activities", []) or []
        previous_end = -1
        for activity in activities:
            if not isinstance(activity, dict):
                continue
            start = _minutes(activity.get("start_time"))
            end = _minutes(activity.get("end_time"))
            if activity.get("type") == "accommodation":
                incoming_end = _incoming_transport_end(activity)
                required_start = max(start, previous_end, incoming_end)
                if required_start > start:
                    duration = max(30, end - start if end > start else 150)
                    old = {
                        "day": day.get("day"),
                        "position": activity.get("position"),
                        "start_time": activity.get("start_time"),
                        "end_time": activity.get("end_time"),
                        "incoming_end": _format_minutes(incoming_end) if incoming_end >= 0 else None,
                        "previous_end": _format_minutes(previous_end) if previous_end >= 0 else None,
                    }
                    activity["start_time"] = _format_minutes(required_start)
                    activity["end_time"] = _format_minutes(required_start + duration)
                    shifted.append(
                        {
                            **old,
                            "new_start_time": activity["start_time"],
                            "new_end_time": activity["end_time"],
                            "reason": "accommodation_after_arrival",
                        }
                    )
                    start = required_start
                    end = required_start + duration
            previous_end = max(previous_end, end)
    return shifted


def _incoming_transport_end(activity: dict) -> int:
    transports = activity.get("transports") or []
    if not transports:
        return -1
    try:
        return _minutes(transports[-1].get("end_time"))
    except Exception:
        return -1


def _prune_accommodation_arrival_conflicts(plan: dict, context: ToolContext) -> dict:
    required = _required_activity_names(plan, context)
    removed = []
    for day in plan.get("itinerary", []) or []:
        activities = list(day.get("activities", []) or [])
        while True:
            conflict_index = _first_accommodation_conflict(activities)
            if conflict_index is None:
                break
            drop_index = _drop_before_accommodation_index(activities, conflict_index, required)
            if drop_index is None:
                break
            activity = activities.pop(drop_index)
            removed.append(
                {
                    "day": day.get("day"),
                    "position": activity.get("position") or activity.get("end"),
                    "type": activity.get("type"),
                    "start_time": activity.get("start_time"),
                    "end_time": activity.get("end_time"),
                    "reason": "accommodation_arrival_conflict",
                }
            )
        if len(activities) != len(day.get("activities", []) or []):
            day["activities"] = activities
    return {"removed": removed}


def _first_accommodation_conflict(activities: list) -> Optional[int]:
    previous_end = -1
    for index, activity in enumerate(activities):
        if not isinstance(activity, dict):
            continue
        start = _minutes(activity.get("start_time"))
        if activity.get("type") == "accommodation":
            incoming_end = _incoming_transport_end(activity)
            if (previous_end >= 0 and start < previous_end) or (incoming_end >= 0 and start < incoming_end):
                return index
        end = _minutes(activity.get("end_time"))
        previous_end = max(previous_end, end)
    return None


def _drop_before_accommodation_index(activities: list, accommodation_index: int, required: set[str]) -> Optional[int]:
    for preferred_type in ("attraction", "dinner", "lunch", "breakfast"):
        for index in range(accommodation_index - 1, -1, -1):
            activity = activities[index]
            if not isinstance(activity, dict) or activity.get("type") != preferred_type:
                continue
            if _norm_name(activity.get("position")) in required:
                continue
            return index
    return None


def _float_value(value, default):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def _int_value(value, default):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _format_minutes(value: int) -> str:
    return "{:02d}:{:02d}".format(int(value) // 60, int(value) % 60)


def _prune_backward_optional_attractions(plan: dict, context: ToolContext) -> dict:
    required = _required_activity_names(plan, context)
    removed = []
    for day in plan.get("itinerary", []) or []:
        activities = day.get("activities", []) or []
        kept = []
        previous_end = -1
        for activity in activities:
            start = _minutes(activity.get("start_time"))
            end = _minutes(activity.get("end_time"))
            name = activity.get("position")
            if (
                kept
                and activity.get("type") == "attraction"
                and start < previous_end
                and _norm_name(name) not in required
            ):
                removed.append({"day": day.get("day"), "position": name, "start_time": activity.get("start_time"), "end_time": activity.get("end_time")})
                continue
            kept.append(activity)
            previous_end = max(previous_end, end)
        if len(kept) != len(activities):
            day["activities"] = kept
            _repair_day_transports(context, day)
    return {"removed": removed}


__all__ = ["FinalRepairTool"]
