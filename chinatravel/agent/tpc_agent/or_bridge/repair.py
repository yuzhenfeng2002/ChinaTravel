"""Automatic best-effort repairs for rendered OR-bridge plans."""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .ir import CandidatePool, ConstraintIR, ConstraintKind, Operator, PlanDraft, RepairReport, TaskIR
from .plan_builder import add_minutes, calculate_cost, canonicalize_transport_route, parse_time
from .scoring import total_cost
from .utils import clean_text, normalize_token


class RepairEngine:
    """Apply deterministic repair operators to final plan JSON."""

    def __init__(self, env_adapter: Optional[Any] = None, lang: str = "en"):
        self.env_adapter = env_adapter
        self.lang = lang

    def repair(
        self,
        plan: Mapping[str, Any],
        task_ir: TaskIR,
        candidate_pool: CandidatePool,
        max_rounds: int = 5,
    ) -> RepairReport:
        current = copy.deepcopy(dict(plan or {}))
        changes: List[str] = []
        issues: List[str] = []

        for round_index in range(max(1, int(max_rounds))):
            before = _fingerprint(current)
            self._fix_missing_required_fields(current, task_ir, changes)
            self._enforce_intercity_endpoints(current, task_ir, changes)
            self._fix_counts_and_costs(current, task_ir, changes)
            self._remove_repeated_places(current, task_ir, changes)
            self._replace_forbidden(current, task_ir, candidate_pool, changes, issues)
            self._force_required_named(current, task_ir, candidate_pool, changes, issues)
            self._remove_repeated_places(current, task_ir, changes)
            self._switch_hotel(current, task_ir, candidate_pool, changes, issues)
            self._fix_time_windows(current, task_ir, candidate_pool, changes, issues)
            self._reduce_budget(current, task_ir, candidate_pool, changes)
            self._enforce_intercity_endpoints(current, task_ir, changes)
            self._regenerate_missing_transports(current, task_ir, changes)
            self._fix_counts_and_costs(current, task_ir, changes)
            if _fingerprint(current) == before:
                break
            changes.append("round_{}_completed".format(round_index + 1))

        issues.extend(self._inspect_json_plan(current, task_ir))
        return RepairReport(
            feasible=not issues,
            issues=_dedupe_strings(issues),
            changes=_dedupe_strings(changes),
            metadata={
                "plan_json": current,
                "rounds": min(max_rounds, max(1, len([c for c in changes if c.startswith("round_")]))),
                "total_cost": _plan_total_cost(current),
            },
        )

    def _fix_missing_required_fields(
        self,
        plan: Dict[str, Any],
        task: TaskIR,
        changes: List[str],
    ) -> None:
        people = max(1, int(task.people_number or plan.get("people_number") or 1))
        days = max(1, int(task.days or len(plan.get("itinerary", []) or []) or 1))

        if plan.get("people_number") != people:
            plan["people_number"] = people
            changes.append("fixed_top_level_people_number")
        for key, value, change in (
            ("start_city", task.start_city or plan.get("start_city", ""), "fixed_top_level_start_city"),
            ("target_city", task.target_city or plan.get("target_city", ""), "fixed_top_level_target_city"),
        ):
            if key not in plan or plan.get(key) is None:
                plan[key] = value
                changes.append(change)

        itinerary = plan.get("itinerary")
        if not isinstance(itinerary, list):
            plan["itinerary"] = []
            itinerary = plan["itinerary"]
            changes.append("created_itinerary")
        while len(itinerary) < days:
            itinerary.append({"day": len(itinerary) + 1, "activities": []})
            changes.append("added_missing_day")
        for index, day in enumerate(itinerary, start=1):
            if not isinstance(day, dict):
                itinerary[index - 1] = {"day": index, "activities": []}
                changes.append("replaced_invalid_day")
                continue
            if day.get("day") != index:
                day["day"] = index
                changes.append("fixed_day_number")
            if not isinstance(day.get("activities"), list):
                day["activities"] = []
                changes.append("fixed_day_activities")

        for _, _, activity in _activities_with_indices(plan):
            if not isinstance(activity, dict):
                continue
            activity_type = clean_text(activity.get("type")) or "attraction"
            activity["type"] = activity_type
            activity.setdefault("start_time", "09:00")
            activity.setdefault("end_time", add_minutes(activity["start_time"], 60))
            activity.setdefault("price", 0.0)
            activity.setdefault("cost", 0.0)
            if not isinstance(activity.get("transports"), list):
                activity["transports"] = []
                changes.append("fixed_activity_transports")

            if activity_type in {"train", "airplane"}:
                activity.setdefault("start", task.start_city)
                activity.setdefault("end", task.target_city)
                if activity_type == "train":
                    activity.setdefault("TrainID", "")
                else:
                    activity.setdefault("FlightID", "")
            elif activity_type in {"attraction", "breakfast", "lunch", "dinner", "accommodation"}:
                activity.setdefault("position", "")

    def _enforce_intercity_endpoints(
        self,
        plan: Dict[str, Any],
        task: TaskIR,
        changes: List[str],
    ) -> None:
        itinerary = plan.get("itinerary")
        if not isinstance(itinerary, list) or not itinerary:
            return

        intercity = [
            (day_index, activity_index, activity)
            for day_index, activity_index, activity in _activities_with_indices(plan)
            if _is_intercity_activity(activity)
        ]
        if not intercity:
            return

        outbound_ref = next(
            (item for item in intercity if _intercity_direction_from_activity(item[2], task) == "outbound"),
            intercity[0],
        )
        return_ref = next(
            (item for item in reversed(intercity) if _intercity_direction_from_activity(item[2], task) == "return"),
            None,
        )
        if return_ref is None and len(intercity) > 1:
            return_ref = intercity[-1]

        outbound_activity = copy.deepcopy(outbound_ref[2])
        outbound_activity["direction"] = "outbound"
        return_activity = copy.deepcopy(return_ref[2]) if return_ref is not None else None
        if return_activity is not None:
            return_activity["direction"] = "return"

        first_before = itinerary[0].get("activities", [None])[0] if itinerary[0].get("activities") else None
        last_before = itinerary[-1].get("activities", [None])[-1] if itinerary[-1].get("activities") else None

        for day_index, activity_index, _ in reversed(intercity):
            try:
                del itinerary[day_index]["activities"][activity_index]
            except (IndexError, KeyError, TypeError):
                continue

        itinerary[0].setdefault("activities", []).insert(0, outbound_activity)
        if return_activity is not None:
            itinerary[-1].setdefault("activities", []).append(return_activity)

        if (
            len(intercity) > (2 if return_activity is not None else 1)
            or not _same_intercity(first_before, outbound_activity)
            or (return_activity is not None and not _same_intercity(last_before, return_activity))
        ):
            changes.append("enforced_intercity_endpoints")

    def _fix_counts_and_costs(
        self,
        plan: Dict[str, Any],
        task: TaskIR,
        changes: List[str],
    ) -> None:
        people = max(1, int(task.people_number or plan.get("people_number") or 1))
        for _, _, activity in _activities_with_indices(plan):
            activity_type = clean_text(activity.get("type"))
            if activity_type in {"airplane", "train", "attraction", "breakfast", "lunch", "dinner"}:
                price, cost, counts = calculate_cost(activity_type, _as_float(activity.get("price")), people)
                _set_if_changed(activity, "tickets", counts["tickets"], changes, "fixed_tickets")
                _set_price_cost(activity, price, cost, changes)
            elif activity_type == "accommodation":
                room_type = _room_capacity_value(activity.get("room_type"))
                rooms = max(1, math.ceil(people / max(1, room_type)))
                price, cost, counts = calculate_cost("accommodation", _as_float(activity.get("price")), people, rooms=rooms)
                _set_if_changed(activity, "room_type", room_type, changes, "fixed_room_type")
                _set_if_changed(activity, "rooms", counts["rooms"], changes, "fixed_rooms")
                _set_price_cost(activity, price, cost, changes)
            else:
                _set_price_cost(activity, _as_float(activity.get("price")), _as_float(activity.get("cost")), changes)

            for transport in activity.get("transports", []) or []:
                if not isinstance(transport, dict):
                    continue
                mode = _mode(transport.get("mode") or transport.get("type"))
                transport["mode"] = mode
                transport["type"] = mode
                transport.setdefault("start", "")
                transport.setdefault("end", "")
                transport.setdefault("start_time", activity.get("start_time", "09:00"))
                transport.setdefault("end_time", activity.get("start_time", "09:00"))
                transport.setdefault("distance", 0.0)
                price = _transport_unit_price(transport, people, mode)
                price, cost, counts = calculate_cost(mode, price, people)
                if mode == "walk":
                    counts = {}
                for key, value in counts.items():
                    _set_if_changed(transport, key, value, changes, "fixed_transport_{}".format(key))
                _set_price_cost(transport, price, cost, changes, prefix="fixed_transport_price_cost")

    def _remove_repeated_places(
        self,
        plan: Dict[str, Any],
        task: TaskIR,
        changes: List[str],
    ) -> None:
        seen = {"attraction": set(), "restaurant": set()}

        for day in plan.get("itinerary", []) or []:
            kept = []
            for activity in day.get("activities", []) or []:
                activity_type = activity.get("type")
                position = normalize_token(activity.get("position"))
                group = "restaurant" if activity_type in {"breakfast", "lunch", "dinner"} else activity_type
                if group not in seen or not position:
                    kept.append(activity)
                    continue
                if position in seen[group]:
                    changes.append("removed_repeated_{}".format(group))
                    continue
                seen[group].add(position)
                kept.append(activity)
            day["activities"] = kept

    def _replace_forbidden(
        self,
        plan: Dict[str, Any],
        task: TaskIR,
        pool: CandidatePool,
        changes: List[str],
        issues: List[str],
    ) -> None:
        for day_index, activity_index, activity in reversed(list(_activities_with_indices(plan))):
            activity_type = activity.get("type")
            position = activity.get("position")
            if activity_type == "attraction" and _is_forbidden_attraction(task, activity):
                replacement = _choose_attraction(pool, task, exclude_plan=plan)
                if replacement:
                    _replace_activity(day_index, activity_index, plan, _attraction_activity(replacement, task, activity))
                    changes.append("replaced_forbidden_attraction")
                else:
                    _remove_activity(day_index, activity_index, plan)
                    changes.append("removed_forbidden_attraction")
            elif activity_type in {"breakfast", "lunch", "dinner"} and _is_forbidden_restaurant(task, activity):
                replacement = _choose_restaurant(pool, task, meal=activity_type, exclude_plan=plan)
                if replacement:
                    _replace_activity(day_index, activity_index, plan, _restaurant_activity(replacement, task, activity_type, activity))
                    changes.append("replaced_forbidden_restaurant")
                else:
                    _remove_activity(day_index, activity_index, plan)
                    changes.append("removed_forbidden_restaurant")
            elif activity_type == "accommodation" and _is_forbidden_hotel(task, activity):
                replacement = _choose_hotel(pool, task)
                if replacement:
                    self._replace_all_hotels(plan, task, replacement, changes, "replaced_forbidden_hotel")
                else:
                    issues.append("forbidden_hotel_without_replacement:{}".format(position))

    def _force_required_named(
        self,
        plan: Dict[str, Any],
        task: TaskIR,
        pool: CandidatePool,
        changes: List[str],
        issues: List[str],
    ) -> None:
        for name in _required_constraint_values(task, ConstraintKind.HOTEL_NAME.value, plan):
            if _activity_named(plan, {"accommodation"}, name):
                continue
            candidate = _candidate_by_name(pool.hotel_options, name)
            if candidate:
                self._replace_all_hotels(plan, task, candidate, changes, "forced_required_hotel")
            else:
                issues.append("required_hotel_missing_from_candidates:{}".format(clean_text(name)))

        for name in _required_constraint_values(task, ConstraintKind.ATTRACTION_NAME.value, plan):
            if _activity_named(plan, {"attraction"}, name):
                continue
            candidate = _candidate_by_name(pool.attraction_options, name)
            if candidate:
                self._insert_activity(plan, _attraction_activity(candidate, task), prefer_day=_least_busy_day(plan, "attraction"))
                changes.append("forced_required_attraction")
            else:
                issues.append("required_attraction_missing_from_candidates:{}".format(clean_text(name)))

        for name in _required_constraint_values(task, ConstraintKind.RESTAURANT_NAME.value, plan):
            if _activity_named(plan, {"breakfast", "lunch", "dinner"}, name):
                continue
            candidate = _candidate_by_name(pool.restaurant_options, name)
            if candidate:
                if not self._replace_soft_meal_with_required(plan, task, candidate, changes):
                    self._insert_activity(
                        plan,
                        _restaurant_activity(candidate, task, "lunch"),
                        prefer_day=_least_busy_day(plan, "lunch"),
                    )
                changes.append("forced_required_restaurant")
            else:
                issues.append("required_restaurant_missing_from_candidates:{}".format(clean_text(name)))

    def _switch_hotel(
        self,
        plan: Dict[str, Any],
        task: TaskIR,
        pool: CandidatePool,
        changes: List[str],
        issues: List[str],
    ) -> None:
        if not pool.hotel_options:
            return
        required_room = _required_room_type(task)
        required_features = _constraint_values(task, ConstraintKind.HOTEL_FEATURE.value, forbid=False)
        needs_switch = False
        for _, _, activity in _activities_with_indices(plan):
            if activity.get("type") != "accommodation":
                continue
            if required_room and _room_type(activity) != required_room:
                needs_switch = True
            if required_features and not _matches_any(activity.get("position"), required_features):
                needs_switch = True

        if not _has_activity_type(plan, "accommodation") and max(1, int(task.days or 1)) > 1:
            needs_switch = True
        if any(c.kind == ConstraintKind.HOTEL_NEAR_POI.value for c in task.constraints):
            needs_switch = True

        if not needs_switch:
            return
        replacement = _choose_hotel(pool, task, prefer_required=True)
        if replacement:
            self._replace_all_hotels(plan, task, replacement, changes, "switched_hotel_for_constraints")
        else:
            issues.append("hotel_constraint_without_replacement")

    def _fix_time_windows(
        self,
        plan: Dict[str, Any],
        task: TaskIR,
        pool: CandidatePool,
        changes: List[str],
        issues: List[str],
    ) -> None:
        for constraint in task.constraints:
            if constraint.kind != ConstraintKind.VISIT_TIME_WINDOW.value or not isinstance(constraint.value, dict):
                continue
            poi = clean_text(constraint.value.get("poi"))
            if not poi:
                continue
            activity = _find_position_activity(plan, poi)
            if activity is None:
                candidate = _candidate_by_name(pool.attraction_options, poi)
                if candidate:
                    activity = _attraction_activity(candidate, task)
                    self._insert_activity(plan, activity, prefer_day=_least_busy_day(plan, "attraction"))
                    changes.append("inserted_time_window_poi")
                else:
                    issues.append("time_window_poi_missing_from_candidates:{}".format(poi))
                    continue

            start, end = _constraint_window_times(constraint.value, activity)
            if start and end:
                duration = max(30, parse_time(end) - parse_time(start))
                if parse_time(activity.get("start_time")) != parse_time(start):
                    activity["start_time"] = start
                    changes.append("moved_required_poi_start")
                if parse_time(activity.get("end_time")) != parse_time(end):
                    activity["end_time"] = add_minutes(start, duration)
                    changes.append("moved_required_poi_end")
            elif start:
                duration = max(30, parse_time(activity.get("end_time")) - parse_time(activity.get("start_time")))
                activity["start_time"] = start
                activity["end_time"] = add_minutes(start, duration)
                changes.append("moved_required_poi_time")

        required_attractions = set(_tokens(_required_constraint_values(task, ConstraintKind.ATTRACTION_NAME.value, plan)))
        required_restaurants = set(_tokens(_required_constraint_values(task, ConstraintKind.RESTAURANT_NAME.value, plan)))

        for day_index, activity_index, activity in reversed(list(_activities_with_indices(plan))):
            if activity.get("type") != "attraction":
                if activity.get("type") in {"breakfast", "lunch", "dinner"}:
                    candidate = _candidate_by_name(pool.restaurant_options, activity.get("position"))
                    if candidate and not _candidate_open_for_activity(candidate, activity):
                        is_required = normalize_token(activity.get("position")) in required_restaurants
                        replacement = _choose_open_restaurant(
                            pool,
                            task,
                            activity,
                            exclude_plan=plan,
                        )
                        if replacement and not is_required:
                            meal_type = activity.get("type", "lunch")
                            activity.update(_restaurant_activity(replacement, task, meal_type, activity))
                            changes.append("replaced_closed_restaurant")
                        elif not is_required and _activity_far_outside_window(activity, candidate):
                            _remove_activity(day_index, activity_index, plan)
                            changes.append("removed_closed_soft_restaurant")
                        else:
                            _move_inside_open_window(activity, candidate, changes)
                continue
            candidate = _candidate_by_name(pool.attraction_options, activity.get("position"))
            if candidate and not _candidate_open_for_activity(candidate, activity):
                is_required = normalize_token(activity.get("position")) in required_attractions
                replacement = _choose_open_attraction(
                    pool,
                    task,
                    activity,
                    exclude_plan=plan,
                )
                if replacement and not is_required:
                    activity.update(_attraction_activity(replacement, task, activity))
                    changes.append("replaced_closed_attraction")
                elif not is_required and _activity_far_outside_window(activity, candidate):
                    _remove_activity(day_index, activity_index, plan)
                    changes.append("removed_closed_soft_attraction")
                else:
                    _move_inside_open_window(activity, candidate, changes)

    def _reduce_budget(
        self,
        plan: Dict[str, Any],
        task: TaskIR,
        pool: CandidatePool,
        changes: List[str],
    ) -> None:
        if not _budget_violated(plan, task):
            return
        self._replace_intercity_with_cheaper(plan, task, pool, changes)
        if not _budget_violated(plan, task):
            return
        cheaper_hotel = _choose_hotel(pool, task, cheapest=True)
        if cheaper_hotel:
            self._replace_all_hotels(plan, task, cheaper_hotel, changes, "reduced_budget_cheaper_hotel")
        if not _budget_violated(plan, task):
            return
        self._downgrade_taxi_transports(plan, task, changes)
        if not _budget_violated(plan, task):
            return
        self._drop_soft_attractions(plan, task, changes)
        if not _budget_violated(plan, task):
            return
        self._replace_restaurants_with_cheaper(plan, task, pool, changes)

    def _regenerate_missing_transports(
        self,
        plan: Dict[str, Any],
        task: TaskIR,
        changes: List[str],
    ) -> None:
        if self.env_adapter is None:
            for _, _, activity in _activities_with_indices(plan):
                activity.setdefault("transports", [])
            return

        try:
            from .plan_builder import _activity_position, _choose_transport, _transport_destination
        except Exception:
            return

        city = task.target_city or plan.get("target_city", "")
        required_positions = _required_named_positions(task, plan)
        prev_position = ""
        current_time = "08:30"
        seen_any = False
        for day_index, day in enumerate(plan.get("itinerary", []) or []):
            day_start = "08:30" if day_index == 0 else "07:30"
            for index, activity in enumerate(list(day.get("activities", []) or [])):
                destination = _transport_destination(activity)
                route_start_time = current_time if seen_any and index > 0 else day_start
                if not seen_any and activity.get("type") in {"train", "airplane"}:
                    activity["transports"] = []
                elif prev_position and destination and prev_position != destination:
                    route = _choose_transport(
                        task,
                        self.env_adapter,
                        city,
                        prev_position,
                        destination,
                        route_start_time,
                        _plan_total_cost(plan),
                    )
                    if route and activity.get("type") in {"train", "airplane"} and parse_time(route[-1].get("end_time")) > parse_time(activity.get("start_time")):
                        travel_minutes = max(1, parse_time(route[-1].get("end_time")) - parse_time(route[0].get("start_time")))
                        latest_start = _clock_from_minutes(parse_time(activity.get("start_time")) - travel_minutes)
                        route = _choose_transport(
                            task,
                            self.env_adapter,
                            city,
                            prev_position,
                            destination,
                            latest_start,
                            _plan_total_cost(plan),
                        )
                    if route:
                        activity["transports"] = route
                        if activity.get("type") not in {"train", "airplane"}:
                            _shift_activity_after_transport(activity, changes)
                        changes.append("regenerated_canonical_transport")
                    else:
                        if _can_drop_missing_route_activity(activity, required_positions):
                            try:
                                day.get("activities", []).remove(activity)
                                changes.append("dropped_soft_activity_without_route")
                            except ValueError:
                                pass
                            continue
                        activity["transports"] = []
                else:
                    activity["transports"] = []
                if _should_drop_after_canonical_timing(activity, required_positions):
                    try:
                        day.get("activities", []).remove(activity)
                        changes.append("dropped_activity_after_canonical_timing")
                    except ValueError:
                        pass
                    continue
                _fix_accommodation_duration(activity, changes)
                prev_position = _activity_position(activity)
                current_time = activity.get("end_time", current_time)
                seen_any = True

    def _replace_all_hotels(
        self,
        plan: Dict[str, Any],
        task: TaskIR,
        candidate: Mapping[str, Any],
        changes: List[str],
        reason: str,
    ) -> None:
        days = max(1, int(task.days or len(plan.get("itinerary", []) or []) or 1))
        people = max(1, int(task.people_number or plan.get("people_number") or 1))
        nights = max(0, days - 1)
        hotel_activity = _hotel_activity(candidate, task)
        replaced = False
        for day in plan.get("itinerary", []) or []:
            for activity in day.get("activities", []) or []:
                if activity.get("type") == "accommodation":
                    start_time = activity.get("start_time", hotel_activity["start_time"])
                    end_time = activity.get("end_time", hotel_activity["end_time"])
                    activity.clear()
                    activity.update(copy.deepcopy(hotel_activity))
                    activity["start_time"] = start_time
                    activity["end_time"] = _activity_end_after(start_time, end_time)
                    replaced = True
        if not replaced and nights:
            for day_index in range(nights):
                if day_index < len(plan.get("itinerary", [])):
                    plan["itinerary"][day_index]["activities"].append(copy.deepcopy(hotel_activity))
                    replaced = True
        if replaced:
            self._fix_counts_and_costs(plan, task, changes)
            changes.append(reason)

    def _insert_activity(
        self,
        plan: Dict[str, Any],
        activity: Dict[str, Any],
        prefer_day: int = 1,
    ) -> None:
        itinerary = plan.get("itinerary", [])
        if not itinerary:
            itinerary.append({"day": 1, "activities": []})
        day_index = min(max(1, prefer_day), len(itinerary)) - 1
        activities = itinerary[day_index].setdefault("activities", [])
        insert_at = len(activities)
        for idx, existing in enumerate(activities):
            if _is_intercity_activity(existing) and (day_index == len(itinerary) - 1 or idx > 0):
                insert_at = idx
                break
            if existing.get("type") == "accommodation" and idx > 0:
                insert_at = idx
                break
        activities.insert(insert_at, activity)

    def _replace_soft_meal_with_required(
        self,
        plan: Dict[str, Any],
        task: TaskIR,
        candidate: Mapping[str, Any],
        changes: List[str],
    ) -> bool:
        required = set(_tokens(_required_constraint_values(task, ConstraintKind.RESTAURANT_NAME.value, plan)))
        meal_priority = {"lunch": 0, "dinner": 1, "breakfast": 2}
        meals = sorted(
            [
                (day_index, activity_index, activity)
                for day_index, activity_index, activity in _activities_with_indices(plan)
                if activity.get("type") in {"breakfast", "lunch", "dinner"}
                and normalize_token(activity.get("position")) not in required
            ],
            key=lambda item: (meal_priority.get(item[2].get("type"), 9), item[0], item[1]),
        )
        for day_index, activity_index, activity in meals:
            meal_type = activity.get("type", "lunch")
            replacement = _restaurant_activity(candidate, task, meal_type, activity)
            if _candidate_open_for_activity(candidate, replacement):
                _replace_activity(day_index, activity_index, plan, replacement)
                changes.append("replaced_soft_meal_with_required_restaurant")
                return True
        return False

    def _replace_intercity_with_cheaper(
        self,
        plan: Dict[str, Any],
        task: TaskIR,
        pool: CandidatePool,
        changes: List[str],
    ) -> None:
        for direction in ("outbound", "return"):
            candidate = _cheapest_intercity(pool, task, direction)
            if not candidate:
                continue
            for day_index, activity_index, activity in _activities_with_indices(plan):
                if activity.get("type") not in {"train", "airplane"}:
                    continue
                is_outbound = day_index == 0 and activity_index == 0
                is_return = day_index == len(plan.get("itinerary", [])) - 1
                if (direction == "outbound" and is_outbound) or (direction == "return" and is_return):
                    new_activity = _intercity_activity(candidate, task, direction)
                    if _activity_cost(new_activity) < _activity_cost(activity):
                        activity.clear()
                        activity.update(new_activity)
                        changes.append("reduced_budget_cheaper_{}".format(direction))

    def _downgrade_taxi_transports(
        self,
        plan: Dict[str, Any],
        task: TaskIR,
        changes: List[str],
    ) -> None:
        allowed = _allowed_innercity_modes(task)
        target_mode = "metro" if "metro" in allowed else "walk" if "walk" in allowed else ""
        if not target_mode:
            return
        for _, _, activity in _activities_with_indices(plan):
            route = activity.get("transports", []) or []
            if not any(segment.get("mode") == "taxi" for segment in route if isinstance(segment, Mapping)):
                continue
            start = route[0].get("start") if route else ""
            end = route[-1].get("end") if route else ""
            start_time = route[0].get("start_time") if route else activity.get("start_time", "09:00")
            if self.env_adapter is not None and start and end:
                try:
                    raw = self.env_adapter.goto(task.target_city, start, end, start_time, target_mode)
                    if raw:
                        activity["transports"] = _normalize_transport_route(raw, task.people_number, target_mode)
                        changes.append("reduced_budget_transport_{}".format(target_mode))
                        continue
                except Exception:
                    pass
            activity["transports"] = [_synthetic_transport(start, end, start_time, target_mode, task.people_number)]
            changes.append("reduced_budget_transport_{}".format(target_mode))

    def _drop_soft_attractions(
        self,
        plan: Dict[str, Any],
        task: TaskIR,
        changes: List[str],
    ) -> None:
        required = set(_tokens(_required_constraint_values(task, ConstraintKind.ATTRACTION_NAME.value, plan)))
        for day in reversed(plan.get("itinerary", []) or []):
            kept = []
            for activity in day.get("activities", []) or []:
                if (
                    activity.get("type") == "attraction"
                    and normalize_token(activity.get("position")) not in required
                    and _budget_violated(plan, task)
                ):
                    changes.append("dropped_soft_attraction_for_budget")
                    continue
                kept.append(activity)
            day["activities"] = kept
            if not _budget_violated(plan, task):
                return

    def _replace_restaurants_with_cheaper(
        self,
        plan: Dict[str, Any],
        task: TaskIR,
        pool: CandidatePool,
        changes: List[str],
    ) -> None:
        used = set()
        cheap = sorted(
            [record for record in pool.restaurant_options if not _candidate_forbidden_restaurant(task, record)],
            key=_candidate_price,
        )
        for _, _, activity in _activities_with_indices(plan):
            if activity.get("type") not in {"breakfast", "lunch", "dinner"}:
                continue
            for candidate in cheap:
                key = normalize_token(_candidate_name(candidate))
                if key in used:
                    continue
                if _candidate_price(candidate) < _as_float(activity.get("price")):
                    meal_type = activity.get("type", "lunch")
                    activity.clear()
                    activity.update(_restaurant_activity(candidate, task, meal_type))
                    used.add(key)
                    changes.append("reduced_budget_cheaper_restaurant")
                    break

    def _inspect_json_plan(self, plan: Mapping[str, Any], task: TaskIR) -> List[str]:
        issues: List[str] = []
        if not isinstance(plan.get("itinerary"), list) or not plan.get("itinerary"):
            issues.append("empty_itinerary")
        if not any(True for _ in _activities_with_indices(plan)):
            issues.append("no_activities")
        if task.days and len(plan.get("itinerary", []) or []) != max(1, int(task.days)):
            issues.append("itinerary_day_count_mismatch")
        if _budget_violated(plan, task):
            issues.append("budget_total_exceeded")
        return issues


def inspect_plan(plan: PlanDraft, task: TaskIR) -> RepairReport:
    issues: List[str] = []

    if task.days and len(plan.itinerary) not in (0, task.days):
        issues.append("itinerary_day_count_mismatch")

    budget = _total_budget(task)
    if budget is not None and total_cost(plan) > budget:
        issues.append("total_budget_exceeded")

    return RepairReport(feasible=not issues, issues=issues, plan=plan)


def repair_plan(plan: PlanDraft, task: TaskIR) -> RepairReport:
    report = inspect_plan(plan, task)
    if report.issues:
        report.changes.append("no_draft_repair_applied")
    return report


def _total_budget(task: TaskIR) -> Optional[float]:
    for constraint in task.constraints:
        if (
            constraint.kind == ConstraintKind.BUDGET_TOTAL.value
            and constraint.operator == Operator.LEQ.value
            and constraint.value is not None
        ):
            try:
                return float(constraint.value)
            except (TypeError, ValueError):
                return None
    return None


def _activities_with_indices(plan: Mapping[str, Any]) -> Iterable[Tuple[int, int, Dict[str, Any]]]:
    for day_index, day in enumerate(plan.get("itinerary", []) or []):
        if not isinstance(day, Mapping):
            continue
        for activity_index, activity in enumerate(day.get("activities", []) or []):
            if isinstance(activity, dict):
                yield day_index, activity_index, activity


def _replace_activity(day_index: int, activity_index: int, plan: Dict[str, Any], activity: Dict[str, Any]) -> None:
    plan["itinerary"][day_index]["activities"][activity_index] = activity


def _remove_activity(day_index: int, activity_index: int, plan: Dict[str, Any]) -> None:
    del plan["itinerary"][day_index]["activities"][activity_index]


def _activity_named(plan: Mapping[str, Any], types: set, name: Any) -> bool:
    target = normalize_token(name)
    return any(
        activity.get("type") in types and normalize_token(activity.get("position")) == target
        for _, _, activity in _activities_with_indices(plan)
    )


def _find_position_activity(plan: Mapping[str, Any], name: Any) -> Optional[Dict[str, Any]]:
    target = normalize_token(name)
    for _, _, activity in _activities_with_indices(plan):
        if normalize_token(activity.get("position")) == target:
            return activity
    return None


def _has_activity_type(plan: Mapping[str, Any], activity_type: str) -> bool:
    return any(activity.get("type") == activity_type for _, _, activity in _activities_with_indices(plan))


def _constraint_values(task: TaskIR, kind: str, forbid: bool) -> List[Any]:
    values: List[Any] = []
    for constraint in task.constraints:
        if constraint.kind != kind:
            continue
        is_forbid = constraint.operator == Operator.FORBID_ANY.value
        if is_forbid == forbid:
            values.extend(_flatten(constraint.value))
    return values


def _required_constraint_values(task: TaskIR, kind: str, plan: Optional[Mapping[str, Any]] = None) -> List[Any]:
    values: List[Any] = []
    for constraint in task.constraints:
        if constraint.kind != kind or constraint.operator == Operator.FORBID_ANY.value:
            continue
        if plan is not None and _or_group_already_satisfied(task, constraint, plan):
            continue
        values.extend(_flatten(constraint.value))
    return values


def _or_group_already_satisfied(
    task: TaskIR,
    constraint: ConstraintIR,
    plan: Mapping[str, Any],
) -> bool:
    group_id = ""
    if isinstance(getattr(constraint, "metadata", None), Mapping):
        group_id = clean_text(constraint.metadata.get("or_group_id"))
    if not group_id:
        return False

    for group in task.or_groups:
        if group.id != group_id:
            continue
        return any(_constraint_satisfied(plan, sibling) for sibling in group.constraints)
    return False


def _constraint_satisfied(plan: Mapping[str, Any], constraint: ConstraintIR) -> bool:
    kind = constraint.kind
    operator = constraint.operator
    targets = set(_tokens(_flatten(constraint.value)))

    if kind in {
        ConstraintKind.ATTRACTION_NAME.value,
        ConstraintKind.RESTAURANT_NAME.value,
        ConstraintKind.HOTEL_NAME.value,
    }:
        type_map = {
            ConstraintKind.ATTRACTION_NAME.value: {"attraction"},
            ConstraintKind.RESTAURANT_NAME.value: {"breakfast", "lunch", "dinner"},
            ConstraintKind.HOTEL_NAME.value: {"accommodation"},
        }
        present = _used_positions(plan, type_map[kind])
        if operator == Operator.FORBID_ANY.value:
            return not (present & targets)
        if operator == Operator.REQUIRE_ALL.value:
            return bool(targets) and targets <= present
        return bool(present & targets)

    budget_kind = {
        ConstraintKind.BUDGET_TOTAL.value: "total",
        ConstraintKind.BUDGET_INTERCITY.value: "intercity",
        ConstraintKind.BUDGET_HOTEL.value: "hotel",
        ConstraintKind.BUDGET_RESTAURANT.value: "restaurant",
        ConstraintKind.BUDGET_ATTRACTION.value: "attraction",
        ConstraintKind.INNERCITY_BUDGET.value: "innercity",
    }.get(kind)
    if budget_kind and operator == Operator.LEQ.value:
        try:
            return _plan_cost_for_budget_kind(plan, budget_kind) <= float(constraint.value)
        except (TypeError, ValueError):
            return False

    return False


def _flatten(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, set):
        return list(value)
    if isinstance(value, Mapping):
        return [value]
    return [value]


def _tokens(values: Iterable[Any]) -> List[str]:
    return [normalize_token(value) for value in values if not isinstance(value, Mapping) and normalize_token(value)]


def _required_named_positions(task: TaskIR, plan: Optional[Mapping[str, Any]] = None) -> set:
    required = set(_tokens(_required_constraint_values(task, ConstraintKind.ATTRACTION_NAME.value, plan)))
    required.update(_tokens(_required_constraint_values(task, ConstraintKind.RESTAURANT_NAME.value, plan)))
    return required


def _matches_any(value: Any, targets: Sequence[Any]) -> bool:
    text = normalize_token(value)
    if not text:
        return False
    for target in targets:
        if isinstance(target, Mapping):
            continue
        target_text = normalize_token(target)
        if not target_text:
            continue
        if text == target_text:
            return True
        shorter = min(len(text), len(target_text))
        longer = max(len(text), len(target_text))
        if shorter >= 10 and (target_text in text or text in target_text) and (shorter / float(longer)) >= 0.85:
            return True
    return False


def _is_forbidden_attraction(task: TaskIR, activity: Mapping[str, Any]) -> bool:
    return _matches_any(activity.get("position"), _constraint_values(task, ConstraintKind.ATTRACTION_NAME.value, True))


def _is_forbidden_restaurant(task: TaskIR, activity: Mapping[str, Any]) -> bool:
    return _matches_any(activity.get("position"), _constraint_values(task, ConstraintKind.RESTAURANT_NAME.value, True))


def _is_forbidden_hotel(task: TaskIR, activity: Mapping[str, Any]) -> bool:
    return _matches_any(activity.get("position"), _constraint_values(task, ConstraintKind.HOTEL_NAME.value, True))


def _candidate_forbidden_attraction(task: TaskIR, candidate: Mapping[str, Any]) -> bool:
    return _matches_any(_candidate_name(candidate), _constraint_values(task, ConstraintKind.ATTRACTION_NAME.value, True)) or _matches_any(
        _candidate_get(candidate, "type", "attraction_type", "category"),
        _constraint_values(task, ConstraintKind.ATTRACTION_TYPE.value, True),
    )


def _candidate_forbidden_restaurant(task: TaskIR, candidate: Mapping[str, Any]) -> bool:
    return _matches_any(_candidate_name(candidate), _constraint_values(task, ConstraintKind.RESTAURANT_NAME.value, True)) or _matches_any(
        _candidate_get(candidate, "cuisine", "type", "restaurant_type"),
        _constraint_values(task, ConstraintKind.RESTAURANT_CUISINE.value, True),
    )


def _candidate_forbidden_hotel(task: TaskIR, candidate: Mapping[str, Any]) -> bool:
    return _matches_any(_candidate_name(candidate), _constraint_values(task, ConstraintKind.HOTEL_NAME.value, True)) or _matches_any(
        _candidate_get(candidate, "feature", "featurehoteltype", "featureHotelType"),
        _constraint_values(task, ConstraintKind.HOTEL_FEATURE.value, True),
    )


def _choose_attraction(pool: CandidatePool, task: TaskIR, exclude_plan: Optional[Mapping[str, Any]] = None) -> Optional[Dict[str, Any]]:
    used = _used_positions(exclude_plan, {"attraction"})
    candidates = [record for record in pool.attraction_options if not _candidate_forbidden_attraction(task, record)]
    candidates = [record for record in candidates if normalize_token(_candidate_name(record)) not in used]
    return dict(min(candidates, key=_candidate_price)) if candidates else None


def _choose_open_attraction(
    pool: CandidatePool,
    task: TaskIR,
    activity: Mapping[str, Any],
    exclude_plan: Optional[Mapping[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    used = _used_positions(exclude_plan, {"attraction"})
    current = normalize_token(activity.get("position"))
    candidates = [record for record in pool.attraction_options if not _candidate_forbidden_attraction(task, record)]
    candidates = [
        record
        for record in candidates
        if normalize_token(_candidate_name(record)) == current
        or normalize_token(_candidate_name(record)) not in used
    ]
    open_candidates = [
        record for record in candidates if _candidate_open_for_activity(record, activity)
    ]
    if not open_candidates:
        return None
    return dict(min(open_candidates, key=_candidate_price))


def _choose_restaurant(
    pool: CandidatePool,
    task: TaskIR,
    meal: str,
    exclude_plan: Optional[Mapping[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    used = _used_positions(exclude_plan, {"breakfast", "lunch", "dinner"})
    candidates = [record for record in pool.restaurant_options if not _candidate_forbidden_restaurant(task, record)]
    candidates = [record for record in candidates if normalize_token(_candidate_name(record)) not in used]
    compatible = [record for record in candidates if meal in {normalize_token(tag) for tag in _flatten(record.get("meal_tags"))}]
    candidates = compatible or candidates
    return dict(min(candidates, key=_candidate_price)) if candidates else None


def _choose_open_restaurant(
    pool: CandidatePool,
    task: TaskIR,
    activity: Mapping[str, Any],
    exclude_plan: Optional[Mapping[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    meal = activity.get("type", "lunch")
    used = _used_positions(exclude_plan, {"breakfast", "lunch", "dinner"})
    current = normalize_token(activity.get("position"))
    candidates = [record for record in pool.restaurant_options if not _candidate_forbidden_restaurant(task, record)]
    candidates = [
        record
        for record in candidates
        if normalize_token(_candidate_name(record)) == current
        or normalize_token(_candidate_name(record)) not in used
    ]
    meal_candidates = [
        record
        for record in candidates
        if meal in {normalize_token(tag) for tag in _flatten(record.get("meal_tags"))}
    ]
    candidates = meal_candidates or candidates
    open_candidates = [record for record in candidates if _candidate_open_for_activity(record, activity)]
    if not open_candidates:
        return None
    return dict(min(open_candidates, key=_candidate_price))


def _choose_hotel(
    pool: CandidatePool,
    task: TaskIR,
    prefer_required: bool = False,
    cheapest: bool = False,
) -> Optional[Dict[str, Any]]:
    candidates = [record for record in pool.hotel_options if not _candidate_forbidden_hotel(task, record)]
    if not candidates:
        return None
    required_room = _required_room_type(task)
    required_features = _constraint_values(task, ConstraintKind.HOTEL_FEATURE.value, False)

    def score(record: Mapping[str, Any]) -> Tuple[int, float]:
        tags = {normalize_token(tag) for tag in _flatten(record.get("tags"))}
        priority = 0
        if prefer_required:
            priority += 0 if "mandatory_name" in tags else 5
            priority += 0 if ("required_feature" in tags or "near_required_poi" in tags or "near_mandatory_poi" in tags) else 2
        if required_room and _candidate_room_type(record) != required_room:
            priority += 3
        if required_features and not _matches_any(_candidate_get(record, "feature", "featurehoteltype", "featureHotelType"), required_features):
            priority += 2
        return (0 if cheapest else priority, _candidate_price(record))

    chosen = dict(min(candidates, key=score))
    if required_room:
        chosen["room_type"] = required_room
    return chosen


def _candidate_by_name(records: Sequence[Mapping[str, Any]], name: Any) -> Optional[Dict[str, Any]]:
    target = normalize_token(name)
    for record in records:
        if normalize_token(_candidate_name(record)) == target:
            return dict(record)
    for record in records:
        if _matches_any(_candidate_name(record), [name]):
            return dict(record)
    return None


def _candidate_name(record: Mapping[str, Any]) -> str:
    return clean_text(_candidate_get(record, "name", "position"))


def _candidate_get(record: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in record and record[key] not in (None, ""):
            return record[key]
    raw = record.get("raw")
    if isinstance(raw, Mapping):
        for key in keys:
            if key in raw and raw[key] not in (None, ""):
                return raw[key]
    return ""


def _candidate_price(record: Mapping[str, Any]) -> float:
    value = _candidate_get(record, "price", "Price", "cost", "Cost", "avg_price")
    return _as_float(value, 0.0)


def _candidate_room_type(record: Mapping[str, Any]) -> str:
    return _room_type_value(_candidate_get(record, "room_type", "numbed", "numBed"))


def _required_room_type(task: TaskIR) -> str:
    for value in _constraint_values(task, ConstraintKind.ROOM_TYPE.value, False):
        room = _room_type_value(value)
        if room:
            return room
    return ""


def _room_type(activity: Mapping[str, Any]) -> str:
    return _room_type_value(activity.get("room_type"))


def _room_type_value(value: Any) -> str:
    token = normalize_token(value)
    if token in {"1", "1.0", "single", "single room", "single bed"}:
        return "single"
    if token in {"2", "2.0", "twin", "twin room", "twin bed", "double"}:
        return "twin"
    if token in {"3", "3.0", "family", "family room"}:
        return "family"
    return token


def _room_capacity_value(value: Any) -> int:
    room = _room_type_value(value)
    if room == "twin":
        return 2
    if room == "family":
        return 3
    try:
        parsed = int(float(value))
        return max(1, parsed)
    except (TypeError, ValueError):
        return 1


def _intercity_activity(candidate: Mapping[str, Any], task: TaskIR, direction: str) -> Dict[str, Any]:
    people = max(1, int(task.people_number or 1))
    mode = _intercity_mode(candidate)
    price = _candidate_price(candidate)
    price, cost, counts = calculate_cost(mode, price, people)
    activity = {
        "type": mode,
        "start_time": _clock(_candidate_get(candidate, "begin_time", "BeginTime", "start_time")),
        "end_time": _clock(_candidate_get(candidate, "end_time", "EndTime")),
        "start": clean_text(_candidate_get(candidate, "from_station", "From", "start")),
        "end": clean_text(_candidate_get(candidate, "to_station", "To", "end")),
        "price": price,
        "cost": cost,
        "transports": [],
        "direction": direction,
    }
    activity.update(counts)
    if mode == "airplane":
        activity["FlightID"] = clean_text(_candidate_get(candidate, "FlightID", "flight_id", "id"))
    else:
        activity["TrainID"] = clean_text(_candidate_get(candidate, "TrainID", "train_id", "id"))
    return activity


def _attraction_activity(
    candidate: Mapping[str, Any],
    task: TaskIR,
    existing: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    people = max(1, int(task.people_number or 1))
    start = _clock((existing or {}).get("start_time"), default=_clock(_candidate_get(candidate, "open_time", "opentime"), "09:30"))
    duration = _attraction_duration(candidate, existing)
    price, cost, counts = calculate_cost("attraction", _candidate_price(candidate), people)
    activity = {
        "type": "attraction",
        "position": _candidate_name(candidate),
        "start_time": start,
        "end_time": add_minutes(start, duration),
        "price": price,
        "cost": cost,
        "transports": [],
    }
    activity.update(counts)
    return activity


def _restaurant_activity(
    candidate: Mapping[str, Any],
    task: TaskIR,
    meal_type: str = "lunch",
    existing: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    people = max(1, int(task.people_number or 1))
    windows = {
        "breakfast": ("07:30", "08:30"),
        "lunch": ("12:00", "13:00"),
        "dinner": ("18:00", "19:30"),
    }
    start, end = windows.get(meal_type, windows["lunch"])
    if existing:
        start = existing.get("start_time", start)
        end = existing.get("end_time", end)
    price, cost, counts = calculate_cost(meal_type, _candidate_price(candidate), people)
    activity = {
        "type": meal_type,
        "position": _candidate_name(candidate),
        "start_time": start,
        "end_time": end,
        "price": price,
        "cost": cost,
        "transports": [],
    }
    activity.update(counts)
    return activity


def _hotel_activity(candidate: Mapping[str, Any], task: TaskIR) -> Dict[str, Any]:
    people = max(1, int(task.people_number or 1))
    room_type = _room_capacity_value(_candidate_get(candidate, "room_type", "numbed", "numBed"))
    required_room = _required_room_type(task)
    if required_room:
        room_type = _room_capacity_value(required_room)
    rooms = max(1, math.ceil(people / max(1, room_type)))
    price, cost, counts = calculate_cost("accommodation", _candidate_price(candidate), people, rooms=rooms)
    activity = {
        "type": "accommodation",
        "position": _candidate_name(candidate),
        "room_type": room_type,
        "rooms": counts["rooms"],
        "start_time": "20:30",
        "end_time": "23:00",
        "price": price,
        "cost": cost,
        "transports": [],
    }
    return activity


def _attraction_duration(candidate: Mapping[str, Any], existing: Optional[Mapping[str, Any]]) -> int:
    if existing:
        duration = parse_time(existing.get("end_time")) - parse_time(existing.get("start_time"))
        if duration > 0:
            return min(180, max(60, duration))
    value = _as_float(_candidate_get(candidate, "recommend_min_time", "recommendmintime"), 1.5)
    minutes = int(round(value * 60)) if value <= 10 else int(round(value))
    return min(180, max(60, minutes))


def _intercity_mode(candidate: Mapping[str, Any]) -> str:
    mode = normalize_token(_candidate_get(candidate, "mode", "type"))
    if mode in {"flight", "plane", "air", "airplane"}:
        return "airplane"
    if _candidate_get(candidate, "FlightID", "flight_id"):
        return "airplane"
    return "train"


def _cheapest_intercity(pool: CandidatePool, task: TaskIR, direction: str) -> Optional[Dict[str, Any]]:
    candidates = [
        record
        for record in pool.intercity_options
        if normalize_token(_candidate_get(record, "direction")) in {direction, ""}
        and _intercity_allowed(task, record, direction)
    ]
    if not candidates:
        return None
    return dict(min(candidates, key=_candidate_price))


def _intercity_allowed(task: TaskIR, candidate: Mapping[str, Any], direction: str) -> bool:
    mode = _intercity_mode(candidate)
    for constraint in task.constraints:
        if constraint.kind != ConstraintKind.INTERCITY_MODE.value:
            continue
        values = _flatten(constraint.value)
        for value in values:
            modes = []
            if isinstance(value, Mapping):
                modes = [normalize_token(value.get(direction)), normalize_token(value.get("any"))]
            else:
                modes = [normalize_token(value)]
            modes = ["airplane" if mode_i in {"flight", "plane", "air"} else mode_i for mode_i in modes if mode_i]
            if constraint.operator == Operator.FORBID_ANY.value and mode in modes:
                return False
            if constraint.operator != Operator.FORBID_ANY.value and modes and mode not in modes:
                return False
    return True


def _allowed_innercity_modes(task: TaskIR) -> List[str]:
    allowed = {"taxi", "metro", "walk"}
    required = set()
    for constraint in task.constraints:
        if constraint.kind != ConstraintKind.INNERCITY_MODE.value:
            continue
        values = {_mode(value) for value in _flatten(constraint.value)}
        if constraint.operator == Operator.FORBID_ANY.value:
            allowed -= values
        else:
            required |= values
    if required:
        allowed &= required
    return [mode for mode in ("taxi", "metro", "walk") if mode in allowed]


def _used_positions(plan: Optional[Mapping[str, Any]], types: set) -> set:
    if not plan:
        return set()
    return {
        normalize_token(activity.get("position"))
        for _, _, activity in _activities_with_indices(plan)
        if activity.get("type") in types
    }


def _least_busy_day(plan: Mapping[str, Any], activity_type: str) -> int:
    counts = []
    for index, day in enumerate(plan.get("itinerary", []) or [], start=1):
        count = sum(1 for activity in day.get("activities", []) if activity.get("type") == activity_type)
        counts.append((count, index))
    return min(counts)[1] if counts else 1


def _constraint_window_times(value: Mapping[str, Any], activity: Mapping[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    if value.get("start") and value.get("end"):
        return _clock(value.get("start")), _clock(value.get("end"))
    start = activity.get("start_time")
    end = activity.get("end_time")
    arrive = value.get("arrive")
    leave = value.get("leave")
    if isinstance(arrive, Mapping) and arrive.get("time"):
        if arrive.get("relation") == "no_earlier_than":
            start = max(start, _clock(arrive.get("time")), key=parse_time)
        elif arrive.get("relation") == "no_later_than":
            start = min(start, _clock(arrive.get("time")), key=parse_time)
    if isinstance(leave, Mapping) and leave.get("time"):
        if leave.get("relation") == "no_earlier_than":
            end = max(end, _clock(leave.get("time")), key=parse_time)
        elif leave.get("relation") == "no_later_than":
            end = min(end, _clock(leave.get("time")), key=parse_time)
    return _clock(start), _clock(end)


def _candidate_open_for_activity(candidate: Mapping[str, Any], activity: Mapping[str, Any]) -> bool:
    open_time = _clock(_candidate_get(candidate, "open_time", "opentime"), default="")
    end_time = _clock(_candidate_get(candidate, "end_time", "endtime", "close_time"), default="")
    if not open_time or not end_time:
        return True
    start = parse_time(activity.get("start_time"))
    end = parse_time(activity.get("end_time"))
    return parse_time(open_time) <= start and end <= parse_time(end_time)


def _move_inside_open_window(activity: Dict[str, Any], candidate: Mapping[str, Any], changes: List[str]) -> None:
    open_time = _clock(_candidate_get(candidate, "open_time", "opentime"), default="")
    end_time = _clock(_candidate_get(candidate, "end_time", "endtime", "close_time"), default="")
    if not open_time or not end_time:
        return
    duration = max(30, parse_time(activity.get("end_time")) - parse_time(activity.get("start_time")))
    start = open_time
    if parse_time(start) + duration > parse_time(end_time):
        duration = max(30, parse_time(end_time) - parse_time(start))
    activity["start_time"] = start
    activity["end_time"] = add_minutes(start, duration)
    changes.append("moved_activity_inside_open_window")


def _shift_activity_after_transport(activity: Dict[str, Any], changes: List[str]) -> None:
    transports = activity.get("transports", []) or []
    if not transports:
        return
    transport_end = transports[-1].get("end_time")
    if parse_time(activity.get("start_time")) >= parse_time(transport_end):
        return
    duration = max(30, parse_time(activity.get("end_time")) - parse_time(activity.get("start_time")))
    transport_end_minutes = parse_time(transport_end)
    if activity.get("type") == "accommodation" and transport_end_minutes + duration >= 24 * 60:
        activity["start_time"] = _clock_from_absolute_minutes(transport_end_minutes)
        activity["end_time"] = _clock_from_absolute_minutes(transport_end_minutes + duration)
    else:
        activity["start_time"] = _clock(transport_end)
        activity["end_time"] = add_minutes(activity["start_time"], duration)
    _fix_accommodation_duration(activity, changes)
    changes.append("shifted_activity_after_transport")


def _should_drop_after_canonical_timing(activity: Mapping[str, Any], required_positions: Optional[set] = None) -> bool:
    if normalize_token(activity.get("position")) in (required_positions or set()):
        return False
    activity_type = activity.get("type")
    if activity_type in {"train", "airplane", "accommodation"}:
        return False
    if parse_time(activity.get("start_time")) >= parse_time(activity.get("end_time")):
        return True
    if activity_type in {"breakfast", "lunch", "dinner"}:
        bounds = {
            "breakfast": ("06:00", "09:00"),
            "lunch": ("11:00", "14:00"),
            "dinner": ("17:00", "20:00"),
        }[activity_type]
        return not (
            parse_time(bounds[0]) <= parse_time(activity.get("start_time"))
            and parse_time(activity.get("end_time")) <= parse_time(bounds[1])
        )
    return False


def _can_drop_missing_route_activity(activity: Mapping[str, Any], required_positions: Optional[set] = None) -> bool:
    if activity.get("type") in {"train", "airplane", "accommodation"}:
        return False
    if normalize_token(activity.get("position")) in (required_positions or set()):
        return False
    return True


def _activity_end_after(start_time: Any, end_time: Any, default_duration: int = 60) -> str:
    start_minutes = parse_time(start_time)
    end_minutes = parse_time(end_time)
    if end_minutes > start_minutes:
        return _clock_from_absolute_minutes(end_minutes)
    return _clock_from_absolute_minutes(start_minutes + max(30, int(default_duration)))


def _fix_accommodation_duration(activity: Dict[str, Any], changes: List[str]) -> None:
    if activity.get("type") != "accommodation":
        return
    if parse_time(activity.get("start_time")) < parse_time(activity.get("end_time")):
        return
    if parse_time(activity.get("start_time")) < parse_time("23:59"):
        activity["end_time"] = "23:59"
        changes.append("fixed_late_accommodation_duration")


def _is_intercity_activity(activity: Mapping[str, Any]) -> bool:
    return activity.get("type") in {"train", "airplane"} or "TrainID" in activity or "FlightID" in activity


def _intercity_direction_from_activity(activity: Mapping[str, Any], task: TaskIR) -> str:
    direction = normalize_token(activity.get("direction"))
    if direction in {"outbound", "go"}:
        return "outbound"
    if direction in {"return", "back"}:
        return "return"

    start = activity.get("start")
    end = activity.get("end")
    if _city_in_text(task.start_city, start) and _city_in_text(task.target_city, end):
        return "outbound"
    if _city_in_text(task.target_city, start) and _city_in_text(task.start_city, end):
        return "return"
    return ""


def _city_in_text(city: Any, text: Any) -> bool:
    city_text = normalize_token(city)
    haystack = normalize_token(text)
    return bool(city_text and haystack and city_text in haystack)


def _same_intercity(left: Optional[Mapping[str, Any]], right: Optional[Mapping[str, Any]]) -> bool:
    if not isinstance(left, Mapping) or not isinstance(right, Mapping):
        return False
    return (
        clean_text(left.get("type")) == clean_text(right.get("type"))
        and clean_text(left.get("TrainID") or left.get("FlightID")) == clean_text(right.get("TrainID") or right.get("FlightID"))
        and clean_text(left.get("start")) == clean_text(right.get("start"))
        and clean_text(left.get("end")) == clean_text(right.get("end"))
    )


def _activity_far_outside_window(activity: Mapping[str, Any], candidate: Mapping[str, Any]) -> bool:
    open_time = _clock(_candidate_get(candidate, "open_time", "opentime"), default="")
    end_time = _clock(_candidate_get(candidate, "end_time", "endtime", "close_time"), default="")
    if not open_time or not end_time:
        return False
    start = parse_time(activity.get("start_time"))
    end = parse_time(activity.get("end_time"))
    open_minutes = parse_time(open_time)
    close_minutes = parse_time(end_time)
    return end <= open_minutes or start >= close_minutes


def _budget_violated(plan: Mapping[str, Any], task: TaskIR) -> bool:
    for kind, budget in _budget_limits(task).items():
        if _plan_cost_for_budget_kind(plan, kind) > budget:
            return True
    return False


def _budget_limits(task: TaskIR) -> Dict[str, float]:
    result = {}
    for constraint in task.constraints:
        if constraint.operator != Operator.LEQ.value:
            continue
        if constraint.kind not in {
            ConstraintKind.BUDGET_TOTAL.value,
            ConstraintKind.BUDGET_INTERCITY.value,
            ConstraintKind.BUDGET_HOTEL.value,
            ConstraintKind.BUDGET_RESTAURANT.value,
            ConstraintKind.BUDGET_ATTRACTION.value,
            ConstraintKind.INNERCITY_BUDGET.value,
        }:
            continue
        try:
            result[constraint.kind] = float(constraint.value)
        except (TypeError, ValueError):
            pass
    return result


def _plan_cost_for_budget_kind(plan: Mapping[str, Any], kind: str) -> float:
    if kind == ConstraintKind.BUDGET_TOTAL.value:
        return _plan_total_cost(plan)
    total = 0.0
    for _, _, activity in _activities_with_indices(plan):
        activity_type = activity.get("type")
        if kind == ConstraintKind.BUDGET_INTERCITY.value and activity_type in {"train", "airplane"}:
            total += _as_float(activity.get("cost"))
        elif kind == ConstraintKind.BUDGET_HOTEL.value and activity_type == "accommodation":
            total += _as_float(activity.get("cost"))
        elif kind == ConstraintKind.BUDGET_RESTAURANT.value and activity_type in {"breakfast", "lunch", "dinner"}:
            total += _as_float(activity.get("cost"))
        elif kind == ConstraintKind.BUDGET_ATTRACTION.value and activity_type == "attraction":
            total += _as_float(activity.get("cost"))
        elif kind == ConstraintKind.INNERCITY_BUDGET.value:
            total += sum(
                _as_float(transport.get("cost"))
                for transport in activity.get("transports", []) or []
                if isinstance(transport, Mapping)
            )
    return round(total, 2)


def _plan_total_cost(plan: Mapping[str, Any]) -> float:
    total = 0.0
    for _, _, activity in _activities_with_indices(plan):
        total += _as_float(activity.get("cost"))
        for transport in activity.get("transports", []) or []:
            if isinstance(transport, Mapping):
                total += _as_float(transport.get("cost"))
    return round(total, 2)


def _activity_cost(activity: Mapping[str, Any]) -> float:
    return _as_float(activity.get("cost")) + sum(_as_float(t.get("cost")) for t in activity.get("transports", []) if isinstance(t, Mapping))


def _valid_transport(route: Any) -> bool:
    if not isinstance(route, list) or not route:
        return False
    for segment in route:
        if not isinstance(segment, Mapping):
            return False
        for key in ("start", "end", "mode", "start_time", "end_time", "price", "cost", "distance"):
            if key not in segment:
                return False
    return True


def _normalize_transport_route(raw: Any, people: int, requested_mode: str) -> List[Dict[str, Any]]:
    return canonicalize_transport_route(raw, max(1, int(people or 1)))


def _synthetic_transport(start: Any, end: Any, start_time: Any, mode: str, people: int) -> Dict[str, Any]:
    price = 0.0 if mode == "walk" else 4.0
    price, cost, counts = calculate_cost(mode, price, max(1, int(people or 1)))
    result = {
        "start": clean_text(start),
        "end": clean_text(end),
        "mode": mode,
        "type": mode,
        "start_time": _clock(start_time),
        "end_time": add_minutes(_clock(start_time), 20 if mode == "metro" else 15),
        "price": price,
        "cost": cost,
        "distance": 1.0 if mode == "walk" else 5.0,
    }
    result.update(counts)
    return result


def _transport_unit_price(transport: Mapping[str, Any], people: int, mode: str) -> float:
    if mode == "walk":
        return 0.0
    if "price" in transport and transport.get("price") not in (None, ""):
        return _as_float(transport.get("price"))
    cost = _as_float(transport.get("cost"))
    divisor = max(1, math.ceil(max(1, people) / 4)) if mode == "taxi" else max(1, people)
    return cost / divisor


def _set_price_cost(target: Dict[str, Any], price: float, cost: float, changes: List[str], prefix: str = "fixed_price_cost") -> None:
    if round(_as_float(target.get("price")), 2) != round(price, 2) or round(_as_float(target.get("cost")), 2) != round(cost, 2):
        target["price"] = round(price, 2)
        target["cost"] = round(cost, 2)
        changes.append(prefix)


def _set_if_changed(target: Dict[str, Any], key: str, value: Any, changes: List[str], change: str) -> None:
    if target.get(key) != value:
        target[key] = value
        changes.append(change)


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in (None, ""):
            return default
        return float(str(value).replace(",", ""))
    except (TypeError, ValueError):
        return default


def _clock(value: Any, default: str = "00:00") -> str:
    text = clean_text(value)
    if not text or ":" not in text:
        return default
    try:
        hour, minute = text.split(":", 1)
        return "{:02d}:{:02d}".format(int(hour) % 24, int(minute))
    except (TypeError, ValueError):
        return default


def _clock_from_minutes(minutes: int) -> str:
    minutes = max(0, int(minutes)) % (24 * 60)
    return "{:02d}:{:02d}".format(minutes // 60, minutes % 60)


def _clock_from_absolute_minutes(minutes: int) -> str:
    minutes = max(0, int(minutes))
    return "{:02d}:{:02d}".format(minutes // 60, minutes % 60)


def _mode(value: Any) -> str:
    token = normalize_token(value)
    if token in {"subway"}:
        return "metro"
    if token in {"cab", "taxis"}:
        return "taxi"
    if token in {"walking"}:
        return "walk"
    return token if token in {"taxi", "metro", "walk"} else "walk"


def _fingerprint(plan: Mapping[str, Any]) -> str:
    import json

    return json.dumps(plan, ensure_ascii=False, sort_keys=True, default=str)


def _dedupe_strings(values: Iterable[str]) -> List[str]:
    seen = set()
    result = []
    for value in values:
        text = clean_text(value)
        if text and text not in seen:
            seen.add(text)
            result.append(text)
    return result
