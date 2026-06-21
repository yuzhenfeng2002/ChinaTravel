"""Build evaluator-compatible ChinaTravel plan JSON."""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .ir import ConstraintKind, Operator, PlanDraft, TaskIR
from .utils import clean_text


logger = logging.getLogger(__name__)

MEAL_WINDOWS = {
    "breakfast": ("07:30", "08:15"),
    "lunch": ("12:00", "13:00"),
    "dinner": ("18:00", "19:00"),
}

MEAL_BOUNDS = {
    "breakfast": ("06:00", "09:00"),
    "lunch": ("11:00", "14:00"),
    "dinner": ("17:00", "20:00"),
}


def parse_time(value: Any, default: str = "00:00") -> int:
    text = clean_text(value) or default
    if "次日" in text:
        text = text.split("次日")[-1]
        offset = 24 * 60
    else:
        offset = 0
    if ":" not in text:
        text = default
    try:
        hour, minute = text.split(":", 1)
        return offset + int(hour) * 60 + int(minute)
    except (TypeError, ValueError):
        hour, minute = default.split(":", 1)
        return int(hour) * 60 + int(minute)


def format_time(minutes: int) -> str:
    minutes = max(0, int(round(minutes))) % (24 * 60)
    return "{:02d}:{:02d}".format(minutes // 60, minutes % 60)


def add_minutes(value: Any, minutes: int) -> str:
    return format_time(parse_time(value) + int(round(minutes)))


def max_time(*values: Any) -> str:
    return format_time(max(parse_time(value) for value in values if value is not None))


def min_time(*values: Any) -> str:
    return format_time(min(parse_time(value) for value in values if value is not None))


def empty_plan(task: Optional[TaskIR] = None) -> PlanDraft:
    metadata: Dict[str, Any] = {}
    if task is not None:
        metadata.update(
            {
                "days": task.days,
                "people_number": task.people_number,
                "start_city": task.start_city,
                "target_city": task.target_city,
            }
        )
    return PlanDraft(itinerary=[], selected={}, cost_breakdown={}, metadata=metadata)


def build_plan_draft(task: TaskIR, selections: Mapping[str, Any]) -> PlanDraft:
    selected = dict(selections)
    cost_breakdown = {
        key: _extract_cost(value)
        for key, value in selected.items()
        if _extract_cost(value) is not None
    }
    return PlanDraft(
        itinerary=_daily_shell(task),
        selected=selected,
        cost_breakdown=cost_breakdown,
        metadata={
            "days": task.days,
            "people_number": task.people_number,
            "start_city": task.start_city,
            "target_city": task.target_city,
        },
    )


def build_plan_json(
    task: TaskIR,
    selected_or_draft: Optional[Any] = None,
    env_adapter: Optional[Any] = None,
) -> Dict[str, Any]:
    """Convert selected candidates or a PlanDraft into schema-valid plan JSON."""

    selected = _selected_mapping(selected_or_draft)
    people = max(1, int(task.people_number or _get(selected, ("people_number",), 1) or 1))
    days = max(1, int(task.days or _get(selected, ("days",), 1) or 1))

    plan = {
        "people_number": people,
        "start_city": task.start_city or clean_text(_get(selected, ("start_city",), "")),
        "target_city": task.target_city or clean_text(_get(selected, ("target_city",), "")),
        "itinerary": [{"day": day, "activities": []} for day in range(1, days + 1)],
    }

    outbound = _pick_intercity(selected, "outbound")
    return_trip = _pick_intercity(selected, "return")
    hotel = _first_candidate(selected, ("hotel", "accommodation", "hotels", "hotel_options"))
    attractions = _candidate_list(selected, ("attractions", "attraction_options"))
    restaurants = _candidate_list(selected, ("restaurants", "restaurant_options"))
    meal_plan = _meal_plan(selected, days)
    attraction_plan = _activity_plan(selected, "attraction_plan", days)

    attraction_days = attraction_plan or _split_across_days(attractions, days)
    restaurant_iter = iter([] if meal_plan else restaurants)
    current_total_cost = 0.0
    prev_position = ""
    current_time = "08:30"

    if outbound:
        activity = _intercity_activity(outbound, people, "outbound")
        plan["itinerary"][0]["activities"].append(activity)
        current_total_cost += activity["cost"]
        prev_position = _activity_position(activity)
        current_time = activity["end_time"]

    for day_index, day_plan in enumerate(plan["itinerary"], start=1):
        activities = day_plan["activities"]
        if activities:
            prev_position, current_time = _day_start_state(activities, day_index)
        elif day_index > 1:
            current_time = "07:30"
        latest_optional_end = None
        if day_index == days and return_trip:
            latest_optional_end = max(0, parse_time(_candidate_get(return_trip, "begin_time", "BeginTime", "start_time")) - 90)

        breakfast_candidate = _meal_candidate(meal_plan, day_index, "breakfast")
        if breakfast_candidate is not None:
            breakfast = _restaurant_activity(
                breakfast_candidate,
                people,
                "breakfast",
                MEAL_WINDOWS["breakfast"][0],
                MEAL_WINDOWS["breakfast"][1],
            )
            _append_with_transport(
                activities,
                breakfast,
                plan["target_city"],
                prev_position,
                current_time,
                task,
                env_adapter,
                current_total_cost,
                latest_optional_end=latest_optional_end,
            )
            if breakfast in activities:
                current_total_cost += _activity_plus_transport_cost(breakfast)
                prev_position, current_time = _activity_position(breakfast), breakfast["end_time"]
        elif day_index > 1 and hotel:
            breakfast = _restaurant_activity(
                hotel,
                people,
                "breakfast",
                MEAL_WINDOWS["breakfast"][0],
                MEAL_WINDOWS["breakfast"][1],
                force_price=0.0,
            )
            _append_with_transport(
                activities,
                breakfast,
                plan["target_city"],
                prev_position,
                current_time,
                task,
                env_adapter,
                current_total_cost,
                latest_optional_end=latest_optional_end,
            )
            if breakfast in activities:
                current_total_cost += _activity_plus_transport_cost(breakfast)
                prev_position, current_time = _activity_position(breakfast), breakfast["end_time"]

        day_attractions = attraction_days[day_index - 1]
        morning_attraction = day_attractions[:1]
        afternoon_attractions = day_attractions[1:]

        for attraction in morning_attraction:
            activity = _attraction_activity(
                attraction,
                people,
                suggested_start=max_time(
                    current_time,
                    _candidate_get(attraction, "slot_start") or "09:30",
                ),
            )
            _append_with_transport(
                activities,
                activity,
                plan["target_city"],
                prev_position,
                current_time,
                task,
                env_adapter,
                current_total_cost,
                latest_optional_end=latest_optional_end,
            )
            if activity in activities:
                current_total_cost += _activity_plus_transport_cost(activity)
                prev_position, current_time = _activity_position(activity), activity["end_time"]

        lunch_candidate = _meal_candidate(meal_plan, day_index, "lunch") or next(restaurant_iter, None)
        if lunch_candidate is not None:
            lunch = _restaurant_activity(
                lunch_candidate,
                people,
                "lunch",
                MEAL_WINDOWS["lunch"][0],
                MEAL_WINDOWS["lunch"][1],
            )
            _append_with_transport(
                activities,
                lunch,
                plan["target_city"],
                prev_position,
                current_time,
                task,
                env_adapter,
                current_total_cost,
                latest_optional_end=latest_optional_end,
            )
            if lunch in activities:
                current_total_cost += _activity_plus_transport_cost(lunch)
                prev_position, current_time = _activity_position(lunch), lunch["end_time"]

        for attraction in afternoon_attractions:
            activity = _attraction_activity(
                attraction,
                people,
                suggested_start=max_time(
                    current_time,
                    _candidate_get(attraction, "slot_start") or "14:00",
                ),
            )
            _append_with_transport(
                activities,
                activity,
                plan["target_city"],
                prev_position,
                current_time,
                task,
                env_adapter,
                current_total_cost,
                latest_optional_end=latest_optional_end,
            )
            if activity in activities:
                current_total_cost += _activity_plus_transport_cost(activity)
                prev_position, current_time = _activity_position(activity), activity["end_time"]

        dinner_candidate = _meal_candidate(meal_plan, day_index, "dinner") or next(restaurant_iter, None)
        if dinner_candidate is not None:
            dinner = _restaurant_activity(
                dinner_candidate,
                people,
                "dinner",
                MEAL_WINDOWS["dinner"][0],
                MEAL_WINDOWS["dinner"][1],
            )
            _append_with_transport(
                activities,
                dinner,
                plan["target_city"],
                prev_position,
                current_time,
                task,
                env_adapter,
                current_total_cost,
                latest_optional_end=latest_optional_end,
            )
            if dinner in activities:
                current_total_cost += _activity_plus_transport_cost(dinner)
                prev_position, current_time = _activity_position(dinner), dinner["end_time"]

        if hotel and day_index < days:
            accommodation = _accommodation_activity(
                hotel,
                people,
                suggested_start=max_time(current_time, "20:30"),
            )
            _append_with_transport(
                activities,
                accommodation,
                plan["target_city"],
                prev_position,
                current_time,
                task,
                env_adapter,
                current_total_cost,
            )
            if accommodation in activities:
                current_total_cost += _activity_plus_transport_cost(accommodation)
                prev_position, current_time = _activity_position(accommodation), accommodation["end_time"]

    if return_trip:
        last_day = plan["itinerary"][-1]["activities"]
        activity = _intercity_activity(return_trip, people, "return")
        if last_day:
            prev_position, current_time = _day_start_state(last_day, days)
        _append_with_transport(
            last_day,
            activity,
            plan["target_city"],
            prev_position,
            current_time,
            task,
            env_adapter,
            current_total_cost,
            required=True,
        )
        current_total_cost += _activity_plus_transport_cost(activity)

    return _finalize_plan(plan)


def plan_to_json(
    task: TaskIR,
    selected_or_draft: Optional[Any] = None,
    env_adapter: Optional[Any] = None,
) -> Dict[str, Any]:
    return build_plan_json(task, selected_or_draft, env_adapter=env_adapter)


def calculate_cost(
    activity_type: str,
    unit_price: Any,
    people: int,
    rooms: Optional[int] = None,
    cars: Optional[int] = None,
) -> Tuple[float, float, Dict[str, int]]:
    """Centralized price/cost/ticket/room/car calculation."""

    price = _safe_float(unit_price, 0.0)
    if activity_type in {"airplane", "train", "attraction", "breakfast", "lunch", "dinner"}:
        tickets = max(1, int(people))
        return price, _round_money(price * tickets), {"tickets": tickets}
    if activity_type == "accommodation":
        room_count = max(1, int(rooms or math.ceil(max(1, people) / 2)))
        return price, _round_money(price * room_count), {"rooms": room_count}
    if activity_type == "metro":
        tickets = max(1, int(people))
        return price, _round_money(price * tickets), {"tickets": tickets}
    if activity_type == "taxi":
        car_count = max(1, int(cars or math.ceil(max(1, people) / 4)))
        return price, _round_money(price * car_count), {"cars": car_count}
    if activity_type == "walk":
        return 0.0, 0.0, {}
    return price, price, {}


def _append_with_transport(
    activities: List[Dict[str, Any]],
    activity: Dict[str, Any],
    city: str,
    prev_position: str,
    current_time: str,
    task: TaskIR,
    env_adapter: Optional[Any],
    current_total_cost: float,
    latest_optional_end: Optional[int] = None,
    required: bool = False,
) -> None:
    if not required and latest_optional_end is not None and parse_time(activity.get("start_time")) >= latest_optional_end:
        return
    current_position = _transport_destination(activity)
    if prev_position and current_position and prev_position != current_position:
        transports = _choose_transport(
            task,
            env_adapter,
            city,
            prev_position,
            current_position,
            current_time,
            current_total_cost,
        )
        if not transports and not required:
            return
        activity["transports"] = transports
        if transports:
            transport_end = transports[-1]["end_time"]
            if activity.get("type") in {"train", "airplane"} and parse_time(activity["start_time"]) < parse_time(transport_end):
                travel_minutes = max(1, parse_time(transport_end) - parse_time(transports[0]["start_time"]))
                latest_start = format_time(parse_time(activity["start_time"]) - travel_minutes)
                earlier = _choose_transport(
                    task,
                    env_adapter,
                    city,
                    prev_position,
                    current_position,
                    latest_start,
                    current_total_cost,
                )
                if earlier and parse_time(earlier[-1]["end_time"]) <= parse_time(activity["start_time"]):
                    transports = earlier
                    activity["transports"] = transports
                    transport_end = transports[-1]["end_time"]
            if activity.get("type") not in {"train", "airplane"} and parse_time(activity["start_time"]) < parse_time(transport_end):
                duration = max(1, parse_time(activity["end_time"]) - parse_time(activity["start_time"]))
                activity["start_time"] = transport_end
                activity["end_time"] = add_minutes(transport_end, duration)
                if activity.get("type") == "accommodation" and parse_time(activity["start_time"]) >= parse_time(activity["end_time"]):
                    activity["end_time"] = "23:59" if parse_time(activity["start_time"]) < parse_time("23:59") else activity["start_time"]
    else:
        activity["transports"] = []
    if not required:
        if activity.get("type") in MEAL_BOUNDS and not _meal_time_valid(activity):
            return
        if latest_optional_end is not None and parse_time(activity.get("end_time")) > latest_optional_end:
            return
    activities.append(activity)


def _choose_transport(
    task: TaskIR,
    env_adapter: Optional[Any],
    city: str,
    start: str,
    end: str,
    start_time: str,
    current_total_cost: float,
) -> List[Dict[str, Any]]:
    if env_adapter is None:
        logger.info("no EnvAdapter supplied; omitting transport %s -> %s", start, end)
        return []

    allowed = _allowed_innercity_modes(task)
    preferred = _preferred_modes(task, env_adapter, city, start, end, start_time, allowed)
    for mode in list(preferred) + [mode for mode in ("taxi", "metro", "walk") if mode in allowed and mode not in preferred]:
        raw_route = _safe_goto(env_adapter, city, start, end, start_time, mode)
        if not raw_route:
            continue
        route = canonicalize_transport_route(raw_route, task.people_number)
        if not route:
            continue
        return route

    logger.info("no inner-city route found for %s -> %s", start, end)
    return []


def _preferred_modes(
    task: TaskIR,
    env_adapter: Any,
    city: str,
    start: str,
    end: str,
    start_time: str,
    allowed: Sequence[str],
) -> List[str]:
    allowed_set = set(allowed)
    ordered: List[str] = []

    for constraint in task.constraints:
        if constraint.kind != ConstraintKind.IF_DISTANCE_GT_MODE.value:
            continue
        if not isinstance(constraint.value, Mapping):
            continue
        threshold = _safe_float(constraint.value.get("distance"), None)
        mode = _mode_name(constraint.value.get("mode"))
        if threshold is None or mode not in allowed_set:
            continue
        try:
            distance = env_adapter.poi_distance(city, start, end, mode="walk", start_time=start_time)
        except Exception as exc:
            logger.info("distance rule lookup failed for %s -> %s: %s", start, end, exc)
            distance = None
        if distance is not None and distance > threshold:
            ordered.append(mode)

    mode_order = ("metro", "walk", "taxi") if _has_innercity_budget(task) else ("taxi", "metro", "walk")
    for mode in mode_order:
        if mode in allowed_set and mode not in ordered:
            if mode == "walk":
                distance = None
                try:
                    distance = env_adapter.poi_distance(city, start, end, mode="walk", start_time=start_time)
                except Exception:
                    distance = None
                if distance is not None and distance > 1.5 and len(allowed_set) > 1:
                    continue
            ordered.append(mode)
    for mode in allowed:
        if mode not in ordered:
            ordered.append(mode)
    return ordered


def _has_innercity_budget(task: TaskIR) -> bool:
    return any(
        constraint.kind == ConstraintKind.INNERCITY_BUDGET.value
        and constraint.operator == Operator.LEQ.value
        for constraint in task.constraints
    )


def _allowed_innercity_modes(task: TaskIR) -> List[str]:
    allowed = {"taxi", "metro", "walk"}
    required = set()
    for constraint in task.constraints:
        if constraint.kind != ConstraintKind.INNERCITY_MODE.value:
            continue
        values = [_mode_name(value) for value in _flatten(constraint.value)]
        if constraint.operator == Operator.FORBID_ANY.value:
            allowed -= set(values)
        elif values:
            required |= set(values)
    if required:
        allowed &= required
    return [mode for mode in ("taxi", "metro", "walk") if mode in allowed]


def _normalize_transports(
    raw_route: Any,
    people: int,
    requested_mode: str,
) -> List[Dict[str, Any]]:
    return canonicalize_transport_route(raw_route, people)


def canonicalize_transport_route(raw_route: Any, people_number: int) -> List[Dict[str, Any]]:
    if not isinstance(raw_route, list):
        return []
    people = max(1, int(people_number or 1))
    route = []
    for segment in raw_route:
        if not isinstance(segment, Mapping):
            return []
        mode = _mode_name(segment.get("mode"))
        if mode not in {"walk", "metro", "taxi"}:
            return []
        price = 0.0 if mode == "walk" else _safe_float(segment.get("cost"), 0.0)
        if mode == "walk":
            cost = 0.0
            count_fields: Dict[str, int] = {}
        elif mode == "metro":
            count_fields = {"tickets": people}
            cost = _round_money(price * people)
        else:
            cars = max(1, math.ceil(people / 4))
            count_fields = {"cars": cars}
            cost = _round_money(price * cars)
        normalized = {
            "start": clean_text(segment.get("start")),
            "end": clean_text(segment.get("end")),
            "mode": mode,
            "type": mode,
            "start_time": segment.get("start_time"),
            "end_time": segment.get("end_time"),
            "price": price,
            "cost": cost,
            "distance": segment.get("distance"),
        }
        normalized.update(count_fields)
        route.append(normalized)
    return route


def assert_transport_chain(plan: Mapping[str, Any]) -> bool:
    previous_position = ""
    for day in plan.get("itinerary", []) or []:
        for activity in day.get("activities", []) or []:
            if "transports" not in activity:
                raise AssertionError("activity missing transports")
            if "position" in activity:
                current_position = activity["position"]
                next_previous = activity["position"]
            elif "start" in activity:
                current_position = activity["start"]
                next_previous = activity.get("end", "")
            else:
                raise AssertionError("activity missing position/start")
            transports = activity.get("transports")
            if previous_position and current_position != previous_position:
                if not isinstance(transports, list) or not transports:
                    raise AssertionError("missing transport {} -> {}".format(previous_position, current_position))
                if transports[0].get("start") != previous_position:
                    raise AssertionError("transport starts at {}, expected {}".format(transports[0].get("start"), previous_position))
                if transports[-1].get("end") != current_position:
                    raise AssertionError("transport ends at {}, expected {}".format(transports[-1].get("end"), current_position))
            previous_position = next_previous
    return True


def _intercity_activity(candidate: Mapping[str, Any], people: int, direction: str) -> Dict[str, Any]:
    mode = _intercity_mode(candidate)
    price = _candidate_price(candidate)
    price, cost, counts = calculate_cost(mode, price, people)
    activity = {
        "type": mode,
        "start_time": _safe_clock(_candidate_get(candidate, "begin_time", "BeginTime", "start_time")),
        "end_time": _safe_clock(_candidate_get(candidate, "end_time", "EndTime")),
        "start": clean_text(_candidate_get(candidate, "from_station", "From", "start")),
        "end": clean_text(_candidate_get(candidate, "to_station", "To", "end")),
        "price": price,
        "cost": cost,
        "transports": [],
    }
    activity.update(counts)
    if mode == "airplane":
        activity["FlightID"] = clean_text(_candidate_get(candidate, "FlightID", "flight_id", "id"))
    else:
        activity["TrainID"] = clean_text(_candidate_get(candidate, "TrainID", "train_id", "id"))
    activity["direction"] = direction
    return activity


def _attraction_activity(candidate: Mapping[str, Any], people: int, suggested_start: str) -> Dict[str, Any]:
    price = _candidate_price(candidate)
    price, cost, counts = calculate_cost("attraction", price, people)
    start_time = _window_start(candidate, suggested_start)
    duration = _attraction_duration(candidate)
    activity = {
        "type": "attraction",
        "position": clean_text(_candidate_get(candidate, "name", "position")),
        "start_time": start_time,
        "end_time": add_minutes(start_time, duration),
        "price": price,
        "cost": cost,
        "transports": [],
    }
    activity.update(counts)
    return activity


def _restaurant_activity(
    candidate: Mapping[str, Any],
    people: int,
    meal_type: str,
    start_time: str,
    end_time: str,
    force_price: Optional[float] = None,
) -> Dict[str, Any]:
    price = force_price if force_price is not None else _candidate_price(candidate)
    price, cost, counts = calculate_cost(meal_type, price, people)
    activity = {
        "type": meal_type,
        "position": clean_text(_candidate_get(candidate, "name", "position")),
        "start_time": start_time,
        "end_time": end_time,
        "price": price,
        "cost": cost,
        "transports": [],
    }
    activity.update(counts)
    return activity


def _accommodation_activity(candidate: Mapping[str, Any], people: int, suggested_start: str) -> Dict[str, Any]:
    room_type = _room_type_int(_candidate_get(candidate, "room_type", "numbed", "numBed"))
    rooms = max(1, math.ceil(people / max(1, room_type)))
    price = _candidate_price(candidate)
    price, cost, counts = calculate_cost("accommodation", price, people, rooms=rooms)
    activity = {
        "type": "accommodation",
        "position": clean_text(_candidate_get(candidate, "name", "position")),
        "room_type": room_type,
        "start_time": suggested_start,
        "end_time": "23:00",
        "price": price,
        "cost": cost,
        "transports": [],
    }
    activity.update(counts)
    return activity


def _finalize_plan(plan: Dict[str, Any]) -> Dict[str, Any]:
    for day in plan["itinerary"]:
        for activity in day["activities"]:
            activity.setdefault("transports", [])
            activity["start_time"] = _safe_clock(activity.get("start_time"))
            activity["end_time"] = _safe_clock(activity.get("end_time"))
            activity["price"] = _round_money(activity.get("price", 0.0))
            activity["cost"] = _round_money(activity.get("cost", 0.0))
            if "tickets" in activity:
                activity["tickets"] = int(activity["tickets"])
            if "rooms" in activity:
                activity["rooms"] = int(activity["rooms"])
            if "room_type" in activity:
                activity["room_type"] = int(activity["room_type"])
    return plan


def _day_start_state(activities: List[Dict[str, Any]], day_index: int) -> Tuple[str, str]:
    if activities:
        last = activities[-1]
        return _activity_position(last), last.get("end_time", "09:00")
    return "", "09:00" if day_index > 1 else "08:30"


def _activity_position(activity: Mapping[str, Any]) -> str:
    return clean_text(activity.get("position") or activity.get("end") or activity.get("start"))


def _transport_destination(activity: Mapping[str, Any]) -> str:
    if activity.get("type") in {"train", "airplane"}:
        return clean_text(activity.get("start"))
    return _activity_position(activity)


def _activity_plus_transport_cost(activity: Mapping[str, Any]) -> float:
    return _safe_float(activity.get("cost"), 0.0) + _route_cost(activity.get("transports", []))


def _meal_time_valid(activity: Mapping[str, Any]) -> bool:
    bounds = MEAL_BOUNDS.get(clean_text(activity.get("type")))
    if not bounds:
        return True
    start_bound, end_bound = bounds
    return parse_time(start_bound) <= parse_time(activity.get("start_time")) and parse_time(activity.get("end_time")) <= parse_time(end_bound)


def _route_cost(route: Iterable[Mapping[str, Any]]) -> float:
    return sum(_safe_float(segment.get("cost"), 0.0) for segment in route)


def _safe_goto(
    env_adapter: Any,
    city: str,
    start: str,
    end: str,
    start_time: str,
    mode: str,
) -> List[Dict[str, Any]]:
    try:
        route = env_adapter.goto(city, start, end, start_time, mode)
    except TypeError:
        try:
            route = env_adapter.goto(
                city=city,
                start=start,
                end=end,
                start_time=start_time,
                mode=mode,
            )
        except Exception as exc:
            logger.info("goto failed for %s -> %s by %s: %s", start, end, mode, exc)
            return []
    except Exception as exc:
        logger.info("goto failed for %s -> %s by %s: %s", start, end, mode, exc)
        return []
    return route if isinstance(route, list) else []


def _budget_remaining(task: TaskIR, current_total_cost: float) -> Optional[float]:
    for constraint in task.constraints:
        if constraint.kind == ConstraintKind.BUDGET_TOTAL.value and constraint.operator == Operator.LEQ.value:
            budget = _safe_float(constraint.value, None)
            if budget is not None:
                return max(0.0, budget - current_total_cost)
    return None


def _selected_mapping(selected_or_draft: Optional[Any]) -> Dict[str, Any]:
    if selected_or_draft is None:
        return {}
    if isinstance(selected_or_draft, PlanDraft):
        return dict(selected_or_draft.selected or {})
    if isinstance(selected_or_draft, Mapping):
        return dict(selected_or_draft)
    if hasattr(selected_or_draft, "to_dict"):
        value = selected_or_draft.to_dict()
        return dict(value.get("selected", value)) if isinstance(value, Mapping) else {}
    return {}


def _pick_intercity(selected: Mapping[str, Any], direction: str) -> Optional[Mapping[str, Any]]:
    direct_keys = (
        ("outbound_intercity", "go_intercity", "intercity_outbound")
        if direction == "outbound"
        else ("return_intercity", "back_intercity", "intercity_return")
    )
    direct = _first_candidate(selected, direct_keys)
    if direct:
        return direct

    candidates = _candidate_list(selected, ("intercity", "intercity_options"))
    for candidate in candidates:
        if normalize(candidate.get("direction")) in {direction, "go" if direction == "outbound" else "back"}:
            return candidate
    if direction == "outbound" and candidates:
        return candidates[0]
    if direction == "return" and len(candidates) > 1:
        return candidates[-1]
    return None


def _first_candidate(selected: Mapping[str, Any], keys: Sequence[str]) -> Optional[Mapping[str, Any]]:
    values = _candidate_list(selected, keys)
    return values[0] if values else None


def _candidate_list(selected: Mapping[str, Any], keys: Sequence[str]) -> List[Mapping[str, Any]]:
    for key in keys:
        if key not in selected or selected[key] is None:
            continue
        value = selected[key]
        if isinstance(value, list):
            return [_candidate_record(item) for item in value if _candidate_record(item)]
        if isinstance(value, tuple):
            return [_candidate_record(item) for item in value if _candidate_record(item)]
        record = _candidate_record(value)
        return [record] if record else []
    return []


def _meal_plan(selected: Mapping[str, Any], days: int) -> List[Dict[str, Mapping[str, Any]]]:
    raw = selected.get("meal_plan") or selected.get("restaurants_by_day")
    if not raw:
        return []

    raw_days: List[Any]
    if isinstance(raw, Mapping):
        raw_days = [raw[key] for key in sorted(raw.keys(), key=lambda item: str(item))]
    elif isinstance(raw, list):
        raw_days = raw
    elif isinstance(raw, tuple):
        raw_days = list(raw)
    else:
        return []

    result: List[Dict[str, Mapping[str, Any]]] = []
    for day in raw_days[:days]:
        if not isinstance(day, Mapping):
            result.append({})
            continue
        day_plan: Dict[str, Mapping[str, Any]] = {}
        for meal in ("breakfast", "lunch", "dinner"):
            record = _candidate_record(day.get(meal))
            if record:
                day_plan[meal] = record
        result.append(day_plan)
    while len(result) < days:
        result.append({})
    return result


def _activity_plan(selected: Mapping[str, Any], key: str, days: int) -> List[List[Mapping[str, Any]]]:
    raw = selected.get(key)
    if not raw:
        return []

    if isinstance(raw, Mapping):
        raw_days = [raw[item] for item in sorted(raw.keys(), key=lambda value: str(value))]
    elif isinstance(raw, list):
        raw_days = raw
    elif isinstance(raw, tuple):
        raw_days = list(raw)
    else:
        return []

    result: List[List[Mapping[str, Any]]] = []
    for day_items in raw_days[:days]:
        if isinstance(day_items, (list, tuple)):
            result.append([record for item in day_items if (record := _candidate_record(item))])
        else:
            record = _candidate_record(day_items)
            result.append([record] if record else [])
    while len(result) < days:
        result.append([])
    return result


def _meal_candidate(
    meal_plan: Sequence[Mapping[str, Mapping[str, Any]]],
    day_index: int,
    meal: str,
) -> Optional[Mapping[str, Any]]:
    if not meal_plan or day_index < 1 or day_index > len(meal_plan):
        return None
    candidate = meal_plan[day_index - 1].get(meal)
    return candidate if candidate else None


def _candidate_record(value: Any) -> Dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "to_record"):
        record = value.to_record()
        return dict(record) if isinstance(record, Mapping) else {}
    if hasattr(value, "to_dict"):
        record = value.to_dict()
        return dict(record) if isinstance(record, Mapping) else {}
    if hasattr(value, "__dict__"):
        return dict(value.__dict__)
    return {}


def _candidate_get(candidate: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in candidate and candidate[key] not in (None, ""):
            return candidate[key]
    raw = candidate.get("raw")
    if isinstance(raw, Mapping):
        for key in keys:
            if key in raw and raw[key] not in (None, ""):
                return raw[key]
    return ""


def _candidate_price(candidate: Mapping[str, Any]) -> float:
    return _safe_float(_candidate_get(candidate, "price", "Price", "Cost", "cost"), 0.0)


def _intercity_mode(candidate: Mapping[str, Any]) -> str:
    mode = normalize(_candidate_get(candidate, "mode", "type"))
    if mode in {"flight", "air", "plane"}:
        return "airplane"
    if mode in {"airplane", "train"}:
        return mode
    if _candidate_get(candidate, "FlightID", "flight_id"):
        return "airplane"
    return "train"


def _attraction_duration(candidate: Mapping[str, Any]) -> int:
    value = _safe_float(_candidate_get(candidate, "recommend_min_time", "recommendmintime"), None)
    if value is None:
        value = _safe_float(_candidate_get(candidate, "duration"), None)
    if value is None:
        minutes = 90
    elif value <= 10:
        minutes = int(round(value * 60))
    else:
        minutes = int(round(value))
    return min(180, max(60, minutes))


def _window_start(candidate: Mapping[str, Any], suggested_start: str) -> str:
    open_time = _safe_clock(_candidate_get(candidate, "open_time", "opentime"), "")
    if open_time:
        return max_time(suggested_start, open_time)
    return suggested_start


def _room_type_int(value: Any) -> int:
    text = clean_text(value).casefold()
    if text in {"2", "2.0", "twin", "twin room", "twin bed"}:
        return 2
    if text in {"3", "3.0", "family", "family room"}:
        return 3
    return 1


def _split_across_days(items: Sequence[Mapping[str, Any]], days: int) -> List[List[Mapping[str, Any]]]:
    buckets: List[List[Mapping[str, Any]]] = [[] for _ in range(days)]
    if not items:
        return buckets
    for index, item in enumerate(items):
        buckets[index % days].append(item)
    return buckets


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
        return list(value.values())
    return [value]


def _mode_name(value: Any) -> str:
    text = normalize(value)
    if text in {"subway"}:
        return "metro"
    if text in {"cab"}:
        return "taxi"
    if text in {"walking"}:
        return "walk"
    return text


def normalize(value: Any) -> str:
    return clean_text(value).casefold()


def _daily_shell(task: TaskIR) -> list:
    return [
        {"day": day, "activities": []}
        for day in range(1, max(task.days, 0) + 1)
    ]


def _extract_cost(value: Any) -> Optional[float]:
    if isinstance(value, Mapping):
        for key in ("cost", "price", "fee", "amount", "total_cost"):
            if key in value and value[key] is not None:
                return _safe_float(value[key], None)
    return None


def _get(mapping: Mapping[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] not in (None, ""):
            return mapping[key]
    return default


def _safe_float(value: Any, default: Optional[float] = 0.0) -> Optional[float]:
    if value is None or value == "":
        return default
    try:
        parsed = float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def _safe_clock(value: Any, default: str = "00:00") -> str:
    text = clean_text(value)
    if not text:
        return default
    if "次日" in text:
        text = text.split("次日")[-1]
    if ":" not in text:
        return default
    try:
        hour, minute = text.split(":", 1)
        hour_i = int(hour) % 24
        minute_i = int(minute)
        if not 0 <= minute_i <= 59:
            return default
        return "{:02d}:{:02d}".format(hour_i, minute_i)
    except (TypeError, ValueError):
        return default


def _round_money(value: Any) -> float:
    return round(_safe_float(value, 0.0) or 0.0, 2)


def _round_distance(value: Any) -> float:
    return round(_safe_float(value, 0.0) or 0.0, 2)
