"""Constraint-aware greedy planner for the OR bridge.

This module intentionally stays dependency-free. It consumes the compact
CandidatePool records and produces a PlanDraft that the plan builder can render
into evaluator-compatible JSON.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .candidates import safe_float
from .ir import CandidatePool, ConstraintKind, Operator, PlanDraft, TaskIR
from .plan_builder import build_plan_draft, parse_time
from .utils import clean_text, normalize_token


class GreedyPlanner:
    """Pick a conservative best-effort itinerary from generated candidates."""

    def __init__(
        self,
        max_attractions_per_day: int = 4,
        max_meals_per_day: int = 3,
    ):
        self.max_attractions_per_day = max_attractions_per_day
        self.max_meals_per_day = max_meals_per_day

    def plan(self, task: TaskIR, pool: CandidatePool) -> PlanDraft:
        people = max(1, int(task.people_number or 1))
        days = max(1, int(task.days or 1))
        notes: List[str] = []
        selected: Dict[str, Any] = {}

        outbound = self._pick_intercity(task, pool, "outbound")
        if outbound is not None:
            selected["outbound_intercity"] = outbound
        else:
            notes.append("no_outbound_intercity_candidate")

        return_trip = self._pick_intercity(task, pool, "return")
        if return_trip is not None:
            selected["return_intercity"] = return_trip
        else:
            notes.append("no_return_intercity_candidate")

        hotel = self._pick_hotel(task, pool.hotel_options)
        if hotel is not None:
            selected["hotel"] = hotel
        else:
            notes.append("no_hotel_candidate")

        fixed_cost = (
            self._intercity_cost(outbound, people)
            + self._intercity_cost(return_trip, people)
            + self._hotel_trip_cost(hotel, people, max(0, days - 1))
        )

        attractions = self._pick_attractions(task, pool.attraction_options, fixed_cost)
        if attractions:
            selected["attractions"] = attractions
        else:
            notes.append("no_attraction_candidate")

        meal_plan, restaurants = self._pick_restaurants(task, pool.restaurant_options, fixed_cost)
        if restaurants:
            selected["restaurants"] = restaurants
        if meal_plan:
            selected["meal_plan"] = meal_plan
        else:
            notes.append("no_restaurant_candidate")

        selected["innercity_mode_preference"] = self._innercity_mode_preference(task, fixed_cost)

        draft = build_plan_draft(task, selected)
        draft.cost_breakdown = self._cost_breakdown(task, selected)
        draft.notes.extend(notes)
        draft.metadata.update(
            {
                "planner": "greedy",
                "candidate_counts": _candidate_counts(pool),
                "max_attractions_per_day": self.max_attractions_per_day,
                "max_meals_per_day": self.max_meals_per_day,
            }
        )
        draft.feasible = bool(selected)
        return draft

    def _pick_intercity(
        self,
        task: TaskIR,
        pool: CandidatePool,
        direction: str,
    ) -> Optional[Dict[str, Any]]:
        candidates = [
            dict(record)
            for record in pool.intercity_options
            if _direction(record) in {direction, ""}
        ]
        if not candidates:
            candidates = [dict(record) for record in pool.intercity_options]
        candidates = self._filter_intercity_modes(task, candidates, direction)
        if not candidates:
            return None

        people = max(1, int(task.people_number or 1))
        budget = _budget(task, ConstraintKind.BUDGET_INTERCITY.value)
        budget_compatible = [
            candidate
            for candidate in candidates
            if budget is None or self._intercity_cost(candidate, people) <= budget
        ]
        preferred = budget_compatible or candidates

        if direction == "return":
            ordered = sorted(
                preferred,
                key=lambda record: (
                    int(not _has_clock(_record_get(record, "begin_time", "BeginTime", "start_time"))),
                    -_time_minutes(_record_get(record, "begin_time", "BeginTime", "start_time")),
                    _money(_record_get(record, "cost", "Cost", "price")),
                ),
            )
        else:
            ordered = sorted(
                preferred,
                key=lambda record: (
                    int(not _has_clock(_record_get(record, "end_time", "EndTime"))),
                    _time_minutes(_record_get(record, "end_time", "EndTime")),
                    _money(_record_get(record, "cost", "Cost", "price")),
                ),
            )

        if ordered:
            return ordered[0]
        return min(candidates, key=lambda record: _money(_record_get(record, "cost", "Cost", "price")))

    def _filter_intercity_modes(
        self,
        task: TaskIR,
        candidates: List[Dict[str, Any]],
        direction: str,
    ) -> List[Dict[str, Any]]:
        required = _mode_constraints(task, ConstraintKind.INTERCITY_MODE.value, forbid=False)
        forbidden = _mode_constraints(task, ConstraintKind.INTERCITY_MODE.value, forbid=True)

        def allowed(record: Mapping[str, Any]) -> bool:
            mode = _intercity_mode(record)
            if mode in forbidden.get("any", set()) or mode in forbidden.get(direction, set()):
                return False
            required_here = required.get(direction, set()) or required.get("any", set())
            return not required_here or mode in required_here

        filtered = [record for record in candidates if allowed(record)]
        return filtered or [
            record
            for record in candidates
            if _intercity_mode(record) not in forbidden.get("any", set())
            and _intercity_mode(record) not in forbidden.get(direction, set())
        ]

    def _pick_hotel(
        self,
        task: TaskIR,
        hotels: Sequence[Mapping[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        feasible = [dict(record) for record in hotels if not self._hotel_forbidden(task, record)]
        if not feasible:
            return None

        people = max(1, int(task.people_number or 1))
        nights = max(0, int(task.days or 1) - 1)
        hotel_budget = _budget(task, ConstraintKind.BUDGET_HOTEL.value)
        required_room = _required_room_type(task)

        def score(record: Mapping[str, Any]) -> Tuple[int, int, float]:
            priority = self._hotel_priority(task, record)
            trip_cost = self._hotel_trip_cost(record, people, nights)
            over_budget = int(hotel_budget is not None and trip_cost > hotel_budget)
            room_penalty = int(bool(required_room) and _room_type(record) != required_room)
            return (priority + room_penalty, over_budget, _candidate_price(record))

        chosen = dict(min(feasible, key=score))
        if required_room:
            chosen["room_type"] = required_room
        return chosen

    def _hotel_forbidden(self, task: TaskIR, record: Mapping[str, Any]) -> bool:
        forbidden_names = _constraint_values(task, ConstraintKind.HOTEL_NAME.value, forbid=True)
        forbidden_features = _constraint_values(task, ConstraintKind.HOTEL_FEATURE.value, forbid=True)
        return _matches_any(_record_name(record), forbidden_names) or _matches_any(
            _record_get(record, "feature", "featurehoteltype", "featureHotelType"),
            forbidden_features,
        )

    def _hotel_priority(self, task: TaskIR, record: Mapping[str, Any]) -> int:
        tags = _tags(record)
        required_names = _constraint_values(task, ConstraintKind.HOTEL_NAME.value, forbid=False)
        required_features = _constraint_values(task, ConstraintKind.HOTEL_FEATURE.value, forbid=False)
        if "mandatory_name" in tags or _matches_any(_record_name(record), required_names):
            return 0
        if (
            "required_feature" in tags
            or "near_required_poi" in tags
            or "near_mandatory_poi" in tags
            or _matches_any(
                _record_get(record, "feature", "featurehoteltype", "featureHotelType"),
                required_features,
            )
        ):
            return 1
        if "required_room_type" in tags:
            return 2
        return 3

    def _pick_attractions(
        self,
        task: TaskIR,
        attractions: Sequence[Mapping[str, Any]],
        fixed_cost: float,
    ) -> List[Dict[str, Any]]:
        feasible = [
            dict(record)
            for record in attractions
            if not self._attraction_forbidden(task, record)
        ]
        if not feasible:
            return []

        people = max(1, int(task.people_number or 1))
        limit = max(0, int(task.days or 1) * self.max_attractions_per_day)
        if limit <= 0:
            return []

        attraction_budget = _budget(task, ConstraintKind.BUDGET_ATTRACTION.value)
        budget_left = self._remaining_budget(task, fixed_cost)
        tight_budget = (
            attraction_budget is not None and attraction_budget <= 100 * people * max(1, task.days)
        ) or (budget_left is not None and budget_left <= 300 * max(1, task.days))

        required = [record for record in feasible if self._attraction_required(task, record)]
        filler = [record for record in feasible if _identity(record) not in {_identity(item) for item in required}]

        def attraction_score(record: Mapping[str, Any]) -> Tuple[int, int, float]:
            tags = _tags(record)
            cheap_rank = 0 if "free" in tags else 1 if "cheap" in tags else 2
            window_rank = 0 if "open_window_feasible" in tags else 1
            priority = 0 if self._attraction_required(task, record) else 1
            price = _candidate_price(record)
            if tight_budget:
                return (cheap_rank, priority, price)
            return (priority, window_rank, price)

        selected = _dedupe_records(sorted(required, key=attraction_score))
        selected.extend(_dedupe_records(sorted(filler, key=attraction_score), existing=selected))

        if attraction_budget is not None:
            mandatory = [item for item in selected if self._attraction_required(task, item)]
            optional = [item for item in selected if not self._attraction_required(task, item)]
            selected = mandatory + self._take_under_budget(optional, attraction_budget, people, limit)

        return selected[:limit]

    def _attraction_forbidden(self, task: TaskIR, record: Mapping[str, Any]) -> bool:
        forbidden_names = _constraint_values(task, ConstraintKind.ATTRACTION_NAME.value, forbid=True)
        forbidden_types = _constraint_values(task, ConstraintKind.ATTRACTION_TYPE.value, forbid=True)
        return _matches_any(_record_name(record), forbidden_names) or _matches_any(
            _record_get(record, "type", "attraction_type", "category"),
            forbidden_types,
        )

    def _attraction_required(self, task: TaskIR, record: Mapping[str, Any]) -> bool:
        tags = _tags(record)
        if "mandatory_name" in tags or "required_type" in tags:
            return True
        return _matches_any(
            _record_name(record),
            _constraint_values(task, ConstraintKind.ATTRACTION_NAME.value, forbid=False),
        ) or _matches_any(
            _record_get(record, "type", "attraction_type", "category"),
            _constraint_values(task, ConstraintKind.ATTRACTION_TYPE.value, forbid=False),
        )

    def _pick_restaurants(
        self,
        task: TaskIR,
        restaurants: Sequence[Mapping[str, Any]],
        fixed_cost: float,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        feasible = [
            dict(record)
            for record in restaurants
            if not self._restaurant_forbidden(task, record)
        ]
        if not feasible:
            return [], []

        people = max(1, int(task.people_number or 1))
        days = max(1, int(task.days or 1))
        meal_slots = ["breakfast", "lunch", "dinner"][: self.max_meals_per_day]
        meal_budget = _budget(task, ConstraintKind.BUDGET_RESTAURANT.value)
        budget_left = self._remaining_budget(task, fixed_cost)

        required = [record for record in feasible if self._restaurant_required(task, record)]
        filler = [record for record in feasible if _identity(record) not in {_identity(item) for item in required}]

        def restaurant_score(record: Mapping[str, Any], meal: str = "") -> Tuple[int, int, float]:
            tags = _tags(record)
            meal_tags = _meal_tags(record)
            required_rank = 0 if self._restaurant_required(task, record) else 1
            meal_rank = 0 if not meal or not meal_tags or meal in meal_tags else 1
            tag_rank = 0 if "required_cuisine" in tags or "mandatory_name" in tags else 1
            return (meal_rank, required_rank + tag_rank, _candidate_price(record))

        candidates = _dedupe_records(sorted(required, key=restaurant_score))
        candidates.extend(_dedupe_records(sorted(filler, key=restaurant_score), existing=candidates))

        meal_plan: List[Dict[str, Dict[str, Any]]] = []
        used = set()
        spent = 0.0

        for _day in range(days):
            day_plan: Dict[str, Dict[str, Any]] = {}
            for meal in meal_slots:
                candidate = self._next_restaurant_for_meal(
                    candidates,
                    used,
                    meal,
                    required,
                    meal_budget,
                    spent,
                    people,
                    restaurant_score,
                )
                if candidate is None:
                    continue
                used.add(_identity(candidate))
                spent += _candidate_price(candidate) * people
                day_plan[meal] = candidate
            meal_plan.append(day_plan)

        selected = [record for day in meal_plan for record in day.values()]
        if not selected and budget_left is not None:
            candidates = [record for record in candidates if _candidate_price(record) * people <= budget_left]
            selected = candidates[: days * len(meal_slots)]
        return meal_plan, selected

    def _next_restaurant_for_meal(
        self,
        candidates: Sequence[Dict[str, Any]],
        used: set,
        meal: str,
        required: Sequence[Mapping[str, Any]],
        budget: Optional[float],
        spent: float,
        people: int,
        score_fn: Any,
    ) -> Optional[Dict[str, Any]]:
        required_ids = {_identity(record) for record in required}
        ordered = sorted(candidates, key=lambda record: score_fn(record, meal))

        for pass_name in ("required", "compatible", "fallback"):
            for record in ordered:
                identity = _identity(record)
                if identity in used:
                    continue
                if pass_name == "required" and identity not in required_ids:
                    continue
                meal_tags = _meal_tags(record)
                if pass_name != "fallback" and meal_tags and meal not in meal_tags:
                    continue
                if budget is not None and identity not in required_ids:
                    if spent + _candidate_price(record) * people > budget:
                        continue
                return dict(record)
        return None

    def _restaurant_forbidden(self, task: TaskIR, record: Mapping[str, Any]) -> bool:
        forbidden_names = _constraint_values(task, ConstraintKind.RESTAURANT_NAME.value, forbid=True)
        forbidden_cuisines = _constraint_values(task, ConstraintKind.RESTAURANT_CUISINE.value, forbid=True)
        return _matches_any(_record_name(record), forbidden_names) or _matches_any(
            _record_get(record, "cuisine", "type", "restaurant_type"),
            forbidden_cuisines,
        )

    def _restaurant_required(self, task: TaskIR, record: Mapping[str, Any]) -> bool:
        tags = _tags(record)
        if "mandatory_name" in tags or "required_cuisine" in tags:
            return True
        return _matches_any(
            _record_name(record),
            _constraint_values(task, ConstraintKind.RESTAURANT_NAME.value, forbid=False),
        ) or _matches_any(
            _record_get(record, "cuisine", "type", "restaurant_type"),
            _constraint_values(task, ConstraintKind.RESTAURANT_CUISINE.value, forbid=False),
        )

    def _take_under_budget(
        self,
        records: Sequence[Dict[str, Any]],
        budget: float,
        people: int,
        limit: int,
    ) -> List[Dict[str, Any]]:
        selected = []
        spent = 0.0
        for record in records:
            cost = _candidate_price(record) * people
            if spent + cost <= budget or not selected:
                selected.append(record)
                spent += cost
            if len(selected) >= limit:
                break
        return selected

    def _remaining_budget(self, task: TaskIR, fixed_cost: float) -> Optional[float]:
        budget = _budget(task, ConstraintKind.BUDGET_TOTAL.value)
        if budget is None:
            return None
        return max(0.0, budget - fixed_cost)

    def _innercity_mode_preference(self, task: TaskIR, fixed_cost: float) -> List[str]:
        allowed = {"taxi", "metro", "walk"}
        required = set()
        for constraint in task.constraints:
            if constraint.kind != ConstraintKind.INNERCITY_MODE.value:
                continue
            values = {_innercity_mode(value) for value in _flatten(constraint.value)}
            if constraint.operator == Operator.FORBID_ANY.value:
                allowed -= values
            else:
                required |= values
        if required:
            allowed &= required

        remaining = self._remaining_budget(task, fixed_cost)
        order = ["taxi", "metro", "walk"]
        if remaining is not None and remaining < 200:
            order = ["metro", "walk", "taxi"]
        return [mode for mode in order if mode in allowed]

    def _cost_breakdown(self, task: TaskIR, selected: Mapping[str, Any]) -> Dict[str, float]:
        people = max(1, int(task.people_number or 1))
        days = max(1, int(task.days or 1))
        nights = max(0, days - 1)
        costs = {
            "outbound_intercity": self._intercity_cost(selected.get("outbound_intercity"), people),
            "return_intercity": self._intercity_cost(selected.get("return_intercity"), people),
            "hotel": self._hotel_trip_cost(selected.get("hotel"), people, nights),
            "attractions": sum(_candidate_price(item) * people for item in selected.get("attractions", [])),
            "restaurants": sum(_candidate_price(item) * people for item in selected.get("restaurants", [])),
        }
        return {key: round(value, 2) for key, value in costs.items() if value}

    def _intercity_cost(self, record: Optional[Mapping[str, Any]], people: int) -> float:
        if not record:
            return 0.0
        return _money(_record_get(record, "cost", "Cost", "price")) * people

    def _hotel_trip_cost(self, record: Optional[Mapping[str, Any]], people: int, nights: int) -> float:
        if not record or nights <= 0:
            return 0.0
        room_type = _room_capacity(record)
        rooms = max(1, math.ceil(people / max(1, room_type)))
        return _candidate_price(record) * rooms * nights


def _budget(task: TaskIR, kind: str) -> Optional[float]:
    for constraint in task.constraints:
        if constraint.kind == kind and constraint.operator == Operator.LEQ.value:
            value = safe_float(constraint.value)
            if value is not None:
                return float(value)
    return None


def _constraint_values(task: TaskIR, kind: str, forbid: bool) -> List[Any]:
    values: List[Any] = []
    for constraint in task.constraints:
        if constraint.kind != kind:
            continue
        is_forbid = constraint.operator == Operator.FORBID_ANY.value
        if is_forbid != forbid:
            continue
        values.extend(_flatten(constraint.value))
    return values


def _mode_constraints(task: TaskIR, kind: str, forbid: bool) -> Dict[str, set]:
    result = {"outbound": set(), "return": set(), "any": set()}
    for constraint in task.constraints:
        if constraint.kind != kind:
            continue
        is_forbid = constraint.operator == Operator.FORBID_ANY.value
        if is_forbid != forbid:
            continue
        for value in _flatten(constraint.value):
            if isinstance(value, Mapping):
                for scope in ("outbound", "return"):
                    if value.get(scope):
                        result[scope].add(_intercity_mode_value(value.get(scope)))
            else:
                result["any"].add(_intercity_mode_value(value))
    return result


def _required_room_type(task: TaskIR) -> str:
    for value in _constraint_values(task, ConstraintKind.ROOM_TYPE.value, forbid=False):
        room = _room_type_value(value)
        if room:
            return room
    return ""


def _direction(record: Mapping[str, Any]) -> str:
    return normalize_token(_record_get(record, "direction"))


def _intercity_mode(record: Mapping[str, Any]) -> str:
    mode = _intercity_mode_value(_record_get(record, "mode", "type"))
    if mode in {"train", "airplane"}:
        return mode
    if _record_get(record, "FlightID", "flight_id"):
        return "airplane"
    return "train"


def _intercity_mode_value(value: Any) -> str:
    token = normalize_token(value)
    if token in {"flight", "flights", "plane", "air", "airplane", "fly", "flying"}:
        return "airplane"
    if token in {"rail", "railway"}:
        return "train"
    return token


def _innercity_mode(value: Any) -> str:
    token = normalize_token(value)
    if token in {"subway"}:
        return "metro"
    if token in {"cab", "cabs", "taxis"}:
        return "taxi"
    if token in {"walking"}:
        return "walk"
    return token


def _record_get(record: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in record and record[key] not in (None, ""):
            return record[key]
    raw = record.get("raw")
    if isinstance(raw, Mapping):
        for key in keys:
            if key in raw and raw[key] not in (None, ""):
                return raw[key]
    return ""


def _record_name(record: Mapping[str, Any]) -> str:
    return clean_text(_record_get(record, "name", "position"))


def _candidate_price(record: Mapping[str, Any]) -> float:
    return _money(_record_get(record, "price", "Price", "cost", "Cost", "avg_price"))


def _money(value: Any) -> float:
    parsed = safe_float(value, math.inf)
    return float(parsed) if parsed is not None else math.inf


def _time_minutes(value: Any) -> int:
    text = clean_text(value)
    if not text:
        return 24 * 60
    return parse_time(text, default="23:59")


def _has_clock(value: Any) -> bool:
    text = clean_text(value)
    return bool(text and ":" in text)


def _room_type(record: Mapping[str, Any]) -> str:
    return _room_type_value(_record_get(record, "room_type", "numbed", "numBed", "roomtype"))


def _room_type_value(value: Any) -> str:
    token = normalize_token(value)
    if token in {
        "1",
        "1.0",
        "single",
        "single bed",
        "single bedroom",
        "single room",
        "singlebed",
        "singlebedroom",
        "singleroom",
    }:
        return "single"
    if token in {
        "2",
        "2.0",
        "twin",
        "twin bed",
        "twin bedroom",
        "twin room",
        "twinbed",
        "twinbedroom",
        "twinroom",
        "double",
    }:
        return "twin"
    if token in {"3", "3.0", "family", "family room", "familyroom"}:
        return "family"
    return token


def _room_capacity(record: Mapping[str, Any]) -> int:
    room = _room_type(record)
    if room == "twin":
        return 2
    if room == "family":
        return 3
    return 1


def _tags(record: Mapping[str, Any]) -> set:
    return {clean_text(tag) for tag in _flatten(record.get("tags")) if clean_text(tag)}


def _meal_tags(record: Mapping[str, Any]) -> set:
    return {normalize_token(tag) for tag in _flatten(record.get("meal_tags")) if normalize_token(tag)}


def _matches_any(value: Any, targets: Sequence[Any]) -> bool:
    text = normalize_token(value)
    if not text:
        return False
    for target in targets:
        if isinstance(target, Mapping):
            continue
        target_text = normalize_token(target)
        if target_text and (text == target_text or target_text in text or text in target_text):
            return True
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


def _dedupe_records(
    records: Iterable[Mapping[str, Any]],
    existing: Optional[Sequence[Mapping[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    seen = {_identity(record) for record in existing or []}
    result = []
    for record in records:
        key = _identity(record)
        if key in seen:
            continue
        seen.add(key)
        result.append(dict(record))
    return result


def _identity(record: Mapping[str, Any]) -> Tuple[str, str]:
    return (
        normalize_token(_record_get(record, "id", "TrainID", "FlightID")),
        normalize_token(_record_name(record) or _record_get(record, "begin_time", "BeginTime")),
    )


def _candidate_counts(pool: CandidatePool) -> Dict[str, int]:
    return {
        "intercity": len(pool.intercity_options),
        "hotels": len(pool.hotel_options),
        "attractions": len(pool.attraction_options),
        "restaurants": len(pool.restaurant_options),
        "innercity": len(pool.innercity_options),
    }
