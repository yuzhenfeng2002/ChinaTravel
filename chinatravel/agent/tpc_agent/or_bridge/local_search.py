"""Deterministic local search over rendered OR-bridge plans."""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .ir import CandidatePool, ConstraintIR, ConstraintKind, Operator, TaskIR
from .plan_builder import add_minutes, calculate_cost, parse_time
from .repair import RepairEngine
from .scoring import evaluate_one, score_proxy
from .utils import clean_text, normalize_token


LOCAL_MEAL_SLOTS = (
    ("breakfast", "07:30", "08:15"),
    ("breakfast", "08:30", "09:15"),
    ("lunch", "12:00", "13:00"),
    ("lunch", "13:00", "14:00"),
    ("dinner", "18:00", "19:00"),
    ("dinner", "19:00", "20:00"),
)

LOCAL_ATTRACTION_SLOTS = (
    ("09:00", "10:00"),
    ("10:30", "11:30"),
    ("14:00", "15:00"),
    ("15:30", "16:30"),
    ("17:00", "18:00"),
)


@dataclass
class LocalSearchResult:
    plan: Dict[str, Any]
    score: Tuple[Any, ...]
    improvements: List[Dict[str, Any]] = field(default_factory=list)
    evaluated_neighbors: int = 0
    accepted_neighbors: int = 0
    start_scores: List[Dict[str, Any]] = field(default_factory=list)
    best_label: str = ""
    best_evaluation: Optional[Dict[str, Any]] = None
    stopped_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "score": list(self.score),
            "improvements": self.improvements,
            "evaluated_neighbors": self.evaluated_neighbors,
            "accepted_neighbors": self.accepted_neighbors,
            "start_scores": self.start_scores,
            "best_label": self.best_label,
            "best_evaluation": self.best_evaluation,
            "stopped_reason": self.stopped_reason,
        }


class LocalSearchEngine:
    """Small deterministic plan-neighborhood search."""

    def __init__(self, env_adapter: Optional[Any] = None, lang: str = "en", seed: int = 0):
        self.env_adapter = env_adapter
        self.lang = lang
        self.seed = seed

    def search(
        self,
        query: Mapping[str, Any],
        initial_plans: Sequence[Any],
        task_ir: TaskIR,
        candidate_pool: CandidatePool,
        max_neighbors: int = 40,
        deadline: Optional[float] = None,
        time_budget_sec: Optional[float] = None,
    ) -> LocalSearchResult:
        deadline = _deadline(deadline, time_budget_sec)
        starts = _normalize_starts(initial_plans)
        if not starts:
            empty = {
                "people_number": max(1, int(task_ir.people_number or 1)),
                "start_city": task_ir.start_city,
                "target_city": task_ir.target_city,
                "itinerary": [],
            }
            starts = [("empty", empty)]

        repairer = RepairEngine(env_adapter=self.env_adapter, lang=self.lang)
        best_plan: Optional[Dict[str, Any]] = None
        best_score: Tuple[Any, ...] = tuple()
        best_label = ""
        start_scores: List[Dict[str, Any]] = []

        for label, plan in starts:
            if _expired(deadline):
                break
            repaired = repairer.repair(plan, task_ir, candidate_pool, max_rounds=2)
            candidate_plan = copy.deepcopy(repaired.metadata.get("plan_json", plan))
            score = _safe_score(query, candidate_plan)
            start_scores.append({"label": label, "score": list(score)})
            if best_plan is None or score > best_score:
                best_plan = candidate_plan
                best_score = score
                best_label = label

        if best_plan is None:
            best_plan = copy.deepcopy(starts[0][1])
            best_score = _safe_score(query, best_plan)
            best_label = starts[0][0]

        improvements: List[Dict[str, Any]] = []
        evaluated = 0
        accepted = 0
        stopped_reason = "no_improvement"

        while evaluated < max_neighbors and not _expired(deadline):
            accepted_this_round = False
            for operator, neighbor, detail in self._neighbors(best_plan, task_ir, candidate_pool, query):
                if evaluated >= max_neighbors:
                    stopped_reason = "max_neighbors"
                    break
                if _expired(deadline):
                    stopped_reason = "time_budget"
                    break
                evaluated += 1
                repaired = repairer.repair(neighbor, task_ir, candidate_pool, max_rounds=2)
                candidate_plan = copy.deepcopy(repaired.metadata.get("plan_json", neighbor))
                score = _safe_score(query, candidate_plan)
                if score > best_score:
                    improvements.append(
                        {
                            "operator": operator,
                            "detail": detail,
                            "from_score": list(best_score),
                            "to_score": list(score),
                            "repair_changes": repaired.changes,
                        }
                    )
                    best_plan = candidate_plan
                    best_score = score
                    best_label = operator
                    accepted += 1
                    accepted_this_round = True
                    break
            if not accepted_this_round:
                if evaluated >= max_neighbors:
                    stopped_reason = "max_neighbors"
                elif _expired(deadline):
                    stopped_reason = "time_budget"
                else:
                    stopped_reason = "local_optimum"
                break

        best_evaluation = None
        if _has_hard_logic(query) and not _expired(deadline):
            best_evaluation = evaluate_one(query, best_plan, lang=self.lang)

        return LocalSearchResult(
            plan=copy.deepcopy(best_plan),
            score=best_score,
            improvements=improvements,
            evaluated_neighbors=evaluated,
            accepted_neighbors=accepted,
            start_scores=start_scores,
            best_label=best_label,
            best_evaluation=best_evaluation,
            stopped_reason=stopped_reason,
        )

    def _neighbors(
        self,
        plan: Mapping[str, Any],
        task: TaskIR,
        pool: CandidatePool,
        query: Mapping[str, Any],
    ) -> Iterable[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
        yield from self._add_restaurant(plan, task, pool)
        yield from self._add_attraction(plan, task, pool)
        yield from self._replace_hotel(plan, task, pool)
        yield from self._replace_intercity(plan, task, pool)
        yield from self._replace_restaurant(plan, task, pool)
        yield from self._replace_attraction(plan, task, pool)
        yield from self._swap_attraction_slots(plan)
        yield from self._drop_soft_attraction(plan, task, query)
        yield from self._transport_mode_change(plan, task)
        yield from self._force_or_branch(plan, task, pool)

    def _add_restaurant(
        self,
        plan: Mapping[str, Any],
        task: TaskIR,
        pool: CandidatePool,
    ) -> Iterable[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
        allowed_cuisines = _constraint_values(task, ConstraintKind.RESTAURANT_CUISINE.value, forbid=False)
        used = _used_positions(plan)
        yielded = 0
        for day_index, day in _days_with_indices(plan):
            present = {activity.get("type") for activity in day.get("activities", []) or [] if isinstance(activity, Mapping)}
            if sum(1 for meal in present if meal in {"breakfast", "lunch", "dinner"}) >= 3:
                continue
            for meal, start, end in LOCAL_MEAL_SLOTS:
                if meal in present or not _slot_available(day, start, end):
                    continue
                ranked = []
                adjacent = _slot_adjacent_positions(day, start, end)
                for candidate in pool.restaurant_options:
                    name = _candidate_name(candidate)
                    if not name or normalize_token(name) in used:
                        continue
                    if _candidate_forbidden(task, candidate, "restaurant"):
                        continue
                    cuisine = normalize_token(_candidate_get(candidate, "cuisine", "type", "restaurant_type"))
                    if allowed_cuisines and not _matches_any(cuisine, allowed_cuisines):
                        continue
                    ranked.append((self._adjacent_distance(name, adjacent, task), _candidate_price(candidate), name, candidate))
                for _, price, name, candidate in sorted(ranked, key=lambda item: item[:3])[:2]:
                    neighbor = _copy_plan(plan)
                    activity = _restaurant_activity(candidate, task, meal)
                    activity["start_time"] = start
                    activity["end_time"] = end
                    neighbor["itinerary"][day_index].setdefault("activities", []).append(activity)
                    _sort_day(neighbor["itinerary"][day_index])
                    yield (
                        "add_restaurant",
                        neighbor,
                        {"meal": meal, "name": name, "price": price, "start_time": start},
                    )
                    yielded += 1
                    if yielded >= 24:
                        return

    def _add_attraction(
        self,
        plan: Mapping[str, Any],
        task: TaskIR,
        pool: CandidatePool,
    ) -> Iterable[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
        allowed_types = _constraint_values(task, ConstraintKind.ATTRACTION_TYPE.value, forbid=False)
        used = _used_positions(plan)
        yielded = 0
        for day_index, day in _days_with_indices(plan):
            if sum(1 for activity in day.get("activities", []) or [] if isinstance(activity, Mapping) and activity.get("type") == "attraction") >= 4:
                continue
            for start, end in LOCAL_ATTRACTION_SLOTS:
                if not _slot_available(day, start, end):
                    continue
                ranked = []
                adjacent = _slot_adjacent_positions(day, start, end)
                for candidate in pool.attraction_options:
                    name = _candidate_name(candidate)
                    if not name or normalize_token(name) in used:
                        continue
                    if _candidate_forbidden(task, candidate, "attraction"):
                        continue
                    attraction_type = normalize_token(_candidate_get(candidate, "type", "attraction_type", "category"))
                    if allowed_types and not _matches_any(attraction_type, allowed_types):
                        continue
                    ranked.append((self._adjacent_distance(name, adjacent, task), _candidate_price(candidate), name, candidate))
                for _, price, name, candidate in sorted(ranked, key=lambda item: item[:3])[:2]:
                    neighbor = _copy_plan(plan)
                    activity = _attraction_activity(candidate, task, {"start_time": start, "end_time": end})
                    neighbor["itinerary"][day_index].setdefault("activities", []).append(activity)
                    _sort_day(neighbor["itinerary"][day_index])
                    yield (
                        "add_attraction",
                        neighbor,
                        {"name": name, "price": price, "start_time": start},
                    )
                    yielded += 1
                    if yielded >= 24:
                        return

    def _replace_hotel(
        self,
        plan: Mapping[str, Any],
        task: TaskIR,
        pool: CandidatePool,
    ) -> Iterable[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
        current = _first_activity(plan, {"accommodation"})
        current_price = _activity_price(current)
        current_candidate = _candidate_by_name(pool.hotel_options, current.get("position"))
        current_distance = _hotel_plan_distance(current_candidate or current, plan, task, self.env_adapter)
        required_room = _required_room_type(task)
        required_features = _constraint_values(task, ConstraintKind.HOTEL_FEATURE.value, forbid=False)

        options = sorted(pool.hotel_options, key=lambda item: (_hotel_plan_distance(item, plan, task, self.env_adapter), _candidate_price(item)))
        for candidate in options[:12]:
            if _candidate_forbidden(task, candidate, "hotel"):
                continue
            if required_room and _room_type(candidate) != required_room:
                continue
            if required_features and not _matches_any(_candidate_get(candidate, "feature", "featurehoteltype", "featureHotelType"), required_features):
                continue
            candidate_price = _candidate_price(candidate)
            candidate_distance = _hotel_plan_distance(candidate, plan, task, self.env_adapter)
            if candidate_price >= current_price and candidate_distance >= current_distance:
                continue
            neighbor = _copy_plan(plan)
            _replace_all_hotels(neighbor, task, candidate)
            yield (
                "replace_hotel",
                neighbor,
                {
                    "name": _candidate_name(candidate),
                    "price": candidate_price,
                    "distance_to_poi": None if math.isinf(candidate_distance) else candidate_distance,
                },
            )

    def _replace_intercity(
        self,
        plan: Mapping[str, Any],
        task: TaskIR,
        pool: CandidatePool,
    ) -> Iterable[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
        for direction in ("outbound", "return"):
            current = _intercity_activity_ref(plan, direction)
            current_cost = _activity_price(current)
            current_time = parse_time(current.get("end_time" if direction == "outbound" else "start_time", "23:59"))
            candidates = [
                candidate
                for candidate in pool.intercity_options
                if _direction(candidate) in {direction, ""}
                and _intercity_allowed(task, candidate, direction)
            ]
            candidates = sorted(
                candidates,
                key=lambda item: (
                    _candidate_price(item),
                    parse_time(_candidate_get(item, "end_time", "EndTime") or "23:59")
                    if direction == "outbound"
                    else -parse_time(_candidate_get(item, "begin_time", "BeginTime") or "00:00"),
                ),
            )
            for candidate in candidates[:8]:
                new_cost = _candidate_price(candidate)
                new_time = parse_time(
                    _candidate_get(candidate, "end_time", "EndTime")
                    if direction == "outbound"
                    else _candidate_get(candidate, "begin_time", "BeginTime")
                )
                improves_time = new_time < current_time if direction == "outbound" else new_time > current_time
                if new_cost >= current_cost and not improves_time:
                    continue
                neighbor = _copy_plan(plan)
                if _replace_intercity_activity(neighbor, task, direction, candidate):
                    yield (
                        "replace_intercity",
                        neighbor,
                        {"direction": direction, "id": _candidate_get(candidate, "id", "TrainID", "FlightID"), "price": new_cost},
                    )

    def _replace_restaurant(
        self,
        plan: Mapping[str, Any],
        task: TaskIR,
        pool: CandidatePool,
    ) -> Iterable[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
        for day_index, activity_index, activity in _activities_with_indices(plan):
            if activity.get("type") not in {"breakfast", "lunch", "dinner"}:
                continue
            meal = activity.get("type", "lunch")
            current_candidate = _candidate_by_name(pool.restaurant_options, activity.get("position"))
            current_cuisine = normalize_token(_candidate_get(current_candidate or {}, "cuisine", "type", "restaurant_type"))
            adjacent = _adjacent_positions(plan, day_index, activity_index)
            current_score = (self._adjacent_distance(activity.get("position"), adjacent, task), _activity_price(activity))
            for candidate in sorted(pool.restaurant_options, key=lambda item: (_candidate_price(item), _candidate_name(item)))[:18]:
                if _candidate_forbidden(task, candidate, "restaurant"):
                    continue
                cuisine = normalize_token(_candidate_get(candidate, "cuisine", "type", "restaurant_type"))
                allowed_cuisines = _constraint_values(task, ConstraintKind.RESTAURANT_CUISINE.value, forbid=False)
                same_or_allowed = (current_cuisine and cuisine == current_cuisine) or not allowed_cuisines or _matches_any(cuisine, allowed_cuisines)
                if not same_or_allowed:
                    continue
                new_score = (self._adjacent_distance(_candidate_name(candidate), adjacent, task), _candidate_price(candidate))
                if new_score >= current_score:
                    continue
                neighbor = _copy_plan(plan)
                _replace_activity(neighbor, day_index, activity_index, _restaurant_activity(candidate, task, meal, activity))
                yield (
                    "replace_restaurant",
                    neighbor,
                    {"meal": meal, "name": _candidate_name(candidate), "price": _candidate_price(candidate)},
                )

    def _adjacent_distance(self, position: Any, adjacent: Tuple[str, str], task: TaskIR) -> float:
        position = clean_text(position)
        total = 0.0
        count = 0
        for other in adjacent:
            if not other or not position:
                continue
            distance = None
            if self.env_adapter is not None:
                try:
                    distance = self.env_adapter.poi_distance(task.target_city, position, other, mode="walk")
                except Exception:
                    distance = None
            total += float(distance) if distance is not None else (0.0 if normalize_token(position) == normalize_token(other) else 1.0)
            count += 1
        return total / max(1, count)

    def _replace_attraction(
        self,
        plan: Mapping[str, Any],
        task: TaskIR,
        pool: CandidatePool,
    ) -> Iterable[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
        for day_index, activity_index, activity in _activities_with_indices(plan):
            if activity.get("type") != "attraction":
                continue
            current_candidate = _candidate_by_name(pool.attraction_options, activity.get("position"))
            current_type = normalize_token(_candidate_get(current_candidate or {}, "type", "attraction_type", "category"))
            current_price = _activity_price(activity)
            for candidate in sorted(pool.attraction_options, key=lambda item: (_candidate_price(item), _candidate_name(item)))[:20]:
                if _candidate_forbidden(task, candidate, "attraction"):
                    continue
                cand_type = normalize_token(_candidate_get(candidate, "type", "attraction_type", "category"))
                same_type = current_type and cand_type == current_type
                cheap_alt = _candidate_price(candidate) <= min(50.0, current_price)
                if not same_type and not cheap_alt:
                    continue
                if _candidate_price(candidate) > current_price and not same_type:
                    continue
                neighbor = _copy_plan(plan)
                _replace_activity(neighbor, day_index, activity_index, _attraction_activity(candidate, task, activity))
                yield (
                    "replace_attraction",
                    neighbor,
                    {"name": _candidate_name(candidate), "price": _candidate_price(candidate), "same_type": same_type},
                )

    def _swap_attraction_slots(
        self,
        plan: Mapping[str, Any],
    ) -> Iterable[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
        attractions = [
            (day_index, activity_index, activity)
            for day_index, activity_index, activity in _activities_with_indices(plan)
            if activity.get("type") == "attraction"
        ]
        for left, right in list(_stable_pairs(attractions))[:16]:
            d1, i1, a1 = left
            d2, i2, a2 = right
            neighbor = _copy_plan(plan)
            n1 = copy.deepcopy(a1)
            n2 = copy.deepcopy(a2)
            n1["start_time"], n2["start_time"] = a2.get("start_time"), a1.get("start_time")
            n1["end_time"], n2["end_time"] = a2.get("end_time"), a1.get("end_time")
            n1["transports"], n2["transports"] = [], []
            _replace_activity(neighbor, d1, i1, n2)
            _replace_activity(neighbor, d2, i2, n1)
            yield (
                "swap_attraction_slots",
                neighbor,
                {
                    "same_day": d1 == d2,
                    "left": a1.get("position"),
                    "right": a2.get("position"),
                },
            )

    def _drop_soft_attraction(
        self,
        plan: Mapping[str, Any],
        task: TaskIR,
        query: Mapping[str, Any],
    ) -> Iterable[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
        if not (_budget_violated(plan, task) or _time_order_issue(plan)):
            return
        required = {normalize_token(value) for value in _constraint_values(task, ConstraintKind.ATTRACTION_NAME.value, forbid=False)}
        attractions = [
            (day_index, activity_index, activity)
            for day_index, activity_index, activity in _activities_with_indices(plan)
            if activity.get("type") == "attraction" and normalize_token(activity.get("position")) not in required
        ]
        attractions = sorted(attractions, key=lambda item: (_activity_price(item[2]), parse_time(item[2].get("start_time"))), reverse=True)
        for day_index, activity_index, activity in attractions[:8]:
            neighbor = _copy_plan(plan)
            del neighbor["itinerary"][day_index]["activities"][activity_index]
            yield (
                "drop_soft_attraction",
                neighbor,
                {"position": activity.get("position"), "reason": "budget_or_time"},
            )

    def _transport_mode_change(
        self,
        plan: Mapping[str, Any],
        task: TaskIR,
    ) -> Iterable[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
        if self.env_adapter is None:
            return
        allowed = _allowed_innercity_modes(task)
        for day_index, activity_index, activity in _activities_with_indices(plan):
            route = activity.get("transports", []) or []
            if not route:
                continue
            current_mode = route[0].get("mode", "")
            start = route[0].get("start", "")
            end = route[-1].get("end", "")
            start_time = route[0].get("start_time", activity.get("start_time", "09:00"))
            for mode in allowed:
                if mode == current_mode:
                    continue
                try:
                    raw_route = self.env_adapter.goto(task.target_city, start, end, start_time, mode)
                except Exception:
                    raw_route = []
                normalized = _normalize_route(raw_route, task.people_number, mode)
                if not normalized:
                    continue
                neighbor = _copy_plan(plan)
                neighbor["itinerary"][day_index]["activities"][activity_index]["transports"] = normalized
                yield (
                    "transport_mode_change",
                    neighbor,
                    {"from": current_mode, "to": mode, "start": start, "end": end},
                )

    def _force_or_branch(
        self,
        plan: Mapping[str, Any],
        task: TaskIR,
        pool: CandidatePool,
    ) -> Iterable[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
        for group in task.or_groups:
            for branch_index, constraint in enumerate(group.constraints):
                neighbor = _copy_plan(plan)
                if _apply_constraint(neighbor, task, pool, constraint):
                    yield (
                        "force_OR_branch",
                        neighbor,
                        {"group": group.id, "branch_index": branch_index, "kind": constraint.kind},
                    )


def _normalize_starts(initial_plans: Sequence[Any]) -> List[Tuple[str, Dict[str, Any]]]:
    result = []
    for index, item in enumerate(initial_plans):
        if isinstance(item, tuple) and len(item) == 2:
            label, plan = item
        elif isinstance(item, Mapping) and "plan" in item:
            label, plan = item.get("label", "start_{}".format(index)), item.get("plan")
        else:
            label, plan = "start_{}".format(index), item
        if isinstance(plan, Mapping):
            result.append((str(label), copy.deepcopy(dict(plan))))
    return result


def _safe_score(query: Mapping[str, Any], plan: Mapping[str, Any]) -> Tuple[Any, ...]:
    try:
        return tuple(score_proxy(query, plan))
    except Exception:
        return (0, 0, 0, -10_000_000.0, 0.0, 0.0, 0.0, -10_000_000.0, -10_000_000.0)


def _deadline(deadline: Optional[float], time_budget_sec: Optional[float]) -> Optional[float]:
    if deadline is not None:
        return deadline
    if time_budget_sec is None:
        return None
    return time.time() + max(0.0, float(time_budget_sec))


def _expired(deadline: Optional[float]) -> bool:
    return deadline is not None and time.time() >= deadline


def _has_hard_logic(query: Mapping[str, Any]) -> bool:
    return bool(query.get("hard_logic_py"))


def _copy_plan(plan: Mapping[str, Any]) -> Dict[str, Any]:
    return copy.deepcopy(dict(plan or {}))


def _activities_with_indices(plan: Mapping[str, Any]) -> Iterable[Tuple[int, int, Dict[str, Any]]]:
    for day_index, day in enumerate(plan.get("itinerary", []) or []):
        if not isinstance(day, Mapping):
            continue
        for activity_index, activity in enumerate(day.get("activities", []) or []):
            if isinstance(activity, dict):
                yield day_index, activity_index, activity


def _days_with_indices(plan: Mapping[str, Any]) -> Iterable[Tuple[int, Dict[str, Any]]]:
    for day_index, day in enumerate(plan.get("itinerary", []) or []):
        if isinstance(day, dict):
            yield day_index, day


def _used_positions(plan: Mapping[str, Any]) -> set:
    result = set()
    for _, _, activity in _activities_with_indices(plan):
        position = activity.get("position") or activity.get("end") or activity.get("start")
        token = normalize_token(position)
        if token:
            result.add(token)
    return result


def _slot_available(day: Mapping[str, Any], start: str, end: str) -> bool:
    start_min = parse_time(start)
    end_min = parse_time(end)
    if end_min <= start_min:
        return False
    for activity in day.get("activities", []) or []:
        if not isinstance(activity, Mapping):
            continue
        activity_start = parse_time(activity.get("start_time"))
        activity_end = parse_time(activity.get("end_time"))
        if activity_end <= activity_start:
            continue
        if start_min < activity_end and end_min > activity_start:
            return False
    return True


def _slot_adjacent_positions(day: Mapping[str, Any], start: str, end: str) -> Tuple[str, str]:
    start_min = parse_time(start)
    end_min = parse_time(end)
    previous: Optional[Mapping[str, Any]] = None
    next_activity: Optional[Mapping[str, Any]] = None
    for activity in day.get("activities", []) or []:
        if not isinstance(activity, Mapping):
            continue
        activity_start = parse_time(activity.get("start_time"))
        activity_end = parse_time(activity.get("end_time"))
        if activity_end <= start_min and (previous is None or activity_end > parse_time(previous.get("end_time"))):
            previous = activity
        if activity_start >= end_min and (next_activity is None or activity_start < parse_time(next_activity.get("start_time"))):
            next_activity = activity
    return (_activity_position(previous or {}), _activity_position(next_activity or {}))


def _sort_day(day: Dict[str, Any]) -> None:
    activities = day.get("activities")
    if isinstance(activities, list):
        activities.sort(key=lambda item: parse_time(item.get("start_time")) if isinstance(item, Mapping) else 0)


def _first_activity(plan: Mapping[str, Any], types: set) -> Dict[str, Any]:
    for _, _, activity in _activities_with_indices(plan):
        if activity.get("type") in types:
            return activity
    return {}


def _intercity_activity_ref(plan: Mapping[str, Any], direction: str) -> Dict[str, Any]:
    activities = list(_activities_with_indices(plan))
    if direction == "outbound":
        for day_index, activity_index, activity in activities:
            if activity.get("type") in {"train", "airplane"}:
                return activity
    for day_index, activity_index, activity in reversed(activities):
        if activity.get("type") in {"train", "airplane"}:
            return activity
    return {}


def _replace_activity(plan: Dict[str, Any], day_index: int, activity_index: int, activity: Dict[str, Any]) -> None:
    plan["itinerary"][day_index]["activities"][activity_index] = activity


def _replace_all_hotels(plan: Dict[str, Any], task: TaskIR, candidate: Mapping[str, Any]) -> None:
    replaced = False
    for _, _, activity in _activities_with_indices(plan):
        if activity.get("type") == "accommodation":
            start_time = activity.get("start_time", "20:30")
            end_time = activity.get("end_time", "23:00")
            activity.clear()
            activity.update(_hotel_activity(candidate, task, start_time, end_time))
            replaced = True
    if not replaced and max(1, int(task.days or 1)) > 1 and plan.get("itinerary"):
        plan["itinerary"][0].setdefault("activities", []).append(_hotel_activity(candidate, task))


def _replace_intercity_activity(
    plan: Dict[str, Any],
    task: TaskIR,
    direction: str,
    candidate: Mapping[str, Any],
) -> bool:
    refs = list(_activities_with_indices(plan))
    iterable = refs if direction == "outbound" else reversed(refs)
    for day_index, activity_index, activity in iterable:
        if activity.get("type") in {"train", "airplane"}:
            _replace_activity(plan, day_index, activity_index, _intercity_activity(candidate, task, direction))
            return True
    return False


def _candidate_by_name(records: Sequence[Mapping[str, Any]], name: Any) -> Optional[Dict[str, Any]]:
    for record in records:
        if _matches_any(_candidate_name(record), [name]):
            return dict(record)
    return None


def _apply_constraint(
    plan: Dict[str, Any],
    task: TaskIR,
    pool: CandidatePool,
    constraint: ConstraintIR,
) -> bool:
    values = _flatten(constraint.value)
    if constraint.kind == ConstraintKind.HOTEL_NAME.value:
        candidate = _candidate_by_any(pool.hotel_options, values, "name")
        if candidate:
            _replace_all_hotels(plan, task, candidate)
            return True
    if constraint.kind == ConstraintKind.HOTEL_FEATURE.value:
        candidate = _candidate_by_any(pool.hotel_options, values, "feature")
        if candidate:
            _replace_all_hotels(plan, task, candidate)
            return True
    if constraint.kind == ConstraintKind.ATTRACTION_NAME.value:
        candidate = _candidate_by_any(pool.attraction_options, values, "name")
        if candidate:
            _insert_or_replace_activity(plan, task, "attraction", _attraction_activity(candidate, task))
            return True
    if constraint.kind == ConstraintKind.ATTRACTION_TYPE.value:
        candidate = _candidate_by_any(pool.attraction_options, values, "type")
        if candidate:
            _insert_or_replace_activity(plan, task, "attraction", _attraction_activity(candidate, task))
            return True
    if constraint.kind == ConstraintKind.RESTAURANT_NAME.value:
        candidate = _candidate_by_any(pool.restaurant_options, values, "name")
        if candidate:
            _insert_or_replace_activity(plan, task, "lunch", _restaurant_activity(candidate, task, "lunch"))
            return True
    if constraint.kind == ConstraintKind.RESTAURANT_CUISINE.value:
        candidate = _candidate_by_any(pool.restaurant_options, values, "cuisine")
        if candidate:
            _insert_or_replace_activity(plan, task, "lunch", _restaurant_activity(candidate, task, "lunch"))
            return True
    return False


def _candidate_by_any(records: Sequence[Mapping[str, Any]], values: Sequence[Any], field: str) -> Optional[Dict[str, Any]]:
    for record in records:
        if field == "name" and _matches_any(_candidate_name(record), values):
            return dict(record)
        if field == "feature" and _matches_any(_candidate_get(record, "feature", "featurehoteltype", "featureHotelType"), values):
            return dict(record)
        if field == "type" and _matches_any(_candidate_get(record, "type", "attraction_type", "category"), values):
            return dict(record)
        if field == "cuisine" and _matches_any(_candidate_get(record, "cuisine", "type", "restaurant_type"), values):
            return dict(record)
    return None


def _insert_or_replace_activity(plan: Dict[str, Any], task: TaskIR, activity_type: str, activity: Dict[str, Any]) -> None:
    for day_index, activity_index, existing in _activities_with_indices(plan):
        if existing.get("type") == activity_type or (
            activity_type == "lunch" and existing.get("type") in {"breakfast", "lunch", "dinner"}
        ):
            _replace_activity(plan, day_index, activity_index, activity)
            return
    if not plan.get("itinerary"):
        plan["itinerary"] = [{"day": 1, "activities": []}]
    plan["itinerary"][0].setdefault("activities", []).append(activity)


def _adjacent_positions(plan: Mapping[str, Any], day_index: int, activity_index: int) -> Tuple[str, str]:
    activities = plan.get("itinerary", [])[day_index].get("activities", [])
    prev_position = _activity_position(activities[activity_index - 1]) if activity_index > 0 else ""
    next_position = _activity_position(activities[activity_index + 1]) if activity_index + 1 < len(activities) else ""
    return prev_position, next_position


def _stable_pairs(items: Sequence[Any]) -> Iterable[Tuple[Any, Any]]:
    for left_index in range(len(items)):
        for right_index in range(left_index + 1, len(items)):
            yield items[left_index], items[right_index]


def _activity_position(activity: Mapping[str, Any]) -> str:
    return clean_text(activity.get("position") or activity.get("end") or activity.get("start"))


def _activity_price(activity: Optional[Mapping[str, Any]]) -> float:
    if not activity:
        return math.inf
    return _safe_float(activity.get("price", activity.get("cost")), math.inf)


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


def _attraction_activity(candidate: Mapping[str, Any], task: TaskIR, existing: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    people = max(1, int(task.people_number or 1))
    start = _clock((existing or {}).get("start_time"), "09:30")
    end = _clock((existing or {}).get("end_time"), add_minutes(start, 90))
    price, cost, counts = calculate_cost("attraction", _candidate_price(candidate), people)
    activity = {
        "type": "attraction",
        "position": _candidate_name(candidate),
        "start_time": start,
        "end_time": end,
        "price": price,
        "cost": cost,
        "transports": [],
    }
    activity.update(counts)
    return activity


def _restaurant_activity(
    candidate: Mapping[str, Any],
    task: TaskIR,
    meal_type: str,
    existing: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    people = max(1, int(task.people_number or 1))
    defaults = {"breakfast": ("07:30", "08:30"), "lunch": ("12:00", "13:00"), "dinner": ("18:00", "19:30")}
    start, end = defaults.get(meal_type, defaults["lunch"])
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


def _hotel_activity(
    candidate: Mapping[str, Any],
    task: TaskIR,
    start_time: str = "20:30",
    end_time: str = "23:00",
) -> Dict[str, Any]:
    people = max(1, int(task.people_number or 1))
    room_type = _room_capacity(candidate)
    rooms = max(1, math.ceil(people / max(1, room_type)))
    price, cost, counts = calculate_cost("accommodation", _candidate_price(candidate), people, rooms=rooms)
    activity = {
        "type": "accommodation",
        "position": _candidate_name(candidate),
        "room_type": room_type,
        "rooms": counts["rooms"],
        "start_time": start_time,
        "end_time": end_time,
        "price": price,
        "cost": cost,
        "transports": [],
    }
    return activity


def _normalize_route(raw_route: Any, people: int, requested_mode: str) -> List[Dict[str, Any]]:
    if not isinstance(raw_route, list):
        return []
    route = []
    for segment in raw_route:
        if not isinstance(segment, Mapping):
            continue
        mode = _mode(segment.get("mode") or requested_mode)
        price = 0.0 if mode == "walk" else _safe_float(segment.get("price", segment.get("cost")), 0.0)
        price, cost, counts = calculate_cost(mode, price, max(1, int(people or 1)))
        item = {
            "start": clean_text(segment.get("start")),
            "end": clean_text(segment.get("end")),
            "mode": mode,
            "type": mode,
            "start_time": _clock(segment.get("start_time")),
            "end_time": _clock(segment.get("end_time")),
            "price": price,
            "cost": cost,
            "distance": _safe_float(segment.get("distance"), 0.0),
        }
        item.update(counts)
        route.append(item)
    return route


def _budget_violated(plan: Mapping[str, Any], task: TaskIR) -> bool:
    total_budget = None
    for constraint in task.constraints:
        if constraint.kind == ConstraintKind.BUDGET_TOTAL.value and constraint.operator == Operator.LEQ.value:
            total_budget = _safe_float(constraint.value, None)
            break
    return total_budget is not None and _plan_cost(plan) > total_budget


def _time_order_issue(plan: Mapping[str, Any]) -> bool:
    for day in plan.get("itinerary", []) or []:
        previous = -1
        for activity in day.get("activities", []) or []:
            start = parse_time(activity.get("start_time"))
            if start < previous:
                return True
            previous = parse_time(activity.get("end_time"))
    return False


def _plan_cost(plan: Mapping[str, Any]) -> float:
    total = 0.0
    for _, _, activity in _activities_with_indices(plan):
        total += _safe_float(activity.get("cost"), 0.0)
        for transport in activity.get("transports", []) or []:
            if isinstance(transport, Mapping):
                total += _safe_float(transport.get("cost"), 0.0)
    return total


def _required_room_type(task: TaskIR) -> str:
    for value in _constraint_values(task, ConstraintKind.ROOM_TYPE.value, forbid=False):
        room = _room_type_value(value)
        if room:
            return room
    return ""


def _constraint_values(task: TaskIR, kind: str, forbid: bool) -> List[Any]:
    values = []
    for constraint in task.constraints:
        if constraint.kind != kind:
            continue
        is_forbid = constraint.operator == Operator.FORBID_ANY.value
        if is_forbid == forbid:
            values.extend(_flatten(constraint.value))
    return values


def _candidate_forbidden(task: TaskIR, candidate: Mapping[str, Any], domain: str) -> bool:
    if domain == "hotel":
        return _matches_any(_candidate_name(candidate), _constraint_values(task, ConstraintKind.HOTEL_NAME.value, True)) or _matches_any(
            _candidate_get(candidate, "feature", "featurehoteltype", "featureHotelType"),
            _constraint_values(task, ConstraintKind.HOTEL_FEATURE.value, True),
        )
    if domain == "attraction":
        return _matches_any(_candidate_name(candidate), _constraint_values(task, ConstraintKind.ATTRACTION_NAME.value, True)) or _matches_any(
            _candidate_get(candidate, "type", "attraction_type", "category"),
            _constraint_values(task, ConstraintKind.ATTRACTION_TYPE.value, True),
        )
    if domain == "restaurant":
        return _matches_any(_candidate_name(candidate), _constraint_values(task, ConstraintKind.RESTAURANT_NAME.value, True)) or _matches_any(
            _candidate_get(candidate, "cuisine", "type", "restaurant_type"),
            _constraint_values(task, ConstraintKind.RESTAURANT_CUISINE.value, True),
        )
    return False


def _intercity_allowed(task: TaskIR, candidate: Mapping[str, Any], direction: str) -> bool:
    mode = _intercity_mode(candidate)
    for constraint in task.constraints:
        if constraint.kind != ConstraintKind.INTERCITY_MODE.value:
            continue
        modes = set()
        for value in _flatten(constraint.value):
            if isinstance(value, Mapping):
                if value.get(direction):
                    modes.add(_intercity_mode_value(value.get(direction)))
                if value.get("any"):
                    modes.add(_intercity_mode_value(value.get("any")))
            else:
                modes.add(_intercity_mode_value(value))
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


def _candidate_name(candidate: Mapping[str, Any]) -> str:
    return clean_text(_candidate_get(candidate, "name", "position"))


def _candidate_price(candidate: Mapping[str, Any]) -> float:
    return _safe_float(_candidate_get(candidate, "price", "Price", "cost", "Cost", "avg_price"), 0.0)


def _candidate_distance(candidate: Mapping[str, Any]) -> float:
    value = _safe_float(candidate.get("distance_to_poi"), None)
    return value if value is not None else math.inf


def _hotel_plan_distance(candidate: Mapping[str, Any], plan: Mapping[str, Any], task: TaskIR, env_adapter: Optional[Any]) -> float:
    metadata_distance = _candidate_distance(candidate)
    name = _candidate_name(candidate) or clean_text(candidate.get("position"))
    if not name:
        return metadata_distance
    anchors = []
    for _, _, activity in _activities_with_indices(plan):
        if activity.get("type") in {"attraction", "breakfast", "lunch", "dinner"}:
            position = clean_text(activity.get("position"))
            if position and normalize_token(position) != normalize_token(name):
                anchors.append(position)
        if len(anchors) >= 8:
            break
    if not anchors or env_adapter is None:
        return metadata_distance
    distances = []
    for position in anchors:
        try:
            distance = env_adapter.poi_distance(task.target_city, name, position, mode="taxi")
        except Exception:
            distance = None
        if distance is not None:
            distances.append(float(distance))
    if not distances:
        return metadata_distance
    route_distance = sum(distances) / float(len(distances))
    if math.isfinite(metadata_distance):
        return min(metadata_distance, route_distance)
    return route_distance


def _direction(candidate: Mapping[str, Any]) -> str:
    return normalize_token(_candidate_get(candidate, "direction"))


def _intercity_mode(candidate: Mapping[str, Any]) -> str:
    mode = _intercity_mode_value(_candidate_get(candidate, "mode", "type"))
    if mode in {"train", "airplane"}:
        return mode
    if _candidate_get(candidate, "FlightID", "flight_id"):
        return "airplane"
    return "train"


def _intercity_mode_value(value: Any) -> str:
    token = normalize_token(value)
    if token in {"flight", "flights", "plane", "air", "fly", "flying"}:
        return "airplane"
    if token in {"rail", "railway"}:
        return "train"
    return token


def _room_type(candidate: Mapping[str, Any]) -> str:
    return _room_type_value(_candidate_get(candidate, "room_type", "numbed", "numBed"))


def _room_type_value(value: Any) -> str:
    token = normalize_token(value)
    if token in {"1", "1.0", "single", "single room", "single bed", "singlebed", "singleroom"}:
        return "single"
    if token in {"2", "2.0", "twin", "twin room", "twin bed", "twinbed", "twinroom", "double"}:
        return "twin"
    if token in {"3", "3.0", "family", "family room", "familyroom"}:
        return "family"
    return token


def _room_capacity(candidate: Mapping[str, Any]) -> int:
    room = _room_type(candidate)
    if room == "twin":
        return 2
    if room == "family":
        return 3
    return 1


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


def _mode(value: Any) -> str:
    token = normalize_token(value)
    if token in {"subway"}:
        return "metro"
    if token in {"cab", "taxis"}:
        return "taxi"
    if token in {"walking"}:
        return "walk"
    return token if token in {"taxi", "metro", "walk"} else "walk"


def _safe_float(value: Any, default: Optional[float] = 0.0) -> float:
    if value in (None, ""):
        return default if default is not None else 0.0
    try:
        return float(str(value).replace(",", ""))
    except (TypeError, ValueError):
        return default if default is not None else 0.0


def _clock(value: Any, default: str = "00:00") -> str:
    text = clean_text(value)
    if not text or ":" not in text:
        return default
    try:
        hour, minute = text.split(":", 1)
        return "{:02d}:{:02d}".format(int(hour) % 24, int(minute))
    except (TypeError, ValueError):
        return default
