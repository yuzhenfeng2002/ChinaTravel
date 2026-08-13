"""Free-route ALNS planner for preference-oriented TPC refinement.

This module deliberately avoids the route-MILP template/slot model.  It builds
daily source-to-sink routes directly from the expanded candidate universe, then
uses a small ALNS-style destroy/repair loop to add, remove, replace, and reorder
meals/attractions under lazy route feasibility checks.
"""

from __future__ import annotations

import copy
import hashlib
import math
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .ir import CandidatePool, ConstraintIR, ConstraintKind, Operator, TaskIR
from .plan_builder import add_minutes, calculate_cost, canonicalize_transport_route, format_time, parse_time
from .scoring import score_proxy
from .utils import clean_text, normalize_token


MEAL_WINDOWS = {
    "breakfast": (parse_time("06:30"), parse_time("09:00"), 45),
    "lunch": (parse_time("11:00"), parse_time("14:00"), 50),
    "dinner": (parse_time("17:00"), parse_time("20:00"), 60),
}


@dataclass
class FreeRouteNode:
    kind: str
    record: Dict[str, Any]
    meal: str = ""

    def key(self) -> str:
        return "{}:{}".format(self.kind, _norm_name(_candidate_name(self.record)))


@dataclass
class FreeRouteState:
    routes: List[List[FreeRouteNode]]
    hotel: Dict[str, Any]
    outbound: Dict[str, Any]
    returned: Dict[str, Any]


@dataclass
class FreeRouteCandidate:
    plan: Dict[str, Any]
    score: Tuple[Any, ...]
    metadata: Dict[str, Any] = field(default_factory=dict)


class FreeRouteALNSPlanner:
    """Preference-biased arbitrary-route ALNS over a candidate pool."""

    def __init__(
        self,
        iterations: int = 80,
        time_limit: float = 30.0,
        max_starts: int = 3,
        seed: int = 0,
    ):
        self.iterations = max(1, int(iterations or 80))
        self.time_limit = max(1.0, float(time_limit or 30.0))
        self.max_starts = max(1, int(max_starts or 3))
        self.seed = int(seed or 0)
        self._route_cache: Dict[Tuple[str, str, str, str, Tuple[str, ...], int], List[Dict[str, Any]]] = {}
        self._route_calls = 0
        self._deadline = 0.0
        self._rng = random.Random(self.seed)

    def solve_many(
        self,
        task: TaskIR,
        pool: CandidatePool,
        base_plan: Mapping[str, Any],
        query: Mapping[str, Any],
        env_adapter: Any,
        max_solutions: Optional[int] = None,
    ) -> Tuple[List[FreeRouteCandidate], Dict[str, Any]]:
        started = time.time()
        self._deadline = started + self.time_limit
        self._rng = random.Random(_stable_seed(task.uid or (query or {}).get("uid"), self.seed))
        self._route_cache = {}
        self._route_calls = 0
        max_solutions = max(1, int(max_solutions or self.max_starts))

        base_state = self._initial_state(task, pool, base_plan)
        if base_state is None:
            return [], {
                "status": "no_initial_state",
                "elapsed": round(time.time() - started, 3),
                "route_calls": self._route_calls,
            }

        candidates: List[FreeRouteCandidate] = []
        best = self._score_state(task, base_state, query, env_adapter, "free_route_warm")
        if best is not None:
            candidates.append(best)

        current = self._repair_state(task, pool, base_state, env_adapter)
        current_candidate = self._score_state(task, current, query, env_adapter, "free_route_initial_repair")
        if current_candidate is not None:
            candidates.append(current_candidate)
            current_score = current_candidate.score
        else:
            current_score = tuple()

        operators = (
            "destroy_repair_meals",
            "destroy_repair_attractions",
            "replace_restaurant",
            "replace_attraction",
            "shuffle_day",
            "dense_repair",
        )
        accepted = 0
        evaluated = 0
        for iteration in range(1, self.iterations + 1):
            if time.time() >= self._deadline:
                break
            op = self._rng.choice(operators)
            trial = self._mutate(task, pool, current, op, env_adapter)
            trial_candidate = self._score_state(task, trial, query, env_adapter, op)
            if trial_candidate is None:
                continue
            evaluated += 1
            if not current_score or trial_candidate.score >= current_score or self._rng.random() < 0.08:
                current = trial
                current_score = trial_candidate.score
                accepted += 1
            candidates.append(trial_candidate)

        ranked = _dedupe_candidates(
            sorted(candidates, key=lambda item: item.score, reverse=True),
            max_solutions=max_solutions,
        )
        log = {
            "status": "ok",
            "iterations": self.iterations,
            "evaluated": evaluated,
            "accepted": accepted,
            "candidate_count": len(candidates),
            "returned_count": len(ranked),
            "route_calls": self._route_calls,
            "route_cache_size": len(self._route_cache),
            "elapsed": round(time.time() - started, 3),
            "best_scores": [list(item.score) for item in ranked],
            "best_metadata": [item.metadata for item in ranked],
        }
        return ranked, log

    def _initial_state(self, task: TaskIR, pool: CandidatePool, base_plan: Mapping[str, Any]) -> Optional[FreeRouteState]:
        plan_outbound = _intercity_from_plan(base_plan, "outbound")
        pool_outbound = _intercity_from_pool(pool, "outbound")
        plan_return = _intercity_from_plan(base_plan, "return")
        pool_return = _intercity_from_pool(pool, "return")
        if _env_bool("TPC_V2_FREE_ROUTE_ALNS_FLEX_INTERCITY", False):
            outbound = _better_outbound(plan_outbound, pool_outbound)
            returned = _better_return(plan_return, pool_return)
        else:
            outbound = plan_outbound or pool_outbound
            returned = plan_return or pool_return
        hotel = _hotel_from_plan(base_plan) or (dict(pool.hotel_options[0]) if pool.hotel_options else {})
        if not hotel and int(task.days or 1) > 1:
            return None
        days = max(1, int(task.days or len(base_plan.get("itinerary", []) or []) or 1))
        routes: List[List[FreeRouteNode]] = [[] for _ in range(days)]
        for day_index, day in enumerate(base_plan.get("itinerary", []) or [], start=1):
            if day_index > days or not isinstance(day, Mapping):
                continue
            for activity in day.get("activities", []) or []:
                if not isinstance(activity, Mapping):
                    continue
                typ = clean_text(activity.get("type")).casefold()
                if typ == "attraction":
                    record = _record_from_activity(activity)
                    routes[day_index - 1].append(FreeRouteNode("attraction", record))
                elif typ in {"breakfast", "lunch", "dinner"}:
                    record = _record_from_activity(activity)
                    routes[day_index - 1].append(FreeRouteNode("restaurant", record, meal=typ))
        return FreeRouteState(routes=routes, hotel=dict(hotel), outbound=dict(outbound or {}), returned=dict(returned or {}))

    def _repair_state(
        self,
        task: TaskIR,
        pool: CandidatePool,
        state: FreeRouteState,
        env_adapter: Any,
    ) -> FreeRouteState:
        repaired = copy.deepcopy(state)
        used = {_norm_name(_candidate_name(node.record)) for day in repaired.routes for node in day}
        for day_index in range(len(repaired.routes)):
            meals = {node.meal for node in repaired.routes[day_index] if node.kind == "restaurant"}
            for meal in ("breakfast", "lunch", "dinner"):
                if meal in meals:
                    continue
                candidate = self._choose_restaurant(task, pool, repaired, day_index, meal, used, env_adapter)
                if candidate:
                    repaired.routes[day_index].append(FreeRouteNode("restaurant", dict(candidate), meal=meal))
                    used.add(_norm_name(_candidate_name(candidate)))
            target_attractions = _target_attractions_per_day()
            while sum(1 for node in repaired.routes[day_index] if node.kind == "attraction") < target_attractions:
                candidate = self._choose_attraction(task, pool, repaired, day_index, used, env_adapter)
                if not candidate:
                    break
                repaired.routes[day_index].append(FreeRouteNode("attraction", dict(candidate)))
                used.add(_norm_name(_candidate_name(candidate)))
            repaired.routes[day_index] = self._order_day(task, repaired, day_index, env_adapter)
        return repaired

    def _mutate(
        self,
        task: TaskIR,
        pool: CandidatePool,
        state: FreeRouteState,
        operator: str,
        env_adapter: Any,
    ) -> FreeRouteState:
        trial = copy.deepcopy(state)
        if not trial.routes:
            return trial
        day_index = self._rng.randrange(len(trial.routes))
        if operator in {"destroy_repair_meals", "dense_repair"}:
            trial.routes[day_index] = [
                node
                for node in trial.routes[day_index]
                if not (node.kind == "restaurant" and self._rng.random() < 0.45)
            ]
        if operator in {"destroy_repair_attractions", "dense_repair"}:
            trial.routes[day_index] = [
                node
                for node in trial.routes[day_index]
                if not (node.kind == "attraction" and self._rng.random() < 0.35)
            ]
        if operator == "replace_restaurant":
            restaurants = [idx for idx, node in enumerate(trial.routes[day_index]) if node.kind == "restaurant"]
            if restaurants:
                idx = self._rng.choice(restaurants)
                trial.routes[day_index].pop(idx)
        if operator == "replace_attraction":
            attractions = [idx for idx, node in enumerate(trial.routes[day_index]) if node.kind == "attraction"]
            if attractions:
                idx = self._rng.choice(attractions)
                trial.routes[day_index].pop(idx)
        if operator == "shuffle_day":
            self._rng.shuffle(trial.routes[day_index])
        return self._repair_state(task, pool, trial, env_adapter)

    def _score_state(
        self,
        task: TaskIR,
        state: FreeRouteState,
        query: Mapping[str, Any],
        env_adapter: Any,
        label: str,
    ) -> Optional[FreeRouteCandidate]:
        plan = self._build_plan(task, state, env_adapter)
        if plan is None:
            return None
        try:
            score = tuple(score_proxy(query, plan))
        except Exception:
            return None
        metadata = _quality_metadata(plan)
        metadata["label"] = label
        return FreeRouteCandidate(plan=plan, score=score, metadata=metadata)

    def _build_plan(self, task: TaskIR, state: FreeRouteState, env_adapter: Any) -> Optional[Dict[str, Any]]:
        days = max(1, int(task.days or len(state.routes) or 1))
        people = max(1, int(task.people_number or 1))
        plan = {
            "people_number": people,
            "start_city": task.start_city,
            "target_city": task.target_city,
            "itinerary": [{"day": day, "activities": []} for day in range(1, days + 1)],
        }
        if state.outbound:
            outbound = _intercity_activity(state.outbound, people, "outbound")
            plan["itinerary"][0]["activities"].append(outbound)
        for day_index in range(days):
            if time.time() >= self._deadline:
                return None
            day = plan["itinerary"][day_index]
            source, current_time = self._day_source(task, state, plan, day_index)
            sink, sink_deadline = self._day_sink(task, state, day_index)
            current_position = source
            current_cost = _plan_cost(plan)
            scheduled: List[Dict[str, Any]] = []
            for node in self._order_day(task, state, day_index, env_adapter):
                activity = self._node_activity(task, node, people, current_time)
                if not activity:
                    continue
                routed = self._append_route(task, env_adapter, current_position, activity, current_time, current_cost)
                if routed is None:
                    continue
                route_end = routed[-1]["end_time"] if routed else current_time
                activity["transports"] = routed
                activity = self._shift_activity(node, activity, route_end)
                if activity is None:
                    continue
                if parse_time(activity["end_time"]) > sink_deadline:
                    continue
                if not self._sink_feasible(task, env_adapter, _activity_destination(activity), activity["end_time"], sink, sink_deadline):
                    continue
                scheduled.append(activity)
                current_position = _activity_destination(activity)
                current_time = activity["end_time"]
                current_cost += _activity_total_cost(activity)
            day["activities"].extend(scheduled)
            if day_index < days - 1 and state.hotel:
                hotel_activity = _hotel_activity(state.hotel, people, max(current_time, "20:30", key=parse_time))
                route = self._append_route(task, env_adapter, current_position, hotel_activity, current_time, current_cost)
                if route is not None:
                    hotel_activity["transports"] = route
                    route_end = route[-1]["end_time"] if route else current_time
                    hotel_activity["start_time"] = max(route_end, hotel_activity["start_time"], key=parse_time)
                    hotel_activity["end_time"] = "23:59"
                    day["activities"].append(hotel_activity)
            elif day_index == days - 1 and state.returned:
                returned = _intercity_activity(state.returned, people, "return")
                current_position = _last_position(day.get("activities", [])) or current_position
                current_time = _last_time(day.get("activities", [])) or current_time
                route = self._append_route(task, env_adapter, current_position, returned, current_time, current_cost)
                if route is None:
                    return None
                returned["transports"] = route
                day["activities"].append(returned)
            day["activities"].sort(key=lambda item: parse_time(item.get("start_time")))
        return _finalize_plan(plan)

    def _day_source(self, task: TaskIR, state: FreeRouteState, plan: Mapping[str, Any], day_index: int) -> Tuple[str, str]:
        if day_index == 0 and plan.get("itinerary", [{}])[0].get("activities"):
            first = plan["itinerary"][0]["activities"][0]
            if first.get("type") in {"train", "airplane"}:
                return clean_text(first.get("end")), clean_text(first.get("end_time"))
        if state.hotel:
            return _candidate_name(state.hotel), "07:30"
        return "", "08:30"

    def _day_sink(self, task: TaskIR, state: FreeRouteState, day_index: int) -> Tuple[str, int]:
        if day_index >= max(1, int(task.days or len(state.routes) or 1)) - 1 and state.returned:
            return clean_text(_candidate_get(state.returned, "from_station", "From", "start")), parse_time(
                _candidate_get(state.returned, "begin_time", "BeginTime", "start_time")
            )
        if state.hotel:
            return _candidate_name(state.hotel), parse_time("23:00")
        return "", parse_time("23:00")

    def _node_activity(self, task: TaskIR, node: FreeRouteNode, people: int, current_time: str) -> Optional[Dict[str, Any]]:
        if node.kind == "restaurant":
            meal = node.meal or _meal_for_time(current_time)
            start_bound, end_bound, duration = MEAL_WINDOWS[meal]
            start = max(parse_time(current_time), start_bound)
            if start + duration > end_bound:
                return None
            price, cost, counts = calculate_cost(meal, _candidate_price(node.record), people)
            activity = {
                "type": meal,
                "position": _candidate_name(node.record),
                "start_time": format_time(start),
                "end_time": format_time(start + duration),
                "price": price,
                "cost": cost,
                "transports": [],
            }
            activity.update(counts)
            return activity
        start = max(parse_time(current_time), parse_time(_clock(_candidate_get(node.record, "open_time", "opentime"), "08:30")))
        duration = _attraction_duration(node.record)
        close_time = parse_time(_clock(_candidate_get(node.record, "end_time", "endtime", "close_time"), "23:00"))
        if start + duration > close_time:
            return None
        price, cost, counts = calculate_cost("attraction", _candidate_price(node.record), people)
        activity = {
            "type": "attraction",
            "position": _candidate_name(node.record),
            "start_time": format_time(start),
            "end_time": format_time(start + duration),
            "price": price,
            "cost": cost,
            "transports": [],
        }
        activity.update(counts)
        return activity

    def _shift_activity(self, node: FreeRouteNode, activity: Dict[str, Any], route_end: str) -> Optional[Dict[str, Any]]:
        if parse_time(activity["start_time"]) >= parse_time(route_end):
            return activity
        duration = max(1, parse_time(activity["end_time"]) - parse_time(activity["start_time"]))
        if node.kind == "restaurant":
            meal = activity["type"]
            _start_bound, end_bound, _duration = MEAL_WINDOWS[meal]
            start = parse_time(route_end)
            if start + duration > end_bound:
                return None
        else:
            close_time = parse_time(_clock(_candidate_get(node.record, "end_time", "endtime", "close_time"), "23:00"))
            start = parse_time(route_end)
            if start + duration > close_time:
                return None
        activity["start_time"] = format_time(start)
        activity["end_time"] = format_time(start + duration)
        return activity

    def _append_route(
        self,
        task: TaskIR,
        env_adapter: Any,
        start: str,
        activity: Mapping[str, Any],
        current_time: str,
        current_cost: float,
    ) -> Optional[List[Dict[str, Any]]]:
        end = clean_text(activity.get("start") if activity.get("type") in {"train", "airplane"} else activity.get("position"))
        if not start or not end or _norm_name(start) == _norm_name(end):
            return []
        route = self._route(task, env_adapter, start, end, current_time)
        return route if route is not None else None

    def _route(self, task: TaskIR, env_adapter: Any, start: str, end: str, start_time: str) -> Optional[List[Dict[str, Any]]]:
        modes = _allowed_modes(task)
        key = (task.target_city, start, end, format_time(parse_time(start_time)), tuple(modes), int(task.people_number or 1))
        if key in self._route_cache:
            return copy.deepcopy(self._route_cache[key])
        best: Optional[List[Dict[str, Any]]] = None
        for mode in modes:
            try:
                self._route_calls += 1
                raw = env_adapter.goto(task.target_city, start, end, start_time, mode)
            except Exception:
                raw = []
            route = canonicalize_transport_route(raw, int(task.people_number or 1))
            if not route or _bad_walk(route, mode):
                continue
            if best is None or (_route_minutes(route), _route_cost(route)) < (_route_minutes(best), _route_cost(best)):
                best = route
        self._route_cache[key] = copy.deepcopy(best or [])
        return copy.deepcopy(best) if best else None

    def _sink_feasible(self, task: TaskIR, env_adapter: Any, start: str, start_time: str, sink: str, latest: int) -> bool:
        if not sink or not start or _norm_name(start) == _norm_name(sink):
            return parse_time(start_time) <= latest
        route = self._route(task, env_adapter, start, sink, start_time)
        if route is None:
            return False
        arrival = parse_time(route[-1]["end_time"]) if route else parse_time(start_time)
        return arrival <= latest

    def _order_day(self, task: TaskIR, state: FreeRouteState, day_index: int, env_adapter: Any) -> List[FreeRouteNode]:
        nodes = list(state.routes[day_index] if day_index < len(state.routes) else [])
        meals: Dict[str, List[FreeRouteNode]] = {"breakfast": [], "lunch": [], "dinner": []}
        attractions: List[FreeRouteNode] = []
        others: List[FreeRouteNode] = []
        for node in nodes:
            if node.kind == "restaurant" and node.meal in meals:
                meals[node.meal].append(node)
            elif node.kind == "attraction":
                attractions.append(node)
            else:
                others.append(node)

        anchor = _candidate_name(state.hotel) if state.hotel else task.target_city
        ordered: List[FreeRouteNode] = []
        breakfast = self._choose_meal_node(meals["breakfast"], anchor, env_adapter, task.target_city)
        if breakfast:
            ordered.append(breakfast)
            anchor = _candidate_name(breakfast.record)

        first_block = max(1, min(2, math.ceil(len(attractions) / 2.0))) if attractions else 0
        ordered_block, attractions = self._nearest_node_block(task, env_adapter, attractions, anchor, first_block)
        ordered.extend(ordered_block)
        if ordered_block:
            anchor = _candidate_name(ordered_block[-1].record)

        lunch = self._choose_meal_node(meals["lunch"], anchor, env_adapter, task.target_city)
        if lunch:
            ordered.append(lunch)
            anchor = _candidate_name(lunch.record)

        second_target = max(0, len(attractions) - (1 if meals["dinner"] and len(attractions) > 2 else 0))
        ordered_block, attractions = self._nearest_node_block(task, env_adapter, attractions, anchor, second_target)
        ordered.extend(ordered_block)
        if ordered_block:
            anchor = _candidate_name(ordered_block[-1].record)

        dinner = self._choose_meal_node(meals["dinner"], anchor, env_adapter, task.target_city)
        if dinner:
            ordered.append(dinner)
            anchor = _candidate_name(dinner.record)

        ordered_block, attractions = self._nearest_node_block(task, env_adapter, attractions, anchor, len(attractions))
        ordered.extend(ordered_block)
        ordered.extend(others)
        return ordered

    def _choose_meal_node(
        self,
        nodes: Sequence[FreeRouteNode],
        anchor: str,
        env_adapter: Any,
        city: str,
    ) -> Optional[FreeRouteNode]:
        if not nodes:
            return None
        return min(
            nodes,
            key=lambda node: (
                _geo_distance_to_anchor(node.record, anchor, env_adapter, city),
                _candidate_price(node.record),
                _candidate_name(node.record),
            ),
        )

    def _nearest_node_block(
        self,
        task: TaskIR,
        env_adapter: Any,
        nodes: Sequence[FreeRouteNode],
        anchor: str,
        limit: int,
    ) -> Tuple[List[FreeRouteNode], List[FreeRouteNode]]:
        remaining = list(nodes)
        ordered: List[FreeRouteNode] = []
        current_anchor = anchor
        while remaining and len(ordered) < max(0, int(limit)):
            remaining.sort(
                key=lambda node: (
                    _geo_distance_to_anchor(node.record, current_anchor, env_adapter, task.target_city),
                    _candidate_price(node.record),
                    _candidate_name(node.record),
                )
            )
            pick_index = 0 if len(remaining) <= 2 else min(len(remaining) - 1, int(self._rng.random() ** 2 * min(len(remaining), 8)))
            node = remaining.pop(pick_index)
            ordered.append(node)
            current_anchor = _candidate_name(node.record)
        return ordered, remaining

    def _choose_restaurant(
        self,
        task: TaskIR,
        pool: CandidatePool,
        state: FreeRouteState,
        day_index: int,
        meal: str,
        used: set[str],
        env_adapter: Any,
    ) -> Optional[Mapping[str, Any]]:
        candidates = [
            item
            for item in pool.restaurant_options
            if _candidate_name(item)
            and _norm_name(_candidate_name(item)) not in used
            and not _candidate_forbidden(task, item, "restaurant")
            and _restaurant_meal_allowed(item, meal)
        ]
        if not candidates:
            return None
        anchor = _candidate_name(state.hotel) if state.hotel else ""
        ranked = sorted(
            candidates,
            key=lambda item: (
                _geo_distance_to_anchor(item, anchor, env_adapter, task.target_city),
                _candidate_price(item),
                _candidate_name(item),
            ),
        )
        return dict(_ranked_choice(ranked, self._rng))

    def _choose_attraction(
        self,
        task: TaskIR,
        pool: CandidatePool,
        state: FreeRouteState,
        day_index: int,
        used: set[str],
        env_adapter: Any,
    ) -> Optional[Mapping[str, Any]]:
        candidates = [
            item
            for item in pool.attraction_options
            if _candidate_name(item)
            and _norm_name(_candidate_name(item)) not in used
            and not _candidate_forbidden(task, item, "attraction")
        ]
        if not candidates:
            return None
        anchor = _candidate_name(state.hotel) if state.hotel else ""
        ranked = sorted(
            candidates,
            key=lambda item: (
                _geo_distance_to_anchor(item, anchor, env_adapter, task.target_city),
                _candidate_price(item),
                _candidate_name(item),
            ),
        )
        return dict(_ranked_choice(ranked, self._rng))


def _intercity_activity(candidate: Mapping[str, Any], people: int, direction: str) -> Dict[str, Any]:
    mode = _intercity_mode(candidate)
    price, cost, counts = calculate_cost(mode, _candidate_price(candidate), people)
    activity = {
        "type": mode,
        "start_time": _clock(_candidate_get(candidate, "begin_time", "BeginTime", "start_time"), "00:00"),
        "end_time": _clock(_candidate_get(candidate, "end_time", "EndTime"), "00:00"),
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


def _hotel_activity(candidate: Mapping[str, Any], people: int, start_time: str) -> Dict[str, Any]:
    room_type = _room_type(candidate)
    rooms = max(1, math.ceil(max(1, people) / max(1, room_type)))
    price, cost, counts = calculate_cost("accommodation", _candidate_price(candidate), people, rooms=rooms)
    activity = {
        "type": "accommodation",
        "position": _candidate_name(candidate),
        "room_type": room_type,
        "start_time": start_time,
        "end_time": "23:59",
        "price": price,
        "cost": cost,
        "transports": [],
    }
    activity.update(counts)
    return activity


def _finalize_plan(plan: Dict[str, Any]) -> Dict[str, Any]:
    for day in plan.get("itinerary", []) or []:
        day.setdefault("activities", [])
        day["activities"].sort(key=lambda item: parse_time(item.get("start_time")))
        for activity in day["activities"]:
            activity.setdefault("transports", [])
            activity["start_time"] = _clock(activity.get("start_time"), "00:00")
            activity["end_time"] = _clock(activity.get("end_time"), "00:00")
            activity["price"] = _round_money(activity.get("price", 0.0))
            activity["cost"] = _round_money(activity.get("cost", 0.0))
            for key in ("tickets", "rooms", "cars", "room_type"):
                if key in activity:
                    activity[key] = int(activity[key])
    return plan


def _intercity_from_plan(plan: Mapping[str, Any], direction: str) -> Dict[str, Any]:
    activities = [
        activity
        for day in plan.get("itinerary", []) or []
        for activity in day.get("activities", []) or []
        if isinstance(activity, Mapping) and activity.get("type") in {"train", "airplane"}
    ]
    if not activities:
        return {}
    activity = activities[0] if direction == "outbound" else activities[-1]
    return {
        "type": activity.get("type"),
        "mode": activity.get("type"),
        "from_station": activity.get("start"),
        "to_station": activity.get("end"),
        "begin_time": activity.get("start_time"),
        "end_time": activity.get("end_time"),
        "price": activity.get("price", activity.get("cost", 0.0)),
        "cost": activity.get("price", activity.get("cost", 0.0)),
        "id": activity.get("TrainID") or activity.get("FlightID"),
        "TrainID": activity.get("TrainID"),
        "FlightID": activity.get("FlightID"),
        "direction": direction,
    }


def _intercity_from_pool(pool: CandidatePool, direction: str) -> Dict[str, Any]:
    rows = [item for item in pool.intercity_options if normalize_token(item.get("direction")) == direction]
    if not rows:
        return {}
    if direction == "return":
        return dict(max(rows, key=lambda item: parse_time(_candidate_get(item, "begin_time", "start_time"))))
    return dict(min(rows, key=lambda item: parse_time(_candidate_get(item, "end_time", "EndTime"))))


def _better_outbound(plan_choice: Mapping[str, Any], pool_choice: Mapping[str, Any]) -> Dict[str, Any]:
    if not plan_choice:
        return dict(pool_choice or {})
    if not pool_choice:
        return dict(plan_choice or {})
    plan_arrival = parse_time(_candidate_get(plan_choice, "end_time", "EndTime"))
    pool_arrival = parse_time(_candidate_get(pool_choice, "end_time", "EndTime"))
    if pool_arrival < plan_arrival:
        return dict(pool_choice)
    if pool_arrival == plan_arrival and _candidate_price(pool_choice) < _candidate_price(plan_choice):
        return dict(pool_choice)
    return dict(plan_choice)


def _better_return(plan_choice: Mapping[str, Any], pool_choice: Mapping[str, Any]) -> Dict[str, Any]:
    if not plan_choice:
        return dict(pool_choice or {})
    if not pool_choice:
        return dict(plan_choice or {})
    plan_departure = parse_time(_candidate_get(plan_choice, "begin_time", "BeginTime", "start_time"))
    pool_departure = parse_time(_candidate_get(pool_choice, "begin_time", "BeginTime", "start_time"))
    if pool_departure > plan_departure:
        return dict(pool_choice)
    if pool_departure == plan_departure and _candidate_price(pool_choice) < _candidate_price(plan_choice):
        return dict(pool_choice)
    return dict(plan_choice)


def _hotel_from_plan(plan: Mapping[str, Any]) -> Dict[str, Any]:
    for day in plan.get("itinerary", []) or []:
        for activity in day.get("activities", []) or []:
            if isinstance(activity, Mapping) and activity.get("type") == "accommodation":
                record = _record_from_activity(activity)
                record["room_type"] = activity.get("room_type", 1)
                return record
    return {}


def _record_from_activity(activity: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "name": clean_text(activity.get("position") or activity.get("name")),
        "position": clean_text(activity.get("position") or activity.get("name")),
        "price": activity.get("price", activity.get("cost", 0.0)),
        "cost": activity.get("price", activity.get("cost", 0.0)),
        "type": activity.get("type"),
        "open_time": activity.get("start_time"),
        "end_time": activity.get("end_time"),
    }


def _dedupe_candidates(items: Sequence[FreeRouteCandidate], max_solutions: int) -> List[FreeRouteCandidate]:
    seen = set()
    result: List[FreeRouteCandidate] = []
    for item in items:
        key = tuple(
            tuple(
                clean_text(activity.get("type")) + ":" + clean_text(activity.get("position") or activity.get("start") or "")
                for activity in day.get("activities", []) or []
            )
            for day in item.plan.get("itinerary", []) or []
        )
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
        if len(result) >= max_solutions:
            break
    return result


def _quality_metadata(plan: Mapping[str, Any]) -> Dict[str, Any]:
    days = max(1, len(plan.get("itinerary", []) or []))
    attractions = 0
    meals = 0
    route_minutes = 0.0
    route_count = 0
    for day in plan.get("itinerary", []) or []:
        for activity in day.get("activities", []) or []:
            typ = clean_text(activity.get("type"))
            if typ == "attraction":
                attractions += 1
            if typ in {"breakfast", "lunch", "dinner"}:
                meals += 1
            transports = activity.get("transports") or []
            if transports:
                route_count += 1
                route_minutes += _route_minutes(transports)
    att = route_minutes / route_count if route_count else -1.0
    return {
        "avg_attractions_per_day": attractions / days,
        "avg_meals_per_day": meals / days,
        "att_minutes": att,
        "route_count": route_count,
    }


def _candidate_forbidden(task: TaskIR, candidate: Mapping[str, Any], domain: str) -> bool:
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


def _constraint_values(task: TaskIR, kind: str, forbid: bool) -> List[Any]:
    values: List[Any] = []
    for constraint in task.constraints or []:
        if constraint.kind != kind:
            continue
        if _constraint_in_or_group(constraint):
            continue
        is_forbid = constraint.operator == Operator.FORBID_ANY.value
        if is_forbid == forbid:
            values.extend(_flatten(constraint.value))
    return values


def _constraint_in_or_group(constraint: ConstraintIR) -> bool:
    metadata = getattr(constraint, "metadata", {}) or {}
    return bool(metadata.get("or_group_id"))


def _allowed_modes(task: TaskIR) -> List[str]:
    allowed = {"taxi", "metro", "walk"}
    required = set()
    for constraint in task.constraints or []:
        if constraint.kind != ConstraintKind.INNERCITY_MODE.value:
            continue
        modes = {_mode_name(value) for value in _flatten(constraint.value)}
        if constraint.operator == Operator.FORBID_ANY.value:
            allowed -= modes
        else:
            required |= modes
    if required:
        allowed &= required
    return [mode for mode in ("taxi", "metro", "walk") if mode in allowed]


def _restaurant_meal_allowed(candidate: Mapping[str, Any], meal: str) -> bool:
    tags = [normalize_token(item) for item in _flatten(candidate.get("meal_tags"))]
    if not tags:
        return True
    return normalize_token(meal) in tags


def _target_attractions_per_day() -> int:
    try:
        value = int(os.environ.get("TPC_V2_FREE_ROUTE_ALNS_TARGET_ATTRACTIONS_PER_DAY", "4"))
    except Exception:
        value = 4
    return max(0, min(8, value))


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return clean_text(raw).casefold() in {"1", "true", "yes", "on"}


def _ranked_choice(items: Sequence[Mapping[str, Any]], rng: random.Random) -> Mapping[str, Any]:
    if not items:
        return {}
    if len(items) == 1:
        return items[0]
    sample_size = min(len(items), max(24, int(math.sqrt(len(items)) * 12)))
    sampled = items[:sample_size]
    weights = [1.0 / ((index + 1) ** 0.65) for index in range(len(sampled))]
    return rng.choices(sampled, weights=weights, k=1)[0]


def _geo_distance_to_anchor(candidate: Mapping[str, Any], anchor: str, env_adapter: Any, city: str) -> float:
    if not anchor:
        return 9999.0
    c1 = _coord(candidate)
    c2 = None
    try:
        c2 = env_adapter.poi_location(city, anchor)
    except Exception:
        c2 = None
    if c1 is None or c2 is None:
        return 9999.0
    return _geo_km(c1, (float(c2[0]), float(c2[1])))


def _coord(record: Mapping[str, Any]) -> Optional[Tuple[float, float]]:
    lat = _safe_float(_candidate_get(record, "lat", "latitude"), None)
    lon = _safe_float(_candidate_get(record, "lon", "lng", "longitude"), None)
    if lat is None or lon is None:
        return None
    return float(lat), float(lon)


def _geo_km(left: Tuple[float, float], right: Tuple[float, float]) -> float:
    lat1, lon1 = math.radians(left[0]), math.radians(left[1])
    lat2, lon2 = math.radians(right[0]), math.radians(right[1])
    d_lat = lat2 - lat1
    d_lon = lon2 - lon1
    a = math.sin(d_lat / 2.0) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(d_lon / 2.0) ** 2
    return 6371.0 * 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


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
    return clean_text(_candidate_get(candidate, "name", "position", "attraction_name", "restaurant_name", "hotel_name"))


def _candidate_price(candidate: Mapping[str, Any]) -> float:
    return _safe_float(_candidate_get(candidate, "price", "Price", "Cost", "cost"), 0.0) or 0.0


def _intercity_mode(candidate: Mapping[str, Any]) -> str:
    mode = normalize_token(_candidate_get(candidate, "mode", "type"))
    if mode in {"flight", "air", "plane", "airplane"}:
        return "airplane"
    return "train"


def _room_type(candidate: Mapping[str, Any]) -> int:
    text = clean_text(_candidate_get(candidate, "room_type", "numbed", "numBed")).casefold()
    if text in {"2", "2.0", "twin", "twin room", "twin bed"}:
        return 2
    if text in {"3", "3.0", "family", "family room"}:
        return 3
    return 1


def _activity_destination(activity: Mapping[str, Any]) -> str:
    if activity.get("type") in {"train", "airplane"}:
        return clean_text(activity.get("end"))
    return clean_text(activity.get("position"))


def _last_position(activities: Sequence[Mapping[str, Any]]) -> str:
    return _activity_destination(activities[-1]) if activities else ""


def _last_time(activities: Sequence[Mapping[str, Any]]) -> str:
    return clean_text(activities[-1].get("end_time")) if activities else ""


def _plan_cost(plan: Mapping[str, Any]) -> float:
    return sum(_activity_total_cost(activity) for day in plan.get("itinerary", []) or [] for activity in day.get("activities", []) or [])


def _activity_total_cost(activity: Mapping[str, Any]) -> float:
    return (_safe_float(activity.get("cost"), 0.0) or 0.0) + _route_cost(activity.get("transports", []) or [])


def _route_cost(route: Sequence[Mapping[str, Any]]) -> float:
    return sum(_safe_float(item.get("cost"), 0.0) or 0.0 for item in route or [])


def _route_minutes(route: Sequence[Mapping[str, Any]]) -> float:
    if not route:
        return 0.0
    return max(0, parse_time(route[-1].get("end_time")) - parse_time(route[0].get("start_time")))


def _bad_walk(route: Sequence[Mapping[str, Any]], mode: str) -> bool:
    if mode != "walk":
        return False
    distance = sum(_safe_float(item.get("distance"), 0.0) or 0.0 for item in route or [])
    return distance > 2.0


def _attraction_duration(candidate: Mapping[str, Any]) -> int:
    value = _safe_float(_candidate_get(candidate, "recommend_min_time", "recommendmintime", "duration"), None)
    if value is None:
        return 60
    return min(120, max(45, int(round(value * 60 if value <= 10 else value))))


def _clock(value: Any, default: str = "00:00") -> int | str:
    text = clean_text(value)
    if not text:
        text = default
    if "次日" in text:
        text = text.split("次日")[-1]
    if ":" not in text:
        text = default
    try:
        hour, minute = text.split(":", 1)
        minutes = int(hour) * 60 + int(minute)
    except Exception:
        minutes = parse_time(default)
    if isinstance(default, int):
        return minutes
    return format_time(minutes)


def _safe_float(value: Any, default: Optional[float] = 0.0) -> Optional[float]:
    if value in (None, ""):
        return default
    try:
        parsed = float(str(value).replace(",", "").strip())
    except Exception:
        return default
    return parsed if math.isfinite(parsed) else default


def _round_money(value: Any) -> float:
    return round(float(_safe_float(value, 0.0) or 0.0) + 1e-9, 2)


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


def _matches_any(value: Any, patterns: Sequence[Any]) -> bool:
    token = normalize_token(value)
    return any(token and (token == normalize_token(pattern) or normalize_token(pattern) in token or token in normalize_token(pattern)) for pattern in patterns)


def _mode_name(value: Any) -> str:
    token = normalize_token(value)
    if token == "subway":
        return "metro"
    if token == "cab":
        return "taxi"
    if token == "walking":
        return "walk"
    return token


def _norm_name(value: Any) -> str:
    return normalize_token(value)


def _meal_for_time(value: str) -> str:
    minute = parse_time(value)
    if minute < parse_time("10:00"):
        return "breakfast"
    if minute < parse_time("15:00"):
        return "lunch"
    return "dinner"


def _stable_seed(uid: Any, seed: int) -> int:
    digest = hashlib.sha256("{}:{}".format(clean_text(uid), int(seed or 0)).encode("utf-8")).hexdigest()
    return int(digest[:12], 16) % (2**31 - 1)


__all__ = ["FreeRouteALNSPlanner", "FreeRouteCandidate"]
