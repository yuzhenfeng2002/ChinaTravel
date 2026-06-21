"""Route-aware dynamic-programming planner for TPC candidate reselection.

This planner is intentionally compact: it solves a bounded label-setting
resource constrained shortest path over fixed day templates.  The state keeps
the current location/time, selected entities, costs, and missing-slot counts;
transitions call the environment route API so routing time and cost influence
the selection before final plan rendering.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .ir import ConstraintIR, ConstraintKind, Operator, PlanDraft, TaskIR
from .milp_planner import (
    MilpRequest,
    _activity_candidate_matches,
    _budget_limits,
    _candidate_forbidden,
    _candidate_get,
    _candidate_name,
    _candidate_price,
    _candidate_slot_feasible,
    _cap,
    _constraints_for_branch,
    _hotel_matches,
    _hotel_rooms,
    _intercity_allowed,
    _metric_targets,
    _objective_cost_scale,
    _objective_profile,
    _objective_profile_names,
    _or_branches,
    _request_constraints,
    _required_constraints,
    _safe_float,
    _template_portfolio,
)
from .plan_builder import (
    MEAL_BOUNDS,
    canonicalize_transport_route,
    format_time,
    parse_time,
)
from .utils import normalize_token


@dataclass
class _Route:
    cost: float = 0.0
    minutes: int = 0
    distance: float = 0.0
    mode: str = ""
    feasible: bool = True


@dataclass
class _Label:
    day_index: int
    position: str
    time_min: int
    attractions_by_day: List[List[Dict[str, Any]]]
    meal_plan: List[Dict[str, Dict[str, Any]]]
    attraction_keys: frozenset[str] = field(default_factory=frozenset)
    restaurant_keys: frozenset[str] = field(default_factory=frozenset)
    cost_money: float = 0.0
    route_cost: float = 0.0
    route_minutes: int = 0
    route_count: int = 0
    missing_slots: int = 0
    selected_attractions: int = 0
    selected_meals: int = 0
    notes: List[str] = field(default_factory=list)

    def clone(self) -> "_Label":
        return _Label(
            day_index=self.day_index,
            position=self.position,
            time_min=self.time_min,
            attractions_by_day=[[dict(item) for item in day] for day in self.attractions_by_day],
            meal_plan=[{meal: dict(record) for meal, record in day.items()} for day in self.meal_plan],
            attraction_keys=frozenset(self.attraction_keys),
            restaurant_keys=frozenset(self.restaurant_keys),
            cost_money=self.cost_money,
            route_cost=self.route_cost,
            route_minutes=self.route_minutes,
            route_count=self.route_count,
            missing_slots=self.missing_slots,
            selected_attractions=self.selected_attractions,
            selected_meals=self.selected_meals,
            notes=list(self.notes),
        )


@dataclass
class _CandidateData:
    task: TaskIR
    pool: Any
    template: Mapping[str, Any]
    constraints: Sequence[ConstraintIR]
    request: MilpRequest
    env_adapter: Any

    def __post_init__(self) -> None:
        self.people = max(1, int(getattr(self.task, "people_number", 1) or 1))
        self.days = max(1, int(getattr(self.task, "days", 1) or 1))
        self.nights = max(0, self.days - 1)
        self.outbounds = _cap(
            [
                record
                for record in getattr(self.pool, "intercity_options", [])
                if _direction(record) in {"outbound", ""}
                and _intercity_allowed(record, "outbound", self.constraints)
            ],
            6,
            _candidate_price,
        )
        self.returns = _cap(
            [
                record
                for record in getattr(self.pool, "intercity_options", [])
                if _direction(record) in {"return", ""}
                and _intercity_allowed(record, "return", self.constraints)
            ],
            6,
            _candidate_price,
        )
        self.hotels = _cap(
            [record for record in getattr(self.pool, "hotel_options", []) if not _candidate_forbidden(record, self.constraints, "hotel")],
            12,
            _candidate_price,
        )
        self.attractions = _cap(
            [record for record in getattr(self.pool, "attraction_options", []) if not _candidate_forbidden(record, self.constraints, "attraction")],
            40,
            _candidate_price,
        )
        self.restaurants = _cap(
            [record for record in getattr(self.pool, "restaurant_options", []) if not _candidate_forbidden(record, self.constraints, "restaurant")],
            45,
            _candidate_price,
        )
        self.slots = sorted(list(self.template.get("slots", []) or []), key=lambda item: (int(item.get("day", 1)), parse_time(item.get("start", "00:00"))))
        self.budgets = _budget_limits(self.constraints)
        self.required = _required_constraints(self.constraints)

    def intercity_cost(self, outbound: Mapping[str, Any], returned: Mapping[str, Any]) -> float:
        return self.people * (_candidate_price(outbound) + _candidate_price(returned))

    def hotel_cost(self, hotel: Mapping[str, Any]) -> float:
        return _candidate_price(hotel) * _hotel_rooms(hotel, self.people) * self.nights


class RouteDpPlanner:
    """Bounded label-setting RCSP over route-aware activity slots."""

    def __init__(self, time_limit: int = 10, label_limit: int = 32, candidates_per_slot: int = 10):
        self.time_limit = max(1, int(time_limit or 10))
        self.label_limit = max(4, int(label_limit or 32))
        self.candidates_per_slot = max(3, int(candidates_per_slot or 10))
        self._route_cache: Dict[Tuple[str, str, str, str, Tuple[str, ...], int], _Route] = {}
        self._slot_feasible_cache: Dict[Tuple[int, str, str, str, str, str], bool] = {}
        self._slot_options_cache: Dict[Tuple[int, str, str, str, str, str], List[Mapping[str, Any]]] = {}
        self._started_at = time.time()
        self._deadline = self._started_at + self.time_limit
        self._route_call_count = 0
        self._route_call_limit = max(10, _env_int("TPC_V2_DP_ROUTE_CALL_LIMIT", 120))
        self._combo_limit = max(1, _env_int("TPC_V2_DP_COMBO_LIMIT", 24))
        self._stopped_reason = ""

    def solve(self, task_ir: TaskIR, candidate_pool: Any, template_set: Optional[Sequence[Mapping[str, Any]]] = None, request: Optional[Any] = None, env_adapter: Any = None) -> Optional[PlanDraft]:
        drafts = self.solve_many(task_ir, candidate_pool, template_set=template_set, request=request, env_adapter=env_adapter, max_solutions=1)
        return drafts[0] if drafts else None

    def solve_many(
        self,
        task_ir: TaskIR,
        candidate_pool: Any,
        template_set: Optional[Sequence[Mapping[str, Any]]] = None,
        request: Optional[Any] = None,
        env_adapter: Any = None,
        max_solutions: int = 3,
        deadline: Optional[float] = None,
    ) -> List[PlanDraft]:
        if env_adapter is None:
            return []
        self._reset_runtime(deadline)
        request_obj = MilpRequest.from_any(request)
        templates = _template_portfolio(task_ir, template_set, request_obj)
        request_constraints = _request_constraints(request_obj)
        drafts: List[Tuple[float, PlanDraft]] = []
        branches = _or_branches(task_ir)
        for profile_name in _objective_profile_names(max_solutions):
            if self._timed_out():
                break
            profile = _objective_profile(profile_name)
            for branch_index, branch_constraints in enumerate(branches):
                if self._timed_out():
                    break
                constraints = _constraints_for_branch(task_ir, branch_constraints) + request_constraints
                for template in templates:
                    if self._timed_out():
                        break
                    data = _CandidateData(task_ir, candidate_pool, template, constraints, request_obj, env_adapter)
                    for objective, draft in self._solve_data(data, profile, profile_name)[: max(1, max_solutions)]:
                        draft.metadata["planner"] = "route_dp"
                        draft.metadata["or_branch_index"] = branch_index
                        draft.metadata["or_branch_constraints"] = [constraint.to_dict() if hasattr(constraint, "to_dict") else dict(getattr(constraint, "__dict__", {})) for constraint in branch_constraints]
                        draft.metadata["portfolio_label"] = profile_name
                        draft.metadata["milp_request"] = request_obj.to_dict()
                        draft.metadata["dp_diagnostics"] = self.diagnostics()
                        drafts.append((objective, draft))
        return _dedupe_drafts(drafts, max_solutions=max(1, int(max_solutions or 1)))

    def _solve_data(self, data: _CandidateData, profile: Mapping[str, float], profile_name: str) -> List[Tuple[float, PlanDraft]]:
        if not data.outbounds or not data.returns or not data.hotels:
            return []
        results: List[Tuple[float, PlanDraft]] = []
        combos = 0
        for outbound in data.outbounds[:4]:
            if self._timed_out():
                break
            for returned in data.returns[:4]:
                if self._timed_out():
                    break
                if not _intercity_pair_chronology_ok(outbound, returned):
                    continue
                for hotel in self._rank_hotels(data)[:8]:
                    if self._timed_out():
                        break
                    combos += 1
                    if combos > self._combo_limit:
                        self._stopped_reason = "combo_limit"
                        return sorted(results, key=lambda item: item[0])
                    labels = self._run_labeling(data, outbound, returned, hotel, profile)
                    for label in labels[:4]:
                        objective = self._final_objective(data, label, outbound, returned, hotel, profile)
                        draft = self._draft(data, label, outbound, returned, hotel, objective, profile_name)
                        results.append((objective, draft))
        return sorted(results, key=lambda item: item[0])

    def _run_labeling(
        self,
        data: _CandidateData,
        outbound: Mapping[str, Any],
        returned: Mapping[str, Any],
        hotel: Mapping[str, Any],
        profile: Mapping[str, float],
        ) -> List[_Label]:
        labels = [
            _Label(
                day_index=1,
                position=_candidate_get(outbound, "to_station", "To", "end"),
                time_min=parse_time(_candidate_get(outbound, "end_time", "EndTime")),
                attractions_by_day=[[] for _ in range(data.days)],
                meal_plan=[{} for _ in range(data.days)],
                cost_money=data.intercity_cost(outbound, returned) + data.hotel_cost(hotel),
            )
        ]
        current_day = 1
        for slot in data.slots:
            if self._timed_out():
                return []
            day = min(max(1, int(_safe_float(slot.get("day"), 1) or 1)), data.days)
            if day != current_day:
                labels = self._close_until_day(data, labels, hotel, returned, current_day, day, profile)
                current_day = day
            next_labels: List[_Label] = []
            for label in labels:
                if label.day_index != day:
                    label = label.clone()
                    label.day_index = day
                next_labels.extend(self._extend_slot(data, label, slot, profile))
            labels = self._prune_labels(next_labels, data, profile)
            if not labels:
                return []
        labels = self._close_until_day(data, labels, hotel, returned, current_day, data.days + 1, profile)
        return self._prune_labels(labels, data, profile)

    def _close_until_day(
        self,
        data: _CandidateData,
        labels: Sequence[_Label],
        hotel: Mapping[str, Any],
        returned: Mapping[str, Any],
        from_day: int,
        to_day: int,
        profile: Mapping[str, float],
    ) -> List[_Label]:
        result = list(labels)
        for day in range(from_day, min(to_day, data.days + 1)):
            if self._timed_out():
                return []
            closed: List[_Label] = []
            for label in result:
                if self._timed_out():
                    return []
                item = label.clone()
                if day < data.days:
                    route = self._route(data, item.position, _location_name(data, hotel), format_time(item.time_min), self._allowed_modes(data))
                    if route.feasible:
                        item.route_cost += route.cost
                        item.route_minutes += route.minutes
                        item.route_count += 1
                        item.position = _location_name(data, hotel)
                        item.time_min = max(parse_time("20:30"), item.time_min + route.minutes)
                    item.day_index = day + 1
                    item.time_min = parse_time("07:30")
                    item.position = _location_name(data, hotel)
                else:
                    station = _candidate_get(returned, "from_station", "From", "start")
                    latest_depart = parse_time(_candidate_get(returned, "begin_time", "BeginTime", "start_time"))
                    route = self._route(data, item.position, station, format_time(item.time_min), self._allowed_modes(data))
                    if route.feasible and item.time_min + route.minutes <= latest_depart:
                        item.route_cost += route.cost
                        item.route_minutes += route.minutes
                        item.route_count += 1
                        item.position = station
                        item.time_min = latest_depart
                    else:
                        item.missing_slots += 1
                        item.notes.append("return_route_infeasible")
                closed.append(item)
            result = self._prune_labels(closed, data, profile)
        return result

    def _extend_slot(self, data: _CandidateData, label: _Label, slot: Mapping[str, Any], profile: Mapping[str, float]) -> List[_Label]:
        if self._timed_out():
            return []
        options = self._slot_options(data, slot)
        result = []
        skip = label.clone()
        skip.missing_slots += 1
        skip.notes.append("skip_slot:{}".format(slot.get("id", "")))
        result.append(skip)
        for candidate in options:
            extended = self._extend_candidate(data, label, slot, candidate)
            if extended is not None:
                result.append(extended)
        return self._prune_labels(result, data, profile)

    def _extend_candidate(self, data: _CandidateData, label: _Label, slot: Mapping[str, Any], candidate: Mapping[str, Any]) -> Optional[_Label]:
        if self._timed_out():
            return None
        kind = str(slot.get("kind") or "")
        name = _location_name(data, candidate)
        key = _norm_name(name)
        if not name or not key:
            return None
        if kind == "attraction" and key in label.attraction_keys:
            return None
        if kind == "restaurant" and key in label.restaurant_keys:
            return None
        start_target = parse_time(slot.get("start", "09:30"))
        end_bound = parse_time(slot.get("end", slot.get("start", "09:30")))
        route = self._route(data, label.position, name, format_time(label.time_min), self._allowed_modes(data))
        if not route.feasible:
            return None
        arrival = label.time_min + route.minutes
        start = max(start_target, arrival, _open_min(candidate))
        duration = _activity_duration(candidate, kind, slot)
        end = start + duration
        if kind == "restaurant":
            meal = str(slot.get("meal") or _meal_for_time(format_time(start)) or "lunch")
            bounds = MEAL_BOUNDS.get(meal, ("00:00", "23:59"))
            if start < parse_time(bounds[0]) or end > parse_time(bounds[1]):
                return None
        if end_bound > start_target and end > end_bound + 30:
            return None
        if not self._slot_feasible(candidate, {**dict(slot), "start": format_time(start), "end": format_time(end)}):
            return None
        next_label = label.clone()
        record = dict(candidate)
        if name:
            record["name"] = name
            record["position"] = name
        record["slot_start"] = format_time(start)
        record["slot_end"] = format_time(end)
        if kind == "attraction":
            next_label.attractions_by_day[label.day_index - 1].append(record)
            next_label.attraction_keys = frozenset(set(next_label.attraction_keys) | {key})
            next_label.selected_attractions += 1
        else:
            meal = str(slot.get("meal") or _meal_for_time(format_time(start)) or "lunch")
            next_label.meal_plan[label.day_index - 1][meal] = record
            next_label.restaurant_keys = frozenset(set(next_label.restaurant_keys) | {key})
            next_label.selected_meals += 1
        next_label.position = name
        next_label.time_min = end
        next_label.cost_money += data.people * _candidate_price(candidate)
        next_label.route_cost += route.cost
        next_label.route_minutes += route.minutes
        next_label.route_count += 1
        return next_label

    def _slot_options(self, data: _CandidateData, slot: Mapping[str, Any]) -> List[Mapping[str, Any]]:
        cache_key = (
            id(data),
            str(slot.get("kind") or ""),
            str(slot.get("id") or ""),
            str(slot.get("start") or ""),
            str(slot.get("end") or ""),
            str(slot.get("target_name") or slot.get("name") or ""),
        )
        if cache_key in self._slot_options_cache:
            return list(self._slot_options_cache[cache_key])
        kind = str(slot.get("kind") or "")
        records = data.attractions if kind == "attraction" else data.restaurants
        records = [record for record in records if self._slot_feasible(record, slot)]
        target_name = str(slot.get("target_name") or slot.get("name") or "").strip()
        label = "attraction_name" if kind == "attraction" else "restaurant_name"
        ranked = sorted(
            records,
            key=lambda record: (
                0 if target_name and _matches_name(record, target_name) else 1,
                -_requirement_match_score(data, record, "attraction" if kind == "attraction" else "restaurant"),
                _candidate_price(record),
                _candidate_name(record),
            ),
        )
        if target_name:
            exact = [record for record in ranked if _matches_name(record, target_name)]
            if exact:
                ranked = exact + [record for record in ranked if record not in exact]
        result = ranked[: self.candidates_per_slot]
        self._slot_options_cache[cache_key] = list(result)
        return result

    def _rank_hotels(self, data: _CandidateData) -> List[Mapping[str, Any]]:
        return sorted(
            data.hotels,
            key=lambda record: (
                -_requirement_match_score(data, record, "hotel"),
                _candidate_price(record) * _hotel_rooms(record, data.people) * data.nights,
                _candidate_name(record),
            ),
        )

    def _route(self, data: _CandidateData, start: Any, end: Any, start_time: str, modes: Sequence[str]) -> _Route:
        if self._timed_out():
            return _Route(feasible=False)
        start_text = str(start or "").strip()
        end_text = str(end or "").strip()
        if not start_text or not end_text or _norm_name(start_text) == _norm_name(end_text):
            return _Route()
        bucketed_start_time = _bucket_time(start_time)
        key = (str(getattr(data.task, "target_city", "")), start_text, end_text, bucketed_start_time, tuple(modes), data.people)
        if key in self._route_cache:
            return self._route_cache[key]
        if self._route_call_count >= self._route_call_limit:
            self._stopped_reason = "route_call_limit"
            return _Route(feasible=False)
        best: Optional[_Route] = None
        for mode in modes:
            if self._timed_out():
                return _Route(feasible=False)
            try:
                self._route_call_count += 1
                raw = data.env_adapter.goto(data.task.target_city, start_text, end_text, bucketed_start_time, mode)
            except Exception:
                raw = []
            route = canonicalize_transport_route(raw, data.people)
            if not route:
                continue
            if _unrealistic_walk(route, mode):
                continue
            cost = sum(_safe_float(item.get("cost"), 0.0) or 0.0 for item in route)
            minutes = max(0, parse_time(route[-1].get("end_time")) - parse_time(route[0].get("start_time")))
            distance = sum(_safe_float(item.get("distance"), 0.0) or 0.0 for item in route)
            candidate = _Route(cost=cost, minutes=minutes, distance=distance, mode=mode)
            if best is None or (candidate.cost, candidate.minutes) < (best.cost, best.minutes):
                best = candidate
            if not _has_innercity_budget(data.constraints):
                break
        if best is None:
            best = _Route(feasible=False)
        self._route_cache[key] = best
        return best

    def _slot_feasible(self, candidate: Mapping[str, Any], slot: Mapping[str, Any]) -> bool:
        key = (
            id(candidate),
            str(slot.get("kind") or ""),
            str(slot.get("start") or ""),
            str(slot.get("end") or ""),
            str(slot.get("meal") or ""),
            str(slot.get("target_name") or slot.get("name") or ""),
        )
        if key not in self._slot_feasible_cache:
            self._slot_feasible_cache[key] = bool(_candidate_slot_feasible(candidate, slot))
        return self._slot_feasible_cache[key]

    def _reset_runtime(self, deadline: Optional[float]) -> None:
        self._started_at = time.time()
        self._deadline = self._started_at + self.time_limit
        if deadline is not None:
            try:
                self._deadline = min(self._deadline, float(deadline))
            except (TypeError, ValueError):
                pass
        self._route_call_count = 0
        self._stopped_reason = ""
        self._slot_feasible_cache.clear()
        self._slot_options_cache.clear()

    def _timed_out(self) -> bool:
        if time.time() >= self._deadline:
            if not self._stopped_reason:
                self._stopped_reason = "time_limit"
            return True
        return False

    def diagnostics(self) -> Dict[str, Any]:
        return {
            "time_limit": self.time_limit,
            "time_left": max(0.0, self._deadline - time.time()),
            "route_call_count": self._route_call_count,
            "route_call_limit": self._route_call_limit,
            "route_cache_size": len(self._route_cache),
            "slot_feasible_cache_size": len(self._slot_feasible_cache),
            "slot_options_cache_size": len(self._slot_options_cache),
            "stopped_reason": self._stopped_reason,
        }

    def _allowed_modes(self, data: _CandidateData) -> List[str]:
        allowed = {"taxi", "metro", "walk"}
        required = set()
        for constraint in data.constraints:
            if getattr(constraint, "kind", "") != ConstraintKind.INNERCITY_MODE.value:
                continue
            values = {_innercity_mode(value) for value in _flatten(getattr(constraint, "value", None))}
            if getattr(constraint, "operator", "") == Operator.FORBID_ANY.value:
                allowed -= values
            else:
                required |= values
        if required:
            allowed &= required
        base = ("metro", "walk", "taxi") if _has_innercity_budget(data.constraints) else ("taxi", "metro", "walk")
        return [mode for mode in base if mode in allowed] or ["taxi"]

    def _prune_labels(self, labels: Sequence[_Label], data: _CandidateData, profile: Mapping[str, float]) -> List[_Label]:
        if not labels:
            return []
        survivors: List[_Label] = []
        for label in sorted(labels, key=lambda item: self._partial_objective(data, item, profile)):
            if any(_dominates(other, label) for other in survivors):
                continue
            survivors.append(label)
            if len(survivors) >= self.label_limit:
                break
        return survivors

    def _partial_objective(self, data: _CandidateData, label: _Label, profile: Mapping[str, float]) -> float:
        return self._eval_aligned_objective(data, label, profile, required_slack=0.0, budget_slack=0.0)

    def _final_objective(self, data: _CandidateData, label: _Label, outbound: Mapping[str, Any], returned: Mapping[str, Any], hotel: Mapping[str, Any], profile: Mapping[str, float]) -> float:
        required_slack = _required_slack(data, label, hotel)
        budget_slack = _budget_slack(data, label, outbound, returned, hotel)
        return self._eval_aligned_objective(data, label, profile, required_slack=required_slack, budget_slack=budget_slack)

    def _eval_aligned_objective(
        self,
        data: _CandidateData,
        label: _Label,
        profile: Mapping[str, float],
        required_slack: float,
        budget_slack: float,
    ) -> float:
        dav_target, ddr_target = _metric_targets(data.days)
        cost_scale = _objective_cost_scale(data)
        route_loss = _att_route_loss(label.route_minutes, label.route_count)
        return (
            profile["required"] * required_slack
            + profile["budget"] * budget_slack
            + profile["missing"] * label.missing_slots
            + profile["transport"] * route_loss
            + profile["cost"] * ((label.cost_money + label.route_cost) / cost_scale)
            - profile["dav_reward"] * (min(label.selected_attractions, dav_target) / dav_target)
            - profile["ddr_reward"] * (min(label.selected_meals, ddr_target) / ddr_target)
        )

    def _draft(self, data: _CandidateData, label: _Label, outbound: Mapping[str, Any], returned: Mapping[str, Any], hotel: Mapping[str, Any], objective: float, profile_name: str) -> PlanDraft:
        attractions = [item for day in label.attractions_by_day for item in day]
        restaurants = [item for day in label.meal_plan for item in day.values()]
        selected = {
            "outbound_intercity": dict(outbound),
            "return_intercity": dict(returned),
            "hotel": dict(hotel),
            "attraction_plan": label.attractions_by_day,
            "attractions": attractions,
            "meal_plan": label.meal_plan,
            "restaurants": restaurants,
            "template": data.template.get("name", "unknown"),
            "innercity_mode_preference": self._allowed_modes(data),
        }
        return PlanDraft(
            itinerary=[],
            selected=selected,
            score=-float(objective),
            feasible=True,
            notes=list(label.notes),
            metadata={
                "planner": "route_dp",
                "template": data.template.get("name", "unknown"),
                "objective": float(objective),
                "objective_profile": profile_name,
                "selected_attraction_slots": label.selected_attractions,
                "selected_restaurant_slots": label.selected_meals,
                "missing_slots": label.missing_slots,
                "route_cost": label.route_cost,
                "route_minutes": label.route_minutes,
                "route_count": label.route_count,
                "objective_metric_proxy": {
                    "dav": min(1.0, label.selected_attractions / _metric_targets(data.days)[0]),
                    "ddr": min(1.0, label.selected_meals / _metric_targets(data.days)[1]),
                    "att_route_loss": _att_route_loss(label.route_minutes, label.route_count),
                    "cost_scale": _objective_cost_scale(data),
                },
            },
        )


def _dedupe_drafts(drafts: Sequence[Tuple[float, PlanDraft]], max_solutions: int) -> List[PlanDraft]:
    seen = set()
    result: List[PlanDraft] = []
    for objective, draft in sorted(drafts, key=lambda item: item[0]):
        selected = draft.selected or {}
        key = (
            _candidate_name(selected.get("hotel", {})),
            _candidate_get(selected.get("outbound_intercity", {}), "id", "TrainID", "FlightID"),
            _candidate_get(selected.get("return_intercity", {}), "id", "TrainID", "FlightID"),
            tuple(_candidate_name(item) for item in selected.get("attractions", [])),
            tuple(_candidate_name(item) for item in selected.get("restaurants", [])),
        )
        if key in seen:
            continue
        seen.add(key)
        draft.metadata["ranked_objective"] = float(objective)
        result.append(draft)
        if len(result) >= max_solutions:
            break
    return result


def _required_slack(data: _CandidateData, label: _Label, hotel: Mapping[str, Any]) -> float:
    slack = 0.0
    selected_attractions = [item for day in label.attractions_by_day for item in day]
    selected_restaurants = [item for day in label.meal_plan for item in day.values()]
    for kind, operator, values in data.required:
        if kind in {ConstraintKind.HOTEL_NAME.value, ConstraintKind.HOTEL_FEATURE.value, ConstraintKind.ROOM_TYPE.value, ConstraintKind.HOTEL_NEAR_POI.value}:
            matcher = lambda value: _hotel_matches(hotel, [value], _hotel_label(kind))
        elif kind in {ConstraintKind.ATTRACTION_NAME.value, ConstraintKind.ATTRACTION_TYPE.value}:
            matcher = lambda value: any(_activity_candidate_matches(record, [value], _activity_label(kind)) for record in selected_attractions)
        elif kind in {ConstraintKind.RESTAURANT_NAME.value, ConstraintKind.RESTAURANT_CUISINE.value}:
            matcher = lambda value: any(_activity_candidate_matches(record, [value], _activity_label(kind)) for record in selected_restaurants)
        else:
            continue
        if operator == Operator.REQUIRE_ANY.value:
            if not any(matcher(value) for value in values):
                slack += 1.0
        else:
            slack += sum(1.0 for value in values if not matcher(value))
    return slack


def _budget_slack(data: _CandidateData, label: _Label, outbound: Mapping[str, Any], returned: Mapping[str, Any], hotel: Mapping[str, Any]) -> float:
    attraction_cost = sum(data.people * _candidate_price(item) for day in label.attractions_by_day for item in day)
    restaurant_cost = sum(data.people * _candidate_price(item) for day in label.meal_plan for item in day.values())
    intercity_cost = data.intercity_cost(outbound, returned)
    hotel_cost = data.hotel_cost(hotel)
    values = {
        ConstraintKind.BUDGET_INTERCITY.value: intercity_cost,
        ConstraintKind.BUDGET_HOTEL.value: hotel_cost,
        ConstraintKind.BUDGET_ATTRACTION.value: attraction_cost,
        ConstraintKind.BUDGET_RESTAURANT.value: restaurant_cost,
        ConstraintKind.INNERCITY_BUDGET.value: label.route_cost,
        ConstraintKind.BUDGET_TOTAL.value: intercity_cost + hotel_cost + attraction_cost + restaurant_cost + label.route_cost,
    }
    return sum(max(0.0, values.get(kind, 0.0) - limit) for kind, limit in data.budgets.items())


def _att_route_loss(route_minutes: int, route_count: int) -> float:
    if route_count <= 0:
        return 0.0
    average_minutes = float(route_minutes) / max(1, route_count)
    return min(2.0, max(0.0, (average_minutes - 15.0) / 105.0))


def _requirement_match_score(data: _CandidateData, record: Mapping[str, Any], domain: str) -> int:
    score = 0
    for kind, _operator, values in data.required:
        if domain == "hotel" and kind in {ConstraintKind.HOTEL_NAME.value, ConstraintKind.HOTEL_FEATURE.value, ConstraintKind.ROOM_TYPE.value, ConstraintKind.HOTEL_NEAR_POI.value}:
            score += int(_hotel_matches(record, values, _hotel_label(kind)))
        elif domain == "attraction" and kind in {ConstraintKind.ATTRACTION_NAME.value, ConstraintKind.ATTRACTION_TYPE.value}:
            score += int(_activity_candidate_matches(record, values, _activity_label(kind)))
        elif domain == "restaurant" and kind in {ConstraintKind.RESTAURANT_NAME.value, ConstraintKind.RESTAURANT_CUISINE.value}:
            score += int(_activity_candidate_matches(record, values, _activity_label(kind)))
    return score


def _hotel_label(kind: str) -> str:
    return {
        ConstraintKind.HOTEL_NAME.value: "hotel_name",
        ConstraintKind.HOTEL_FEATURE.value: "hotel_feature",
        ConstraintKind.ROOM_TYPE.value: "room_type",
        ConstraintKind.HOTEL_NEAR_POI.value: "hotel_near_poi",
    }.get(kind, "hotel_name")


def _activity_label(kind: str) -> str:
    return {
        ConstraintKind.ATTRACTION_NAME.value: "attraction_name",
        ConstraintKind.ATTRACTION_TYPE.value: "attraction_type",
        ConstraintKind.RESTAURANT_NAME.value: "restaurant_name",
        ConstraintKind.RESTAURANT_CUISINE.value: "restaurant_cuisine",
    }.get(kind, "attraction_name")


def _direction(candidate: Mapping[str, Any]) -> str:
    return normalize_token(_candidate_get(candidate, "direction"))


def _intercity_pair_chronology_ok(outbound: Mapping[str, Any], returned: Mapping[str, Any]) -> bool:
    return bool(outbound and returned)


def _activity_duration(candidate: Mapping[str, Any], kind: str, slot: Mapping[str, Any]) -> int:
    if kind == "restaurant":
        return max(30, parse_time(slot.get("end", "13:00")) - parse_time(slot.get("start", "12:00")))
    value = _safe_float(_candidate_get(candidate, "recommend_min_time", "recommendmintime", "duration"), None)
    if value is None:
        return 90
    minutes = int(round(value * 60)) if value <= 10 else int(round(value))
    return min(180, max(60, minutes))


def _open_min(candidate: Mapping[str, Any]) -> int:
    value = _candidate_get(candidate, "open_time", "opentime")
    return parse_time(value) if value else 0


def _meal_for_time(value: str) -> str:
    minute = parse_time(value)
    if minute < 10 * 60:
        return "breakfast"
    if minute < 16 * 60:
        return "lunch"
    return "dinner"


def _matches_name(record: Mapping[str, Any], target: str) -> bool:
    return _norm_name(_candidate_name(record)) == _norm_name(target)


def _location_name(data: _CandidateData, value: Any) -> str:
    text = _candidate_name(value) if isinstance(value, Mapping) else str(value or "").strip()
    text = str(text or "").strip()
    for city in (getattr(data.task, "target_city", ""), getattr(data.task, "start_city", "")):
        city_text = str(city or "").strip()
        if city_text and text.casefold().startswith((city_text + " ").casefold()):
            return text[len(city_text) :].strip()
    return text


def _norm_name(value: Any) -> str:
    return "".join(ch for ch in str(value or "").casefold() if ch.isalnum())


def _innercity_mode(value: Any) -> str:
    token = normalize_token(value)
    return {"subway": "metro", "cab": "taxi", "walking": "walk"}.get(token, token)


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


def _has_innercity_budget(constraints: Sequence[ConstraintIR]) -> bool:
    return any(getattr(constraint, "kind", "") == ConstraintKind.INNERCITY_BUDGET.value and getattr(constraint, "operator", "") == Operator.LEQ.value for constraint in constraints)


def _unrealistic_walk(route: Sequence[Mapping[str, Any]], requested_mode: str) -> bool:
    if requested_mode != "walk":
        return False
    return any(
        str(segment.get("mode") or segment.get("type") or "").casefold() == "walk"
        and (_safe_float(segment.get("distance"), 0.0) or 0.0) > 1.5
        for segment in route
        if isinstance(segment, Mapping)
    )


def _bucket_time(value: Any, minutes: int = 30) -> str:
    step = max(1, int(minutes or 30))
    minute = parse_time(value)
    return format_time((minute // step) * step)


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None:
        return int(default)
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _dominates(left: _Label, right: _Label) -> bool:
    if left.position != right.position or left.day_index != right.day_index:
        return False
    if not left.attraction_keys.issuperset(right.attraction_keys):
        return False
    if not left.restaurant_keys.issuperset(right.restaurant_keys):
        return False
    return (
        left.time_min <= right.time_min
        and left.cost_money <= right.cost_money
        and left.route_cost <= right.route_cost
        and left.missing_slots <= right.missing_slots
        and left.route_minutes <= right.route_minutes
    )


__all__ = ["RouteDpPlanner"]
