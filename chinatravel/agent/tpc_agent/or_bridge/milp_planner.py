"""Optional compact MILP planner for OR-bridge candidate selection."""

from __future__ import annotations

import itertools
import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

try:
    import gurobipy as gp  # type: ignore[import-not-found]

    HAS_GUROBI = True
except Exception:  # pragma: no cover - depends on optional local install.
    gp = None  # type: ignore[assignment]
    HAS_GUROBI = False

from .ir import CandidatePool, ConstraintIR, ConstraintKind, Operator, PlanDraft, TaskIR
from .plan_builder import build_plan_draft, parse_time
from .utils import clean_text, normalize_token


class MilpPlanner:
    """Solve compact slot-based selection over a fixed template portfolio."""

    def __init__(self, time_limit: int = 30, mip_gap: float = 0.05, threads: int = 1):
        self.time_limit = time_limit
        self.mip_gap = mip_gap
        self.threads = threads

    def solve(
        self,
        task_ir: TaskIR,
        candidate_pool: CandidatePool,
        template_set: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> Optional[PlanDraft]:
        if not HAS_GUROBI or gp is None:
            return None

        templates = list(template_set or generate_template_set(task_ir))
        if not templates:
            return None

        best: Optional[PlanDraft] = None
        best_objective = math.inf
        branches = _or_branches(task_ir)

        for branch_index, branch_constraints in enumerate(branches):
            constraints = _constraints_for_branch(task_ir, branch_constraints)
            for template in templates:
                draft, objective = self._solve_one(task_ir, candidate_pool, template, constraints)
                if draft is None:
                    continue
                draft.metadata["or_branch_index"] = branch_index
                draft.metadata["or_branch_constraints"] = [
                    constraint.to_dict() for constraint in branch_constraints
                ]
                if objective < best_objective:
                    best = draft
                    best_objective = objective

        return best

    def _solve_one(
        self,
        task: TaskIR,
        pool: CandidatePool,
        template: Mapping[str, Any],
        constraints: Sequence[ConstraintIR],
    ) -> Tuple[Optional[PlanDraft], float]:
        data = _ModelData(task, pool, template, constraints)
        if not data.outbounds or not data.returns or not data.hotels:
            return None, math.inf

        model = gp.Model("tpc_or_bridge")
        model.Params.OutputFlag = 0
        model.Params.TimeLimit = float(self.time_limit)
        model.Params.MIPGap = float(self.mip_gap)
        model.Params.Threads = int(self.threads)

        u = model.addVars(len(data.outbounds), vtype=gp.GRB.BINARY, name="u")
        v = model.addVars(len(data.returns), vtype=gp.GRB.BINARY, name="v")
        z = model.addVars(len(data.hotels), vtype=gp.GRB.BINARY, name="z")

        x: Dict[Tuple[int, int], Any] = {}
        for slot_index, slot in enumerate(data.attraction_slots):
            for candidate_index, candidate in enumerate(data.attractions):
                if _candidate_slot_feasible(candidate, slot):
                    x[(candidate_index, slot_index)] = model.addVar(
                        vtype=gp.GRB.BINARY,
                        name="x_{}_{}".format(candidate_index, slot_index),
                    )

        y: Dict[Tuple[int, int], Any] = {}
        for slot_index, slot in enumerate(data.restaurant_slots):
            for candidate_index, candidate in enumerate(data.restaurants):
                if _candidate_slot_feasible(candidate, slot):
                    y[(candidate_index, slot_index)] = model.addVar(
                        vtype=gp.GRB.BINARY,
                        name="y_{}_{}".format(candidate_index, slot_index),
                    )

        slacks: List[Any] = []
        required_slacks: List[Any] = []
        meal_miss: List[Any] = []

        model.addConstr(_qsum(u[i] for i in range(len(data.outbounds))) == 1, "one_outbound")
        model.addConstr(_qsum(v[i] for i in range(len(data.returns))) == 1, "one_return")
        model.addConstr(_qsum(z[i] for i in range(len(data.hotels))) == 1, "one_hotel")

        for slot_index in range(len(data.attraction_slots)):
            model.addConstr(
                _qsum(var for (candidate_index, s_idx), var in x.items() if s_idx == slot_index) <= 1,
                "attraction_slot_{}".format(slot_index),
            )
        for candidate_index in range(len(data.attractions)):
            model.addConstr(
                _qsum(var for (a_idx, slot_index), var in x.items() if a_idx == candidate_index) <= 1,
                "attraction_unique_{}".format(candidate_index),
            )

        for slot_index in range(len(data.restaurant_slots)):
            slot_vars = [var for (candidate_index, s_idx), var in y.items() if s_idx == slot_index]
            miss = model.addVar(vtype=gp.GRB.BINARY, name="meal_miss_{}".format(slot_index))
            meal_miss.append(miss)
            if slot_vars:
                model.addConstr(_qsum(slot_vars) + miss == 1, "restaurant_slot_{}".format(slot_index))
            else:
                model.addConstr(miss == 1, "restaurant_slot_missing_{}".format(slot_index))
        for candidate_index in range(len(data.restaurants)):
            model.addConstr(
                _qsum(var for (r_idx, slot_index), var in y.items() if r_idx == candidate_index) <= 1,
                "restaurant_unique_{}".format(candidate_index),
            )

        self._add_budget_constraints(model, data, u, v, z, x, y, slacks)
        self._add_required_constraints(model, data, z, x, y, required_slacks)

        hard_slack_expr = _qsum(slacks)
        required_slack_expr = _qsum(required_slacks)
        selected_attractions = _qsum(x.values())
        selected_meals = _qsum(y.values())
        cost_expr = data.intercity_cost_expr(u, v) + data.hotel_cost_expr(z) + data.attraction_cost_expr(x) + data.restaurant_cost_expr(y)
        transport_expr = 12.0 * selected_attractions + 8.0 * selected_meals

        objective = (
            1_000_000.0 * hard_slack_expr
            + 100_000.0 * required_slack_expr
            + 25_000.0 * _qsum(meal_miss)
            - 500.0 * selected_attractions
            - 250.0 * selected_meals
            + transport_expr
            + cost_expr
        )
        model.setObjective(objective, gp.GRB.MINIMIZE)
        model.optimize()

        if model.SolCount < 1:
            return None, math.inf

        selected = data.to_selected(
            u_values=[u[i].X for i in range(len(data.outbounds))],
            v_values=[v[i].X for i in range(len(data.returns))],
            z_values=[z[i].X for i in range(len(data.hotels))],
            x_values={key: var.X for key, var in x.items()},
            y_values={key: var.X for key, var in y.items()},
        )
        draft = build_plan_draft(task, selected)
        draft.metadata.update(
            {
                "planner": "milp",
                "template": template.get("name", "unknown"),
                "objective": float(model.ObjVal),
                "status": int(model.Status),
                "selected_attraction_slots": len(selected.get("attractions", [])),
                "selected_restaurant_slots": len(selected.get("restaurants", [])),
            }
        )
        draft.score = -float(model.ObjVal)
        return draft, float(model.ObjVal)

    def _add_budget_constraints(
        self,
        model: Any,
        data: "_ModelData",
        u: Any,
        v: Any,
        z: Any,
        x: Mapping[Tuple[int, int], Any],
        y: Mapping[Tuple[int, int], Any],
        slacks: List[Any],
    ) -> None:
        budget_exprs = {
            ConstraintKind.BUDGET_INTERCITY.value: data.intercity_cost_expr(u, v),
            ConstraintKind.BUDGET_HOTEL.value: data.hotel_cost_expr(z),
            ConstraintKind.BUDGET_ATTRACTION.value: data.attraction_cost_expr(x),
            ConstraintKind.BUDGET_RESTAURANT.value: data.restaurant_cost_expr(y),
            ConstraintKind.INNERCITY_BUDGET.value: 20.0 * (_qsum(x.values()) + _qsum(y.values())),
        }
        budget_exprs[ConstraintKind.BUDGET_TOTAL.value] = (
            budget_exprs[ConstraintKind.BUDGET_INTERCITY.value]
            + budget_exprs[ConstraintKind.BUDGET_HOTEL.value]
            + budget_exprs[ConstraintKind.BUDGET_ATTRACTION.value]
            + budget_exprs[ConstraintKind.BUDGET_RESTAURANT.value]
            + budget_exprs[ConstraintKind.INNERCITY_BUDGET.value]
        )

        for kind, budget in data.budgets.items():
            if kind not in budget_exprs:
                continue
            slack = model.addVar(lb=0.0, vtype=gp.GRB.CONTINUOUS, name="slack_budget_{}".format(kind))
            slacks.append(slack)
            model.addConstr(budget_exprs[kind] <= float(budget) + slack, "budget_{}".format(kind))

    def _add_required_constraints(
        self,
        model: Any,
        data: "_ModelData",
        z: Any,
        x: Mapping[Tuple[int, int], Any],
        y: Mapping[Tuple[int, int], Any],
        required_slacks: List[Any],
    ) -> None:
        for kind, operator, values in data.required_constraints:
            if kind == ConstraintKind.HOTEL_NAME.value:
                self._add_hotel_requirement(model, data, z, values, operator, required_slacks, "hotel_name")
            elif kind == ConstraintKind.HOTEL_FEATURE.value:
                self._add_hotel_requirement(model, data, z, values, operator, required_slacks, "hotel_feature")
            elif kind == ConstraintKind.ROOM_TYPE.value:
                self._add_hotel_requirement(model, data, z, values, Operator.REQUIRE_ALL.value, required_slacks, "room_type")
            elif kind == ConstraintKind.HOTEL_NEAR_POI.value:
                self._add_hotel_requirement(model, data, z, values, Operator.REQUIRE_ALL.value, required_slacks, "hotel_near_poi")
            elif kind == ConstraintKind.ATTRACTION_NAME.value:
                self._add_slot_requirement(model, data, x, values, operator, required_slacks, "attraction_name", data.attractions)
            elif kind == ConstraintKind.ATTRACTION_TYPE.value:
                self._add_slot_requirement(model, data, x, values, operator, required_slacks, "attraction_type", data.attractions)
            elif kind == ConstraintKind.RESTAURANT_NAME.value:
                self._add_slot_requirement(model, data, y, values, operator, required_slacks, "restaurant_name", data.restaurants)
            elif kind == ConstraintKind.RESTAURANT_CUISINE.value:
                self._add_slot_requirement(model, data, y, values, operator, required_slacks, "restaurant_cuisine", data.restaurants)

    def _add_hotel_requirement(
        self,
        model: Any,
        data: "_ModelData",
        z: Any,
        values: Sequence[Any],
        operator: str,
        required_slacks: List[Any],
        label: str,
    ) -> None:
        targets = list(values)
        if operator == Operator.REQUIRE_ANY.value:
            slack = model.addVar(lb=0.0, vtype=gp.GRB.CONTINUOUS, name="req_{}".format(label))
            required_slacks.append(slack)
            model.addConstr(
                _qsum(z[i] for i, candidate in enumerate(data.hotels) if _hotel_matches(candidate, targets, label)) + slack >= 1,
                "req_{}".format(label),
            )
            return

        for index, target in enumerate(targets):
            slack = model.addVar(lb=0.0, vtype=gp.GRB.CONTINUOUS, name="req_{}_{}".format(label, index))
            required_slacks.append(slack)
            model.addConstr(
                _qsum(z[i] for i, candidate in enumerate(data.hotels) if _hotel_matches(candidate, [target], label)) + slack >= 1,
                "req_{}_{}".format(label, index),
            )

    def _add_slot_requirement(
        self,
        model: Any,
        data: "_ModelData",
        variables: Mapping[Tuple[int, int], Any],
        values: Sequence[Any],
        operator: str,
        required_slacks: List[Any],
        label: str,
        candidates: Sequence[Mapping[str, Any]],
    ) -> None:
        if operator == Operator.REQUIRE_ANY.value:
            slack = model.addVar(lb=0.0, vtype=gp.GRB.CONTINUOUS, name="req_{}".format(label))
            required_slacks.append(slack)
            model.addConstr(
                _qsum(
                    var
                    for (candidate_index, slot_index), var in variables.items()
                    if _activity_candidate_matches(candidates[candidate_index], values, label)
                )
                + slack
                >= 1,
                "req_{}".format(label),
            )
            return

        for index, target in enumerate(values):
            slack = model.addVar(lb=0.0, vtype=gp.GRB.CONTINUOUS, name="req_{}_{}".format(label, index))
            required_slacks.append(slack)
            model.addConstr(
                _qsum(
                    var
                    for (candidate_index, slot_index), var in variables.items()
                    if _activity_candidate_matches(candidates[candidate_index], [target], label)
                )
                + slack
                >= 1,
                "req_{}_{}".format(label, index),
            )

    def plan(self, task: TaskIR, pool: CandidatePool) -> Optional[PlanDraft]:
        return self.solve(task, pool, None)


class _ModelData:
    def __init__(
        self,
        task: TaskIR,
        pool: CandidatePool,
        template: Mapping[str, Any],
        constraints: Sequence[ConstraintIR],
    ):
        self.task = task
        self.people = max(1, int(task.people_number or 1))
        self.days = max(1, int(task.days or 1))
        self.nights = max(0, self.days - 1)
        self.template = template
        self.constraints = list(constraints)
        self.attraction_slots = [slot for slot in template.get("slots", []) if slot.get("kind") == "attraction"]
        self.restaurant_slots = [slot for slot in template.get("slots", []) if slot.get("kind") == "restaurant"]

        self.outbounds = _cap(
            [
                record
                for record in pool.intercity_options
                if _direction(record) in {"outbound", ""}
                and _intercity_allowed(record, "outbound", self.constraints)
            ],
            10,
            _candidate_price,
        )
        self.returns = _cap(
            [
                record
                for record in pool.intercity_options
                if _direction(record) in {"return", ""}
                and _intercity_allowed(record, "return", self.constraints)
            ],
            10,
            _candidate_price,
        )
        self.hotels = _cap(
            [record for record in pool.hotel_options if not _candidate_forbidden(record, self.constraints, "hotel")],
            30,
            _candidate_price,
        )
        self.attractions = _cap(
            [
                record
                for record in pool.attraction_options
                if not _candidate_forbidden(record, self.constraints, "attraction")
            ],
            45,
            _candidate_price,
        )
        self.restaurants = _cap(
            [
                record
                for record in pool.restaurant_options
                if not _candidate_forbidden(record, self.constraints, "restaurant")
            ],
            55,
            _candidate_price,
        )
        self.budgets = _budget_limits(self.constraints)
        self.required_constraints = _required_constraints(self.constraints)

    def intercity_cost_expr(self, u: Any, v: Any) -> Any:
        return self.people * (
            _qsum(_candidate_price(candidate) * u[i] for i, candidate in enumerate(self.outbounds))
            + _qsum(_candidate_price(candidate) * v[i] for i, candidate in enumerate(self.returns))
        )

    def hotel_cost_expr(self, z: Any) -> Any:
        return _qsum(
            _candidate_price(candidate) * _hotel_rooms(candidate, self.people) * self.nights * z[i]
            for i, candidate in enumerate(self.hotels)
        )

    def attraction_cost_expr(self, x: Mapping[Tuple[int, int], Any]) -> Any:
        return self.people * _qsum(
            _candidate_price(self.attractions[candidate_index]) * var
            for (candidate_index, slot_index), var in x.items()
        )

    def restaurant_cost_expr(self, y: Mapping[Tuple[int, int], Any]) -> Any:
        return self.people * _qsum(
            _candidate_price(self.restaurants[candidate_index]) * var
            for (candidate_index, slot_index), var in y.items()
        )

    def to_selected(
        self,
        u_values: Sequence[float],
        v_values: Sequence[float],
        z_values: Sequence[float],
        x_values: Mapping[Tuple[int, int], float],
        y_values: Mapping[Tuple[int, int], float],
    ) -> Dict[str, Any]:
        selected: Dict[str, Any] = {
            "outbound_intercity": dict(self.outbounds[_argmax(u_values)]),
            "return_intercity": dict(self.returns[_argmax(v_values)]),
            "hotel": dict(self.hotels[_argmax(z_values)]),
            "template": self.template.get("name", "unknown"),
        }

        attraction_by_day: List[List[Dict[str, Any]]] = [[] for _ in range(self.days)]
        for (candidate_index, slot_index), value in sorted(
            x_values.items(),
            key=lambda item: _slot_order(self.attraction_slots[item[0][1]]),
        ):
            if value < 0.5:
                continue
            slot = self.attraction_slots[slot_index]
            candidate = dict(self.attractions[candidate_index])
            candidate["slot_start"] = slot.get("start")
            candidate["slot_end"] = slot.get("end")
            day_index = min(max(1, int(slot.get("day", 1))), self.days) - 1
            attraction_by_day[day_index].append(candidate)

        meal_plan: List[Dict[str, Dict[str, Any]]] = [{} for _ in range(self.days)]
        restaurants: List[Dict[str, Any]] = []
        for (candidate_index, slot_index), value in sorted(
            y_values.items(),
            key=lambda item: _slot_order(self.restaurant_slots[item[0][1]]),
        ):
            if value < 0.5:
                continue
            slot = self.restaurant_slots[slot_index]
            candidate = dict(self.restaurants[candidate_index])
            day_index = min(max(1, int(slot.get("day", 1))), self.days) - 1
            meal = slot.get("meal", "lunch")
            meal_plan[day_index][meal] = candidate
            restaurants.append(candidate)

        selected["attraction_plan"] = attraction_by_day
        selected["attractions"] = _interleave_days(attraction_by_day)
        selected["meal_plan"] = meal_plan
        selected["restaurants"] = restaurants
        selected["innercity_mode_preference"] = _innercity_mode_preference(self.constraints)
        return selected


def generate_template_set(task: TaskIR) -> List[Dict[str, Any]]:
    days = max(1, int(task.days or 1))
    return [
        _template_sparse_budget(days),
        _template_normal(days),
        _template_high_dav(days),
        _template_late_arrival(days),
        _template_early_return(days),
    ]


def _template_sparse_budget(days: int) -> Dict[str, Any]:
    slots = []
    for day in range(1, days + 1):
        slots.append(_slot(day, "restaurant", "lunch", "12:00", "13:00"))
        slots.append(_slot(day, "attraction", "", "14:00", "16:00"))
        if day < days:
            slots.append(_slot(day, "restaurant", "dinner", "18:00", "19:30"))
    return {"name": "sparse_budget", "slots": slots}


def _template_normal(days: int) -> Dict[str, Any]:
    slots = []
    for day in range(1, days + 1):
        slots.append(_slot(day, "attraction", "", "09:30", "11:30"))
        slots.append(_slot(day, "restaurant", "lunch", "12:00", "13:00"))
        slots.append(_slot(day, "attraction", "", "14:00", "16:30"))
        slots.append(_slot(day, "restaurant", "dinner", "18:00", "19:30"))
    return {"name": "normal", "slots": slots}


def _template_high_dav(days: int) -> Dict[str, Any]:
    slots = []
    for day in range(1, days + 1):
        slots.append(_slot(day, "restaurant", "breakfast", "07:30", "08:30"))
        slots.append(_slot(day, "attraction", "", "09:00", "10:30"))
        slots.append(_slot(day, "restaurant", "lunch", "12:00", "13:00"))
        slots.append(_slot(day, "attraction", "", "13:30", "15:00"))
        slots.append(_slot(day, "attraction", "", "15:30", "17:30"))
        slots.append(_slot(day, "restaurant", "dinner", "18:00", "19:30"))
    return {"name": "high_DAV", "slots": slots}


def _template_late_arrival(days: int) -> Dict[str, Any]:
    slots = []
    for day in range(1, days + 1):
        if day == 1:
            slots.append(_slot(day, "attraction", "", "15:00", "17:00"))
            slots.append(_slot(day, "restaurant", "dinner", "18:00", "19:30"))
        else:
            slots.append(_slot(day, "attraction", "", "09:30", "11:30"))
            slots.append(_slot(day, "restaurant", "lunch", "12:00", "13:00"))
            slots.append(_slot(day, "attraction", "", "14:00", "16:30"))
            slots.append(_slot(day, "restaurant", "dinner", "18:00", "19:30"))
    return {"name": "late_arrival", "slots": slots}


def _template_early_return(days: int) -> Dict[str, Any]:
    slots = []
    for day in range(1, days + 1):
        slots.append(_slot(day, "attraction", "", "09:30", "11:30"))
        slots.append(_slot(day, "restaurant", "lunch", "12:00", "13:00"))
        if day < days:
            slots.append(_slot(day, "attraction", "", "14:00", "16:30"))
            slots.append(_slot(day, "restaurant", "dinner", "18:00", "19:30"))
    return {"name": "early_return", "slots": slots}


def _slot(day: int, kind: str, meal: str, start: str, end: str) -> Dict[str, Any]:
    return {
        "id": "{}_{}_{}_{}".format(kind, meal or "visit", day, start.replace(":", "")),
        "day": day,
        "kind": kind,
        "meal": meal,
        "start": start,
        "end": end,
    }


def _or_branches(task: TaskIR) -> List[List[ConstraintIR]]:
    if not task.or_groups:
        return [[]]
    group_options = [group.constraints or [] for group in task.or_groups if group.constraints]
    if not group_options:
        return [[]]
    branches = []
    for combo in itertools.product(*group_options):
        branches.append(list(combo))
        if len(branches) >= 12:
            break
    return branches or [[]]


def _constraints_for_branch(task: TaskIR, branch: Sequence[ConstraintIR]) -> List[ConstraintIR]:
    if not task.or_groups:
        return list(task.constraints)
    or_ids = {
        constraint.metadata.get("or_group_id")
        for group in task.or_groups
        for constraint in group.constraints
        if constraint.metadata.get("or_group_id")
    }
    result = [
        constraint
        for constraint in task.constraints
        if not constraint.metadata.get("or_group_id") or constraint.metadata.get("or_group_id") not in or_ids
    ]
    result.extend(branch)
    return result


def _budget_limits(constraints: Sequence[ConstraintIR]) -> Dict[str, float]:
    result: Dict[str, float] = {}
    for constraint in constraints:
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
        value = _safe_float(constraint.value, None)
        if value is not None:
            result[constraint.kind] = value if constraint.kind not in result else min(result[constraint.kind], value)
    return result


def _required_constraints(constraints: Sequence[ConstraintIR]) -> List[Tuple[str, str, List[Any]]]:
    result = []
    for constraint in constraints:
        if constraint.operator == Operator.FORBID_ANY.value:
            continue
        if constraint.kind not in {
            ConstraintKind.HOTEL_NAME.value,
            ConstraintKind.HOTEL_FEATURE.value,
            ConstraintKind.HOTEL_NEAR_POI.value,
            ConstraintKind.ROOM_TYPE.value,
            ConstraintKind.ATTRACTION_NAME.value,
            ConstraintKind.ATTRACTION_TYPE.value,
            ConstraintKind.RESTAURANT_NAME.value,
            ConstraintKind.RESTAURANT_CUISINE.value,
        }:
            continue
        result.append((constraint.kind, constraint.operator, _flatten(constraint.value)))
    return result


def _candidate_forbidden(candidate: Mapping[str, Any], constraints: Sequence[ConstraintIR], domain: str) -> bool:
    for constraint in constraints:
        if constraint.operator != Operator.FORBID_ANY.value:
            continue
        values = _flatten(constraint.value)
        if domain == "hotel":
            if constraint.kind == ConstraintKind.HOTEL_NAME.value and _matches_any(_candidate_name(candidate), values):
                return True
            if constraint.kind == ConstraintKind.HOTEL_FEATURE.value and _matches_any(_candidate_get(candidate, "feature", "featurehoteltype", "featureHotelType"), values):
                return True
        elif domain == "attraction":
            if constraint.kind == ConstraintKind.ATTRACTION_NAME.value and _matches_any(_candidate_name(candidate), values):
                return True
            if constraint.kind == ConstraintKind.ATTRACTION_TYPE.value and _matches_any(_candidate_get(candidate, "type", "attraction_type", "category"), values):
                return True
        elif domain == "restaurant":
            if constraint.kind == ConstraintKind.RESTAURANT_NAME.value and _matches_any(_candidate_name(candidate), values):
                return True
            if constraint.kind == ConstraintKind.RESTAURANT_CUISINE.value and _matches_any(_candidate_get(candidate, "cuisine", "type", "restaurant_type"), values):
                return True
    return False


def _intercity_allowed(candidate: Mapping[str, Any], direction: str, constraints: Sequence[ConstraintIR]) -> bool:
    mode = _intercity_mode(candidate)
    for constraint in constraints:
        if constraint.kind != ConstraintKind.INTERCITY_MODE.value:
            continue
        values = _flatten(constraint.value)
        modes = set()
        for value in values:
            if isinstance(value, Mapping):
                if value.get(direction):
                    modes.add(_normalize_intercity_mode(value.get(direction)))
                if value.get("any"):
                    modes.add(_normalize_intercity_mode(value.get("any")))
            else:
                modes.add(_normalize_intercity_mode(value))
        if constraint.operator == Operator.FORBID_ANY.value and mode in modes:
            return False
        if constraint.operator != Operator.FORBID_ANY.value and modes and mode not in modes:
            return False
    return True


def _hotel_matches(candidate: Mapping[str, Any], values: Sequence[Any], label: str) -> bool:
    if label == "hotel_name":
        return _matches_any(_candidate_name(candidate), values)
    if label == "hotel_feature":
        return _matches_any(_candidate_get(candidate, "feature", "featurehoteltype", "featureHotelType"), values)
    if label == "room_type":
        return _room_type(candidate) in {_room_type_value(value) for value in values}
    if label == "hotel_near_poi":
        tags = {normalize_token(tag) for tag in _flatten(candidate.get("tags"))}
        if "near_required_poi" in tags:
            return True
        for value in values:
            if isinstance(value, Mapping):
                threshold = _safe_float(value.get("distance"), None)
                distance = _safe_float(candidate.get("distance_to_poi"), None)
                if threshold is not None and distance is not None and distance <= threshold:
                    return True
    return False


def _activity_candidate_matches(candidate: Mapping[str, Any], values: Sequence[Any], label: str) -> bool:
    if label == "attraction_name":
        return _matches_any(_candidate_name(candidate), values)
    if label == "attraction_type":
        if any(normalize_token(value) == "free" for value in values if not isinstance(value, Mapping)):
            return _candidate_price(candidate) <= 0
        return _matches_any(_candidate_get(candidate, "type", "attraction_type", "category"), values)
    if label == "restaurant_name":
        return _matches_any(_candidate_name(candidate), values)
    if label == "restaurant_cuisine":
        return _matches_any(_candidate_get(candidate, "cuisine", "type", "restaurant_type"), values)
    return False


def _candidate_slot_feasible(candidate: Mapping[str, Any], slot: Mapping[str, Any]) -> bool:
    open_time = _clock(_candidate_get(candidate, "open_time", "opentime"), "")
    end_time = _clock(_candidate_get(candidate, "end_time", "endtime", "close_time"), "")
    if not open_time or not end_time:
        return True
    start = _clock(slot.get("start"), "00:00")
    end = _clock(slot.get("end"), start)
    return _time_in_window(start, open_time, end_time) and _time_in_window(end, open_time, end_time)


def _time_in_window(value: str, start: str, end: str) -> bool:
    value_m = parse_time(value)
    start_m = parse_time(start)
    end_m = parse_time(end)
    if start_m <= end_m:
        return start_m <= value_m <= end_m
    return value_m >= start_m or value_m <= end_m


def _innercity_mode_preference(constraints: Sequence[ConstraintIR]) -> List[str]:
    allowed = {"taxi", "metro", "walk"}
    required = set()
    for constraint in constraints:
        if constraint.kind != ConstraintKind.INNERCITY_MODE.value:
            continue
        values = {_innercity_mode(value) for value in _flatten(constraint.value)}
        if constraint.operator == Operator.FORBID_ANY.value:
            allowed -= values
        else:
            required |= values
    if required:
        allowed &= required
    return [mode for mode in ("taxi", "metro", "walk") if mode in allowed]


def _interleave_days(items_by_day: Sequence[Sequence[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    result = []
    max_len = max((len(items) for items in items_by_day), default=0)
    for offset in range(max_len):
        for day_items in items_by_day:
            if offset < len(day_items):
                result.append(day_items[offset])
    return result


def _qsum(values: Iterable[Any]) -> Any:
    items = list(values)
    if gp is None:
        return sum(items)
    return gp.quicksum(items) if items else 0.0


def _cap(records: Sequence[Mapping[str, Any]], limit: int, key: Any) -> List[Dict[str, Any]]:
    priority = []
    regular = []
    for record in records:
        tags = {normalize_token(tag) for tag in _flatten(record.get("tags"))}
        if any(tag.startswith("mandatory") or tag.startswith("required") or tag.startswith("near_required") for tag in tags):
            priority.append(record)
        else:
            regular.append(record)
    combined = list(priority) + sorted(regular, key=key)
    return [dict(record) for record in _dedupe_records(combined)[:limit]]


def _dedupe_records(records: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    seen = set()
    result = []
    for record in records:
        key = (
            normalize_token(_candidate_get(record, "id", "TrainID", "FlightID")),
            normalize_token(_candidate_name(record)),
            normalize_token(_candidate_get(record, "begin_time", "BeginTime")),
        )
        if key in seen:
            continue
        seen.add(key)
        result.append(record)
    return result


def _slot_order(slot: Mapping[str, Any]) -> Tuple[int, int]:
    return (int(slot.get("day", 1)), parse_time(slot.get("start", "00:00")))


def _argmax(values: Sequence[float]) -> int:
    return max(range(len(values)), key=lambda index: values[index])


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
    value = _candidate_get(candidate, "price", "Price", "cost", "Cost", "avg_price")
    return _safe_float(value, 0.0) or 0.0


def _direction(candidate: Mapping[str, Any]) -> str:
    return normalize_token(_candidate_get(candidate, "direction"))


def _intercity_mode(candidate: Mapping[str, Any]) -> str:
    mode = _normalize_intercity_mode(_candidate_get(candidate, "mode", "type"))
    if mode in {"train", "airplane"}:
        return mode
    if _candidate_get(candidate, "FlightID", "flight_id"):
        return "airplane"
    return "train"


def _normalize_intercity_mode(value: Any) -> str:
    token = normalize_token(value)
    if token in {"flight", "flights", "plane", "air", "fly", "flying"}:
        return "airplane"
    if token in {"rail", "railway"}:
        return "train"
    return token


def _innercity_mode(value: Any) -> str:
    token = normalize_token(value)
    if token in {"subway"}:
        return "metro"
    if token in {"cab", "taxis"}:
        return "taxi"
    if token in {"walking"}:
        return "walk"
    return token


def _hotel_rooms(candidate: Mapping[str, Any], people: int) -> int:
    room_type = _room_capacity(candidate)
    return max(1, math.ceil(max(1, people) / max(1, room_type)))


def _room_capacity(candidate: Mapping[str, Any]) -> int:
    room = _room_type(candidate)
    if room == "twin":
        return 2
    if room == "family":
        return 3
    return 1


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


def _safe_float(value: Any, default: Optional[float] = 0.0) -> Optional[float]:
    if value in (None, ""):
        return default
    try:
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


MILPPlanner = MilpPlanner
