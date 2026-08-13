"""Route-arc MILP planner for TPC itinerary reselection.

The legacy compact MILP optimizes slot choices with a coarse transport
surrogate.  This planner builds a small ordered-orienteering MILP: activities
are nodes, feasible inner-city routes are directed arcs, and each day is a
source-to-sink path through time-windowed nodes.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .ir import ConstraintIR, ConstraintKind, Operator, PlanDraft, TaskIR
from .milp_planner import (
    HAS_GUROBI,
    MilpRequest,
    _activity_candidate_matches,
    _budget_limits,
    _candidate_forbidden,
    _candidate_get,
    _candidate_name,
    _candidate_price,
    _candidate_slot_feasible,
    _constraints_for_branch,
    _direction,
    _hotel_matches,
    _hotel_rooms,
    _intercity_allowed,
    _metric_targets,
    _new_quiet_model,
    _objective_cost_scale,
    _objective_profile,
    _objective_profile_names,
    _or_branches,
    _qsum,
    _request_constraints,
    _required_constraints,
    _safe_float,
    _template_portfolio,
)
from .plan_builder import MEAL_BOUNDS, canonicalize_transport_route, format_time, parse_time
from .utils import normalize_token

try:
    import gurobipy as gp  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional solver dependency.
    gp = None  # type: ignore[assignment]


@dataclass(frozen=True)
class _Route:
    cost: float = 0.0
    minutes: int = 0
    distance: float = 0.0
    mode: str = ""
    feasible: bool = True


@dataclass(frozen=True)
class _Node:
    index: int
    day: int
    slot_index: int
    slot_id: str
    kind: str
    meal: str
    record_index: int
    record: Mapping[str, Any]
    name: str
    key: str
    start: int
    end: int
    direct_cost: float


@dataclass(frozen=True)
class _Arc:
    start: Any
    end: Any
    route: _Route


@dataclass
class _RouteMilpData:
    task: TaskIR
    pool: Any
    template: Mapping[str, Any]
    constraints: Sequence[ConstraintIR]
    request: MilpRequest
    env_adapter: Any
    candidates_per_slot: int
    seed_plan: Optional[Mapping[str, Any]] = None

    def __post_init__(self) -> None:
        self.people = max(1, int(getattr(self.task, "people_number", 1) or 1))
        self.days = max(1, int(getattr(self.task, "days", 1) or 1))
        self.nights = max(0, self.days - 1)
        self.slots = sorted(
            list(self.template.get("slots", []) or []),
            key=lambda item: (int(_safe_float(item.get("day"), 1) or 1), parse_time(item.get("start", "00:00"))),
        )
        self.budgets = _budget_limits(self.constraints)
        self.required = _required_constraints(self.constraints)
        self.seed_routes = _seed_route_map(self.seed_plan)
        self.seed_anchor_coords_by_day = _seed_anchor_coords_by_day(self.seed_plan, self.env_adapter, self.task.target_city)

        seed_intercities = _seed_intercity_records(self.seed_plan)
        intercity_records = seed_intercities + _pool_records(self.pool, "intercity_options", "intercities")
        self.outbounds = _rank_records(
            [
                record
                for record in intercity_records
                if _direction(record) in {"outbound", ""}
                and _intercity_allowed(record, "outbound", self.constraints)
            ],
            self,
            "intercity",
            5,
        )
        self.returns = _rank_records(
            [
                record
                for record in intercity_records
                if _direction(record) in {"return", ""}
                and _intercity_allowed(record, "return", self.constraints)
            ],
            self,
            "intercity",
            5,
        )
        seed_hotels = [
            record
            for record in _seed_records(self.seed_plan, {"accommodation"})
            if not _candidate_forbidden(record, self.constraints, "hotel")
        ]
        seed_attractions = [
            record
            for record in _seed_records(self.seed_plan, {"attraction"})
            if not _candidate_forbidden(record, self.constraints, "attraction")
        ]
        seed_restaurants = [
            record
            for record in _seed_records(self.seed_plan, {"breakfast", "lunch", "dinner"})
            if not _candidate_forbidden(record, self.constraints, "restaurant")
        ]

        self.hotels = _rank_records(
            seed_hotels
            + [
                record
                for record in _pool_records(self.pool, "hotel_options", "hotels")
                if not _candidate_forbidden(record, self.constraints, "hotel")
            ],
            self,
            "hotel",
            _env_int("TPC_V2_ROUTE_MILP_HOTEL_LIMIT", 10),
        )
        self.attractions = _rank_records(
            seed_attractions
            + [
                record
                for record in _pool_records(self.pool, "attraction_options", "attractions")
                if not _candidate_forbidden(record, self.constraints, "attraction")
            ],
            self,
            "attraction",
            _env_int("TPC_V2_ROUTE_MILP_ATTRACTION_LIMIT", 36),
        )
        self.restaurants = _rank_records(
            seed_restaurants
            + [
                record
                for record in _pool_records(self.pool, "restaurant_options", "restaurants")
                if not _candidate_forbidden(record, self.constraints, "restaurant")
            ],
            self,
            "restaurant",
            _env_int("TPC_V2_ROUTE_MILP_RESTAURANT_LIMIT", 42),
        )

    def intercity_cost(self, outbound: Mapping[str, Any], returned: Mapping[str, Any]) -> float:
        return self.people * (_candidate_price(outbound) + _candidate_price(returned))

    def hotel_cost(self, hotel: Mapping[str, Any]) -> float:
        return _candidate_price(hotel) * _hotel_rooms(hotel, self.people) * self.nights


class RouteMilpPlanner:
    """Solve a bounded time-windowed route MILP using actual environment routes."""

    def __init__(
        self,
        time_limit: int = 10,
        mip_gap: float = 0.08,
        threads: int = 1,
        candidates_per_slot: int = 4,
    ):
        self.time_limit = max(1, int(time_limit or 10))
        self.mip_gap = float(mip_gap)
        self.threads = int(threads)
        self.candidates_per_slot = max(2, int(candidates_per_slot or 6))
        self._started_at = time.time()
        self._deadline = self._started_at + self.time_limit
        self._route_cache: Dict[Tuple[str, str, str, str, Tuple[str, ...], int], _Route] = {}
        self._route_call_count = 0
        self._route_call_limit = max(20, _env_int("TPC_V2_ROUTE_MILP_ROUTE_CALL_LIMIT", 180))
        self._combo_limit = max(1, _env_int("TPC_V2_ROUTE_MILP_COMBO_LIMIT", 8))
        self._stopped_reason = ""
        self._models_solved = 0
        self._max_seed_route_count = 0
        self._max_node_count = 0
        self._max_arc_count = 0
        self._max_seed_node_count = 0
        self._max_seed_arc_count = 0

    def solve(
        self,
        task_ir: TaskIR,
        candidate_pool: Any,
        template_set: Optional[Sequence[Mapping[str, Any]]] = None,
        request: Optional[Any] = None,
        env_adapter: Any = None,
        seed_plan: Optional[Mapping[str, Any]] = None,
    ) -> Optional[PlanDraft]:
        drafts = self.solve_many(
            task_ir,
            candidate_pool,
            template_set=template_set,
            request=request,
            env_adapter=env_adapter,
            seed_plan=seed_plan,
            max_solutions=1,
        )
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
        seed_plan: Optional[Mapping[str, Any]] = None,
    ) -> List[PlanDraft]:
        if not HAS_GUROBI or gp is None or env_adapter is None:
            return []

        self._reset_runtime(deadline)
        request_obj = MilpRequest.from_any(request)
        templates = _template_portfolio(task_ir, template_set, request_obj)
        request_constraints = _request_constraints(request_obj)
        branches = _or_branches(task_ir)
        drafts: List[Tuple[float, PlanDraft]] = []
        combo_count = 0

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
                    data = _RouteMilpData(
                        task=task_ir,
                        pool=candidate_pool,
                        template=template,
                        constraints=constraints,
                        request=request_obj,
                        env_adapter=env_adapter,
                        candidates_per_slot=self.candidates_per_slot,
                        seed_plan=seed_plan,
                    )
                    if not data.outbounds or not data.returns or not data.hotels or not data.slots:
                        continue
                    self._max_seed_route_count = max(self._max_seed_route_count, len(getattr(data, "seed_routes", {}) or {}))
                    for outbound, returned, hotel in self._combo_candidates(data):
                        if self._timed_out():
                            break
                        combo_count += 1
                        if combo_count > self._combo_limit:
                            self._stopped_reason = "combo_limit"
                            return _dedupe_drafts(drafts, max_solutions=max_solutions)
                        objective, draft = self._solve_combo(
                            data,
                            outbound,
                            returned,
                            hotel,
                            profile,
                            profile_name,
                        )
                        if draft is None:
                            continue
                        draft.metadata["or_branch_index"] = branch_index
                        draft.metadata["or_branch_constraints"] = [
                            constraint.to_dict() if hasattr(constraint, "to_dict") else {}
                            for constraint in branch_constraints
                        ]
                        draft.metadata["portfolio_label"] = profile_name
                        draft.metadata["milp_request"] = request_obj.to_dict()
                        draft.metadata["route_milp_diagnostics"] = self.diagnostics()
                        drafts.append((objective, draft))

        return _dedupe_drafts(drafts, max_solutions=max(1, int(max_solutions or 1)))

    def _combo_candidates(self, data: _RouteMilpData) -> List[Tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]]]:
        pairs = [
            (outbound, returned)
            for outbound in data.outbounds[:6]
            for returned in data.returns[:6]
            if _intercity_pair_ok(data, outbound, returned)
        ]
        pairs = sorted(
            pairs,
            key=lambda pair: (
                -_onsite_minutes(data, pair[0], pair[1]),
                _intercity_seed_penalty(pair[0]) + _intercity_seed_penalty(pair[1]),
                data.intercity_cost(pair[0], pair[1]),
                _candidate_get(pair[0], "id", "TrainID", "FlightID"),
                _candidate_get(pair[1], "id", "TrainID", "FlightID"),
            ),
        )
        hotels = list(data.hotels[:6])
        combos: List[Tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]]] = []
        for hotel_rank in range(len(hotels)):
            for outbound, returned in pairs:
                combos.append((outbound, returned, hotels[hotel_rank]))
        return combos

    def _solve_combo(
        self,
        data: _RouteMilpData,
        outbound: Mapping[str, Any],
        returned: Mapping[str, Any],
        hotel: Mapping[str, Any],
        profile: Mapping[str, float],
        profile_name: str,
    ) -> Tuple[float, Optional[PlanDraft]]:
        nodes = self._build_nodes(data, hotel)
        if not nodes:
            return math.inf, None

        source_arcs, middle_arcs, sink_arcs, empty_arcs = self._build_arcs(data, nodes, outbound, returned, hotel)
        self._max_node_count = max(self._max_node_count, len(nodes))
        self._max_arc_count = max(self._max_arc_count, len(source_arcs) + len(middle_arcs) + len(sink_arcs) + len(empty_arcs))
        seed_node_ids = {node.index for node in nodes if node.record.get("_route_milp_seed")}
        self._max_seed_node_count = max(self._max_seed_node_count, len(seed_node_ids))
        seed_arc_count = sum(1 for (_day, node_id) in source_arcs if node_id in seed_node_ids)
        seed_arc_count += sum(1 for (left, right) in middle_arcs if left in seed_node_ids or right in seed_node_ids)
        seed_arc_count += sum(1 for (node_id, _day) in sink_arcs if node_id in seed_node_ids)
        self._max_seed_arc_count = max(self._max_seed_arc_count, seed_arc_count)
        if time.time() >= self._deadline:
            return math.inf, None

        model = _new_quiet_model("tpc_route_milp")
        model.Params.OutputFlag = 0
        model.Params.TimeLimit = max(1.0, float(self._deadline - time.time()))
        model.Params.MIPGap = float(self.mip_gap)
        model.Params.Threads = int(self.threads)

        x = {node.index: model.addVar(vtype=gp.GRB.BINARY, name="x_{}".format(node.index)) for node in nodes}
        start_vars = {
            key: model.addVar(vtype=gp.GRB.BINARY, name="s_{}_{}".format(key[0], key[1]))
            for key in source_arcs
        }
        middle_vars = {
            key: model.addVar(vtype=gp.GRB.BINARY, name="a_{}_{}".format(key[0], key[1]))
            for key in middle_arcs
        }
        sink_vars = {
            key: model.addVar(vtype=gp.GRB.BINARY, name="t_{}_{}".format(key[0], key[1]))
            for key in sink_arcs
        }
        empty_vars = {
            day: model.addVar(vtype=gp.GRB.BINARY, name="empty_{}".format(day))
            for day in range(1, data.days + 1)
        }
        required_slacks: List[Any] = []
        budget_slacks: List[Any] = []

        nodes_by_day: Dict[int, List[_Node]] = {}
        for node in nodes:
            nodes_by_day.setdefault(node.day, []).append(node)

        for day in range(1, data.days + 1):
            day_nodes = nodes_by_day.get(day, [])
            model.addConstr(
                _qsum(start_vars[(day, node.index)] for node in day_nodes if (day, node.index) in start_vars)
                + empty_vars[day]
                == 1,
                "day_{}_source".format(day),
            )
            model.addConstr(
                _qsum(sink_vars[(node.index, day)] for node in day_nodes if (node.index, day) in sink_vars)
                + empty_vars[day]
                == 1,
                "day_{}_sink".format(day),
            )

        for node in nodes:
            incoming = _qsum(
                [start_vars[(node.day, node.index)]]
                if (node.day, node.index) in start_vars
                else []
            ) + _qsum(
                var
                for (left, right), var in middle_vars.items()
                if right == node.index
            )
            outgoing = _qsum(
                var
                for (left, right), var in middle_vars.items()
                if left == node.index
            ) + _qsum(
                [sink_vars[(node.index, node.day)]]
                if (node.index, node.day) in sink_vars
                else []
            )
            model.addConstr(incoming == x[node.index], "node_{}_in".format(node.index))
            model.addConstr(outgoing == x[node.index], "node_{}_out".format(node.index))

        for slot_id in {node.slot_id for node in nodes}:
            model.addConstr(
                _qsum(x[node.index] for node in nodes if node.slot_id == slot_id) <= 1,
                "slot_{}".format(_safe_name(slot_id)),
            )
        for key in {node.key for node in nodes if node.key}:
            model.addConstr(
                _qsum(x[node.index] for node in nodes if node.key == key) <= 1,
                "unique_{}".format(_safe_name(key)),
            )

        selected_attractions = _qsum(x[node.index] for node in nodes if node.kind == "attraction")
        selected_meals = _qsum(x[node.index] for node in nodes if node.kind == "restaurant")
        activity_cost_expr = _qsum(node.direct_cost * x[node.index] for node in nodes)
        route_cost_expr = (
            _qsum(arc.route.cost * start_vars[key] for key, arc in source_arcs.items())
            + _qsum(arc.route.cost * middle_vars[key] for key, arc in middle_arcs.items())
            + _qsum(arc.route.cost * sink_vars[key] for key, arc in sink_arcs.items())
            + _qsum(empty_arcs[day].route.cost * empty_vars[day] for day in empty_vars)
        )
        route_minutes_expr = (
            _qsum(arc.route.minutes * start_vars[key] for key, arc in source_arcs.items())
            + _qsum(arc.route.minutes * middle_vars[key] for key, arc in middle_arcs.items())
            + _qsum(arc.route.minutes * sink_vars[key] for key, arc in sink_arcs.items())
            + _qsum(empty_arcs[day].route.minutes * empty_vars[day] for day in empty_vars)
        )
        route_count_expr = (
            _qsum(_route_count(arc.route) * start_vars[key] for key, arc in source_arcs.items())
            + _qsum(_route_count(arc.route) * middle_vars[key] for key, arc in middle_arcs.items())
            + _qsum(_route_count(arc.route) * sink_vars[key] for key, arc in sink_arcs.items())
            + _qsum(_route_count(empty_arcs[day].route) * empty_vars[day] for day in empty_vars)
        )

        fixed_intercity = data.intercity_cost(outbound, returned)
        fixed_hotel = data.hotel_cost(hotel)
        self._add_budget_constraints(
            model,
            data,
            fixed_intercity,
            fixed_hotel,
            activity_cost_expr,
            route_cost_expr,
            nodes,
            x,
            budget_slacks,
        )
        self._add_required_constraints(model, data, hotel, nodes, x, required_slacks)

        dav_target, ddr_target = _metric_targets(data.days)
        cost_scale = _objective_cost_scale(data)
        total_slots = len(data.slots)
        max_route_count = max(1.0, float(total_slots + data.days))
        att_excess_expr = model.addVar(lb=0.0, vtype=gp.GRB.CONTINUOUS, name="att_excess")
        model.addConstr(att_excess_expr >= route_minutes_expr - 15.0 * route_count_expr, "att_excess_lower")
        att_loss_expr = att_excess_expr / (105.0 * max_route_count)
        missing_expr = float(total_slots) - selected_attractions - selected_meals

        objective = (
            profile["required"] * _qsum(required_slacks)
            + profile["budget"] * _qsum(budget_slacks)
            + profile["missing"] * missing_expr
            + profile["transport"] * att_loss_expr
            + profile["cost"] * ((fixed_intercity + fixed_hotel + activity_cost_expr + route_cost_expr) / cost_scale)
            - profile["dav_reward"] * (selected_attractions / dav_target)
            - profile["ddr_reward"] * (selected_meals / ddr_target)
        )
        model.setObjective(objective, gp.GRB.MINIMIZE)
        self._models_solved += 1
        model.optimize()

        if model.SolCount < 1:
            return math.inf, None

        selected_nodes = [node for node in nodes if x[node.index].X > 0.5]
        objective_value = float(model.ObjVal)
        route_minutes_value = _expr_value(route_minutes_expr)
        route_count_value = _expr_value(route_count_expr)
        route_cost_value = _expr_value(route_cost_expr)
        draft = self._draft(
            data,
            outbound,
            returned,
            hotel,
            selected_nodes,
            objective_value,
            profile_name,
            route_minutes_value,
            route_cost_value,
            route_count_value,
            sum(float(getattr(slack, "X", 0.0) or 0.0) for slack in required_slacks),
            sum(float(getattr(slack, "X", 0.0) or 0.0) for slack in budget_slacks),
            int(model.Status),
        )
        return objective_value, draft

    def _build_nodes(self, data: _RouteMilpData, hotel: Mapping[str, Any]) -> List[_Node]:
        nodes: List[_Node] = []
        next_index = 0
        for slot_index, slot in enumerate(data.slots):
            kind = str(slot.get("kind") or "")
            records = data.attractions if kind == "attraction" else data.restaurants
            options = self._slot_options(data, slot, records, kind, hotel)
            for record_index, record in enumerate(options):
                if not _seed_record_matches_slot(record, slot, kind):
                    continue
                name = _location_name(data, record)
                if not name:
                    continue
                start = _node_start(record, slot)
                duration = _activity_duration(record, kind, slot)
                end = _node_end(record, start, duration)
                slot_end = parse_time(slot.get("end", format_time(end)))
                if not record.get("_route_milp_seed") and slot_end > start and end > slot_end + 30:
                    continue
                if kind == "restaurant":
                    meal = str(slot.get("meal") or _meal_for_time(format_time(start)) or "lunch")
                    bounds = MEAL_BOUNDS.get(meal, ("00:00", "23:59"))
                    if start < parse_time(bounds[0]) or end > parse_time(bounds[1]):
                        continue
                else:
                    meal = ""
                effective_slot = dict(slot)
                effective_slot["start"] = format_time(start)
                effective_slot["end"] = format_time(end)
                if not _candidate_slot_feasible(record, effective_slot):
                    continue
                key = "{}:{}".format(kind, _norm_name(name))
                nodes.append(
                    _Node(
                        index=next_index,
                        day=min(max(1, int(_safe_float(slot.get("day"), 1) or 1)), data.days),
                        slot_index=slot_index,
                        slot_id=str(slot.get("id") or "{}_{}".format(kind, slot_index)),
                        kind=kind,
                        meal=meal,
                        record_index=record_index,
                        record=record,
                        name=name,
                        key=key,
                        start=start,
                        end=end,
                        direct_cost=data.people * _candidate_price(record),
                    )
                )
                next_index += 1
        return nodes

    def _slot_options(
        self,
        data: _RouteMilpData,
        slot: Mapping[str, Any],
        records: Sequence[Mapping[str, Any]],
        kind: str,
        hotel: Mapping[str, Any],
    ) -> List[Mapping[str, Any]]:
        target_name = str(slot.get("target_name") or slot.get("name") or "").strip()
        label = "attraction_name" if kind == "attraction" else "restaurant_name"
        feasible = [record for record in records if _candidate_slot_feasible(record, slot)]
        ranked = sorted(
            feasible,
            key=lambda record: (
                0 if target_name and _matches_name(record, target_name) else 1,
                -_requirement_match_score(data, record, kind),
                _candidate_anchor_distance(data, record, slot, hotel),
                _candidate_price(record),
                _candidate_name(record),
            ),
        )
        priority = [
            record
            for record in ranked
            if (target_name and _matches_name(record, target_name))
            or _required_record(data, record, label)
        ]
        result = _dedupe_records(priority + ranked)
        return result[: max(1, data.candidates_per_slot)]

    def _build_arcs(
        self,
        data: _RouteMilpData,
        nodes: Sequence[_Node],
        outbound: Mapping[str, Any],
        returned: Mapping[str, Any],
        hotel: Mapping[str, Any],
    ) -> Tuple[Dict[Tuple[int, int], _Arc], Dict[Tuple[int, int], _Arc], Dict[Tuple[int, int], _Arc], Dict[int, _Arc]]:
        source_arcs: Dict[Tuple[int, int], _Arc] = {}
        middle_arcs: Dict[Tuple[int, int], _Arc] = {}
        sink_arcs: Dict[Tuple[int, int], _Arc] = {}
        empty_arcs: Dict[int, _Arc] = {}
        nodes_by_day: Dict[int, List[_Node]] = {}
        modes = self._allowed_modes(data)
        for node in nodes:
            nodes_by_day.setdefault(node.day, []).append(node)

        for day in range(1, data.days + 1):
            empty_arcs[day] = _Arc(("source", day), ("sink", day), _Route(cost=9999.0, minutes=240, feasible=True))

        for day in range(1, data.days + 1):
            if self._precompute_budget_exhausted():
                break
            source_position, source_time = _day_source(data, outbound, hotel, day)
            sink_position, sink_latest = _day_sink(data, returned, hotel, day)
            empty_route = self._route(data, source_position, sink_position, format_time(source_time), modes)
            if not empty_route.feasible or source_time + empty_route.minutes > sink_latest:
                empty_route = _Route(cost=9999.0, minutes=240, feasible=True)
            empty_arcs[day] = _Arc(("source", day), ("sink", day), empty_route)

            prioritized_nodes = sorted(
                nodes_by_day.get(day, []),
                key=lambda item: (
                    0 if item.record.get("_route_milp_seed") else 1,
                    item.start,
                    item.end,
                    item.index,
                ),
            )
            for node in prioritized_nodes:
                if self._precompute_budget_exhausted():
                    break
                source_route = self._route(data, source_position, node.name, format_time(source_time), modes)
                if source_route.feasible and source_time + source_route.minutes <= node.start:
                    source_arcs[(day, node.index)] = _Arc(("source", day), node.index, source_route)
                sink_route = self._route(data, node.name, sink_position, format_time(node.end), modes)
                if sink_route.feasible and node.end + sink_route.minutes <= sink_latest:
                    sink_arcs[(node.index, day)] = _Arc(node.index, ("sink", day), sink_route)

            day_nodes = sorted(nodes_by_day.get(day, []), key=lambda item: (item.start, item.end, item.index))
            for left_index, left in enumerate(day_nodes):
                if self._precompute_budget_exhausted():
                    break
                for right in day_nodes[left_index + 1 :]:
                    if self._precompute_budget_exhausted():
                        break
                    if right.start < left.end:
                        continue
                    route = self._route(data, left.name, right.name, format_time(left.end), modes)
                    if route.feasible and left.end + route.minutes <= right.start:
                        middle_arcs[(left.index, right.index)] = _Arc(left.index, right.index, route)
        return source_arcs, middle_arcs, sink_arcs, empty_arcs

    def _route(self, data: _RouteMilpData, start: Any, end: Any, start_time: str, modes: Sequence[str]) -> _Route:
        if self._timed_out():
            return _Route(feasible=False)
        start_text = str(start or "").strip()
        end_text = str(end or "").strip()
        if not start_text or not end_text:
            return _Route(feasible=False)
        if _norm_name(start_text) == _norm_name(end_text):
            return _Route()
        seed_route = _lookup_seed_route(data, start_text, end_text)
        if seed_route is not None and _seed_route_allowed(seed_route, modes):
            return seed_route
        route_start_time = format_time(parse_time(start_time))
        key = (str(getattr(data.task, "target_city", "")), start_text, end_text, route_start_time, tuple(modes), data.people)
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
                raw = data.env_adapter.goto(data.task.target_city, start_text, end_text, route_start_time, mode)
            except Exception:
                raw = []
            route = canonicalize_transport_route(raw, data.people)
            if not route or _unrealistic_walk(route, mode):
                continue
            minutes = max(0, parse_time(route[-1].get("end_time")) - parse_time(route[0].get("start_time")))
            cost = sum(_safe_float(item.get("cost"), 0.0) or 0.0 for item in route)
            distance = sum(_safe_float(item.get("distance"), 0.0) or 0.0 for item in route)
            candidate = _Route(cost=cost, minutes=minutes, distance=distance, mode=mode)
            if best is None:
                best = candidate
            elif _has_innercity_budget(data.constraints):
                if (candidate.cost, candidate.minutes) < (best.cost, best.minutes):
                    best = candidate
            elif (candidate.minutes, candidate.cost) < (best.minutes, best.cost):
                best = candidate
                break
        if best is None and "walk" not in modes:
            fallback = self._short_walk_fallback(data, start_text, end_text, route_start_time)
            if fallback.feasible:
                best = fallback
        if best is None:
            best = _Route(feasible=False)
        self._route_cache[key] = best
        return best

    def _short_walk_fallback(self, data: _RouteMilpData, start: str, end: str, start_time: str) -> _Route:
        if self._route_call_count >= self._route_call_limit:
            return _Route(feasible=False)
        try:
            self._route_call_count += 1
            raw = data.env_adapter.goto(data.task.target_city, start, end, start_time, "walk")
        except Exception:
            raw = []
        route = canonicalize_transport_route(raw, data.people)
        if not route:
            return _Route(feasible=False)
        distance = sum(_safe_float(item.get("distance"), 0.0) or 0.0 for item in route)
        if distance > 2.0:
            return _Route(feasible=False)
        minutes = max(0, parse_time(route[-1].get("end_time")) - parse_time(route[0].get("start_time")))
        cost = sum(_safe_float(item.get("cost"), 0.0) or 0.0 for item in route)
        return _Route(cost=cost, minutes=minutes, distance=distance, mode="walk")

    def _add_budget_constraints(
        self,
        model: Any,
        data: _RouteMilpData,
        fixed_intercity: float,
        fixed_hotel: float,
        activity_cost_expr: Any,
        route_cost_expr: Any,
        nodes: Sequence[_Node],
        x: Mapping[int, Any],
        slacks: List[Any],
    ) -> None:
        attraction_cost_expr = _qsum(node.direct_cost * x[node.index] for node in nodes if node.kind == "attraction")
        restaurant_cost_expr = _qsum(node.direct_cost * x[node.index] for node in nodes if node.kind == "restaurant")
        budget_exprs = {
            ConstraintKind.BUDGET_INTERCITY.value: fixed_intercity,
            ConstraintKind.BUDGET_HOTEL.value: fixed_hotel,
            ConstraintKind.BUDGET_ATTRACTION.value: attraction_cost_expr,
            ConstraintKind.BUDGET_RESTAURANT.value: restaurant_cost_expr,
            ConstraintKind.INNERCITY_BUDGET.value: route_cost_expr,
            ConstraintKind.BUDGET_TOTAL.value: fixed_intercity + fixed_hotel + activity_cost_expr + route_cost_expr,
        }
        for kind, budget in data.budgets.items():
            if kind not in budget_exprs:
                continue
            slack = model.addVar(lb=0.0, vtype=gp.GRB.CONTINUOUS, name="budget_slack_{}".format(kind))
            slacks.append(slack)
            model.addConstr(budget_exprs[kind] <= float(budget) + slack, "budget_{}".format(kind))

    def _add_required_constraints(
        self,
        model: Any,
        data: _RouteMilpData,
        hotel: Mapping[str, Any],
        nodes: Sequence[_Node],
        x: Mapping[int, Any],
        slacks: List[Any],
    ) -> None:
        for kind, operator, values in data.required:
            label = _requirement_label(kind)
            if not label:
                continue
            if operator == Operator.REQUIRE_ANY.value:
                slack = model.addVar(lb=0.0, vtype=gp.GRB.CONTINUOUS, name="req_{}".format(label))
                slacks.append(slack)
                model.addConstr(
                    _fixed_requirement_match(kind, hotel, values)
                    + _qsum(x[node.index] for node in nodes if _node_matches(node, values, label))
                    + slack
                    >= 1,
                    "req_{}".format(label),
                )
                continue
            for index, value in enumerate(values):
                slack = model.addVar(lb=0.0, vtype=gp.GRB.CONTINUOUS, name="req_{}_{}".format(label, index))
                slacks.append(slack)
                model.addConstr(
                    _fixed_requirement_match(kind, hotel, [value])
                    + _qsum(x[node.index] for node in nodes if _node_matches(node, [value], label))
                    + slack
                    >= 1,
                    "req_{}_{}".format(label, index),
                )

    def _draft(
        self,
        data: _RouteMilpData,
        outbound: Mapping[str, Any],
        returned: Mapping[str, Any],
        hotel: Mapping[str, Any],
        selected_nodes: Sequence[_Node],
        objective: float,
        profile_name: str,
        route_minutes: float,
        route_cost: float,
        route_count: float,
        required_slack: float,
        budget_slack: float,
        status: int,
    ) -> PlanDraft:
        attractions_by_day: List[List[Dict[str, Any]]] = [[] for _ in range(data.days)]
        meal_plan: List[Dict[str, Dict[str, Any]]] = [{} for _ in range(data.days)]
        for node in sorted(selected_nodes, key=lambda item: (item.day, item.start, item.end, item.index)):
            record = dict(node.record)
            record["name"] = node.name
            record["position"] = node.name
            record["slot_start"] = format_time(node.start)
            record["slot_end"] = format_time(node.end)
            if node.kind == "attraction":
                attractions_by_day[node.day - 1].append(record)
            else:
                meal_plan[node.day - 1][node.meal or _meal_for_time(format_time(node.start))] = record

        attractions = [item for day in attractions_by_day for item in day]
        restaurants = [item for day in meal_plan for item in day.values()]
        selected = {
            "outbound_intercity": dict(outbound),
            "return_intercity": dict(returned),
            "hotel": dict(hotel),
            "attraction_plan": attractions_by_day,
            "attractions": attractions,
            "meal_plan": meal_plan,
            "restaurants": restaurants,
            "template": data.template.get("name", "unknown"),
            "innercity_mode_preference": self._allowed_modes(data),
        }
        dav_target, ddr_target = _metric_targets(data.days)
        return PlanDraft(
            itinerary=[],
            selected=selected,
            score=-float(objective),
            feasible=True,
            metadata={
                "planner": "route_milp",
                "template": data.template.get("name", "unknown"),
                "objective": float(objective),
                "objective_profile": profile_name,
                "status": status,
                "selected_attraction_slots": len(attractions),
                "selected_restaurant_slots": len(restaurants),
                "route_cost": float(route_cost),
                "route_minutes": float(route_minutes),
                "route_count": float(route_count),
                "required_slack": float(required_slack),
                "budget_slack": float(budget_slack),
                "objective_metric_proxy": {
                    "dav": min(1.0, len(attractions) / dav_target),
                    "ddr": min(1.0, len(restaurants) / ddr_target),
                    "att_loss": _att_loss(float(route_minutes), float(route_count)),
                    "cost_scale": _objective_cost_scale(data),
                },
            },
        )

    def _allowed_modes(self, data: _RouteMilpData) -> List[str]:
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
        self._models_solved = 0
        self._max_seed_route_count = 0
        self._max_node_count = 0
        self._max_arc_count = 0
        self._max_seed_node_count = 0
        self._max_seed_arc_count = 0

    def _timed_out(self) -> bool:
        if time.time() >= self._deadline:
            if not self._stopped_reason:
                self._stopped_reason = "time_limit"
            return True
        return False

    def _precompute_budget_exhausted(self) -> bool:
        reserve = max(1.0, min(2.5, 0.30 * float(self.time_limit)))
        if (self._deadline - time.time()) <= reserve:
            if not self._stopped_reason:
                self._stopped_reason = "route_precompute_budget"
            return True
        return False

    def diagnostics(self) -> Dict[str, Any]:
        return {
            "time_limit": self.time_limit,
            "time_left": max(0.0, self._deadline - time.time()),
            "route_call_count": self._route_call_count,
            "route_call_limit": self._route_call_limit,
            "route_cache_size": len(self._route_cache),
            "combo_limit": self._combo_limit,
            "models_solved": self._models_solved,
            "max_seed_route_count": self._max_seed_route_count,
            "max_node_count": self._max_node_count,
            "max_arc_count": self._max_arc_count,
            "max_seed_node_count": self._max_seed_node_count,
            "max_seed_arc_count": self._max_seed_arc_count,
            "stopped_reason": self._stopped_reason,
        }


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
        if len(result) >= max(1, int(max_solutions or 1)):
            break
    return result


def _rank_records(records: Sequence[Mapping[str, Any]], data: _RouteMilpData, domain: str, limit: int) -> List[Dict[str, Any]]:
    ranked = sorted(
        [dict(record) for record in _dedupe_records(records)],
        key=lambda record: _record_rank_key(record, data, domain),
    )
    return ranked[:limit]


def _record_rank_key(record: Mapping[str, Any], data: _RouteMilpData, domain: str) -> Tuple[Any, ...]:
    if domain == "intercity":
        direction = _direction(record)
        if direction == "return":
            schedule_rank = -parse_time(_candidate_get(record, "begin_time", "BeginTime", "start_time"))
        else:
            schedule_rank = parse_time(_candidate_get(record, "end_time", "EndTime"))
        return (
            -_requirement_match_score(data, record, domain),
            schedule_rank,
            0 if record.get("_route_milp_seed") else 1,
            _candidate_price(record),
            _candidate_name(record),
        )
    return (
        0 if record.get("_route_milp_seed") else 1,
        -_requirement_match_score(data, record, domain),
        _candidate_price(record),
        _candidate_name(record),
    )


def _seed_records(seed_plan: Optional[Mapping[str, Any]], activity_types: Iterable[str]) -> List[Dict[str, Any]]:
    if not isinstance(seed_plan, Mapping):
        return []
    wanted = {str(item or "").casefold() for item in activity_types}
    result: List[Dict[str, Any]] = []
    for day_index, day in enumerate(seed_plan.get("itinerary", []) or [], start=1):
        if not isinstance(day, Mapping):
            continue
        day_number = int(_safe_float(day.get("day"), day_index) or day_index)
        for activity in day.get("activities", []) or []:
            if not isinstance(activity, Mapping):
                continue
            activity_type = str(activity.get("type") or "").casefold()
            if activity_type not in wanted:
                continue
            name = str(activity.get("position") or activity.get("name") or "").strip()
            if not name:
                continue
            record = dict(activity)
            record["name"] = name
            record["position"] = name
            record["price"] = _safe_float(activity.get("price"), _safe_float(activity.get("cost"), 0.0)) or 0.0
            record["_route_milp_seed"] = True
            record["_route_milp_day"] = day_number
            record["_route_milp_meal"] = activity_type if activity_type in {"breakfast", "lunch", "dinner"} else ""
            record["slot_start"] = activity.get("start_time")
            record["slot_end"] = activity.get("end_time")
            result.append(record)
    return result


def _seed_intercity_records(seed_plan: Optional[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    if not isinstance(seed_plan, Mapping):
        return []
    result: List[Dict[str, Any]] = []
    for day_index, day in enumerate(seed_plan.get("itinerary", []) or [], start=1):
        if not isinstance(day, Mapping):
            continue
        for activity in day.get("activities", []) or []:
            if not isinstance(activity, Mapping):
                continue
            activity_type = str(activity.get("type") or "").casefold()
            if activity_type not in {"airplane", "train"}:
                continue
            record = dict(activity)
            record["name"] = _candidate_get(activity, "FlightID", "TrainID", "id") or "{}_{}".format(activity_type, day_index)
            record["mode"] = activity_type
            record["type"] = activity_type
            record["from_station"] = activity.get("start")
            record["to_station"] = activity.get("end")
            record["begin_time"] = activity.get("start_time")
            record["end_time"] = activity.get("end_time")
            record["_route_milp_seed"] = True
            result.append(record)
    return result


def _seed_anchor_coords_by_day(
    seed_plan: Optional[Mapping[str, Any]],
    env_adapter: Any,
    city: str,
) -> Dict[int, List[Tuple[float, float]]]:
    if not isinstance(seed_plan, Mapping) or env_adapter is None:
        return {}
    result: Dict[int, List[Tuple[float, float]]] = {}
    for day_index, day in enumerate(seed_plan.get("itinerary", []) or [], start=1):
        if not isinstance(day, Mapping):
            continue
        day_number = int(_safe_float(day.get("day"), day_index) or day_index)
        for activity in day.get("activities", []) or []:
            if not isinstance(activity, Mapping):
                continue
            activity_type = str(activity.get("type") or "").casefold()
            if activity_type in {"airplane", "train"}:
                continue
            name = str(activity.get("position") or "").strip()
            coord = _coord_from_name(env_adapter, city, name)
            if coord is not None:
                result.setdefault(day_number, []).append(coord)
    return result


def _candidate_anchor_distance(
    data: _RouteMilpData,
    record: Mapping[str, Any],
    slot: Mapping[str, Any],
    hotel: Mapping[str, Any],
) -> float:
    coord = _candidate_coord(data, record)
    if coord is None:
        return 9999.0
    day = int(_safe_float(slot.get("day"), 1) or 1)
    anchors: List[Tuple[float, float]] = []
    hotel_coord = _candidate_coord(data, hotel)
    if hotel_coord is not None:
        anchors.append(hotel_coord)
    anchors.extend((getattr(data, "seed_anchor_coords_by_day", {}) or {}).get(day, [])[:12])
    if not anchors:
        return 9999.0
    return min(_geo_km(coord, anchor) for anchor in anchors)


def _candidate_coord(data: _RouteMilpData, record: Mapping[str, Any]) -> Optional[Tuple[float, float]]:
    lat = _safe_float(_candidate_get(record, "lat", "latitude"), None)
    lon = _safe_float(_candidate_get(record, "lon", "lng", "longitude"), None)
    if lat is not None and lon is not None:
        return float(lat), float(lon)
    if getattr(data, "env_adapter", None) is None:
        return None
    return _coord_from_name(data.env_adapter, getattr(data.task, "target_city", ""), _location_name(data, record))


def _coord_from_name(env_adapter: Any, city: str, name: str) -> Optional[Tuple[float, float]]:
    if env_adapter is None or not name:
        return None
    try:
        coord = env_adapter.poi_location(city, name)
    except Exception:
        return None
    if coord is None:
        return None
    return float(coord[0]), float(coord[1])


def _geo_km(left: Tuple[float, float], right: Tuple[float, float]) -> float:
    lat1, lon1 = math.radians(left[0]), math.radians(left[1])
    lat2, lon2 = math.radians(right[0]), math.radians(right[1])
    d_lat = lat2 - lat1
    d_lon = lon2 - lon1
    a = math.sin(d_lat / 2.0) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(d_lon / 2.0) ** 2
    return 6371.0 * 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def _seed_route_map(seed_plan: Optional[Mapping[str, Any]]) -> Dict[Tuple[str, str], _Route]:
    if not isinstance(seed_plan, Mapping):
        return {}
    routes: Dict[Tuple[str, str], _Route] = {}
    previous_position = ""
    previous_end = "00:00"
    for day in seed_plan.get("itinerary", []) or []:
        if not isinstance(day, Mapping):
            continue
        for activity in day.get("activities", []) or []:
            if not isinstance(activity, Mapping):
                continue
            current_position = _plan_activity_entry(activity)
            next_position = _plan_activity_exit(activity)
            transports = [dict(item) for item in activity.get("transports", []) or [] if isinstance(item, Mapping)]
            if transports:
                route = _route_from_segments(transports)
                start = str(transports[0].get("start") or previous_position or "").strip()
                end = str(transports[-1].get("end") or current_position or "").strip()
                if start and end and route.feasible:
                    routes[(_norm_name(start), _norm_name(end))] = route
                if previous_position and current_position and route.feasible:
                    routes[(_norm_name(previous_position), _norm_name(current_position))] = route
            previous_position = next_position
            previous_end = str(activity.get("end_time") or previous_end or "00:00")
    return routes


def _lookup_seed_route(data: _RouteMilpData, start: str, end: str) -> Optional[_Route]:
    routes = getattr(data, "seed_routes", {}) or {}
    city = str(getattr(data.task, "target_city", "") or "").strip()
    start_variants = _route_name_variants(data, start, city)
    end_variants = _route_name_variants(data, end, city)
    for start_item in start_variants:
        for end_item in end_variants:
            route = routes.get((_norm_name(start_item), _norm_name(end_item)))
            if route is not None:
                return route
    return None


def _route_name_variants(data: _RouteMilpData, value: str, city: str) -> List[str]:
    text = str(value or "").strip()
    variants = [text, _clean_city_prefix(data, text)]
    if city:
        variants.append("{} {}".format(city, variants[-1]).strip())
    result = []
    seen = set()
    for item in variants:
        key = _norm_name(item)
        if key and key not in seen:
            seen.add(key)
            result.append(item)
    return result


def _route_from_segments(segments: Sequence[Mapping[str, Any]]) -> _Route:
    if not segments:
        return _Route(feasible=False)
    cost = sum(_safe_float(item.get("cost"), 0.0) or 0.0 for item in segments)
    distance = sum(_safe_float(item.get("distance"), 0.0) or 0.0 for item in segments)
    minutes = max(0, parse_time(segments[-1].get("end_time")) - parse_time(segments[0].get("start_time")))
    mode = _route_mode_from_segments(segments)
    return _Route(cost=cost, minutes=minutes, distance=distance, mode=mode, feasible=True)


def _route_mode_from_segments(segments: Sequence[Mapping[str, Any]]) -> str:
    modes = {str(item.get("mode") or item.get("type") or "").casefold() for item in segments}
    if "metro" in modes:
        return "metro"
    if "taxi" in modes:
        return "taxi"
    if "walk" in modes:
        return "walk"
    return next(iter(modes), "")


def _seed_route_allowed(route: _Route, modes: Sequence[str]) -> bool:
    allowed = set(modes)
    if route.mode in allowed:
        return True
    if route.mode == "metro" and "metro" in allowed:
        return True
    if route.mode == "walk" and route.distance <= 2.0:
        return True
    return False


def _plan_activity_entry(activity: Mapping[str, Any]) -> str:
    activity_type = str(activity.get("type") or "").casefold()
    if activity_type in {"train", "airplane", "flight"}:
        return str(activity.get("start") or "").strip()
    return str(activity.get("position") or activity.get("name") or activity.get("start") or "").strip()


def _plan_activity_exit(activity: Mapping[str, Any]) -> str:
    activity_type = str(activity.get("type") or "").casefold()
    if activity_type in {"train", "airplane", "flight"}:
        return str(activity.get("end") or activity.get("start") or "").strip()
    return str(activity.get("position") or activity.get("name") or activity.get("end") or "").strip()


def _pool_records(pool: Any, *names: str) -> List[Mapping[str, Any]]:
    for name in names:
        value = getattr(pool, name, None)
        if value:
            return list(value)
    return []


def _dedupe_records(records: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    seen = set()
    result = []
    for record in records:
        key = (
            _norm_name(_candidate_get(record, "id", "TrainID", "FlightID")),
            _norm_name(_candidate_name(record)),
            str(_candidate_get(record, "begin_time", "BeginTime")),
        )
        if key in seen:
            continue
        seen.add(key)
        result.append(record)
    return result


def _requirement_match_score(data: _RouteMilpData, record: Mapping[str, Any], domain: str) -> int:
    score = 0
    for kind, _operator, values in data.required:
        if domain == "hotel" and kind in {
            ConstraintKind.HOTEL_NAME.value,
            ConstraintKind.HOTEL_FEATURE.value,
            ConstraintKind.ROOM_TYPE.value,
            ConstraintKind.HOTEL_NEAR_POI.value,
        }:
            score += int(_hotel_matches(record, values, _hotel_label(kind)))
        elif domain == "attraction" and kind in {ConstraintKind.ATTRACTION_NAME.value, ConstraintKind.ATTRACTION_TYPE.value}:
            score += int(_activity_candidate_matches(record, values, _activity_label(kind)))
        elif domain == "restaurant" and kind in {ConstraintKind.RESTAURANT_NAME.value, ConstraintKind.RESTAURANT_CUISINE.value}:
            score += int(_activity_candidate_matches(record, values, _activity_label(kind)))
    return score


def _required_record(data: _RouteMilpData, record: Mapping[str, Any], label: str) -> bool:
    for kind, _operator, values in data.required:
        if label in {"attraction_name", "attraction_type"} and kind in {
            ConstraintKind.ATTRACTION_NAME.value,
            ConstraintKind.ATTRACTION_TYPE.value,
        }:
            if _activity_candidate_matches(record, values, _activity_label(kind)):
                return True
        if label in {"restaurant_name", "restaurant_cuisine"} and kind in {
            ConstraintKind.RESTAURANT_NAME.value,
            ConstraintKind.RESTAURANT_CUISINE.value,
        }:
            if _activity_candidate_matches(record, values, _activity_label(kind)):
                return True
    return False


def _fixed_requirement_match(kind: str, hotel: Mapping[str, Any], values: Sequence[Any]) -> float:
    if kind == ConstraintKind.HOTEL_NAME.value:
        return 1.0 if _hotel_matches(hotel, values, "hotel_name") else 0.0
    if kind == ConstraintKind.HOTEL_FEATURE.value:
        return 1.0 if _hotel_matches(hotel, values, "hotel_feature") else 0.0
    if kind == ConstraintKind.ROOM_TYPE.value:
        return 1.0 if _hotel_matches(hotel, values, "room_type") else 0.0
    if kind == ConstraintKind.HOTEL_NEAR_POI.value:
        return 1.0 if _hotel_matches(hotel, values, "hotel_near_poi") else 0.0
    return 0.0


def _node_matches(node: _Node, values: Sequence[Any], label: str) -> bool:
    if label.startswith("attraction") and node.kind != "attraction":
        return False
    if label.startswith("restaurant") and node.kind != "restaurant":
        return False
    return _activity_candidate_matches(node.record, values, label)


def _requirement_label(kind: str) -> str:
    return {
        ConstraintKind.HOTEL_NAME.value: "hotel_name",
        ConstraintKind.HOTEL_FEATURE.value: "hotel_feature",
        ConstraintKind.ROOM_TYPE.value: "room_type",
        ConstraintKind.HOTEL_NEAR_POI.value: "hotel_near_poi",
        ConstraintKind.ATTRACTION_NAME.value: "attraction_name",
        ConstraintKind.ATTRACTION_TYPE.value: "attraction_type",
        ConstraintKind.RESTAURANT_NAME.value: "restaurant_name",
        ConstraintKind.RESTAURANT_CUISINE.value: "restaurant_cuisine",
    }.get(kind, "")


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


def _intercity_pair_ok(data: _RouteMilpData, outbound: Mapping[str, Any], returned: Mapping[str, Any]) -> bool:
    if not outbound or not returned:
        return False
    if data.days > 1:
        return True
    return parse_time(_candidate_get(outbound, "end_time", "EndTime")) < parse_time(
        _candidate_get(returned, "begin_time", "BeginTime", "start_time")
    )


def _onsite_minutes(data: _RouteMilpData, outbound: Mapping[str, Any], returned: Mapping[str, Any]) -> int:
    outbound_arrival = parse_time(_candidate_get(outbound, "end_time", "EndTime"))
    return_departure = parse_time(_candidate_get(returned, "begin_time", "BeginTime", "start_time"))
    if data.days <= 1:
        return max(0, return_departure - outbound_arrival)
    first_day = max(0, parse_time("23:30") - outbound_arrival)
    middle_days = max(0, data.days - 2) * (parse_time("23:30") - parse_time("07:30"))
    final_day = max(0, return_departure - parse_time("07:30"))
    return first_day + middle_days + final_day


def _intercity_seed_penalty(record: Mapping[str, Any]) -> int:
    return 0 if record.get("_route_milp_seed") else 1


def _day_source(data: _RouteMilpData, outbound: Mapping[str, Any], hotel: Mapping[str, Any], day: int) -> Tuple[str, int]:
    if day <= 1:
        return (
            _clean_city_prefix(data, _candidate_get(outbound, "to_station", "To", "end")),
            parse_time(_candidate_get(outbound, "end_time", "EndTime")),
        )
    return (_location_name(data, hotel), parse_time("07:30"))


def _day_sink(data: _RouteMilpData, returned: Mapping[str, Any], hotel: Mapping[str, Any], day: int) -> Tuple[str, int]:
    if day >= data.days:
        return (
            _clean_city_prefix(data, _candidate_get(returned, "from_station", "From", "start")),
            parse_time(_candidate_get(returned, "begin_time", "BeginTime", "start_time")),
        )
    return (_location_name(data, hotel), parse_time("23:30"))


def _location_name(data: _RouteMilpData, value: Any) -> str:
    text = _candidate_name(value) if isinstance(value, Mapping) else str(value or "").strip()
    return _clean_city_prefix(data, text)


def _clean_city_prefix(data: _RouteMilpData, value: Any) -> str:
    text = str(value or "").strip()
    for city in (getattr(data.task, "target_city", ""), getattr(data.task, "start_city", "")):
        city_text = str(city or "").strip()
        if city_text and text.casefold().startswith((city_text + " ").casefold()):
            stripped = text[len(city_text) :].strip()
            adapter = getattr(data, "env_adapter", None)
            if adapter is not None:
                try:
                    if adapter.poi_location(city_text, text) is not None:
                        return text
                    if stripped and adapter.poi_location(city_text, stripped) is not None:
                        return stripped
                except Exception:
                    pass
            if any(token in text.casefold() for token in ("airport", "railway station", "train station")):
                return text
            return stripped
    return text


def _activity_duration(candidate: Mapping[str, Any], kind: str, slot: Mapping[str, Any]) -> int:
    if candidate.get("_route_milp_seed") and _candidate_get(candidate, "slot_start", "start_time") and _candidate_get(candidate, "slot_end", "end_time"):
        duration = parse_time(_candidate_get(candidate, "slot_end", "end_time")) - parse_time(_candidate_get(candidate, "slot_start", "start_time"))
        if duration > 0:
            return max(30, duration)
    if kind == "restaurant":
        return max(30, parse_time(slot.get("end", "13:00")) - parse_time(slot.get("start", "12:00")))
    value = _safe_float(_candidate_get(candidate, "recommend_min_time", "recommendmintime", "duration"), None)
    if value is None:
        default = parse_time(slot.get("end", "11:30")) - parse_time(slot.get("start", "09:30"))
        return min(180, max(60, default or 90))
    minutes = int(round(value * 60)) if value <= 10 else int(round(value))
    return min(180, max(60, minutes))


def _seed_record_matches_slot(record: Mapping[str, Any], slot: Mapping[str, Any], kind: str) -> bool:
    if not record.get("_route_milp_seed"):
        return True
    record_day = int(_safe_float(record.get("_route_milp_day"), 0) or 0)
    slot_day = int(_safe_float(slot.get("day"), 0) or 0)
    if record_day and slot_day and record_day != slot_day:
        return False
    if kind == "restaurant":
        record_meal = str(record.get("_route_milp_meal") or "").casefold()
        slot_meal = str(slot.get("meal") or "").casefold()
        if record_meal and slot_meal and record_meal != slot_meal:
            return False
    return True


def _node_start(record: Mapping[str, Any], slot: Mapping[str, Any]) -> int:
    if record.get("_route_milp_seed"):
        value = _candidate_get(record, "slot_start", "start_time")
        if value:
            return parse_time(value)
    return parse_time(slot.get("start", "09:30"))


def _node_end(record: Mapping[str, Any], start: int, duration: int) -> int:
    if record.get("_route_milp_seed"):
        value = _candidate_get(record, "slot_end", "end_time")
        if value:
            end = parse_time(value)
            if end > start:
                return end
    return start + duration


def _meal_for_time(value: str) -> str:
    minute = parse_time(value)
    if minute < 10 * 60:
        return "breakfast"
    if minute < 16 * 60:
        return "lunch"
    return "dinner"


def _matches_name(record: Mapping[str, Any], target: str) -> bool:
    return _norm_name(_candidate_name(record)) == _norm_name(target)


def _innercity_mode(value: Any) -> str:
    token = normalize_token(value)
    return {"subway": "metro", "cab": "taxi", "walking": "walk"}.get(token, token)


def _has_innercity_budget(constraints: Sequence[ConstraintIR]) -> bool:
    return any(
        getattr(constraint, "kind", "") == ConstraintKind.INNERCITY_BUDGET.value
        and getattr(constraint, "operator", "") == Operator.LEQ.value
        for constraint in constraints
    )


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


def _route_count(route: _Route) -> float:
    return 1.0 if route.feasible and route.minutes > 0 else 0.0


def _att_loss(route_minutes: float, route_count: float) -> float:
    if route_count <= 0:
        return 0.0
    return min(2.0, max(0.0, (float(route_minutes) / max(1.0, route_count) - 15.0) / 105.0))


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


def _norm_name(value: Any) -> str:
    return "".join(ch for ch in str(value or "").casefold() if ch.isalnum())


def _safe_name(value: Any) -> str:
    text = _norm_name(value)[:48]
    return text or "item"


def _expr_value(expr: Any) -> float:
    try:
        return float(expr.getValue())
    except Exception:
        try:
            return float(expr)
        except Exception:
            return 0.0


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None:
        return int(default)
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


__all__ = ["RouteMilpPlanner"]
