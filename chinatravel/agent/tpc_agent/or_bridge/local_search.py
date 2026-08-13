"""Deterministic local search over rendered OR-bridge plans."""

from __future__ import annotations

import copy
import math
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .ir import CandidatePool, ConstraintIR, ConstraintKind, Operator, TaskIR
from .plan_builder import add_minutes, calculate_cost, format_time, parse_time
from .repair import RepairEngine
from .scoring import evaluate_one, score_proxy
from .utils import clean_text, normalize_token


LOCAL_MEAL_SLOTS = (
    ("breakfast", "07:00", "07:45"),
    ("breakfast", "07:30", "08:15"),
    ("breakfast", "08:30", "09:15"),
    ("breakfast", "09:15", "10:00"),
    ("lunch", "11:30", "12:15"),
    ("lunch", "12:00", "13:00"),
    ("lunch", "12:30", "13:15"),
    ("lunch", "13:00", "14:00"),
    ("lunch", "13:30", "14:15"),
    ("dinner", "17:30", "18:15"),
    ("dinner", "18:00", "19:00"),
    ("dinner", "18:30", "19:15"),
    ("dinner", "19:00", "20:00"),
    ("dinner", "20:00", "20:45"),
)

LOCAL_ATTRACTION_SLOTS = (
    ("09:00", "10:00"),
    ("10:30", "11:30"),
    ("14:00", "15:00"),
    ("15:30", "16:30"),
    ("17:00", "18:00"),
)

_NAME_KINDS = {
    ConstraintKind.ATTRACTION_NAME.value: {"attraction"},
    ConstraintKind.RESTAURANT_NAME.value: {"breakfast", "lunch", "dinner"},
    ConstraintKind.HOTEL_NAME.value: {"accommodation"},
}

_PROPERTY_KINDS = {
    ConstraintKind.ATTRACTION_TYPE.value: {
        "types": {"attraction"},
        "records": "attraction_options",
        "keys": ("type", "attraction_type", "category"),
    },
    ConstraintKind.RESTAURANT_CUISINE.value: {
        "types": {"breakfast", "lunch", "dinner"},
        "records": "restaurant_options",
        "keys": ("cuisine", "type", "restaurant_type"),
    },
    ConstraintKind.HOTEL_FEATURE.value: {
        "types": {"accommodation"},
        "records": "hotel_options",
        "keys": ("feature", "featurehoteltype", "featureHotelType", "type"),
    },
}

_BUDGET_KINDS = {
    ConstraintKind.BUDGET_TOTAL.value,
    ConstraintKind.BUDGET_INTERCITY.value,
    ConstraintKind.BUDGET_HOTEL.value,
    ConstraintKind.BUDGET_RESTAURANT.value,
    ConstraintKind.BUDGET_ATTRACTION.value,
    ConstraintKind.INNERCITY_BUDGET.value,
}


@dataclass
class LocalSearchResult:
    plan: Dict[str, Any]
    score: Tuple[Any, ...]
    improvements: List[Dict[str, Any]] = field(default_factory=list)
    evaluated_neighbors: int = 0
    accepted_neighbors: int = 0
    rejected_neighbors: int = 0
    start_scores: List[Dict[str, Any]] = field(default_factory=list)
    best_label: str = ""
    best_evaluation: Optional[Dict[str, Any]] = None
    stopped_reason: str = ""
    constraint_guard: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "score": list(self.score),
            "improvements": self.improvements,
            "evaluated_neighbors": self.evaluated_neighbors,
            "accepted_neighbors": self.accepted_neighbors,
            "rejected_neighbors": self.rejected_neighbors,
            "start_scores": self.start_scores,
            "best_label": self.best_label,
            "best_evaluation": self.best_evaluation,
            "stopped_reason": self.stopped_reason,
            "constraint_guard": self.constraint_guard,
        }


@dataclass
class ParsedConstraintGuard:
    """Constraint-aware ALNS guard for local destroy/repair neighborhoods."""

    task: TaskIR
    pool: CandidatePool
    env_adapter: Optional[Any] = None

    def issues(self, plan: Mapping[str, Any]) -> List[str]:
        issues: List[str] = []
        if not isinstance(plan, Mapping):
            return ["invalid_plan:not_mapping"]
        issues.extend(_top_level_issues(plan, self.task))
        if _time_order_issue(plan):
            issues.append("chronology:time_order")
        issues.extend(_budget_issues(plan, self.task))

        for constraint in self._global_constraints():
            issues.extend(_constraint_issues(plan, self.task, self.pool, constraint, self.env_adapter))

        for group in self.task.or_groups or []:
            constraints = list(getattr(group, "constraints", []) or [])
            if not constraints:
                continue
            if not any(
                not _constraint_issues(plan, self.task, self.pool, constraint, self.env_adapter)
                for constraint in constraints
            ):
                issues.append("or_group_unsatisfied:{}".format(clean_text(getattr(group, "id", "") or "or_group")))
        return sorted(set(issues))

    def allows_transition(self, previous_issues: Sequence[str], next_issues: Sequence[str]) -> bool:
        previous = set(previous_issues or [])
        current = set(next_issues or [])
        if not previous:
            return not current
        return current <= previous

    def summary(self, plan: Mapping[str, Any]) -> Dict[str, Any]:
        issues = self.issues(plan)
        return {
            "issue_count": len(issues),
            "issues": issues[:12],
            "constraint_count": len(list(self._global_constraints())),
            "or_group_count": len(self.task.or_groups or []),
        }

    def _global_constraints(self) -> Iterable[ConstraintIR]:
        for constraint in self.task.constraints or []:
            if _constraint_in_or_group(constraint):
                continue
            if constraint.operator == Operator.PREFER.value:
                continue
            yield constraint


@dataclass
class _ALNSPlanState:
    plan: Dict[str, Any]
    score: Tuple[Any, ...]
    guard_issues: List[str]
    objective_value: float
    label: str = ""
    operator: str = ""
    detail: Dict[str, Any] = field(default_factory=dict)
    repair_changes: List[str] = field(default_factory=list)
    parent_score: Tuple[Any, ...] = tuple()
    parent_guard_issues: List[str] = field(default_factory=list)
    pending_neighbors: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = field(default_factory=list)
    rejected_by_guard: bool = False
    empty_operator: bool = False

    def objective(self) -> float:
        return float(self.objective_value)


class _ALNSAnyStop:
    def __init__(self, criteria: Sequence[Any]):
        self.criteria = list(criteria or [])

    def __call__(self, rng: Any, best: Any, current: Any) -> bool:
        return any(criterion(rng, best, current) for criterion in self.criteria)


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
        guard = ParsedConstraintGuard(task_ir, candidate_pool, self.env_adapter)
        best_plan: Optional[Dict[str, Any]] = None
        best_score: Tuple[Any, ...] = tuple()
        best_guard_issues: List[str] = []
        best_rank: Tuple[Any, ...] = tuple()
        best_label = ""
        start_scores: List[Dict[str, Any]] = []

        for label, plan in starts:
            if _expired(deadline):
                break
            original_plan = copy.deepcopy(plan)
            original_guard_issues = guard.issues(original_plan)
            original_score = _safe_score(query, original_plan)
            original_rank = _guarded_rank(original_score, original_guard_issues)
            repaired = repairer.repair(plan, task_ir, candidate_pool, max_rounds=2)
            repaired_plan = copy.deepcopy(repaired.metadata.get("plan_json", plan))
            repaired_guard_issues = guard.issues(repaired_plan)
            repaired_score = _safe_score(query, repaired_plan)
            repaired_rank = _guarded_rank(repaired_score, repaired_guard_issues)
            if repaired_rank >= original_rank:
                candidate_plan = repaired_plan
                guard_issues = repaired_guard_issues
                score = repaired_score
                rank = repaired_rank
                repair_selected = True
            else:
                candidate_plan = original_plan
                guard_issues = original_guard_issues
                score = original_score
                rank = original_rank
                repair_selected = False
            start_scores.append(
                {
                    "label": label,
                    "score": list(score),
                    "constraint_issues": guard_issues[:8],
                    "initial_repair_selected": repair_selected,
                    "repaired_score": list(repaired_score),
                    "repaired_constraint_issues": repaired_guard_issues[:8],
                }
            )
            if best_plan is None or rank > best_rank:
                best_plan = candidate_plan
                best_score = score
                best_guard_issues = guard_issues
                best_rank = rank
                best_label = label

        if best_plan is None:
            best_plan = copy.deepcopy(starts[0][1])
            best_guard_issues = guard.issues(best_plan)
            best_score = _safe_score(query, best_plan)
            best_rank = _guarded_rank(best_score, best_guard_issues)
            best_label = starts[0][0]

        if _alns_enabled():
            return self._search_alns(
                query=query,
                task_ir=task_ir,
                candidate_pool=candidate_pool,
                repairer=repairer,
                guard=guard,
                best_plan=best_plan,
                best_score=best_score,
                best_guard_issues=best_guard_issues,
                best_rank=best_rank,
                best_label=best_label,
                start_scores=start_scores,
                max_neighbors=max_neighbors,
                deadline=deadline,
            )

        improvements: List[Dict[str, Any]] = []
        evaluated = 0
        accepted = 0
        rejected = 0
        rejected_samples: List[Dict[str, Any]] = []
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
                candidate_plan, score, guard_issues, repair_changes, repair_selected = _repair_neighbor_if_not_worse(
                    query,
                    guard,
                    repairer,
                    neighbor,
                    task_ir,
                    candidate_pool,
                )
                if not guard.allows_transition(best_guard_issues, guard_issues):
                    rejected += 1
                    if len(rejected_samples) < 8:
                        rejected_samples.append(
                            {
                                "operator": operator,
                                "detail": detail,
                                "issues": sorted(set(guard_issues) - set(best_guard_issues))[:8],
                            }
                        )
                    continue
                rank = _guarded_rank(score, guard_issues)
                if rank > best_rank:
                    improvements.append(
                        {
                            "operator": operator,
                            "detail": detail,
                            "from_score": list(best_score),
                            "to_score": list(score),
                            "from_constraint_issues": best_guard_issues[:8],
                            "to_constraint_issues": guard_issues[:8],
                            "repair_changes": repair_changes,
                            "repair_selected": repair_selected,
                        }
                    )
                    best_plan = candidate_plan
                    best_score = score
                    best_guard_issues = guard_issues
                    best_rank = rank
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
            rejected_neighbors=rejected,
            start_scores=start_scores,
            best_label=best_label,
            best_evaluation=best_evaluation,
            stopped_reason=stopped_reason,
            constraint_guard={
                "final_issue_count": len(best_guard_issues),
                "final_issues": best_guard_issues[:12],
                "rejected_samples": rejected_samples,
                "strict_transition": True,
            },
        )

    def _neighbors(
        self,
        plan: Mapping[str, Any],
        task: TaskIR,
        pool: CandidatePool,
        query: Mapping[str, Any],
    ) -> Iterable[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
        for operator in self._operator_names():
            yield from self._operator_neighbors(operator, plan, task, pool, query)

    def _operator_names(self) -> List[str]:
        return [
            "fill_missing_meal",
            "add_restaurant",
            "replace_soft_activity_with_meal",
            "add_attraction",
            "replace_hotel",
            "delay_return_for_meals",
            "replace_intercity",
            "replace_restaurant",
            "replace_attraction",
            "swap_attraction_slots",
            "drop_soft_attraction",
            "transport_mode_change",
            "force_OR_branch",
        ]

    def _operator_neighbors(
        self,
        operator: str,
        plan: Mapping[str, Any],
        task: TaskIR,
        pool: CandidatePool,
        query: Mapping[str, Any],
    ) -> Iterable[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
        if operator == "fill_missing_meal":
            yield from self._fill_missing_meal(plan, task, pool)
        elif operator == "add_restaurant":
            yield from self._add_restaurant(plan, task, pool)
        elif operator == "replace_soft_activity_with_meal":
            yield from self._replace_soft_activity_with_meal(plan, task, pool)
        elif operator == "add_attraction":
            yield from self._add_attraction(plan, task, pool)
        elif operator == "replace_hotel":
            yield from self._replace_hotel(plan, task, pool)
        elif operator == "delay_return_for_meals":
            yield from self._delay_return_for_meals(plan, task, pool)
        elif operator == "replace_intercity":
            yield from self._replace_intercity(plan, task, pool)
        elif operator == "replace_restaurant":
            yield from self._replace_restaurant(plan, task, pool)
        elif operator == "replace_attraction":
            yield from self._replace_attraction(plan, task, pool)
        elif operator == "swap_attraction_slots":
            yield from self._swap_attraction_slots(plan, task)
        elif operator == "drop_soft_attraction":
            yield from self._drop_soft_attraction(plan, task, query)
        elif operator == "transport_mode_change":
            yield from self._transport_mode_change(plan, task)
        elif operator == "force_OR_branch":
            yield from self._force_or_branch(plan, task, pool)

    def _search_alns(
        self,
        query: Mapping[str, Any],
        task_ir: TaskIR,
        candidate_pool: CandidatePool,
        repairer: RepairEngine,
        guard: ParsedConstraintGuard,
        best_plan: Dict[str, Any],
        best_score: Tuple[Any, ...],
        best_guard_issues: List[str],
        best_rank: Tuple[Any, ...],
        best_label: str,
        start_scores: List[Dict[str, Any]],
        max_neighbors: int,
        deadline: Optional[float],
    ) -> LocalSearchResult:
        if _alns_package_enabled():
            try:
                return self._search_alns_package(
                    query=query,
                    task_ir=task_ir,
                    candidate_pool=candidate_pool,
                    repairer=repairer,
                    guard=guard,
                    best_plan=best_plan,
                    best_score=best_score,
                    best_guard_issues=best_guard_issues,
                    best_rank=best_rank,
                    best_label=best_label,
                    start_scores=start_scores,
                    max_neighbors=max_neighbors,
                    deadline=deadline,
                )
            except Exception:
                if _env_bool("TPC_V2_ALNS_REQUIRE_PACKAGE", False):
                    raise

        rng = random.Random(_stable_seed(task_ir.uid or (query or {}).get("uid"), self.seed))
        operators = self._operator_names()
        weights = {operator: _alns_initial_weight(operator, best_guard_issues) for operator in operators}
        stats = {
            operator: {
                "selected": 0,
                "evaluated": 0,
                "accepted": 0,
                "best": 0,
                "rejected": 0,
                "empty": 0,
            }
            for operator in operators
        }
        current_plan = copy.deepcopy(best_plan)
        current_score = tuple(best_score)
        current_guard_issues = list(best_guard_issues)
        current_rank = tuple(best_rank)
        current_label = best_label

        improvements: List[Dict[str, Any]] = []
        rejected_samples: List[Dict[str, Any]] = []
        evaluated = 0
        accepted = 0
        rejected = 0
        iteration = 0
        stall = 0
        max_stall = _alns_max_stall(max_neighbors)
        batch_size = _alns_batch_size()
        reaction = _alns_reaction()
        stopped_reason = "local_optimum"

        while evaluated < max_neighbors and not _expired(deadline):
            iteration += 1
            operator = _weighted_choice(weights, rng)
            stats[operator]["selected"] += 1
            raw_neighbors = list(self._operator_neighbors(operator, current_plan, task_ir, candidate_pool, query))
            if not raw_neighbors:
                stats[operator]["empty"] += 1
                _alns_update_weight(weights, operator, 0.05, reaction)
                stall += 1
                if stall >= max_stall:
                    stopped_reason = "stall"
                    break
                continue
            rng.shuffle(raw_neighbors)

            chosen = None
            chosen_rank: Tuple[Any, ...] = tuple()
            chosen_score: Tuple[Any, ...] = tuple()
            chosen_guard_issues: List[str] = []
            chosen_repair_changes: List[str] = []
            chosen_detail: Dict[str, Any] = {}

            for _, neighbor, detail in raw_neighbors[:batch_size]:
                if evaluated >= max_neighbors or _expired(deadline):
                    break
                evaluated += 1
                stats[operator]["evaluated"] += 1
                candidate_plan, score, guard_issues, repair_changes, repair_selected = _repair_neighbor_if_not_worse(
                    query,
                    guard,
                    repairer,
                    neighbor,
                    task_ir,
                    candidate_pool,
                )
                if not guard.allows_transition(current_guard_issues, guard_issues):
                    rejected += 1
                    stats[operator]["rejected"] += 1
                    if len(rejected_samples) < 8:
                        rejected_samples.append(
                            {
                                "operator": operator,
                                "detail": detail,
                                "issues": sorted(set(guard_issues) - set(current_guard_issues))[:8],
                            }
                        )
                    continue
                rank = _guarded_rank(score, guard_issues)
                if chosen is None or rank > chosen_rank:
                    chosen = candidate_plan
                    chosen_rank = rank
                    chosen_score = score
                    chosen_guard_issues = guard_issues
                    chosen_repair_changes = repair_changes
                    chosen_detail = dict(detail or {})
                    chosen_detail["repair_selected"] = repair_selected

            if chosen is None:
                _alns_update_weight(weights, operator, 0.1, reaction)
                stall += 1
                continue

            reward = 0.2
            if chosen_rank > best_rank:
                improvements.append(
                    {
                        "operator": operator,
                        "detail": chosen_detail,
                        "from_score": list(best_score),
                        "to_score": list(chosen_score),
                        "from_constraint_issues": best_guard_issues[:8],
                        "to_constraint_issues": chosen_guard_issues[:8],
                        "repair_changes": chosen_repair_changes,
                        "alns_iteration": iteration,
                    }
                )
                best_plan = copy.deepcopy(chosen)
                best_score = tuple(chosen_score)
                best_guard_issues = list(chosen_guard_issues)
                best_rank = tuple(chosen_rank)
                best_label = operator
                current_plan = copy.deepcopy(chosen)
                current_score = tuple(chosen_score)
                current_guard_issues = list(chosen_guard_issues)
                current_rank = tuple(chosen_rank)
                current_label = operator
                accepted += 1
                stats[operator]["accepted"] += 1
                stats[operator]["best"] += 1
                reward = 8.0
                stall = 0
            else:
                improved_current = chosen_rank > current_rank
                if improved_current or _alns_accept_nonworse(current_score, chosen_score, current_guard_issues, chosen_guard_issues):
                    current_plan = copy.deepcopy(chosen)
                    current_score = tuple(chosen_score)
                    current_guard_issues = list(chosen_guard_issues)
                    current_rank = tuple(chosen_rank)
                    current_label = operator
                    accepted += 1
                    stats[operator]["accepted"] += 1
                    reward = 3.0 if improved_current else 1.0
                    stall = 0
                else:
                    stall += 1

            _alns_update_weight(weights, operator, reward, reaction)
            if evaluated >= max_neighbors:
                stopped_reason = "max_neighbors"
                break
            if stall >= max_stall:
                stopped_reason = "stall"
                break

        if _expired(deadline):
            stopped_reason = "time_budget"

        best_evaluation = None
        if _has_hard_logic(query) and not _expired(deadline):
            best_evaluation = evaluate_one(query, best_plan, lang=self.lang)

        return LocalSearchResult(
            plan=copy.deepcopy(best_plan),
            score=best_score,
            improvements=improvements,
            evaluated_neighbors=evaluated,
            accepted_neighbors=accepted,
            rejected_neighbors=rejected,
            start_scores=start_scores,
            best_label=best_label,
            best_evaluation=best_evaluation,
            stopped_reason=stopped_reason,
            constraint_guard={
                "mode": "alns",
                "final_issue_count": len(best_guard_issues),
                "final_issues": best_guard_issues[:12],
                "rejected_samples": rejected_samples,
                "strict_transition": True,
                "operator_weights": {key: round(value, 4) for key, value in sorted(weights.items())},
                "operator_stats": stats,
                "batch_size": batch_size,
                "current_label": current_label,
            },
        )

    def _search_alns_package(
        self,
        query: Mapping[str, Any],
        task_ir: TaskIR,
        candidate_pool: CandidatePool,
        repairer: RepairEngine,
        guard: ParsedConstraintGuard,
        best_plan: Dict[str, Any],
        best_score: Tuple[Any, ...],
        best_guard_issues: List[str],
        best_rank: Tuple[Any, ...],
        best_label: str,
        start_scores: List[Dict[str, Any]],
        max_neighbors: int,
        deadline: Optional[float],
    ) -> LocalSearchResult:
        backend = _load_alns_backend()
        ALNS = backend["ALNS"]
        SegmentedRouletteWheel = backend["SegmentedRouletteWheel"]
        HillClimbing = backend["HillClimbing"]
        MaxIterations = backend["MaxIterations"]
        MaxRuntime = backend["MaxRuntime"]
        NoImprovement = backend["NoImprovement"]
        np = backend["numpy"]

        seed = _stable_seed(task_ir.uid or (query or {}).get("uid"), self.seed)
        runner = ALNS(np.random.default_rng(seed))
        operator_pairs = _expanded_alns_operator_names(self._operator_names(), best_guard_issues)
        batch_size = _alns_batch_size()
        iterations = _alns_iterations(max_neighbors)
        max_stall = _alns_max_stall(iterations)
        initial_state = _ALNSPlanState(
            plan=copy.deepcopy(best_plan),
            score=tuple(best_score),
            guard_issues=list(best_guard_issues),
            objective_value=_alns_objective(best_score, best_guard_issues, best_plan),
            label=best_label,
        )
        context: Dict[str, Any] = {
            "evaluated": 0,
            "accepted": 0,
            "package_rejected": 0,
            "guard_rejected": 0,
            "empty": 0,
            "rejected_samples": [],
            "improvements": [],
        }

        def make_destroy(operator: str, operator_label: str):
            def destroy(state: _ALNSPlanState, rng: Any, **_: Any) -> _ALNSPlanState:
                raw_neighbors = list(self._operator_neighbors(operator, state.plan, task_ir, candidate_pool, query))
                if not raw_neighbors:
                    context["empty"] += 1
                    return _ALNSPlanState(
                        plan=copy.deepcopy(state.plan),
                        score=tuple(state.score),
                        guard_issues=list(state.guard_issues),
                        objective_value=state.objective(),
                        label=state.label,
                        operator=operator,
                        parent_score=tuple(state.score),
                        parent_guard_issues=list(state.guard_issues),
                        empty_operator=True,
                    )
                selected = _rng_sample(raw_neighbors, min(batch_size, len(raw_neighbors)), rng)
                return _ALNSPlanState(
                    plan=copy.deepcopy(state.plan),
                    score=tuple(state.score),
                    guard_issues=list(state.guard_issues),
                    objective_value=state.objective(),
                    label=state.label,
                    operator=operator,
                    parent_score=tuple(state.score),
                    parent_guard_issues=list(state.guard_issues),
                    pending_neighbors=selected,
                )

            destroy.__name__ = "destroy_{}".format(operator_label)
            return destroy

        def repair_operator(state: _ALNSPlanState, rng: Any, **_: Any) -> _ALNSPlanState:
            if not state.pending_neighbors or _expired(deadline):
                return _rejected_alns_state(state)

            chosen: Optional[_ALNSPlanState] = None
            for operator, neighbor, detail in state.pending_neighbors:
                if _expired(deadline):
                    break
                context["evaluated"] += 1
                candidate_plan, score, guard_issues, repair_changes, repair_selected = _repair_neighbor_if_not_worse(
                    query,
                    guard,
                    repairer,
                    neighbor,
                    task_ir,
                    candidate_pool,
                )
                if not guard.allows_transition(state.guard_issues, guard_issues):
                    context["guard_rejected"] += 1
                    samples = context["rejected_samples"]
                    if len(samples) < 12:
                        samples.append(
                            {
                                "operator": operator,
                                "detail": detail,
                                "issues": sorted(set(guard_issues) - set(state.guard_issues))[:8],
                            }
                        )
                    continue
                candidate_state = _ALNSPlanState(
                    plan=candidate_plan,
                    score=tuple(score),
                    guard_issues=list(guard_issues),
                    objective_value=_alns_objective(score, guard_issues, candidate_plan),
                    label=operator,
                    operator=operator,
                    detail={**dict(detail or {}), "repair_selected": repair_selected},
                    repair_changes=list(repair_changes or []),
                    parent_score=tuple(state.parent_score or state.score),
                    parent_guard_issues=list(state.parent_guard_issues or state.guard_issues),
                )
                if chosen is None or candidate_state.objective() < chosen.objective():
                    chosen = candidate_state
                elif chosen is not None and candidate_state.objective() == chosen.objective() and candidate_state.score > chosen.score:
                    chosen = candidate_state

            if chosen is None:
                return _rejected_alns_state(state)
            return chosen

        repair_operator.__name__ = "repair_guard_score"

        for operator_label, operator in operator_pairs:
            runner.add_destroy_operator(make_destroy(operator, operator_label), name=operator_label)
        runner.add_repair_operator(repair_operator, name="repair_guard_score")

        def on_best(state: _ALNSPlanState, rng: Any, **_: Any) -> None:
            context["accepted"] += 1
            context["improvements"].append(
                {
                    "operator": state.operator,
                    "detail": state.detail,
                    "from_score": list(state.parent_score),
                    "to_score": list(state.score),
                    "from_constraint_issues": list(state.parent_guard_issues)[:8],
                    "to_constraint_issues": list(state.guard_issues)[:8],
                    "repair_changes": state.repair_changes,
                    "objective": state.objective(),
                    "quality": _alns_quality_summary(state.plan),
                }
            )

        def on_better_or_accept(state: _ALNSPlanState, rng: Any, **_: Any) -> None:
            context["accepted"] += 1

        def on_reject(state: _ALNSPlanState, rng: Any, **_: Any) -> None:
            context["package_rejected"] += 1

        runner.on_best(on_best)
        runner.on_better(on_better_or_accept)
        runner.on_accept(on_better_or_accept)
        runner.on_reject(on_reject)

        criteria: List[Any] = [MaxIterations(iterations), NoImprovement(max_stall)]
        if deadline is not None:
            criteria.append(MaxRuntime(max(0.001, deadline - time.time())))

        selector = SegmentedRouletteWheel(
            [8.0, 3.0, 1.0, 0.05],
            max(0.0, min(1.0, 1.0 - _alns_reaction())),
            _alns_segment_length(),
            len(runner.destroy_operators),
            len(runner.repair_operators),
        )
        result = runner.iterate(initial_state, selector, HillClimbing(), _ALNSAnyStop(criteria))
        best_state = result.best_state

        best_evaluation = None
        if _has_hard_logic(query) and not _expired(deadline):
            best_evaluation = evaluate_one(query, best_state.plan, lang=self.lang)

        stats = result.statistics
        stopped_reason = "time_budget" if _expired(deadline) else "package_alns_complete"
        return LocalSearchResult(
            plan=copy.deepcopy(best_state.plan),
            score=tuple(best_state.score),
            improvements=list(context["improvements"]),
            evaluated_neighbors=int(context["evaluated"]),
            accepted_neighbors=int(context["accepted"]),
            rejected_neighbors=int(context["guard_rejected"]) + int(context["package_rejected"]),
            start_scores=start_scores,
            best_label=best_state.label,
            best_evaluation=best_evaluation,
            stopped_reason=stopped_reason,
            constraint_guard={
                "mode": "alns_package",
                "package": "alns",
                "final_issue_count": len(best_state.guard_issues),
                "final_issues": list(best_state.guard_issues)[:12],
                "rejected_samples": list(context["rejected_samples"])[:12],
                "strict_transition": True,
                "batch_size": batch_size,
                "iterations": iterations,
                "max_stall": max_stall,
                "operator_repeats": _alns_operator_repeat_summary(operator_pairs),
                "destroy_operator_counts": _operator_counts(stats.destroy_operator_counts),
                "repair_operator_counts": _operator_counts(stats.repair_operator_counts),
                "objective_start": initial_state.objective(),
                "objective_best": best_state.objective(),
                "quality_best": _alns_quality_summary(best_state.plan),
                "guard_rejected": int(context["guard_rejected"]),
                "package_rejected": int(context["package_rejected"]),
                "empty_operator_calls": int(context["empty"]),
            },
        )

    def _add_restaurant(
        self,
        plan: Mapping[str, Any],
        task: TaskIR,
        pool: CandidatePool,
    ) -> Iterable[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
        allowed_cuisines = _constraint_values(task, ConstraintKind.RESTAURANT_CUISINE.value, forbid=False)
        used = _used_positions(plan)
        itinerary = plan.get("itinerary", []) or []
        day_count = len(itinerary)
        yielded = 0
        for day_index, day in _days_with_indices(plan):
            present = {activity.get("type") for activity in day.get("activities", []) or [] if isinstance(activity, Mapping)}
            if sum(1 for meal in present if meal in {"breakfast", "lunch", "dinner"}) >= 3:
                continue
            for meal in ("breakfast", "lunch", "dinner"):
                if meal in present:
                    continue
                for start, end in _meal_slots_for_day(day, meal, day_index, day_count):
                    if not _slot_available(day, start, end):
                        continue
                    if not _slot_allowed_by_day_anchors(day, start, end, day_index, day_count):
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
                        activity = _restaurant_activity(candidate, task, meal)
                        activity["start_time"] = start
                        activity["end_time"] = end
                        if not _candidate_open_for_activity(candidate, activity):
                            continue
                        ranked.append((self._adjacent_distance(name, adjacent, task), _candidate_price(candidate), name, candidate))
                    for _, price, name, candidate in sorted(ranked, key=lambda item: item[:3])[: max(2, _operator_pool_limit(2))]:
                        neighbor = _copy_plan(plan)
                        activity = _restaurant_activity(candidate, task, meal)
                        activity["start_time"] = start
                        activity["end_time"] = end
                        neighbor["itinerary"][day_index].setdefault("activities", []).append(activity)
                        _sort_day(neighbor["itinerary"][day_index])
                        yield (
                            "add_restaurant",
                            neighbor,
                            {"meal": meal, "name": name, "price": price, "start_time": start, "end_time": end},
                        )
                        yielded += 1
                        if yielded >= _operator_pool_limit(24):
                            return

    def _fill_missing_meal(
        self,
        plan: Mapping[str, Any],
        task: TaskIR,
        pool: CandidatePool,
    ) -> Iterable[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
        allowed_cuisines = _constraint_values(task, ConstraintKind.RESTAURANT_CUISINE.value, forbid=False)
        used = _used_positions(plan)
        itinerary = plan.get("itinerary", []) or []
        day_count = len(itinerary)
        day_rows: List[Tuple[int, int, Mapping[str, Any], List[str]]] = []
        for day_index, day in _days_with_indices(plan):
            present = {activity.get("type") for activity in day.get("activities", []) or [] if isinstance(activity, Mapping)}
            meal_count = sum(1 for meal in present if meal in {"breakfast", "lunch", "dinner"})
            missing = [meal for meal in ("breakfast", "lunch", "dinner") if meal not in present]
            if missing:
                day_rows.append((meal_count, day_index, day, missing))

        yielded = 0
        per_slot_limit = max(2, _operator_pool_limit(3))
        for _, day_index, day, missing in sorted(day_rows, key=lambda item: (item[0], item[1])):
            for meal in missing:
                for slot_index, (start, end) in enumerate(_meal_slots_for_day(day, meal, day_index, day_count)):
                    if not _slot_allowed_by_day_anchors(day, start, end, day_index, day_count):
                        continue
                    if not _slot_available(day, start, end):
                        continue

                    adjacent = _slot_adjacent_positions(day, start, end)
                    ranked: List[Tuple[float, float, str, Mapping[str, Any]]] = []
                    for candidate in pool.restaurant_options:
                        name = _candidate_name(candidate)
                        if not name or normalize_token(name) in used:
                            continue
                        if _candidate_forbidden(task, candidate, "restaurant"):
                            continue
                        cuisine = normalize_token(_candidate_get(candidate, "cuisine", "type", "restaurant_type"))
                        if allowed_cuisines and not _matches_any(cuisine, allowed_cuisines):
                            continue
                        activity = _restaurant_activity(candidate, task, meal)
                        activity["start_time"] = start
                        activity["end_time"] = end
                        if not _candidate_open_for_activity(candidate, activity):
                            continue
                        ranked.append((self._adjacent_distance(name, adjacent, task), _candidate_price(candidate), name, candidate))

                    for _, price, name, candidate in sorted(ranked, key=lambda item: item[:3])[:per_slot_limit]:
                        neighbor = _copy_plan(plan)
                        activity = _restaurant_activity(candidate, task, meal)
                        activity["start_time"] = start
                        activity["end_time"] = end
                        neighbor["itinerary"][day_index].setdefault("activities", []).append(activity)
                        _sort_day(neighbor["itinerary"][day_index])
                        yield (
                            "fill_missing_meal",
                            neighbor,
                            {
                                "meal": meal,
                                "name": name,
                                "price": price,
                                "start_time": start,
                                "slot_index": slot_index,
                                "source": "restaurant_pool",
                            },
                        )
                        yielded += 1
                        if yielded >= _operator_pool_limit(72):
                            return

                    if meal == "breakfast" and _env_bool("TPC_V2_ALNS_ALLOW_HOTEL_BREAKFAST", True):
                        activity = _hotel_breakfast_activity(plan, day_index, task, start, end)
                        if activity is None:
                            continue
                        neighbor = _copy_plan(plan)
                        neighbor["itinerary"][day_index].setdefault("activities", []).append(activity)
                        _sort_day(neighbor["itinerary"][day_index])
                        yield (
                            "fill_missing_meal",
                            neighbor,
                            {
                                "meal": meal,
                                "name": activity.get("position"),
                                "price": 0.0,
                                "start_time": start,
                                "slot_index": slot_index,
                                "source": "hotel_breakfast",
                            },
                        )
                        yielded += 1
                        if yielded >= _operator_pool_limit(72):
                            return

    def _replace_soft_activity_with_meal(
        self,
        plan: Mapping[str, Any],
        task: TaskIR,
        pool: CandidatePool,
    ) -> Iterable[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
        allowed_cuisines = _constraint_values(task, ConstraintKind.RESTAURANT_CUISINE.value, forbid=False)
        used = _used_positions(plan)
        itinerary = plan.get("itinerary", []) or []
        day_count = len(itinerary)
        yielded = 0
        per_slot_limit = max(2, _operator_pool_limit(4))

        for day_index, day in _days_with_indices(plan):
            activities = day.get("activities", []) or []
            present = {activity.get("type") for activity in activities if isinstance(activity, Mapping)}
            missing_meals = [meal for meal in ("breakfast", "lunch", "dinner") if meal not in present]
            if not missing_meals:
                continue
            replaceable = [
                (activity_index, activity)
                for activity_index, activity in enumerate(activities)
                if isinstance(activity, Mapping)
                and activity.get("type") == "attraction"
                and not _protected_activity(task, activity)
            ]
            replaceable.sort(
                key=lambda item: (
                    _meal_window_distance(item[1], missing_meals),
                    -parse_time(item[1].get("end_time")),
                    _activity_price(item[1]),
                )
            )
            for activity_index, activity in replaceable[: _operator_pool_limit(10)]:
                for meal in missing_meals:
                    slot = _meal_replacement_slot(activity, meal, day, day_index, day_count)
                    if slot is None:
                        continue
                    start, end = slot
                    adjacent = _replacement_adjacent_positions(day, activity_index)
                    ranked: List[Tuple[float, float, str, Mapping[str, Any]]] = []
                    for candidate in pool.restaurant_options:
                        name = _candidate_name(candidate)
                        if not name or normalize_token(name) in used:
                            continue
                        if _candidate_forbidden(task, candidate, "restaurant"):
                            continue
                        cuisine = normalize_token(_candidate_get(candidate, "cuisine", "type", "restaurant_type"))
                        if allowed_cuisines and not _matches_any(cuisine, allowed_cuisines):
                            continue
                        meal_activity = _restaurant_activity(candidate, task, meal)
                        meal_activity["start_time"] = start
                        meal_activity["end_time"] = end
                        if not _candidate_open_for_activity(candidate, meal_activity):
                            continue
                        ranked.append((self._adjacent_distance(name, adjacent, task), _candidate_price(candidate), name, candidate))

                    for _, price, name, candidate in sorted(ranked, key=lambda item: item[:3])[:per_slot_limit]:
                        neighbor = _copy_plan(plan)
                        meal_activity = _restaurant_activity(candidate, task, meal)
                        meal_activity["start_time"] = start
                        meal_activity["end_time"] = end
                        _replace_activity(neighbor, day_index, activity_index, meal_activity)
                        _sort_day(neighbor["itinerary"][day_index])
                        yield (
                            "replace_soft_activity_with_meal",
                            neighbor,
                            {
                                "meal": meal,
                                "name": name,
                                "price": price,
                                "start_time": start,
                                "end_time": end,
                                "replaced": activity.get("position"),
                            },
                        )
                        yielded += 1
                        if yielded >= _operator_pool_limit(72):
                            return

                        restored_neighbor = _copy_plan(neighbor)
                        restored = _restore_activity_after_meal(
                            restored_neighbor,
                            task,
                            activity,
                            day_index,
                            start,
                            end,
                        )
                        if restored:
                            yield (
                                "replace_soft_activity_with_meal",
                                restored_neighbor,
                                {
                                    "meal": meal,
                                    "name": name,
                                    "price": price,
                                    "start_time": start,
                                    "end_time": end,
                                    "replaced": activity.get("position"),
                                    "restored_attraction": True,
                                },
                            )
                            yielded += 1
                            if yielded >= _operator_pool_limit(72):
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
                for _, price, name, candidate in sorted(ranked, key=lambda item: item[:3])[: max(2, _operator_pool_limit(2))]:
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
                    if yielded >= _operator_pool_limit(24):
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
        required_names = _constraint_values(task, ConstraintKind.HOTEL_NAME.value, forbid=False)

        options = sorted(pool.hotel_options, key=lambda item: (_hotel_plan_distance(item, plan, task, self.env_adapter), _candidate_price(item)))
        for candidate in options[: _operator_pool_limit(12)]:
            if _candidate_forbidden(task, candidate, "hotel"):
                continue
            if required_names and not _matches_any(_candidate_name(candidate), required_names):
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
            for candidate in candidates[: _operator_pool_limit(8)]:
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

    def _delay_return_for_meals(
        self,
        plan: Mapping[str, Any],
        task: TaskIR,
        pool: CandidatePool,
    ) -> Iterable[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
        ref = _return_intercity_ref(plan)
        if ref is None:
            return
        day_index, activity_index, current = ref
        current_start = parse_time(current.get("start_time"))
        current_mode = current.get("type") or _intercity_mode(current)
        if current_start >= parse_time("14:30"):
            return
        candidates = [
            candidate
            for candidate in pool.intercity_options
            if _direction(candidate) in {"return", ""}
            and _intercity_allowed(task, candidate, "return")
            and _intercity_mode(candidate) == current_mode
            and parse_time(_candidate_get(candidate, "begin_time", "BeginTime", "start_time")) >= current_start + 45
        ]
        ranked = sorted(
            candidates,
            key=lambda item: (
                -_return_meal_capacity(plan, day_index, item),
                _candidate_price(item),
                parse_time(_candidate_get(item, "begin_time", "BeginTime", "start_time")),
            ),
        )
        yielded = 0
        for candidate in ranked[: _operator_pool_limit(10)]:
            neighbor = _copy_plan(plan)
            _replace_activity(neighbor, day_index, activity_index, _intercity_activity(candidate, task, "return"))
            inserted = self._insert_best_missing_meals(neighbor, task, pool, day_index)
            if not inserted:
                continue
            _sort_day(neighbor["itinerary"][day_index])
            yield (
                "delay_return_for_meals",
                neighbor,
                {
                    "id": _candidate_get(candidate, "id", "TrainID", "FlightID"),
                    "price": _candidate_price(candidate),
                    "departure": _candidate_get(candidate, "begin_time", "BeginTime", "start_time"),
                    "inserted_meals": inserted,
                },
            )
            yielded += 1
            if yielded >= _operator_pool_limit(18):
                return

    def _insert_best_missing_meals(
        self,
        plan: Dict[str, Any],
        task: TaskIR,
        pool: CandidatePool,
        day_index: int,
    ) -> List[Dict[str, Any]]:
        itinerary = plan.get("itinerary", []) or []
        if day_index < 0 or day_index >= len(itinerary):
            return []
        day = itinerary[day_index]
        if not isinstance(day, dict):
            return []
        allowed_cuisines = _constraint_values(task, ConstraintKind.RESTAURANT_CUISINE.value, forbid=False)
        inserted: List[Dict[str, Any]] = []
        for meal in ("breakfast", "lunch", "dinner"):
            present = {activity.get("type") for activity in day.get("activities", []) or [] if isinstance(activity, Mapping)}
            if meal in present:
                continue
            slot = _first_available_meal_slot(day, meal, day_index, len(itinerary))
            if slot is None:
                continue
            start, end = slot
            adjacent = _slot_adjacent_positions(day, start, end)
            used = _used_positions(plan)
            ranked: List[Tuple[float, float, str, Mapping[str, Any]]] = []
            for candidate in pool.restaurant_options:
                name = _candidate_name(candidate)
                if not name or normalize_token(name) in used:
                    continue
                if _candidate_forbidden(task, candidate, "restaurant"):
                    continue
                cuisine = normalize_token(_candidate_get(candidate, "cuisine", "type", "restaurant_type"))
                if allowed_cuisines and not _matches_any(cuisine, allowed_cuisines):
                    continue
                activity = _restaurant_activity(candidate, task, meal)
                activity["start_time"] = start
                activity["end_time"] = end
                if not _candidate_open_for_activity(candidate, activity):
                    continue
                ranked.append((self._adjacent_distance(name, adjacent, task), _candidate_price(candidate), name, candidate))
            if ranked:
                _, price, name, candidate = sorted(ranked, key=lambda item: item[:3])[0]
                activity = _restaurant_activity(candidate, task, meal)
                activity["start_time"] = start
                activity["end_time"] = end
                day.setdefault("activities", []).append(activity)
                _sort_day(day)
                inserted.append({"meal": meal, "name": name, "price": price, "start_time": start, "end_time": end})
                continue
            if meal == "breakfast" and _env_bool("TPC_V2_ALNS_ALLOW_HOTEL_BREAKFAST", True):
                activity = _hotel_breakfast_activity(plan, day_index, task, start, end)
                if activity is not None:
                    day.setdefault("activities", []).append(activity)
                    _sort_day(day)
                    inserted.append(
                        {
                            "meal": meal,
                            "name": activity.get("position"),
                            "price": 0.0,
                            "start_time": start,
                            "end_time": end,
                            "source": "hotel_breakfast",
                        }
                    )
        return inserted

    def _replace_restaurant(
        self,
        plan: Mapping[str, Any],
        task: TaskIR,
        pool: CandidatePool,
    ) -> Iterable[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
        for day_index, activity_index, activity in _activities_with_indices(plan):
            if activity.get("type") not in {"breakfast", "lunch", "dinner"}:
                continue
            if _protected_activity(task, activity):
                continue
            meal = activity.get("type", "lunch")
            current_candidate = _candidate_by_name(pool.restaurant_options, activity.get("position"))
            current_cuisine = normalize_token(_candidate_get(current_candidate or {}, "cuisine", "type", "restaurant_type"))
            adjacent = _adjacent_positions(plan, day_index, activity_index)
            current_score = (self._adjacent_distance(activity.get("position"), adjacent, task), _activity_price(activity))
            for candidate in sorted(pool.restaurant_options, key=lambda item: (_candidate_price(item), _candidate_name(item)))[: _operator_pool_limit(18)]:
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
        allowed_types = _constraint_values(task, ConstraintKind.ATTRACTION_TYPE.value, forbid=False)
        for day_index, activity_index, activity in _activities_with_indices(plan):
            if activity.get("type") != "attraction":
                continue
            if _protected_activity(task, activity):
                continue
            current_candidate = _candidate_by_name(pool.attraction_options, activity.get("position"))
            current_type = normalize_token(_candidate_get(current_candidate or {}, "type", "attraction_type", "category"))
            current_price = _activity_price(activity)
            for candidate in sorted(pool.attraction_options, key=lambda item: (_candidate_price(item), _candidate_name(item)))[: _operator_pool_limit(20)]:
                if _candidate_forbidden(task, candidate, "attraction"):
                    continue
                cand_type = normalize_token(_candidate_get(candidate, "type", "attraction_type", "category"))
                if allowed_types and not _matches_any(cand_type, allowed_types):
                    continue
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
        task: TaskIR,
    ) -> Iterable[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
        attractions = [
            (day_index, activity_index, activity)
            for day_index, activity_index, activity in _activities_with_indices(plan)
            if activity.get("type") == "attraction" and not _protected_activity(task, activity)
        ]
        for left, right in list(_stable_pairs(attractions))[: _operator_pool_limit(16)]:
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
        attractions = [
            (day_index, activity_index, activity)
            for day_index, activity_index, activity in _activities_with_indices(plan)
            if activity.get("type") == "attraction" and not _protected_activity(task, activity)
        ]
        attractions = sorted(attractions, key=lambda item: (_activity_price(item[2]), parse_time(item[2].get("start_time"))), reverse=True)
        for day_index, activity_index, activity in attractions[: _operator_pool_limit(8)]:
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
        return (0, 0, 0, -10_000_000.0, 0.0, 0.0, 0.0, 0.0, 0.0, -10_000_000.0, -10_000_000.0)


def _repair_neighbor_if_not_worse(
    query: Mapping[str, Any],
    guard: ParsedConstraintGuard,
    repairer: RepairEngine,
    neighbor: Mapping[str, Any],
    task_ir: TaskIR,
    candidate_pool: CandidatePool,
) -> Tuple[Dict[str, Any], Tuple[Any, ...], List[str], List[str], bool]:
    raw_plan = copy.deepcopy(dict(neighbor or {}))
    raw_guard_issues = guard.issues(raw_plan)
    raw_score = _safe_score(query, raw_plan)
    raw_rank = _guarded_rank(raw_score, raw_guard_issues)

    repaired = repairer.repair(neighbor, task_ir, candidate_pool, max_rounds=2)
    repaired_plan = copy.deepcopy(repaired.metadata.get("plan_json", neighbor))
    repaired_guard_issues = guard.issues(repaired_plan)
    repaired_score = _safe_score(query, repaired_plan)
    repaired_rank = _guarded_rank(repaired_score, repaired_guard_issues)
    if repaired_rank >= raw_rank:
        return repaired_plan, repaired_score, repaired_guard_issues, list(repaired.changes or []), True
    return raw_plan, raw_score, raw_guard_issues, [], False


def _alns_enabled() -> bool:
    return _env_bool("TPC_V2_LOCAL_SEARCH_ALNS", True)


def _alns_package_enabled() -> bool:
    backend = os.environ.get("TPC_V2_ALNS_BACKEND", "package").strip().casefold()
    return backend != "manual" and _env_bool("TPC_V2_ALNS_USE_PACKAGE", True)


def _alns_batch_size() -> int:
    return max(1, int(_env_int("TPC_V2_ALNS_CANDIDATES_PER_OPERATOR", 4)))


def _alns_iterations(max_neighbors: int) -> int:
    return max(1, int(_env_int("TPC_V2_ALNS_ITERATIONS", max(1, int(max_neighbors or 1)))))


def _alns_segment_length() -> int:
    return max(1, int(_env_int("TPC_V2_ALNS_SEGMENT_LENGTH", 8)))


def _alns_reaction() -> float:
    return min(1.0, max(0.01, _env_float("TPC_V2_ALNS_REACTION", 0.25)))


def _alns_max_stall(max_neighbors: int) -> int:
    return max(3, int(_env_int("TPC_V2_ALNS_MAX_STALL", max(12, max_neighbors // 2))))


def _alns_operator_pool_factor() -> float:
    return max(1.0, _env_float("TPC_V2_ALNS_OPERATOR_POOL_FACTOR", 2.0))


def _operator_pool_limit(base: int) -> int:
    if _env_bool("TPC_V2_ALNS_FULL_CANDIDATES", False):
        return max(int(base), int(_env_int("TPC_V2_ALNS_FULL_CANDIDATE_LIMIT", 100000)))
    return max(int(base), int(math.ceil(float(base) * _alns_operator_pool_factor())))


def _alns_accept_nonworse(
    current_score: Tuple[Any, ...],
    candidate_score: Tuple[Any, ...],
    current_guard_issues: Sequence[str],
    candidate_guard_issues: Sequence[str],
) -> bool:
    if set(candidate_guard_issues or []) - set(current_guard_issues or []):
        return False
    if not _env_bool("TPC_V2_ALNS_ACCEPT_NONWORSE", False):
        return False
    current = tuple(current_score or ())
    candidate = tuple(candidate_score or ())
    if len(current) < 4 or len(candidate) < 4:
        return candidate >= current
    if candidate[:3] < current[:3]:
        return False
    tolerance = max(0.0, _env_float("TPC_V2_ALNS_ACCEPTANCE_TOLERANCE", 0.0))
    return float(candidate[3]) + tolerance >= float(current[3])


def _alns_update_weight(weights: Dict[str, float], operator: str, reward: float, reaction: float) -> None:
    current = float(weights.get(operator, 1.0))
    updated = (1.0 - reaction) * current + reaction * max(0.01, float(reward))
    weights[operator] = min(20.0, max(0.05, updated))


def _alns_initial_weight(operator: str, guard_issues: Sequence[str]) -> float:
    quality_priors = {
        "fill_missing_meal": 2.4,
        "replace_soft_activity_with_meal": 2.2,
        "add_attraction": 1.8,
        "add_restaurant": 1.6,
        "delay_return_for_meals": 1.5,
        "swap_attraction_slots": 1.2,
        "transport_mode_change": 1.1,
        "replace_hotel": 1.0,
        "replace_intercity": 1.0,
        "replace_restaurant": 0.9,
        "replace_attraction": 0.9,
        "drop_soft_attraction": 0.6,
        "force_OR_branch": 1.0,
    }
    weight = quality_priors.get(operator, 1.0)
    issue_text = " ".join(guard_issues or [])
    if issue_text:
        if operator == "force_OR_branch" and "or_group" in issue_text:
            weight += 2.0
        if operator == "replace_hotel" and "hotel" in issue_text:
            weight += 1.5
        if operator in {"replace_intercity", "delay_return_for_meals"} and "intercity" in issue_text:
            weight += 1.5
        if operator == "transport_mode_change" and ("innercity" in issue_text or "distance_mode" in issue_text):
            weight += 1.5
        if operator in {"add_attraction", "replace_attraction"} and "attraction" in issue_text:
            weight += 1.0
        if operator in {"fill_missing_meal", "add_restaurant", "replace_soft_activity_with_meal", "delay_return_for_meals", "replace_restaurant"} and ("restaurant" in issue_text or "meal" in issue_text):
            weight += 1.0
    return weight


def _expanded_alns_operator_names(operators: Sequence[str], guard_issues: Sequence[str]) -> List[Tuple[str, str]]:
    expanded: List[Tuple[str, str]] = []
    for operator in operators:
        repeats = _alns_operator_repeats(operator, guard_issues)
        for index in range(repeats):
            label = operator if repeats == 1 else "{}__{}".format(operator, index + 1)
            expanded.append((label, operator))
    return expanded


def _alns_operator_repeats(operator: str, guard_issues: Sequence[str]) -> int:
    if not _env_bool("TPC_V2_ALNS_WEIGHTED_OPERATOR_REPEATS", True):
        return 1
    base = {
        "fill_missing_meal": 6,
        "replace_soft_activity_with_meal": 5,
        "add_restaurant": 4,
        "add_attraction": 3,
        "swap_attraction_slots": 2,
        "transport_mode_change": 2,
        "replace_hotel": 1,
        "delay_return_for_meals": 3,
        "replace_intercity": 1,
        "replace_restaurant": 2,
        "replace_attraction": 2,
        "drop_soft_attraction": 1,
        "force_OR_branch": 1,
    }.get(operator, 1)
    issue_text = " ".join(guard_issues or [])
    if operator == "force_OR_branch" and "or_group" in issue_text:
        base += 2
    if operator == "fill_missing_meal" and ("restaurant" in issue_text or "meal" in issue_text):
        base += 2
    if operator == "replace_soft_activity_with_meal" and ("restaurant" in issue_text or "meal" in issue_text):
        base += 2
    if operator == "add_restaurant" and ("restaurant" in issue_text or "meal" in issue_text):
        base += 2
    if operator == "delay_return_for_meals" and ("restaurant" in issue_text or "meal" in issue_text):
        base += 2
    if operator == "add_attraction" and "attraction" in issue_text:
        base += 2
    return max(1, min(8, int(_env_int("TPC_V2_ALNS_OPERATOR_REPEAT_{}".format(operator.upper()), base))))


def _alns_operator_repeat_summary(operator_pairs: Sequence[Tuple[str, str]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for _, operator in operator_pairs:
        counts[operator] = counts.get(operator, 0) + 1
    return counts


def _load_alns_backend() -> Dict[str, Any]:
    mpl_dir = os.environ.setdefault("MPLCONFIGDIR", "/tmp/chinatravel_mplconfig")
    try:
        os.makedirs(mpl_dir, exist_ok=True)
    except Exception:
        pass
    import numpy as np
    from alns import ALNS
    from alns.accept import HillClimbing
    from alns.select import SegmentedRouletteWheel
    from alns.stop import MaxIterations, MaxRuntime, NoImprovement

    return {
        "numpy": np,
        "ALNS": ALNS,
        "SegmentedRouletteWheel": SegmentedRouletteWheel,
        "HillClimbing": HillClimbing,
        "MaxIterations": MaxIterations,
        "MaxRuntime": MaxRuntime,
        "NoImprovement": NoImprovement,
    }


def _rng_sample(items: Sequence[Any], count: int, rng: Any) -> List[Any]:
    if count >= len(items):
        indices = list(range(len(items)))
    else:
        indices = [int(index) for index in rng.choice(len(items), size=count, replace=False)]
    return [items[index] for index in indices]


def _rejected_alns_state(state: _ALNSPlanState) -> _ALNSPlanState:
    return _ALNSPlanState(
        plan=copy.deepcopy(state.plan),
        score=tuple(state.score),
        guard_issues=list(state.guard_issues),
        objective_value=max(1.0e15, state.objective() + 1.0e9),
        label=state.label,
        operator=state.operator,
        detail=dict(state.detail or {}),
        parent_score=tuple(state.parent_score or state.score),
        parent_guard_issues=list(state.parent_guard_issues or state.guard_issues),
        rejected_by_guard=True,
    )


def _alns_objective(score: Sequence[Any], guard_issues: Sequence[str], plan: Mapping[str, Any]) -> float:
    score = tuple(score or ())
    schema = _numeric_score_slot(score, 0)
    commonsense = _numeric_score_slot(score, 1)
    hard_logic = _numeric_score_slot(score, 2)
    hard_penalty = (1.0 - schema) * 1.0e9 + (1.0 - commonsense) * 1.0e8 + (1.0 - hard_logic) * 1.0e7
    guard_penalty = len(set(guard_issues or [])) * 1.0e10
    quality = _alns_quality_value(plan)
    return guard_penalty + hard_penalty - quality * 100000.0 + _plan_cost(plan) * 0.01


def _numeric_score_slot(score: Sequence[Any], index: int) -> float:
    try:
        return max(0.0, min(1.0, float(score[index])))
    except Exception:
        return 0.0


def _alns_quality_value(plan: Mapping[str, Any]) -> float:
    summary = _alns_quality_summary(plan)
    return (
        _env_float("TPC_V2_SCORE_WEIGHT_DDR", 2.2) * float(summary["ddr_score"])
        + _env_float("TPC_V2_SCORE_WEIGHT_DAV", 1.25) * float(summary["dav_score"])
        + _env_float("TPC_V2_SCORE_WEIGHT_ATT", 1.0) * float(summary["att_score"])
        + 0.03 * float(summary["avg_meals_per_day"])
        + 0.02 * float(summary["avg_attractions_per_day"])
    )


def _alns_quality_summary(plan: Mapping[str, Any]) -> Dict[str, float]:
    days = max(1, len(plan.get("itinerary", []) or []) if isinstance(plan, Mapping) else 1)
    attraction_count = sum(1 for _, _, activity in _activities_with_indices(plan) if activity.get("type") == "attraction")
    meal_count = sum(1 for _, _, activity in _activities_with_indices(plan) if activity.get("type") in {"breakfast", "lunch", "dinner"})
    avg_attractions = attraction_count / float(days)
    avg_meals = meal_count / float(days)
    att = _average_transport_minutes(plan)
    att_score = _local_att_score(att)
    return {
        "avg_attractions_per_day": round(avg_attractions, 4),
        "avg_meals_per_day": round(avg_meals, 4),
        "dav_score": round(max(0.0, min(1.0, avg_attractions / 4.0)), 6),
        "ddr_score": round(max(0.0, min(1.0, avg_meals / 3.0)), 6),
        "att_minutes": round(att, 4),
        "att_score": round(att_score, 6),
    }


def _average_transport_minutes(plan: Mapping[str, Any]) -> float:
    total = 0.0
    count = 0
    for _, _, activity in _activities_with_indices(plan):
        transports = [segment for segment in activity.get("transports", []) or [] if isinstance(segment, Mapping)]
        if not transports:
            continue
        count += 1
        for segment in transports:
            total += max(0.0, parse_time(segment.get("end_time")) - parse_time(segment.get("start_time")))
    return total / float(count) if count else -1.0


def _local_att_score(avg_transport_minutes: float) -> float:
    if avg_transport_minutes < 0:
        return 1.0
    score = (-1.0 / 105.0) * float(avg_transport_minutes or 0.0) + (8.0 / 7.0)
    return max(0.0, min(1.0, score))


def _operator_counts(counts: Mapping[str, Sequence[Any]]) -> Dict[str, List[int]]:
    return {str(key): [int(value) for value in values] for key, values in dict(counts or {}).items()}


def _weighted_choice(weights: Mapping[str, float], rng: random.Random) -> str:
    items = list(weights.items())
    total = sum(max(0.0, float(weight)) for _, weight in items)
    if total <= 0:
        return items[0][0]
    threshold = rng.random() * total
    cumulative = 0.0
    for operator, weight in items:
        cumulative += max(0.0, float(weight))
        if cumulative >= threshold:
            return operator
    return items[-1][0]


def _stable_seed(uid: Any, seed: int) -> int:
    text = "{}:{}".format(clean_text(uid), int(seed or 0))
    total = 0
    for char in text:
        total = (total * 131 + ord(char)) % (2**31 - 1)
    return total


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    return str(value).strip().casefold() in {"1", "true", "yes", "y", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value in (None, ""):
        return int(default)
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value in (None, ""):
        return float(default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _guarded_rank(score: Tuple[Any, ...], guard_issues: Sequence[str]) -> Tuple[Any, ...]:
    return (-len(set(guard_issues or [])),) + tuple(score or ())


def _top_level_issues(plan: Mapping[str, Any], task: TaskIR) -> List[str]:
    issues = []
    itinerary = plan.get("itinerary", []) or []
    if task.days and len(itinerary) != max(1, int(task.days)):
        issues.append("top_level:day_count")
    if task.people_number and int(plan.get("people_number") or 0) != max(1, int(task.people_number)):
        issues.append("top_level:people_number")
    for key in ("start_city", "target_city"):
        expected = clean_text(getattr(task, key, "") or "")
        actual = clean_text(plan.get(key) or "")
        if expected and normalize_token(expected) != normalize_token(actual):
            issues.append("top_level:{}".format(key))
    return issues


def _constraint_issues(
    plan: Mapping[str, Any],
    task: TaskIR,
    pool: CandidatePool,
    constraint: ConstraintIR,
    env_adapter: Optional[Any],
) -> List[str]:
    kind = str(constraint.kind or "")
    operator = str(constraint.operator or Operator.REQUIRE_ANY.value)
    if operator == Operator.UNKNOWN.value:
        operator = Operator.LEQ.value if kind in _BUDGET_KINDS else Operator.REQUIRE_ANY.value
    if kind == ConstraintKind.UNKNOWN.value or operator == Operator.PREFER.value:
        return []
    if kind in _NAME_KINDS:
        return _name_constraint_issues(plan, constraint, kind, operator)
    if kind in _PROPERTY_KINDS:
        return _property_constraint_issues(plan, pool, constraint, kind, operator)
    if kind == ConstraintKind.ROOM_TYPE.value:
        return _room_constraint_issues(plan, constraint, operator)
    if kind == ConstraintKind.HOTEL_NEAR_POI.value:
        return _hotel_near_poi_issues(plan, task, pool, constraint, env_adapter)
    if kind == ConstraintKind.VISIT_TIME_WINDOW.value:
        return _visit_time_window_issues(plan, pool, constraint)
    if kind == ConstraintKind.VISIT_ORDER.value or kind == "visit_order":
        return _visit_order_issues(plan, constraint)
    if kind == ConstraintKind.INTERCITY_MODE.value:
        return _intercity_mode_issues(plan, constraint, operator)
    if kind == ConstraintKind.INNERCITY_MODE.value:
        return _innercity_mode_issues(plan, constraint, operator)
    if kind == ConstraintKind.IF_DISTANCE_GT_MODE.value:
        return _distance_mode_issues(plan, task, constraint, env_adapter)
    if kind in _BUDGET_KINDS and operator == Operator.LEQ.value:
        limit = _optional_float(constraint.value)
        if limit is None:
            return []
        cost = _plan_cost_for_budget_kind(plan, kind)
        if cost > limit + 1e-6:
            return ["budget:{}:{:.2f}>{:.2f}".format(kind, cost, limit)]
    return []


def _name_constraint_issues(
    plan: Mapping[str, Any],
    constraint: ConstraintIR,
    kind: str,
    operator: str,
) -> List[str]:
    values = _string_values(constraint.value)
    present = _activity_names(plan, _NAME_KINDS[kind])
    return _set_constraint_issues(kind, operator, values, present)


def _property_constraint_issues(
    plan: Mapping[str, Any],
    pool: CandidatePool,
    constraint: ConstraintIR,
    kind: str,
    operator: str,
) -> List[str]:
    spec = _PROPERTY_KINDS[kind]
    values = _string_values(constraint.value)
    present = _activity_property_values(plan, pool, spec["types"], spec["records"], spec["keys"])
    return _set_constraint_issues(kind, operator, values, present)


def _room_constraint_issues(plan: Mapping[str, Any], constraint: ConstraintIR, operator: str) -> List[str]:
    values = [_room_type_value(value) for value in _string_values(constraint.value)]
    present = [_room_type(activity) for _, _, activity in _activities_with_indices(plan) if activity.get("type") == "accommodation"]
    return _set_constraint_issues(ConstraintKind.ROOM_TYPE.value, operator, values, present)


def _hotel_near_poi_issues(
    plan: Mapping[str, Any],
    task: TaskIR,
    pool: CandidatePool,
    constraint: ConstraintIR,
    env_adapter: Optional[Any],
) -> List[str]:
    issues = []
    specs = _flatten(constraint.value)
    hotels = [activity for _, _, activity in _activities_with_indices(plan) if activity.get("type") == "accommodation"]
    for spec in specs:
        if not isinstance(spec, Mapping):
            continue
        poi = clean_text(spec.get("poi"))
        threshold = _safe_float(spec.get("distance"), 5.0)
        if not poi or threshold is None:
            continue
        if not any(_hotel_within_distance(activity, poi, threshold, task, pool, env_adapter) for activity in hotels):
            issues.append("hotel_near_poi:{}:{:.2f}".format(normalize_token(poi), float(threshold)))
    return issues


def _visit_time_window_issues(
    plan: Mapping[str, Any],
    pool: CandidatePool,
    constraint: ConstraintIR,
) -> List[str]:
    value = constraint.value
    if not isinstance(value, Mapping):
        return []
    poi = clean_text(value.get("poi"))
    if not poi:
        return []
    activity = _find_position_activity(plan, poi)
    if activity is None:
        return ["visit_time_window_missing:{}".format(normalize_token(poi))]
    activity_start = parse_time(activity.get("start_time"))
    activity_end = parse_time(activity.get("end_time"))
    start = _clock(value.get("start"), default="") if value.get("start") else ""
    end = _clock(value.get("end"), default="") if value.get("end") else ""
    if start and activity_start > parse_time(start):
        return ["visit_time_window_start:{}".format(normalize_token(poi))]
    if end and activity_end < parse_time(end):
        return ["visit_time_window_end:{}".format(normalize_token(poi))]
    arrive = value.get("arrive")
    if isinstance(arrive, Mapping) and arrive.get("time"):
        time_value = parse_time(arrive.get("time"))
        if arrive.get("relation") == "no_earlier_than" and activity_start < time_value:
            return ["visit_time_window_arrive_early:{}".format(normalize_token(poi))]
        if arrive.get("relation") == "no_later_than" and activity_start > time_value:
            return ["visit_time_window_arrive_late:{}".format(normalize_token(poi))]
    leave = value.get("leave")
    if isinstance(leave, Mapping) and leave.get("time"):
        time_value = parse_time(leave.get("time"))
        if leave.get("relation") == "no_earlier_than" and activity_end < time_value:
            return ["visit_time_window_leave_early:{}".format(normalize_token(poi))]
        if leave.get("relation") == "no_later_than" and activity_end > time_value:
            return ["visit_time_window_leave_late:{}".format(normalize_token(poi))]
    candidate = _candidate_by_name(pool.attraction_options, poi) or _candidate_by_name(pool.restaurant_options, poi)
    if candidate and not _candidate_open_for_activity(candidate, activity):
        return ["visit_time_window_closed:{}".format(normalize_token(poi))]
    return []


def _visit_order_issues(plan: Mapping[str, Any], constraint: ConstraintIR) -> List[str]:
    value = constraint.value
    if not isinstance(value, Mapping):
        return []
    before = clean_text(value.get("before"))
    after = clean_text(value.get("after"))
    if not before or not after:
        return []
    before_index = _position_activity_index(plan, before)
    after_index = _position_activity_index(plan, after)
    issues = []
    if before_index is None:
        issues.append("visit_order_missing_before:{}".format(normalize_token(before)))
    if after_index is None:
        issues.append("visit_order_missing_after:{}".format(normalize_token(after)))
    if issues:
        return issues
    if before_index >= after_index:
        return ["visit_order:{}<{}".format(normalize_token(before), normalize_token(after))]
    return []


def _position_activity_index(plan: Mapping[str, Any], name: str) -> Optional[int]:
    for index, (_, _, activity) in enumerate(_activities_with_indices(plan)):
        if _matches_any(activity.get("position"), [name]):
            return index
    return None


def _intercity_mode_issues(plan: Mapping[str, Any], constraint: ConstraintIR, operator: str) -> List[str]:
    issues = []
    required = _directional_modes(constraint.value)
    if not required:
        return []
    for direction in ("outbound", "return"):
        modes = set(required.get(direction) or []) | set(required.get("any") or [])
        if not modes:
            continue
        activity = _intercity_activity_ref(plan, direction)
        mode = _intercity_mode_value(activity.get("type"))
        if operator == Operator.FORBID_ANY.value:
            if mode in modes:
                issues.append("intercity_mode_forbidden:{}:{}".format(direction, mode))
        elif mode not in modes:
            issues.append("intercity_mode_required:{}:{}".format(direction, ",".join(sorted(modes))))
    return issues


def _innercity_mode_issues(plan: Mapping[str, Any], constraint: ConstraintIR, operator: str) -> List[str]:
    modes = {_mode(value) for value in _flatten(constraint.value)}
    modes.discard("")
    if not modes:
        return []
    used = _used_transport_modes(plan)
    if operator == Operator.FORBID_ANY.value:
        bad = sorted(used & modes)
        return ["innercity_mode_forbidden:{}".format(mode) for mode in bad]
    missing = sorted(mode for mode in used if mode not in modes)
    return ["innercity_mode_required:{}".format(",".join(sorted(modes)))] if missing else []


def _distance_mode_issues(
    plan: Mapping[str, Any],
    task: TaskIR,
    constraint: ConstraintIR,
    env_adapter: Optional[Any],
) -> List[str]:
    value = constraint.value
    if not isinstance(value, Mapping):
        return []
    threshold = _optional_float(value.get("distance"))
    required_mode = _mode(value.get("mode"))
    if threshold is None or not required_mode:
        return []
    issues = []
    for segment in _transport_segments(plan):
        distance = _optional_float(segment.get("distance"))
        if distance is None and env_adapter is not None:
            try:
                distance = env_adapter.poi_distance(
                    task.target_city,
                    segment.get("start"),
                    segment.get("end"),
                    mode="walk",
                    start_time=segment.get("start_time"),
                )
            except Exception:
                distance = None
        if distance is not None and distance > threshold and _mode(segment.get("mode")) != required_mode:
            issues.append("distance_mode:{:.2f}:{}".format(float(threshold), required_mode))
    return sorted(set(issues))


def _set_constraint_issues(kind: str, operator: str, values: Sequence[str], present: Sequence[str]) -> List[str]:
    values = [value for value in values if normalize_token(value)]
    present = [value for value in present if normalize_token(value)]
    if not values:
        return []
    if operator == Operator.FORBID_ANY.value:
        offenders = [value for value in values if _contains_match(present, value)]
        return ["forbidden:{}:{}".format(kind, normalize_token(value)) for value in offenders]
    if operator == Operator.REQUIRE_ALL.value:
        missing = [value for value in values if not _contains_match(present, value)]
        return ["missing:{}:{}".format(kind, normalize_token(value)) for value in missing]
    if not any(_contains_match(present, value) for value in values):
        return ["missing_any:{}:{}".format(kind, "|".join(sorted(normalize_token(value) for value in values)))]
    return []


def _constraint_in_or_group(constraint: ConstraintIR) -> bool:
    metadata = getattr(constraint, "metadata", {}) or {}
    return bool(metadata.get("or_group_id"))


def _string_values(value: Any) -> List[str]:
    result = []
    for item in _flatten(value):
        if isinstance(item, Mapping):
            for nested in item.values():
                if isinstance(nested, (list, tuple, set)):
                    result.extend(clean_text(part) for part in nested if clean_text(part))
                elif clean_text(nested):
                    result.append(clean_text(nested))
            continue
        text = clean_text(item)
        if text:
            result.append(text)
    return result


def _activity_names(plan: Mapping[str, Any], types: set) -> List[str]:
    return [
        _activity_position(activity)
        for _, _, activity in _activities_with_indices(plan)
        if activity.get("type") in types and _activity_position(activity)
    ]


def _activity_property_values(
    plan: Mapping[str, Any],
    pool: CandidatePool,
    activity_types: set,
    records_attr: str,
    keys: Sequence[str],
) -> List[str]:
    records = getattr(pool, records_attr, []) or []
    values = []
    for _, _, activity in _activities_with_indices(plan):
        if activity.get("type") not in activity_types:
            continue
        record = _candidate_by_name(records, activity.get("position")) or activity
        for key in keys:
            value = _candidate_get(record, key)
            if clean_text(value):
                values.append(clean_text(value))
    return values


def _contains_match(present: Sequence[str], target: Any) -> bool:
    return any(_matches_any(value, [target]) for value in present)


def _budget_issues(plan: Mapping[str, Any], task: TaskIR) -> List[str]:
    issues = []
    for kind, limit in _budget_limits(task).items():
        cost = _plan_cost_for_budget_kind(plan, kind)
        if cost > limit + 1e-6:
            issues.append("budget:{}:{:.2f}>{:.2f}".format(kind, cost, limit))
    return issues


def _budget_limits(task: TaskIR) -> Dict[str, float]:
    limits: Dict[str, float] = {}
    for constraint in task.constraints or []:
        if constraint.operator != Operator.LEQ.value or constraint.kind not in _BUDGET_KINDS:
            continue
        value = _optional_float(constraint.value)
        if value is not None:
            limits[constraint.kind] = float(value)
    return limits


def _plan_cost_for_budget_kind(plan: Mapping[str, Any], kind: str) -> float:
    if kind == ConstraintKind.BUDGET_TOTAL.value:
        return round(_plan_cost(plan), 2)
    total = 0.0
    for _, _, activity in _activities_with_indices(plan):
        activity_type = activity.get("type")
        if kind == ConstraintKind.BUDGET_INTERCITY.value and activity_type in {"train", "airplane"}:
            total += _safe_float(activity.get("cost"), 0.0)
        elif kind == ConstraintKind.BUDGET_HOTEL.value and activity_type == "accommodation":
            total += _safe_float(activity.get("cost"), 0.0)
        elif kind == ConstraintKind.BUDGET_RESTAURANT.value and activity_type in {"breakfast", "lunch", "dinner"}:
            total += _safe_float(activity.get("cost"), 0.0)
        elif kind == ConstraintKind.BUDGET_ATTRACTION.value and activity_type == "attraction":
            total += _safe_float(activity.get("cost"), 0.0)
        elif kind == ConstraintKind.INNERCITY_BUDGET.value:
            total += sum(
                _safe_float(transport.get("cost"), 0.0)
                for transport in activity.get("transports", []) or []
                if isinstance(transport, Mapping)
            )
    return round(total, 2)


def _find_position_activity(plan: Mapping[str, Any], name: Any) -> Optional[Dict[str, Any]]:
    for _, _, activity in _activities_with_indices(plan):
        if _matches_any(activity.get("position"), [name]):
            return activity
    return None


def _constraint_window_times(value: Mapping[str, Any], activity: Mapping[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    start = _clock(value.get("start"), default="") if value.get("start") else ""
    end = _clock(value.get("end"), default="") if value.get("end") else ""
    arrive = value.get("arrive")
    leave = value.get("leave")
    if isinstance(arrive, Mapping) and arrive.get("time"):
        time_value = _clock(arrive.get("time"), default="")
        if arrive.get("relation") == "no_earlier_than":
            start = max(start or activity.get("start_time", ""), time_value, key=parse_time)
        elif arrive.get("relation") == "no_later_than":
            start = min(start or activity.get("start_time", ""), time_value, key=parse_time)
    if isinstance(leave, Mapping) and leave.get("time"):
        time_value = _clock(leave.get("time"), default="")
        if leave.get("relation") == "no_earlier_than":
            end = max(end or activity.get("end_time", ""), time_value, key=parse_time)
        elif leave.get("relation") == "no_later_than":
            end = min(end or activity.get("end_time", ""), time_value, key=parse_time)
    return (start or None), (end or None)


def _candidate_open_for_activity(candidate: Mapping[str, Any], activity: Mapping[str, Any]) -> bool:
    open_time = _clock(_candidate_get(candidate, "open_time", "opentime"), default="")
    close_time = _clock(_candidate_get(candidate, "end_time", "endtime", "close_time"), default="")
    if not open_time or not close_time:
        return True
    return parse_time(open_time) <= parse_time(activity.get("start_time")) and parse_time(activity.get("end_time")) <= parse_time(close_time)


def _hotel_within_distance(
    activity: Mapping[str, Any],
    poi: str,
    threshold: float,
    task: TaskIR,
    pool: CandidatePool,
    env_adapter: Optional[Any],
) -> bool:
    name = activity.get("position")
    candidate = _candidate_by_name(pool.hotel_options, name) or activity
    if env_adapter is not None and name and poi:
        try:
            distance = env_adapter.poi_distance(task.target_city, name, poi, mode="taxi")
        except Exception:
            distance = None
        if distance is not None:
            return float(distance) <= threshold
    metadata_distance = _candidate_distance(candidate)
    return math.isfinite(metadata_distance) and metadata_distance <= threshold


def _directional_modes(value: Any) -> Dict[str, List[str]]:
    result: Dict[str, List[str]] = {"outbound": [], "return": [], "any": []}
    for item in _flatten(value):
        if isinstance(item, Mapping):
            for direction in ("outbound", "return", "any"):
                mode = _intercity_mode_value(item.get(direction))
                if mode:
                    result[direction].append(mode)
        else:
            mode = _intercity_mode_value(item)
            if mode:
                result["any"].append(mode)
    return result


def _used_transport_modes(plan: Mapping[str, Any]) -> set:
    return {_mode(segment.get("mode") or segment.get("type")) for segment in _transport_segments(plan)}


def _transport_segments(plan: Mapping[str, Any]) -> Iterable[Mapping[str, Any]]:
    for _, _, activity in _activities_with_indices(plan):
        for segment in activity.get("transports", []) or []:
            if isinstance(segment, Mapping):
                yield segment


def _protected_activity(task: Optional[TaskIR], activity: Mapping[str, Any]) -> bool:
    if task is None:
        return False
    activity_type = activity.get("type")
    name = activity.get("position")
    if not name:
        return False
    protected_kinds = []
    if activity_type == "attraction":
        protected_kinds.append(ConstraintKind.ATTRACTION_NAME.value)
    elif activity_type in {"breakfast", "lunch", "dinner"}:
        protected_kinds.append(ConstraintKind.RESTAURANT_NAME.value)
    elif activity_type == "accommodation":
        protected_kinds.append(ConstraintKind.HOTEL_NAME.value)
    for constraint in _all_constraints(task):
        if constraint.operator in {Operator.FORBID_ANY.value, Operator.PREFER.value}:
            continue
        if constraint.kind in protected_kinds and _matches_any(name, _string_values(constraint.value)):
            return True
        if constraint.kind == ConstraintKind.VISIT_TIME_WINDOW.value and isinstance(constraint.value, Mapping):
            if _matches_any(name, [constraint.value.get("poi")]):
                return True
    return False


def _all_constraints(task: TaskIR) -> Iterable[ConstraintIR]:
    for constraint in task.constraints or []:
        yield constraint
    for group in task.or_groups or []:
        for constraint in group.constraints or []:
            yield constraint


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


def _slot_allowed_by_day_anchors(day: Mapping[str, Any], start: str, end: str, day_index: int, day_count: int) -> bool:
    start_min = parse_time(start)
    end_min = parse_time(end)
    if day_index == 0:
        outbound = _first_intercity_on_day(day, prefer_first=True)
        if outbound and start_min < parse_time(outbound.get("end_time")) + 30:
            return False
    if day_count and day_index == day_count - 1:
        returned = _first_intercity_on_day(day, prefer_first=False)
        if returned and end_min > parse_time(returned.get("start_time")) - 45:
            return False
    return True


def _first_intercity_on_day(day: Mapping[str, Any], prefer_first: bool) -> Optional[Mapping[str, Any]]:
    activities = [
        activity
        for activity in day.get("activities", []) or []
        if isinstance(activity, Mapping) and activity.get("type") in {"train", "airplane"}
    ]
    if not activities:
        return None
    return activities[0] if prefer_first else activities[-1]


def _meal_slots(meal: str) -> List[Tuple[str, str]]:
    return [(start, end) for slot_meal, start, end in LOCAL_MEAL_SLOTS if slot_meal == meal]


def _meal_slots_for_day(day: Mapping[str, Any], meal: str, day_index: int, day_count: int) -> List[Tuple[str, str]]:
    slots: List[Tuple[str, str]] = list(_meal_slots(meal))
    slots.extend(_gap_meal_slots(day, meal, day_index, day_count))
    deduped: List[Tuple[str, str]] = []
    seen = set()
    for start, end in sorted(slots, key=lambda item: (parse_time(item[0]), parse_time(item[1]))):
        key = (start, end)
        if key not in seen:
            deduped.append(key)
            seen.add(key)
    return deduped


def _gap_meal_slots(day: Mapping[str, Any], meal: str, day_index: int, day_count: int) -> List[Tuple[str, str]]:
    windows = _meal_windows(meal)
    if not windows:
        return []

    duration = _meal_duration(meal)
    busy = []
    for activity in day.get("activities", []) or []:
        if not isinstance(activity, Mapping):
            continue
        start = parse_time(activity.get("start_time"))
        end = parse_time(activity.get("end_time"))
        if end > start:
            busy.append((start, end))
    busy.sort()

    free_ranges: List[Tuple[int, int]] = []
    cursor = parse_time("06:00")
    for start, end in busy:
        if start > cursor:
            free_ranges.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < parse_time("23:30"):
        free_ranges.append((cursor, parse_time("23:30")))

    slots: List[Tuple[str, str]] = []
    for free_start, free_end in free_ranges:
        for window_start, window_end in windows:
            start_bound = max(free_start + 5, window_start)
            end_bound = min(free_end - 5, window_end)
            if end_bound - start_bound < duration:
                continue
            starts = [
                start_bound,
                min(end_bound - duration, max(start_bound, _preferred_meal_start(meal))),
                end_bound - duration,
            ]
            for start in starts:
                rounded_start = _round_to_five(max(start_bound, min(start, end_bound - duration)))
                rounded_end = rounded_start + duration
                if rounded_end > end_bound:
                    continue
                slot = (format_time(rounded_start), format_time(rounded_end))
                if _slot_allowed_by_day_anchors(day, slot[0], slot[1], day_index, day_count):
                    slots.append(slot)
    return slots


def _meal_windows(meal: str) -> List[Tuple[int, int]]:
    return {
        "breakfast": [(parse_time("06:30"), parse_time("10:30"))],
        "lunch": [(parse_time("11:00"), parse_time("14:30"))],
        "dinner": [(parse_time("17:00"), parse_time("21:30"))],
    }.get(meal, [])


def _meal_duration(meal: str) -> int:
    return 50 if meal == "lunch" else 45


def _meal_window_distance(activity: Mapping[str, Any], meals: Sequence[str]) -> int:
    activity_start = parse_time(activity.get("start_time"))
    activity_end = parse_time(activity.get("end_time"))
    if activity_end <= activity_start:
        return 10_000
    best = 10_000
    midpoint = (activity_start + activity_end) // 2
    for meal in meals:
        for window_start, window_end in _meal_windows(meal):
            if activity_start < window_end and activity_end > window_start:
                return 0
            best = min(best, abs(midpoint - _preferred_meal_start(meal)))
    return best


def _meal_replacement_slot(
    activity: Mapping[str, Any],
    meal: str,
    day: Mapping[str, Any],
    day_index: int,
    day_count: int,
) -> Optional[Tuple[str, str]]:
    activity_start = parse_time(activity.get("start_time"))
    activity_end = parse_time(activity.get("end_time"))
    if activity_end <= activity_start:
        return None
    duration = _meal_duration(meal)
    for window_start, window_end in _meal_windows(meal):
        start_bound = max(activity_start, window_start)
        end_bound = min(activity_end, window_end)
        if end_bound - start_bound < duration:
            continue
        preferred = _preferred_meal_start(meal)
        start = _round_to_five(max(start_bound, min(preferred, end_bound - duration)))
        end = start + duration
        if end > end_bound:
            start = _round_to_five(end_bound - duration)
            end = start + duration
        slot = (format_time(start), format_time(end))
        if _slot_allowed_by_day_anchors(day, slot[0], slot[1], day_index, day_count):
            return slot
    return None


def _preferred_meal_start(meal: str) -> int:
    return {
        "breakfast": parse_time("08:00"),
        "lunch": parse_time("12:15"),
        "dinner": parse_time("18:30"),
    }.get(meal, parse_time("12:00"))


def _round_to_five(minutes: int) -> int:
    return int(math.ceil(float(minutes) / 5.0) * 5)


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


def _replacement_adjacent_positions(day: Mapping[str, Any], activity_index: int) -> Tuple[str, str]:
    activities = day.get("activities", []) or []
    previous = _activity_position(activities[activity_index - 1]) if activity_index > 0 else ""
    next_position = _activity_position(activities[activity_index + 1]) if activity_index + 1 < len(activities) else ""
    return previous, next_position


def _restore_activity_after_meal(
    plan: Dict[str, Any],
    task: TaskIR,
    original: Mapping[str, Any],
    preferred_day_index: int,
    meal_start: str,
    meal_end: str,
) -> bool:
    name = clean_text(original.get("position"))
    if not name:
        return False
    if normalize_token(name) in _used_positions(plan):
        return False
    duration = parse_time(original.get("end_time")) - parse_time(original.get("start_time"))
    duration = max(45, min(120, duration if duration > 0 else 60))
    itinerary = plan.get("itinerary", []) or []
    if not isinstance(itinerary, list) or not itinerary:
        return False
    day_count = len(itinerary)
    day_order = [preferred_day_index] + [idx for idx in range(day_count) if idx != preferred_day_index]

    for day_index in day_order:
        if day_index < 0 or day_index >= day_count:
            continue
        day = itinerary[day_index]
        if not isinstance(day, dict):
            continue
        if _attraction_count(day) >= 4:
            continue
        for start, end in _restore_candidate_slots(day_index, preferred_day_index, meal_start, meal_end, duration):
            if not _slot_available(day, start, end):
                continue
            if not _slot_allowed_by_day_anchors(day, start, end, day_index, day_count):
                continue
            restored = copy.deepcopy(dict(original))
            restored["type"] = "attraction"
            restored["position"] = name
            restored["start_time"] = start
            restored["end_time"] = end
            restored["transports"] = []
            day.setdefault("activities", []).append(restored)
            _sort_day(day)
            return True
    return False


def _restore_candidate_slots(
    day_index: int,
    preferred_day_index: int,
    meal_start: str,
    meal_end: str,
    duration: int,
) -> List[Tuple[str, str]]:
    slots: List[Tuple[str, str]] = []
    if day_index == preferred_day_index:
        after_start = _round_to_five(parse_time(meal_end) + 10)
        after_end = after_start + duration
        if after_end <= parse_time("22:30"):
            slots.append((format_time(after_start), format_time(after_end)))
        before_end = _round_to_five(parse_time(meal_start) - 10)
        before_start = before_end - duration
        if before_start >= parse_time("07:00"):
            slots.append((format_time(before_start), format_time(before_end)))
    slots.extend(LOCAL_ATTRACTION_SLOTS)
    result: List[Tuple[str, str]] = []
    seen = set()
    for start, end in slots:
        key = (start, end)
        if key in seen:
            continue
        seen.add(key)
        result.append(key)
    return result


def _attraction_count(day: Mapping[str, Any]) -> int:
    return sum(
        1
        for activity in day.get("activities", []) or []
        if isinstance(activity, Mapping) and activity.get("type") == "attraction"
    )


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


def _return_intercity_ref(plan: Mapping[str, Any]) -> Optional[Tuple[int, int, Dict[str, Any]]]:
    for day_index, activity_index, activity in reversed(list(_activities_with_indices(plan))):
        if activity.get("type") in {"train", "airplane"}:
            return day_index, activity_index, activity
    return None


def _first_available_meal_slot(
    day: Mapping[str, Any],
    meal: str,
    day_index: int,
    day_count: int,
) -> Optional[Tuple[str, str]]:
    for start, end in _meal_slots_for_day(day, meal, day_index, day_count):
        if not _slot_allowed_by_day_anchors(day, start, end, day_index, day_count):
            continue
        if not _slot_available(day, start, end):
            continue
        return start, end
    return None


def _return_meal_capacity(plan: Mapping[str, Any], day_index: int, candidate: Mapping[str, Any]) -> int:
    neighbor = _copy_plan(plan)
    ref = _return_intercity_ref(neighbor)
    if ref is None:
        return 0
    ref_day_index, activity_index, _ = ref
    if ref_day_index != day_index:
        return 0
    _replace_activity(neighbor, day_index, activity_index, _intercity_activity(candidate, _task_stub_from_plan(neighbor), "return"))
    itinerary = neighbor.get("itinerary", []) or []
    if day_index < 0 or day_index >= len(itinerary):
        return 0
    day = itinerary[day_index]
    if not isinstance(day, Mapping):
        return 0
    present = {activity.get("type") for activity in day.get("activities", []) or [] if isinstance(activity, Mapping)}
    return sum(
        1
        for meal in ("breakfast", "lunch", "dinner")
        if meal not in present and _first_available_meal_slot(day, meal, day_index, len(itinerary)) is not None
    )


def _task_stub_from_plan(plan: Mapping[str, Any]) -> TaskIR:
    return TaskIR(
        uid="",
        start_city=clean_text(plan.get("start_city")),
        target_city=clean_text(plan.get("target_city")),
        days=max(1, len(plan.get("itinerary", []) or [])),
        people_number=max(1, int(plan.get("people_number") or 1)),
    )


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


def _hotel_breakfast_activity(
    plan: Mapping[str, Any],
    day_index: int,
    task: TaskIR,
    start: str,
    end: str,
) -> Optional[Dict[str, Any]]:
    if day_index <= 0:
        return None
    itinerary = plan.get("itinerary", []) or []
    if day_index > len(itinerary) - 1:
        return None
    previous_day = itinerary[day_index - 1]
    if not isinstance(previous_day, Mapping):
        return None
    hotel = _last_accommodation(previous_day)
    if not hotel:
        return None
    hotel_name = clean_text(hotel.get("position"))
    if not hotel_name:
        return None
    people = max(1, int(task.people_number or 1))
    return {
        "type": "breakfast",
        "position": hotel_name,
        "start_time": start,
        "end_time": end,
        "price": 0.0,
        "cost": 0.0,
        "tickets": people,
        "transports": [],
    }


def _last_accommodation(day: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
    for activity in reversed(day.get("activities", []) or []):
        if isinstance(activity, Mapping) and activity.get("type") == "accommodation":
            return activity
    return None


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
        if _constraint_in_or_group(constraint):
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
    raw = candidate.get("distance_to_poi")
    if raw in (None, ""):
        return math.inf
    value = _safe_float(raw, None)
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


def _optional_float(value: Any) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        return float(str(value).replace(",", ""))
    except (TypeError, ValueError):
        return None


def _clock(value: Any, default: str = "00:00") -> str:
    text = clean_text(value)
    if not text or ":" not in text:
        return default
    try:
        hour, minute = text.split(":", 1)
        return "{:02d}:{:02d}".format(int(hour) % 24, int(minute))
    except (TypeError, ValueError):
        return default
