"""Opt-in portfolio refinement for TPCAgent OR-bridge plans.

The refinement layer is deliberately advisory and conservative. Existing greedy,
MILP, local-search, repair, and evaluator paths remain the source of truth; this
module only proposes more candidates and lets ``score_proxy`` select among them.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field, is_dataclass
from enum import Enum
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .day_scheduler import DayScheduleRepair
from .entity_resolver import EntityResolver, ResolvedEntity
from .ir import CandidatePool, ConstraintKind, Operator, TaskIR
from .local_search import LocalSearchEngine, ParsedConstraintGuard
from .plan_builder import build_plan_json, parse_time
from .reachability import ReachabilityRepair
from .repair import RepairEngine
from .scoring import evaluate_one, score_proxy
from .utils import clean_text, normalize_token


@dataclass
class CandidatePlan:
    label: str
    plan: dict
    source: str
    score: Optional[Tuple[Any, ...] | List[Any]] = None
    evaluation: Optional[dict] = None
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass
class RepairIntent:
    action: str
    target_type: Optional[str] = None
    target_name: Optional[str] = None
    day: Optional[int] = None
    slot: Optional[str] = None
    reason: str = ""
    solver_hint: str = "none"
    priority: int = 3
    confidence: float = 0.0
    source: str = ""
    raw: dict = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass
class CriticReport:
    status: str = "skipped"
    summary: str = ""
    intents: List[RepairIntent] = field(default_factory=list)
    candidate_ranking: List[dict] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    raw_response: Any = None

    def to_dict(self) -> Dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass
class RefinementResult:
    plan: dict
    score: Tuple[Any, ...] | List[Any]
    evaluation: Optional[dict]
    selected_label: str
    candidates_considered: int
    rounds_completed: int
    logs: dict = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass
class FailureVector:
    schema_failures: int = 0
    commonsense_failures: int = 0
    hard_logic_failures: int = 0
    invalid_transport_edges: int = 0
    missing_transport_routes: int = 0
    closed_attractions: int = 0
    repeated_attractions: int = 0
    chronological_violations: int = 0
    meal_time_violations: int = 0
    intercity_fidelity_failures: int = 0
    accommodation_failures: int = 0
    wrong_cost_count: int = 0
    missing_required_attractions: int = 0
    missing_required_restaurants: int = 0
    missing_required_hotels: int = 0
    forbidden_attractions_used: int = 0
    forbidden_restaurants_used: int = 0
    forbidden_hotels_used: int = 0
    attraction_type_failures: int = 0
    restaurant_type_failures: int = 0
    hotel_feature_failures: int = 0
    time_window_failures: int = 0
    innercity_mode_failures: int = 0
    innercity_budget_excess: float = 0.0
    intercity_mode_failures: int = 0
    intercity_budget_excess: float = 0.0
    total_budget_excess: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return _jsonable(asdict(self))


def env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    return str(value).strip().casefold() in {"1", "true", "yes", "y", "on"}


def env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value in (None, ""):
        return int(default)
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value in (None, ""):
        return float(default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def stable_seed(uid: Any, base_seed: int, round_index: int) -> int:
    payload = "{}:{}:{}".format(clean_text(uid), int(base_seed or 0), int(round_index or 0))
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return int(digest[:12], 16) % (2**31 - 1)


def summarize_plan_for_critic(plan: Mapping[str, Any], max_activities: int = 40) -> dict:
    activities = list(_activities(plan))
    attractions_by_day: Dict[str, List[str]] = {}
    restaurants_by_day: Dict[str, Dict[str, str]] = {}
    hotel_names = []
    transport_modes = []
    attraction_names = []
    activity_rows = []

    for day_index, activity_index, activity in activities[: max(0, int(max_activities))]:
        activity_type = clean_text(activity.get("type"))
        position = clean_text(activity.get("position"))
        if activity_type == "attraction":
            attraction_names.append(position)
            attractions_by_day.setdefault(str(day_index + 1), []).append(position)
        elif activity_type in {"breakfast", "lunch", "dinner"}:
            restaurants_by_day.setdefault(str(day_index + 1), {})[activity_type] = position
        elif activity_type == "accommodation" and position:
            hotel_names.append(position)
        for segment in activity.get("transports", []) or []:
            if isinstance(segment, Mapping):
                mode = clean_text(segment.get("mode") or segment.get("type"))
                if mode:
                    transport_modes.append(mode)
        activity_rows.append(
            {
                "day": day_index + 1,
                "index": activity_index + 1,
                "type": activity_type,
                "name": position or clean_text(activity.get("start")) + " -> " + clean_text(activity.get("end")),
                "start_time": activity.get("start_time"),
                "end_time": activity.get("end_time"),
            }
        )

    repeated = sorted(name for name, count in _counts(attraction_names).items() if name and count > 1)
    summary = {
        "people_number": plan.get("people_number"),
        "start_city": plan.get("start_city"),
        "target_city": plan.get("target_city"),
        "days": len(plan.get("itinerary", []) or []),
        "activity_count": len(activities),
        "activities_truncated": len(activities) > max_activities,
        "total_cost": round(_plan_cost(plan), 2),
        "innercity_transport_cost": round(_innercity_cost(plan), 2),
        "intercity_cost": round(_domain_cost(plan, {"train", "airplane"}), 2),
        "hotel_names": _dedupe(hotel_names),
        "attraction_names_by_day": attractions_by_day,
        "restaurant_names_by_day": restaurants_by_day,
        "transport_modes_used": sorted(set(transport_modes)),
        "obvious_repeated_attractions": repeated,
        "activity_outline": activity_rows,
    }
    if isinstance(plan, CandidatePlan):
        summary["label"] = plan.label
        summary["score_proxy"] = list(plan.score or [])
        summary["evaluator_summary"] = _compact_evaluation(plan.evaluation)
    return _jsonable(summary)


def deterministic_failure_summary(
    query: Mapping[str, Any],
    plan: Mapping[str, Any],
    evaluation: Optional[Mapping[str, Any]],
    task: TaskIR,
    pool: Optional[CandidatePool] = None,
) -> dict:
    evaluation = evaluation or {}
    commonsense = [
        key
        for key, value in (evaluation.get("commonsense_table") or {}).items()
        if key != "data_id" and _as_float(value) > 0
    ]
    hard_logic = [
        key
        for key, value in (evaluation.get("hard_logic_table") or {}).items()
        if key != "data_id" and key.startswith("logic_py_") and _as_float(value) <= 0
    ]

    attraction_names = [
        clean_text(activity.get("position"))
        for _, _, activity in _activities(plan)
        if activity.get("type") == "attraction"
    ]
    restaurant_names = [
        clean_text(activity.get("position"))
        for _, _, activity in _activities(plan)
        if activity.get("type") in {"breakfast", "lunch", "dinner"}
    ]
    hotel_names = [
        clean_text(activity.get("position"))
        for _, _, activity in _activities(plan)
        if activity.get("type") == "accommodation"
    ]
    entity_resolution = _entity_resolution_summary(task, pool) if pool is not None else {}
    missing_required = _missing_required_names_resolved(
        task,
        plan,
        pool,
        attraction_names,
        restaurant_names,
        hotel_names,
    )

    return _jsonable(
        {
            "uid": task.uid or query.get("uid"),
            "schema_ok": evaluation.get("schema_ok"),
            "commonsense_ok": evaluation.get("commonsense_ok"),
            "hard_logic_ok": evaluation.get("hard_logic_ok"),
            "commonsense_issues": commonsense,
            "hard_logic_issues": hard_logic,
            "repeated_attractions": [
                name for name, count in _counts(attraction_names).items() if name and count > 1
            ],
            "closed_attraction_issue": "Visiting attraction in their closed time" in commonsense,
            "meal_time_issue": "Inappropriate Meal Times" in commonsense,
            "chronological_issue": "Does not follow Chronological Order" in commonsense,
            "transport_issue": "Invalid Transport information across positions" in commonsense,
            "budget_estimates": {
                "total": round(_plan_cost(plan), 2),
                "innercity": round(_innercity_cost(plan), 2),
                "intercity": round(_domain_cost(plan, {"train", "airplane"}), 2),
                "hotel": round(_domain_cost(plan, {"accommodation"}), 2),
                "restaurant": round(_domain_cost(plan, {"breakfast", "lunch", "dinner"}), 2),
                "attraction": round(_domain_cost(plan, {"attraction"}), 2),
                "limits": _budget_limits(task),
            },
            "transport_modes": sorted(set(_transport_modes(plan))),
            "missing_required_names": {
                "attractions": missing_required["attractions"],
                "restaurants": missing_required["restaurants"],
                "hotels": missing_required["hotels"],
            },
            "entity_resolution": entity_resolution,
            "unresolved_required_names": _unresolved_entities(entity_resolution.get("required")),
            "ambiguous_required_names": _ambiguous_entities(entity_resolution.get("required")),
        }
    )


def _entity_resolution_summary(task: TaskIR, pool: Optional[CandidatePool]) -> dict:
    if pool is None:
        return {}
    try:
        resolver = EntityResolver(task, pool)
        required = resolver.resolve_many_required(task)
        forbidden = resolver.resolve_forbidden(task)
        return {
            "required": {
                key: [entity.to_dict() for entity in value]
                for key, value in required.items()
            },
            "forbidden": {
                key: [entity.to_dict() for entity in value]
                for key, value in forbidden.items()
            },
        }
    except Exception as exc:
        return {"error": _error_payload(exc)}


def _missing_required_names_resolved(
    task: TaskIR,
    plan: Mapping[str, Any],
    pool: Optional[CandidatePool],
    attraction_names: Optional[Sequence[str]] = None,
    restaurant_names: Optional[Sequence[str]] = None,
    hotel_names: Optional[Sequence[str]] = None,
) -> Dict[str, List[str]]:
    attraction_names = list(attraction_names or [
        clean_text(activity.get("position"))
        for _, _, activity in _activities(plan)
        if activity.get("type") == "attraction"
    ])
    restaurant_names = list(restaurant_names or [
        clean_text(activity.get("position"))
        for _, _, activity in _activities(plan)
        if activity.get("type") in {"breakfast", "lunch", "dinner"}
    ])
    hotel_names = list(hotel_names or [
        clean_text(activity.get("position"))
        for _, _, activity in _activities(plan)
        if activity.get("type") == "accommodation"
    ])

    if pool is None:
        return {
            "attractions": _missing_names(
                _constraint_values(task, ConstraintKind.ATTRACTION_NAME.value, forbid=False),
                attraction_names,
            ),
            "restaurants": _missing_names(
                _constraint_values(task, ConstraintKind.RESTAURANT_NAME.value, forbid=False),
                restaurant_names,
            ),
            "hotels": _missing_names(
                _constraint_values(task, ConstraintKind.HOTEL_NAME.value, forbid=False),
                hotel_names,
            ),
        }

    resolver = EntityResolver(task, pool)
    resolved = resolver.resolve_many_required(task)
    return {
        "attractions": _missing_resolved_entities(resolved.get("attractions", []), attraction_names),
        "restaurants": _missing_resolved_entities(resolved.get("restaurants", []), restaurant_names),
        "hotels": _missing_resolved_entities(resolved.get("hotels", []), hotel_names),
    }


def _missing_resolved_entities(entities: Sequence[ResolvedEntity], present: Sequence[str]) -> List[str]:
    present_exact = {normalize_token(item) for item in present}
    present_resolved = {EntityResolver.normalize_name(item) for item in present}
    missing: List[str] = []
    for entity in entities:
        if entity.match_type == "unresolved":
            value = clean_text(entity.requested_name)
            if value and value not in missing:
                missing.append(value)
            continue
        matched = clean_text(entity.matched_name or entity.requested_name)
        if not matched:
            continue
        if normalize_token(matched) in present_exact or EntityResolver.normalize_name(matched) in present_resolved:
            continue
        if matched not in missing:
            missing.append(matched)
    return missing


def _unresolved_entities(section: Any) -> List[dict]:
    result = []
    if not isinstance(section, Mapping):
        return result
    for domain, items in section.items():
        for item in items or []:
            if isinstance(item, Mapping) and item.get("match_type") == "unresolved":
                payload = dict(item)
                payload["domain"] = domain
                result.append(payload)
    return result


def _ambiguous_entities(section: Any) -> List[dict]:
    result = []
    if not isinstance(section, Mapping):
        return result
    for domain, items in section.items():
        for item in items or []:
            if isinstance(item, Mapping) and "ambiguous" in clean_text(item.get("reason")).casefold():
                payload = dict(item)
                payload["domain"] = domain
                result.append(payload)
    return result


def compute_failure_vector(
    query: Mapping[str, Any],
    plan: Mapping[str, Any],
    task: TaskIR,
    evaluation: Optional[Mapping[str, Any]] = None,
    pool: Optional[CandidatePool] = None,
) -> FailureVector:
    evaluation = evaluation or {}
    commonsense_table = evaluation.get("commonsense_table") or {}
    hard_logic_table = evaluation.get("hard_logic_table") or {}
    commonsense_issues = [
        key
        for key, value in commonsense_table.items()
        if key != "data_id" and _as_float(value) > 0
    ]
    hard_logic_issues = [
        key
        for key, value in hard_logic_table.items()
        if key != "data_id" and key.startswith("logic_py_") and _as_float(value) <= 0
    ]

    attraction_names = [
        clean_text(activity.get("position"))
        for _, _, activity in _activities(plan)
        if activity.get("type") == "attraction"
    ]
    restaurant_names = [
        clean_text(activity.get("position"))
        for _, _, activity in _activities(plan)
        if activity.get("type") in {"breakfast", "lunch", "dinner"}
    ]
    hotel_names = [
        clean_text(activity.get("position"))
        for _, _, activity in _activities(plan)
        if activity.get("type") == "accommodation"
    ]
    missing_required = _missing_required_names_resolved(
        task,
        plan,
        pool,
        attraction_names,
        restaurant_names,
        hotel_names,
    )

    repeated = [name for name, count in _counts(attraction_names).items() if name and count > 1]
    transport_issues = _transport_chain_issues(plan)
    missing_routes = [item for item in transport_issues if item.get("missing_route")]
    limits = _budget_limits(task)
    hard_categories = _hard_logic_categories(query, hard_logic_issues)

    forbidden_attractions = _used_forbidden(
        attraction_names,
        _constraint_values(task, ConstraintKind.ATTRACTION_NAME.value, forbid=True),
    )
    forbidden_restaurants = _used_forbidden(
        restaurant_names,
        _constraint_values(task, ConstraintKind.RESTAURANT_NAME.value, forbid=True),
    )
    forbidden_hotels = _used_forbidden(
        hotel_names,
        _constraint_values(task, ConstraintKind.HOTEL_NAME.value, forbid=True),
    )

    modes = _transport_modes(plan)
    innercity_required, innercity_forbidden = _mode_constraints(task, ConstraintKind.INNERCITY_MODE.value)
    intercity_required, intercity_forbidden = _mode_constraints(task, ConstraintKind.INTERCITY_MODE.value)
    intercity_modes = [
        clean_text(activity.get("type"))
        for _, _, activity in _activities(plan)
        if activity.get("type") in {"train", "airplane"}
    ]

    vector = FailureVector(
        schema_failures=0 if evaluation.get("schema_ok") is True else 1,
        commonsense_failures=len(commonsense_issues),
        hard_logic_failures=len(hard_logic_issues),
        invalid_transport_edges=max(
            len(transport_issues),
            1 if _issue_contains(commonsense_issues, "Invalid Transport") else 0,
        ),
        missing_transport_routes=len(missing_routes),
        closed_attractions=max(
            len(_closed_activity_names(plan, task, None, {"attraction"})),
            1 if _issue_contains(commonsense_issues, "closed time") else 0,
        ),
        repeated_attractions=len(repeated),
        chronological_violations=1 if _issue_contains(commonsense_issues, "Chronological") else 0,
        meal_time_violations=1 if _issue_contains(commonsense_issues, "Meal Times") else 0,
        intercity_fidelity_failures=sum(
            1
            for issue in commonsense_issues
            if any(token in issue.casefold() for token in ("intercity", "train", "flight", "airplane", "id", "ticket"))
        ),
        accommodation_failures=sum(1 for issue in commonsense_issues if "accommodation" in issue.casefold()),
        wrong_cost_count=sum(
            1
            for issue in commonsense_issues
            if any(token in issue.casefold() for token in ("price", "cost", "budget"))
        ),
        missing_required_attractions=len(
            missing_required["attractions"]
        ),
        missing_required_restaurants=len(
            missing_required["restaurants"]
        ),
        missing_required_hotels=len(
            missing_required["hotels"]
        ),
        forbidden_attractions_used=len(forbidden_attractions),
        forbidden_restaurants_used=len(forbidden_restaurants),
        forbidden_hotels_used=len(forbidden_hotels),
        attraction_type_failures=hard_categories.get("attraction_type", 0),
        restaurant_type_failures=hard_categories.get("restaurant_type", 0),
        hotel_feature_failures=hard_categories.get("hotel_feature", 0),
        time_window_failures=max(
            hard_categories.get("time_window", 0),
            _time_window_failure_count(plan, task),
        ),
        innercity_mode_failures=_mode_failure_count(modes, innercity_required, innercity_forbidden)
        + hard_categories.get("innercity_mode", 0),
        innercity_budget_excess=max(0.0, _innercity_cost(plan) - limits.get("innercity", float("inf"))),
        intercity_mode_failures=_mode_failure_count(
            intercity_modes,
            intercity_required,
            intercity_forbidden,
        )
        + hard_categories.get("intercity_mode", 0),
        intercity_budget_excess=max(0.0, _domain_cost(plan, {"train", "airplane"}) - limits.get("intercity", float("inf"))),
        total_budget_excess=max(0.0, _plan_cost(plan) - limits.get("total", float("inf"))),
    )
    return vector


def category_aware_score(
    query: Mapping[str, Any],
    plan: Mapping[str, Any],
    task: TaskIR,
    evaluation: Optional[Mapping[str, Any]] = None,
    pool: Optional[CandidatePool] = None,
) -> Tuple[Any, ...]:
    if evaluation is None:
        evaluation = evaluate_one(query, plan, lang="en")
    vector = compute_failure_vector(query, plan, task, evaluation, pool=pool)
    coarse = _score(query, plan)
    preference_quality = coarse[3] if len(coarse) > 3 else 0.0
    ddr = coarse[4] if len(coarse) > 4 else 0.0
    dav = coarse[5] if len(coarse) > 5 else 0.0
    att = coarse[6] if len(coarse) > 6 else 0.0
    avg_meals_per_day = coarse[7] if len(coarse) > 7 else 0.0
    avg_attractions_per_day = coarse[8] if len(coarse) > 8 else 0.0
    total_cost = _plan_cost(plan)
    return (
        _bool_value(evaluation.get("schema_ok")),
        _bool_value(evaluation.get("commonsense_ok")),
        _bool_value(evaluation.get("hard_logic_ok")),
        -vector.schema_failures,
        -vector.commonsense_failures,
        -vector.hard_logic_failures,
        -vector.invalid_transport_edges,
        -vector.closed_attractions,
        -vector.repeated_attractions,
        -vector.chronological_violations,
        -vector.meal_time_violations,
        -vector.wrong_cost_count,
        -vector.missing_required_restaurants,
        -vector.missing_required_attractions,
        -vector.missing_required_hotels,
        -vector.forbidden_restaurants_used,
        -vector.forbidden_attractions_used,
        -vector.forbidden_hotels_used,
        -vector.time_window_failures,
        -vector.innercity_mode_failures,
        -round(vector.innercity_budget_excess, 4),
        -vector.intercity_mode_failures,
        -round(vector.intercity_budget_excess, 4),
        -round(vector.total_budget_excess, 4),
        ddr,
        dav,
        att,
        avg_meals_per_day,
        avg_attractions_per_day,
        preference_quality,
        -total_cost,
    )


class DeterministicIntentGenerator:
    def generate(
        self,
        query: Mapping[str, Any],
        task: TaskIR,
        pool: CandidatePool,
        plan: Mapping[str, Any],
        failure_vector: FailureVector,
        failure_summary: Mapping[str, Any],
    ) -> List[RepairIntent]:
        intents: List[RepairIntent] = []
        missing = failure_summary.get("missing_required_names") or {}

        if failure_vector.closed_attractions > 0:
            names = _closed_activity_names(plan, task, pool, {"attraction"}) or [None]
            for name in names:
                intents.append(
                    _det_intent(
                        "replace_closed_attraction",
                        "attraction",
                        name,
                        "Closed attraction visit detected by evaluator or opening-hour audit.",
                        "local",
                        1,
                    )
                )

        if failure_vector.repeated_attractions > 0:
            for name in failure_summary.get("repeated_attractions") or [None]:
                intents.append(
                    _det_intent(
                        "remove_duplicate_attraction",
                        "attraction",
                        name,
                        "Repeated attraction detected.",
                        "local",
                        1,
                    )
                )

        if failure_vector.invalid_transport_edges > 0 or failure_vector.missing_transport_routes > 0:
            intents.append(
                _det_intent(
                    "repair_transport_chain",
                    "innercity",
                    None,
                    "Transport chain is missing or inconsistent across adjacent positions.",
                    "local",
                    1,
                )
            )

        missing_restaurants = list(missing.get("restaurants") or [])
        if failure_vector.missing_required_restaurants > 0:
            hint = "local" if len(missing_restaurants) == 1 else "milp"
            for name in missing_restaurants or [None]:
                intents.append(
                    _det_intent(
                        "force_required_restaurant",
                        "restaurant",
                        name,
                        "Required restaurant name is absent from the itinerary.",
                        hint,
                        1,
                    )
                )

        missing_attractions = list(missing.get("attractions") or [])
        if failure_vector.missing_required_attractions > 0:
            hint = "local" if len(missing_attractions) == 1 else "milp"
            for name in missing_attractions or [None]:
                intents.append(
                    _det_intent(
                        "force_required_attraction",
                        "attraction",
                        name,
                        "Required attraction name is absent from the itinerary.",
                        hint,
                        1,
                    )
                )

        missing_hotels = list(missing.get("hotels") or [])
        if failure_vector.missing_required_hotels > 0 or failure_vector.hotel_feature_failures > 0:
            for name in missing_hotels or _constraint_values(task, ConstraintKind.HOTEL_FEATURE.value, forbid=False) or [None]:
                intents.append(
                    _det_intent(
                        "replace_hotel_for_requirement",
                        "hotel",
                        name,
                        "Hotel name, room, feature, or location requirement is failing.",
                        "either",
                        2,
                    )
                )

        if failure_vector.time_window_failures > 0:
            targets = _time_window_targets(task)
            hint = "local" if len(targets) <= 1 else "milp"
            for target in targets or [None]:
                intents.append(
                    _det_intent(
                        "enforce_time_window",
                        "time",
                        target.get("poi") if isinstance(target, Mapping) else target,
                        "Required POI time window is failing.",
                        hint,
                        1,
                        raw={"window": target} if isinstance(target, Mapping) else {},
                    )
                )

        if failure_vector.innercity_mode_failures > 0:
            intents.append(
                _det_intent(
                    "fix_innercity_mode",
                    "innercity",
                    None,
                    "Inner-city mode constraint is failing.",
                    "local",
                    1,
                )
            )

        if failure_vector.innercity_budget_excess > 0:
            intents.append(
                _det_intent(
                    "reduce_innercity_budget",
                    "budget",
                    None,
                    "Inner-city transport budget is exceeded.",
                    "local",
                    2,
                    raw={"excess": failure_vector.innercity_budget_excess},
                )
            )

        if failure_vector.total_budget_excess > 0:
            intents.append(
                _det_intent(
                    "reduce_total_budget",
                    "budget",
                    None,
                    "Total budget is exceeded.",
                    "milp",
                    2,
                    raw={"excess": failure_vector.total_budget_excess},
                )
            )

        if failure_vector.forbidden_restaurants_used > 0:
            for name in _forbidden_used_names(plan, task, "restaurant") or [None]:
                intents.append(
                    _det_intent(
                        "remove_forbidden_restaurant",
                        "restaurant",
                        name,
                        "Forbidden restaurant was used.",
                        "local",
                        1,
                    )
                )
        if failure_vector.forbidden_attractions_used > 0:
            for name in _forbidden_used_names(plan, task, "attraction") or [None]:
                intents.append(
                    _det_intent(
                        "remove_forbidden_attraction",
                        "attraction",
                        name,
                        "Forbidden attraction was used.",
                        "local",
                        1,
                    )
                )
        if failure_vector.forbidden_hotels_used > 0:
            for name in _forbidden_used_names(plan, task, "hotel") or [None]:
                intents.append(
                    _det_intent(
                        "remove_forbidden_hotel",
                        "hotel",
                        name,
                        "Forbidden hotel was used.",
                        "local",
                        1,
                    )
                )

        return _dedupe_intents(intents)[:8]


class StochasticPerturbationEngine:
    """Generate reproducible random neighbors and score them deterministically."""

    def __init__(self, env_adapter: Optional[Any] = None, lang: str = "en", seed: int = 0):
        self.env_adapter = env_adapter
        self.lang = lang
        self.seed = int(seed or 0)

    def generate(
        self,
        query: Mapping[str, Any],
        task: TaskIR,
        pool: CandidatePool,
        base_candidates: Sequence[CandidatePlan],
        deadline: Optional[float],
        round_index: int,
        max_new_candidates: int = 8,
    ) -> List[CandidatePlan]:
        rng = random.Random(stable_seed(task.uid or query.get("uid"), self.seed, round_index))
        repairer = RepairEngine(env_adapter=self.env_adapter, lang=self.lang)
        guard = ParsedConstraintGuard(task, pool, self.env_adapter)
        results: List[CandidatePlan] = []
        seen = set()

        for base in list(base_candidates):
            if _expired(deadline) or len(results) >= max_new_candidates:
                break
            base_vector = _candidate_failure_vector(query, base.plan, task, base.evaluation, pool)
            base_guard_issues = guard.issues(base.plan)
            operators = self._neighbors(base.plan, task, pool, query)
            operators.extend(_targeted_neighbor_plans(base.plan, task, pool, base_vector))
            operators = _weighted_shuffle(operators, base_vector, rng)
            for operator, neighbor, detail in operators:
                if _expired(deadline) or len(results) >= max_new_candidates:
                    break
                fingerprint = _fingerprint(neighbor)
                if fingerprint in seen:
                    continue
                seen.add(fingerprint)
                before_score = tuple(base.score or category_aware_score(query, base.plan, task, base.evaluation, pool=pool))
                repaired = repairer.repair(neighbor, task, pool, max_rounds=2)
                candidate_plan = dict(repaired.metadata.get("plan_json", neighbor))
                if not _non_empty(candidate_plan):
                    continue
                guard_issues = guard.issues(candidate_plan)
                if not guard.allows_transition(base_guard_issues, guard_issues):
                    continue
                evaluation = evaluate_one(query, candidate_plan, lang=self.lang)
                if evaluation.get("schema_ok") is False:
                    continue
                score = category_aware_score(query, candidate_plan, task, evaluation, pool=pool)
                proxy = _score(query, candidate_plan)
                failure_vector = compute_failure_vector(query, candidate_plan, task, evaluation, pool=pool)
                results.append(
                    CandidatePlan(
                        label="stochastic_r{}_{}_{}".format(round_index, operator, len(results)),
                        plan=candidate_plan,
                        source="stochastic",
                        score=score,
                        evaluation=evaluation,
                        metadata={
                            "operator": operator,
                            "detail": detail,
                            "seed": stable_seed(task.uid or query.get("uid"), self.seed, round_index),
                            "before_score": list(before_score),
                            "after_score": list(score),
                            "score_proxy": list(proxy),
                            "category_aware_score": list(score),
                            "failure_vector": failure_vector.to_dict(),
                            "repair_changes": repaired.changes,
                            "constraint_guard_issues": guard_issues[:12],
                        },
                    )
                )
        return results[:max_new_candidates]

    def _neighbors(
        self,
        plan: Mapping[str, Any],
        task: TaskIR,
        pool: CandidatePool,
        query: Mapping[str, Any],
    ) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
        engine = LocalSearchEngine(env_adapter=self.env_adapter, lang=self.lang, seed=self.seed)
        neighbors = list(engine._neighbors(plan, task, pool, query))
        neighbors.extend(_duplicate_replacement_neighbors(plan, task, pool))
        neighbors.extend(_missing_required_neighbors(plan, task, pool))
        return neighbors


class RepairIntentRouter:
    LOCAL_ACTIONS = {
        "replace_closed_attraction",
        "remove_duplicate_attraction",
        "repair_transport_chain",
        "force_required_attraction",
        "force_required_restaurant",
        "remove_forbidden_attraction",
        "remove_forbidden_hotel",
        "replace_restaurant_for_required_name",
        "replace_restaurant_for_required_type",
        "remove_forbidden_restaurant",
        "fix_meal_time",
        "replace_hotel_for_required_name",
        "replace_hotel_for_feature",
        "replace_hotel_for_room_type",
        "replace_hotel_for_requirement",
        "fix_innercity_mode",
        "reduce_innercity_budget",
        "enforce_time_window",
        "use_local_search_for_point_repair",
    }
    MILP_ACTIONS = {
        "fix_intercity_mode_or_budget",
        "reduce_total_budget",
        "use_milp_for_global_reselection",
    }

    def __init__(self) -> None:
        self.local_failures: Dict[str, int] = {}

    def route(
        self,
        intent: RepairIntent,
        task: TaskIR,
        pool: CandidatePool,
        current_candidates: Sequence[CandidatePlan],
    ) -> str:
        if intent.action == "no_change":
            return "skip"
        if intent.action == "uncertain" and intent.confidence < 0.5:
            return "skip"
        if (
            intent.target_name
            and not _name_in_pool(intent.target_name, intent.target_type, pool)
            and not (
                intent.source == "deterministic"
                and intent.action in {"force_required_restaurant", "force_required_attraction", "replace_hotel_for_requirement"}
            )
        ):
            return "skip"
        if intent.solver_hint == "milp" or intent.action in self.MILP_ACTIONS:
            return "milp"
        if intent.action in self.LOCAL_ACTIONS:
            return "local"
        if intent.solver_hint == "local":
            return "local"
        if self.local_failures.get(intent.action, 0) >= 2:
            return "milp"
        return "skip"


def apply_intents_with_local_search(
    query: Mapping[str, Any],
    task: TaskIR,
    pool: CandidatePool,
    current_candidates: Sequence[CandidatePlan],
    intents: Sequence[RepairIntent],
    env_adapter: Optional[Any],
    lang: str,
    deadline: Optional[float],
    seed: int,
    max_new_candidates: int = 4,
) -> Tuple[List[CandidatePlan], List[dict]]:
    generated: List[CandidatePlan] = []
    logs: List[dict] = []
    repairer = RepairEngine(env_adapter=env_adapter, lang=lang)
    guard = ParsedConstraintGuard(task, pool, env_adapter)
    baseline_issue_sets = [guard.issues(candidate.plan) for candidate in current_candidates]
    starts = [{"label": candidate.label, "plan": candidate.plan} for candidate in current_candidates]
    for intent in intents:
        if _expired(deadline) or len(generated) >= max_new_candidates:
            break
        try:
            targeted = _apply_targeted_local_intent(
                query,
                task,
                pool,
                current_candidates,
                intent,
                env_adapter,
                lang,
                deadline,
                max_new=max(1, max_new_candidates - len(generated)),
            )
            if targeted:
                generated.extend(targeted)
                logs.append(
                    {
                        "intent": intent.to_dict(),
                        "status": "targeted_generated",
                        "count": len(targeted),
                        "scores": [list(candidate.score or []) for candidate in targeted],
                        "candidates": [
                            {
                                "label": candidate.label,
                                "source": candidate.source,
                                "operator": (candidate.metadata or {}).get("operator"),
                                "detail": (candidate.metadata or {}).get("detail"),
                                "failure_vector": (candidate.metadata or {}).get("failure_vector"),
                            }
                            for candidate in targeted
                        ],
                    }
                )
                continue

            result = LocalSearchEngine(env_adapter=env_adapter, lang=lang, seed=seed).search(
                query,
                starts,
                task,
                pool,
                max_neighbors=10,
                deadline=deadline,
            )
            repaired = repairer.repair(result.plan, task, pool, max_rounds=2)
            candidate_plan = dict(repaired.metadata.get("plan_json", result.plan))
            guard_issues = guard.issues(candidate_plan)
            if baseline_issue_sets and not any(
                guard.allows_transition(baseline_issues, guard_issues)
                for baseline_issues in baseline_issue_sets
            ):
                logs.append(
                    {
                        "intent": intent.to_dict(),
                        "status": "constraint_guard_rejected",
                        "issues": guard_issues[:12],
                    }
                )
                continue
            evaluation = evaluate_one(query, candidate_plan, lang=lang)
            score = category_aware_score(query, candidate_plan, task, evaluation, pool=pool)
            proxy = _score(query, candidate_plan)
            failure_vector = compute_failure_vector(query, candidate_plan, task, evaluation, pool=pool)
            generated.append(
                CandidatePlan(
                    label="intent_local_{}_{}".format(intent.action, len(generated)),
                    plan=candidate_plan,
                    source="intent_local",
                    score=score,
                    evaluation=evaluation,
                    metadata={
                        "intent": intent.to_dict(),
                        "local_search": result.to_dict(),
                        "score_proxy": list(proxy),
                        "category_aware_score": list(score),
                        "failure_vector": failure_vector.to_dict(),
                        "repair_changes": repaired.changes,
                        "constraint_guard_issues": guard_issues[:12],
                    },
                )
            )
            logs.append({"intent": intent.to_dict(), "status": "generated", "score": list(score)})
        except Exception as exc:
            logs.append({"intent": intent.to_dict(), "status": "error", "error": _error_payload(exc)})
    return generated, logs


def apply_intents_with_milp(
    query: Mapping[str, Any],
    task: TaskIR,
    pool: CandidatePool,
    intents: Sequence[RepairIntent],
    env_adapter: Optional[Any],
    lang: str,
    deadline: Optional[float],
    has_gurobi: bool,
    max_new_candidates: int = 2,
) -> Tuple[List[CandidatePlan], List[dict]]:
    if not has_gurobi or _expired(deadline):
        return [], [{"status": "skipped_no_gurobi_or_time"}]
    try:
        from .milp_planner import MilpPlanner
    except Exception as exc:
        return [], [{"status": "import_error", "error": _error_payload(exc)}]

    hints = _hints_from_intents(intents)
    hinted_pool, hint_log = _pool_with_hints(pool, hints)
    time_left = max(1.0, (deadline or (time.time() + 5.0)) - time.time())
    try:
        draft = MilpPlanner(time_limit=max(1, int(min(12.0, time_left))), mip_gap=0.05, threads=1).solve(
            task,
            hinted_pool,
            template_set=None,
        )
        if draft is None:
            return [], [{"status": "no_solution", "hints": hints, "hint_log": hint_log}]
        plan = build_plan_json(task, draft, env_adapter=env_adapter)
        repair = RepairEngine(env_adapter=env_adapter, lang=lang).repair(plan, task, hinted_pool, max_rounds=3)
        candidate_plan = dict(repair.metadata.get("plan_json", plan))
        evaluation = evaluate_one(query, candidate_plan, lang=lang)
        score = category_aware_score(query, candidate_plan, task, evaluation, pool=hinted_pool)
        proxy = _score(query, candidate_plan)
        failure_vector = compute_failure_vector(query, candidate_plan, task, evaluation, pool=hinted_pool)
        return [
            CandidatePlan(
                label="intent_milp_0",
                plan=candidate_plan,
                source="intent_milp",
                score=score,
                evaluation=evaluation,
                metadata={
                    "hints": hints,
                    "hint_log": hint_log,
                    "draft": draft.to_dict(),
                    "repair_changes": repair.changes,
                    "score_proxy": list(proxy),
                    "category_aware_score": list(score),
                    "failure_vector": failure_vector.to_dict(),
                },
            )
        ][:max_new_candidates], [
            {
                "status": "generated",
                "hints": hints,
                "hint_log": hint_log,
                "score": list(score),
                "score_proxy": list(proxy),
                "failure_vector": failure_vector.to_dict(),
            }
        ]
    except Exception as exc:
        return [], [{"status": "error", "hints": hints, "hint_log": hint_log, "error": _error_payload(exc)}]


class PortfolioRefinementEngine:
    def __init__(
        self,
        env_adapter: Optional[Any],
        lang: str,
        backbone_llm: Any,
        use_gurobi: bool,
        has_gurobi: bool,
        enable_llm_critic: bool,
        enable_deterministic_intents: bool,
        enable_stochastic: bool,
        seed: int,
    ) -> None:
        self.env_adapter = env_adapter
        self.lang = lang
        self.backbone_llm = backbone_llm
        self.use_gurobi = bool(use_gurobi)
        self.has_gurobi = bool(has_gurobi)
        self.enable_llm_critic = bool(enable_llm_critic)
        self.enable_deterministic_intents = bool(enable_deterministic_intents)
        self.enable_stochastic = bool(enable_stochastic)
        self.seed = int(seed or 0)
        self.router = RepairIntentRouter()

    def refine(
        self,
        query: Mapping[str, Any],
        task: TaskIR,
        pool: CandidatePool,
        initial_candidates: Sequence[Any],
        deadline: Optional[float],
        max_rounds: int = 2,
        top_k: int = 4,
    ) -> RefinementResult:
        logs: Dict[str, Any] = {
            "enabled": True,
            "rounds": [],
            "errors": [],
            "used_milp_count": 0,
            "used_local_count": 0,
            "used_stochastic_count": 0,
            "llm_critic_status": [],
            "intents": [],
            "deterministic_intents": [],
            "llm_intents": [],
        }
        resolution_summary = _entity_resolution_summary(task, pool)
        logs["entity_resolution"] = resolution_summary
        logs["unresolved_required_names"] = _unresolved_entities(resolution_summary.get("required"))
        logs["ambiguous_required_names"] = _ambiguous_entities(resolution_summary.get("required"))
        candidates = [
            self._evaluate_candidate(query, task, pool, candidate, "initial_{}".format(index))
            for index, candidate in enumerate(initial_candidates)
            if not _expired(deadline)
        ]
        candidates = [candidate for candidate in candidates if candidate is not None]
        if not candidates:
            fallback = CandidatePlan(
                label="empty",
                plan={},
                source="fallback",
                score=(0,),
                evaluation={"schema_ok": False},
            )
            candidates = [fallback]

        incumbent = _select_best(candidates)
        rounds_completed = 0

        for round_index in range(max(0, int(max_rounds))):
            if _time_low(deadline):
                break
            round_log: Dict[str, Any] = {"round": round_index, "new_candidates": []}
            top = sorted(candidates, key=_candidate_key, reverse=True)[: max(1, int(top_k))]

            if self.enable_stochastic and not _time_low(deadline):
                try:
                    stochastic = StochasticPerturbationEngine(
                        env_adapter=self.env_adapter,
                        lang=self.lang,
                        seed=self.seed,
                    ).generate(
                        query,
                        task,
                        pool,
                        top,
                        deadline,
                        round_index=round_index,
                        max_new_candidates=max(1, int(top_k) * 2),
                    )
                    candidates.extend(stochastic)
                    logs["used_stochastic_count"] += len(stochastic)
                    round_log["new_candidates"].extend([candidate.to_dict() for candidate in stochastic])
                except Exception as exc:
                    logs["errors"].append({"stage": "stochastic", "error": _error_payload(exc)})

            critic_report = None
            deterministic_intents: List[RepairIntent] = []
            llm_intents: List[RepairIntent] = []
            routed_local: List[RepairIntent] = []
            routed_milp: List[RepairIntent] = []

            if self.enable_deterministic_intents and not _time_low(deadline):
                for candidate in top:
                    try:
                        failure_vector = _candidate_failure_vector(
                            query,
                            candidate.plan,
                            task,
                            candidate.evaluation,
                            pool,
                        )
                        failure_summary = deterministic_failure_summary(
                            query,
                            candidate.plan,
                            candidate.evaluation,
                            task,
                            pool,
                        )
                        generated_intents = DeterministicIntentGenerator().generate(
                            query,
                            task,
                            pool,
                            candidate.plan,
                            failure_vector,
                            failure_summary,
                        )
                        deterministic_intents.extend(generated_intents)
                    except Exception as exc:
                        logs["errors"].append({"stage": "deterministic_intents", "error": _error_payload(exc)})
                deterministic_intents = _dedupe_intents(deterministic_intents)[:8]
                logs["deterministic_intents"].extend([intent.to_dict() for intent in deterministic_intents])
                round_log["deterministic_intents"] = [intent.to_dict() for intent in deterministic_intents]

            if self.enable_llm_critic and not _time_low(deadline):
                try:
                    from .critic import LLMCritic

                    summaries = []
                    failures = []
                    for candidate in top:
                        summary = summarize_plan_for_critic(candidate.plan)
                        summary["label"] = candidate.label
                        summary["score_proxy"] = list(candidate.score or [])
                        summary["category_aware_score"] = list(candidate.score or [])
                        summary["failure_vector"] = _candidate_failure_vector(
                            query,
                            candidate.plan,
                            task,
                            candidate.evaluation,
                            pool,
                        ).to_dict()
                        summary["evaluator_summary"] = _compact_evaluation(candidate.evaluation)
                        summaries.append(summary)
                        failures.append(
                            {
                                "label": candidate.label,
                                "failure_vector": summary["failure_vector"],
                                "failures": deterministic_failure_summary(
                                    query,
                                    candidate.plan,
                                    candidate.evaluation,
                                    task,
                                    pool,
                                ),
                            }
                        )
                    critic_report = LLMCritic(
                        self.backbone_llm,
                        enabled=self.enable_llm_critic,
                        lang=self.lang,
                    ).critique(query, task, summaries, failures, round_index)
                    logs["llm_critic_status"].append(critic_report.status)
                    llm_intents = list(critic_report.intents or [])
                    logs["llm_intents"].extend([intent.to_dict() for intent in llm_intents])
                    round_log["critic"] = critic_report.to_dict()
                except Exception as exc:
                    logs["errors"].append({"stage": "critic", "error": _error_payload(exc)})

            merged_intents = _dedupe_intents(list(deterministic_intents) + list(llm_intents))[:10]
            logs["intents"].extend([intent.to_dict() for intent in merged_intents])
            for intent in merged_intents:
                route = self.router.route(intent, task, pool, top)
                if route == "local":
                    routed_local.append(intent)
                elif route == "milp":
                    routed_milp.append(intent)

            if routed_local and not _time_low(deadline):
                new_local, local_logs = apply_intents_with_local_search(
                    query,
                    task,
                    pool,
                    top,
                    routed_local,
                    self.env_adapter,
                    self.lang,
                    deadline,
                    seed=stable_seed(task.uid or query.get("uid"), self.seed, round_index),
                    max_new_candidates=max(1, int(top_k)),
                )
                candidates.extend(new_local)
                logs["used_local_count"] += len(new_local)
                round_log["local_intents"] = local_logs

            if self.use_gurobi and routed_milp and not _time_low(deadline):
                new_milp, milp_logs = apply_intents_with_milp(
                    query,
                    task,
                    pool,
                    routed_milp,
                    self.env_adapter,
                    self.lang,
                    deadline,
                    has_gurobi=self.has_gurobi,
                    max_new_candidates=2,
                )
                candidates.extend(new_milp)
                logs["used_milp_count"] += len(new_milp)
                round_log["milp_intents"] = milp_logs

            previous = incumbent
            incumbent = _select_best(candidates, critic_report=critic_report)
            round_log["incumbent_before"] = previous.label
            round_log["incumbent_after"] = incumbent.label
            round_log["candidate_count"] = len(candidates)
            logs["rounds"].append(round_log)
            rounds_completed += 1

            if incumbent.label == previous.label and not round_log.get("new_candidates"):
                break

        logs["candidates"] = [
            {
                "label": candidate.label,
                "source": candidate.source,
                "score": list(candidate.score or []),
                "score_proxy": list((candidate.metadata or {}).get("score_proxy") or []),
                "category_aware_score": list((candidate.metadata or {}).get("category_aware_score") or candidate.score or []),
                "failure_vector": (candidate.metadata or {}).get("failure_vector"),
                "schema_ok": (candidate.evaluation or {}).get("schema_ok"),
                "commonsense_ok": (candidate.evaluation or {}).get("commonsense_ok"),
                "hard_logic_ok": (candidate.evaluation or {}).get("hard_logic_ok"),
            }
            for candidate in candidates
        ]
        return RefinementResult(
            plan=dict(incumbent.plan),
            score=tuple(incumbent.score or ()),
            evaluation=incumbent.evaluation,
            selected_label=incumbent.label,
            candidates_considered=len(candidates),
            rounds_completed=rounds_completed,
            logs=logs,
        )

    def _evaluate_candidate(
        self,
        query: Mapping[str, Any],
        task: TaskIR,
        pool: CandidatePool,
        item: Any,
        fallback_label: str,
    ) -> Optional[CandidatePlan]:
        if isinstance(item, CandidatePlan):
            candidate = item
        elif isinstance(item, Mapping) and isinstance(item.get("plan"), Mapping):
            candidate = CandidatePlan(
                label=clean_text(item.get("label")) or fallback_label,
                plan=dict(item.get("plan") or {}),
                source=clean_text(item.get("source")) or "initial",
                metadata=dict(item.get("metadata") or {}),
            )
        elif isinstance(item, Mapping):
            candidate = CandidatePlan(label=fallback_label, plan=dict(item), source="initial")
        else:
            return None
        repair = RepairEngine(env_adapter=self.env_adapter, lang=self.lang).repair(
            candidate.plan,
            task,
            pool,
            max_rounds=2,
        )
        plan = dict(repair.metadata.get("plan_json", candidate.plan))
        evaluation = evaluate_one(query, plan, lang=self.lang)
        score = category_aware_score(query, plan, task, evaluation, pool=pool)
        proxy = _score(query, plan)
        failure_vector = compute_failure_vector(query, plan, task, evaluation, pool=pool)
        metadata = dict(candidate.metadata or {})
        metadata["repair_changes"] = repair.changes
        metadata["score_proxy"] = list(proxy)
        metadata["category_aware_score"] = list(score)
        metadata["failure_vector"] = failure_vector.to_dict()
        return CandidatePlan(
            label=candidate.label,
            plan=plan,
            source=candidate.source,
            score=score,
            evaluation=evaluation,
            metadata=metadata,
        )


def _det_intent(
    action: str,
    target_type: Optional[str],
    target_name: Optional[Any],
    reason: str,
    solver_hint: str,
    priority: int,
    confidence: float = 1.0,
    raw: Optional[Mapping[str, Any]] = None,
) -> RepairIntent:
    payload = dict(raw or {})
    payload.setdefault("source", "deterministic")
    return RepairIntent(
        action=action,
        target_type=target_type,
        target_name=clean_text(target_name) or None,
        reason=reason,
        solver_hint=solver_hint,
        priority=priority,
        confidence=confidence,
        source="deterministic",
        raw=payload,
    )


def _dedupe_intents(intents: Sequence[RepairIntent]) -> List[RepairIntent]:
    seen = set()
    result: List[RepairIntent] = []
    for intent in sorted(intents, key=lambda item: (item.priority, -item.confidence, item.action)):
        key = (
            intent.action,
            normalize_token(intent.target_type),
            normalize_token(intent.target_name),
            intent.day,
            normalize_token(intent.slot),
        )
        if key in seen:
            continue
        seen.add(key)
        result.append(intent)
    return result


def _candidate_failure_vector(
    query: Mapping[str, Any],
    plan: Mapping[str, Any],
    task: TaskIR,
    evaluation: Optional[Mapping[str, Any]],
    pool: Optional[CandidatePool] = None,
) -> FailureVector:
    return compute_failure_vector(query, plan, task, evaluation or {}, pool=pool)


def _repair_evaluate_candidate(
    query: Mapping[str, Any],
    task: TaskIR,
    pool: CandidatePool,
    plan: Mapping[str, Any],
    env_adapter: Optional[Any],
    lang: str,
    label: str,
    source: str,
    metadata: Optional[Mapping[str, Any]] = None,
    constraint_guard: Optional[ParsedConstraintGuard] = None,
    baseline_issues: Optional[Sequence[str]] = None,
) -> Optional[CandidatePlan]:
    repair = RepairEngine(env_adapter=env_adapter, lang=lang).repair(plan, task, pool, max_rounds=3)
    candidate_plan = dict(repair.metadata.get("plan_json", plan))
    if not _non_empty(candidate_plan):
        return None
    guard_issues: List[str] = []
    if constraint_guard is not None:
        guard_issues = constraint_guard.issues(candidate_plan)
        if baseline_issues is not None and not constraint_guard.allows_transition(baseline_issues, guard_issues):
            return None
    evaluation = evaluate_one(query, candidate_plan, lang=lang)
    if evaluation.get("schema_ok") is False:
        return None
    score = category_aware_score(query, candidate_plan, task, evaluation, pool=pool)
    proxy = _score(query, candidate_plan)
    failure_vector = compute_failure_vector(query, candidate_plan, task, evaluation, pool=pool)
    candidate_metadata = dict(metadata or {})
    candidate_metadata.update(
        {
            "repair_changes": repair.changes,
            "repair_issues": repair.issues,
            "score_proxy": list(proxy),
            "category_aware_score": list(score),
            "failure_vector": failure_vector.to_dict(),
            "constraint_guard_issues": guard_issues[:12],
        }
    )
    return CandidatePlan(
        label=label,
        plan=candidate_plan,
        source=source,
        score=score,
        evaluation=evaluation,
        metadata=candidate_metadata,
    )


def _apply_targeted_local_intent(
    query: Mapping[str, Any],
    task: TaskIR,
    pool: CandidatePool,
    current_candidates: Sequence[CandidatePlan],
    intent: RepairIntent,
    env_adapter: Optional[Any],
    lang: str,
    deadline: Optional[float],
    max_new: int,
) -> List[CandidatePlan]:
    results: List[CandidatePlan] = []
    seen = set()
    guard = ParsedConstraintGuard(task, pool, env_adapter)
    if intent.action == "repair_transport_chain" and env_adapter is not None:
        for base in current_candidates:
            if _expired(deadline) or len(results) >= max_new:
                break
            base_guard_issues = guard.issues(base.plan)
            try:
                repaired = ReachabilityRepair().repair_unreachable_edges(
                    base.plan,
                    task,
                    pool,
                    env_adapter,
                    deadline,
                    query=query,
                    lang=lang,
                    max_candidates=max(1, max_new - len(results)),
                )
                for candidate in repaired:
                    fingerprint = _fingerprint(candidate.plan)
                    if fingerprint in seen:
                        continue
                    guard_issues = guard.issues(candidate.plan)
                    if not guard.allows_transition(base_guard_issues, guard_issues):
                        continue
                    seen.add(fingerprint)
                    candidate.metadata = dict(candidate.metadata or {})
                    candidate.metadata["constraint_guard_issues"] = guard_issues[:12]
                    results.append(candidate)
                    if len(results) >= max_new:
                        break
            except Exception:
                continue
        if results:
            return results

    if intent.action == "enforce_time_window":
        for base in current_candidates:
            if _expired(deadline) or len(results) >= max_new:
                break
            base_guard_issues = guard.issues(base.plan)
            try:
                repaired = DayScheduleRepair().repair_time_windows(
                    base.plan,
                    task,
                    pool,
                    env_adapter,
                    deadline,
                    query=query,
                    lang=lang,
                    max_candidates=max(1, max_new - len(results)),
                )
                for candidate in repaired:
                    fingerprint = _fingerprint(candidate.plan)
                    if fingerprint in seen:
                        continue
                    guard_issues = guard.issues(candidate.plan)
                    if not guard.allows_transition(base_guard_issues, guard_issues):
                        continue
                    seen.add(fingerprint)
                    candidate.metadata = dict(candidate.metadata or {})
                    candidate.metadata["constraint_guard_issues"] = guard_issues[:12]
                    results.append(candidate)
                    if len(results) >= max_new:
                        break
            except Exception:
                continue
        if results:
            return results

    for base in current_candidates:
        if _expired(deadline) or len(results) >= max_new:
            break
        base_guard_issues = guard.issues(base.plan)
        variants = _intent_plan_variants(base.plan, task, pool, intent, env_adapter)
        for operator, neighbor, detail in variants:
            if _expired(deadline) or len(results) >= max_new:
                break
            fingerprint = _fingerprint(neighbor)
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            candidate = _repair_evaluate_candidate(
                query,
                task,
                pool,
                neighbor,
                env_adapter,
                lang,
                "intent_{}_{}_{}".format(intent.action, operator, len(results)),
                "intent_local",
                {
                    "operator": operator,
                    "target": intent.target_name,
                    "intent": intent.to_dict(),
                    "detail": detail,
                },
                constraint_guard=guard,
                baseline_issues=base_guard_issues,
            )
            if candidate is not None:
                results.append(candidate)
    return results


def _intent_plan_variants(
    plan: Mapping[str, Any],
    task: TaskIR,
    pool: CandidatePool,
    intent: RepairIntent,
    env_adapter: Optional[Any],
) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    action = intent.action
    if action == "replace_closed_attraction":
        return _repair_closed_attraction_variants(plan, task, pool, intent.target_name)
    if action == "remove_duplicate_attraction":
        return _remove_duplicate_attraction_variants(plan, task, intent.target_name)
    if action in {"force_required_restaurant", "replace_restaurant_for_required_name", "replace_restaurant_for_required_type"}:
        return _repair_required_restaurant_variants(plan, task, pool, intent.target_name)
    if action == "force_required_attraction":
        return _repair_required_attraction_variants(plan, task, pool, intent.target_name)
    if action == "enforce_time_window":
        return _repair_time_window_variants(plan, task, pool, intent)
    if action in {"repair_transport_chain", "fix_innercity_mode", "reduce_innercity_budget", "fix_innercity_mode"}:
        return _repair_transport_variants(plan, task, env_adapter)
    if action in {"replace_hotel_for_requirement", "replace_hotel_for_required_name", "replace_hotel_for_feature", "replace_hotel_for_room_type"}:
        return _repair_hotel_variants(plan, task, pool, intent.target_name)
    if action in {"remove_forbidden_attraction", "remove_forbidden_restaurant", "remove_forbidden_hotel"}:
        return _repair_forbidden_variants(plan, task, pool, intent)
    return []


def _targeted_neighbor_plans(
    plan: Mapping[str, Any],
    task: TaskIR,
    pool: CandidatePool,
    failure_vector: FailureVector,
) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    variants: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
    if failure_vector.closed_attractions:
        variants.extend(_repair_closed_attraction_variants(plan, task, pool, None))
    if failure_vector.repeated_attractions:
        variants.extend(_remove_duplicate_attraction_variants(plan, task, None))
    if failure_vector.missing_required_restaurants:
        for name in _missing_required_names_resolved(task, plan, pool).get("restaurants", []):
            variants.extend(_repair_required_restaurant_variants(plan, task, pool, name))
    if failure_vector.missing_required_attractions:
        for name in _missing_required_names_resolved(task, plan, pool).get("attractions", []):
            variants.extend(_repair_required_attraction_variants(plan, task, pool, name))
    if failure_vector.time_window_failures:
        for target in _time_window_targets(task):
            variants.extend(
                _repair_time_window_variants(
                    plan,
                    task,
                    pool,
                    RepairIntent(
                        action="enforce_time_window",
                        target_name=target.get("poi"),
                        raw={"window": target},
                    ),
                )
            )
    return variants[:20]


def _repair_closed_attraction_variants(
    plan: Mapping[str, Any],
    task: TaskIR,
    pool: CandidatePool,
    target: Optional[str],
) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    result: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
    required = {normalize_token(value) for value in _constraint_values(task, ConstraintKind.ATTRACTION_NAME.value, forbid=False)}
    for day_index, activity_index, activity in _activities(plan):
        if activity.get("type") != "attraction":
            continue
        name = clean_text(activity.get("position"))
        if target and normalize_token(name) != normalize_token(target):
            continue
        candidate = _candidate_by_name(pool.attraction_options, name)
        if not candidate or _candidate_open_for_activity(candidate, activity):
            continue

        shifted = _shift_activity_inside_open_window(activity, candidate)
        if shifted:
            neighbor = copy.deepcopy(dict(plan))
            shifted["transports"] = []
            neighbor["itinerary"][day_index]["activities"][activity_index] = shifted
            result.append(("repair_closed_shift", neighbor, {"name": name}))

        current_type = normalize_token(_candidate_get(candidate, "type", "attraction_type", "category"))
        for replacement in pool.attraction_options[:30]:
            replacement_name = _candidate_name(replacement)
            if normalize_token(replacement_name) == normalize_token(name):
                continue
            if normalize_token(replacement_name) in _used_positions(plan, {"attraction"}):
                continue
            replacement_type = normalize_token(_candidate_get(replacement, "type", "attraction_type", "category"))
            if current_type and replacement_type != current_type:
                continue
            replacement_activity = _attraction_activity_from_candidate(replacement, task, activity)
            if not _candidate_open_for_activity(replacement, replacement_activity):
                continue
            neighbor = copy.deepcopy(dict(plan))
            neighbor["itinerary"][day_index]["activities"][activity_index] = replacement_activity
            result.append(
                (
                    "repair_closed_replace",
                    neighbor,
                    {"from": name, "to": replacement_name, "same_type": True},
                )
            )
            break

        if normalize_token(name) not in required:
            neighbor = copy.deepcopy(dict(plan))
            del neighbor["itinerary"][day_index]["activities"][activity_index]
            result.append(("repair_closed_drop_soft", neighbor, {"name": name}))
    return result


def _remove_duplicate_attraction_variants(
    plan: Mapping[str, Any],
    task: TaskIR,
    target: Optional[str],
) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    seen = set()
    required = {normalize_token(value) for value in _constraint_values(task, ConstraintKind.ATTRACTION_NAME.value, forbid=False)}
    result = []
    for day_index, activity_index, activity in _activities(plan):
        if activity.get("type") != "attraction":
            continue
        name = clean_text(activity.get("position"))
        token = normalize_token(name)
        if target and token != normalize_token(target):
            seen.add(token)
            continue
        if token not in seen:
            seen.add(token)
            continue
        if token in required:
            continue
        neighbor = copy.deepcopy(dict(plan))
        del neighbor["itinerary"][day_index]["activities"][activity_index]
        result.append(("repair_duplicate_drop", neighbor, {"name": name}))
    return result


def _resolved_targets(
    task: TaskIR,
    pool: CandidatePool,
    domain: str,
    target: Optional[str] = None,
) -> List[ResolvedEntity]:
    resolver = EntityResolver(task, pool)
    if domain == "restaurant":
        resolve_one = resolver.resolve_restaurant_name
        section = "restaurants"
    elif domain == "attraction":
        resolve_one = resolver.resolve_attraction_name
        section = "attractions"
    else:
        resolve_one = resolver.resolve_hotel_name
        section = "hotels"

    if target:
        full = resolve_one(target)
        if full.match_type != "unresolved":
            return [full]
        pieces = EntityResolver.split_requested_names(target)
        split_entities = [resolve_one(piece) for piece in pieces if clean_text(piece)]
        return split_entities or [full]
    return list(resolver.resolve_many_required(task).get(section, []))


def _repair_required_restaurant_variants(
    plan: Mapping[str, Any],
    task: TaskIR,
    pool: CandidatePool,
    target: Optional[str],
) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    entities = _resolved_targets(task, pool, "restaurant", target)
    result = []
    required_tokens = {
        normalize_token(entity.matched_name or entity.requested_name)
        for entity in entities
    }
    for entity in entities:
        name = entity.matched_name or entity.requested_name
        candidate = entity.candidate_object if entity.match_type != "unresolved" else None
        if not candidate:
            result.append(
                (
                    "required_restaurant_unresolved_exact_name",
                    dict(plan),
                    {
                        "requested_name": clean_text(entity.requested_name),
                        "reason": entity.reason,
                        "candidates_considered": entity.candidates_considered,
                    },
                )
            )
            continue
        if _activity_named(plan, {"breakfast", "lunch", "dinner"}, name):
            continue
        meal_slots = sorted(
            [
                (day_index, activity_index, activity)
                for day_index, activity_index, activity in _activities(plan)
                if activity.get("type") in {"lunch", "dinner", "breakfast"}
                and normalize_token(activity.get("position")) not in required_tokens
            ],
            key=lambda item: (0 if item[2].get("type") in {"lunch", "dinner"} else 1, item[0], item[1]),
        )
        for day_index, activity_index, activity in meal_slots[:4]:
            replacement = _restaurant_activity_from_candidate(candidate, task, activity.get("type", "lunch"), activity)
            if not _candidate_open_for_activity(candidate, replacement):
                continue
            neighbor = copy.deepcopy(dict(plan))
            neighbor["itinerary"][day_index]["activities"][activity_index] = replacement
            result.append(
                (
                    "repair_required_restaurant_replace",
                    neighbor,
                    {
                        "requested_name": entity.requested_name,
                        "matched_name": _candidate_name(candidate),
                        "resolution": entity.to_dict(),
                    },
                )
            )
        if not meal_slots:
            neighbor = copy.deepcopy(dict(plan))
            _insert_activity_json(neighbor, _restaurant_activity_from_candidate(candidate, task, "lunch"), prefer_day=1)
            result.append(
                (
                    "repair_required_restaurant_insert",
                    neighbor,
                    {
                        "requested_name": entity.requested_name,
                        "matched_name": _candidate_name(candidate),
                        "resolution": entity.to_dict(),
                    },
                )
            )
    return result


def _repair_required_attraction_variants(
    plan: Mapping[str, Any],
    task: TaskIR,
    pool: CandidatePool,
    target: Optional[str],
) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    entities = _resolved_targets(task, pool, "attraction", target)
    required_tokens = {
        normalize_token(entity.matched_name or entity.requested_name)
        for entity in entities
    }
    result = []
    for entity in entities:
        name = entity.matched_name or entity.requested_name
        candidate = entity.candidate_object if entity.match_type != "unresolved" else None
        if not candidate:
            result.append(
                (
                    "required_attraction_unresolved_exact_name",
                    dict(plan),
                    {
                        "requested_name": clean_text(entity.requested_name),
                        "reason": entity.reason,
                        "candidates_considered": entity.candidates_considered,
                    },
                )
            )
            continue
        if _activity_named(plan, {"attraction"}, name):
            continue
        soft_slots = [
            (day_index, activity_index, activity)
            for day_index, activity_index, activity in _activities(plan)
            if activity.get("type") == "attraction"
            and normalize_token(activity.get("position")) not in required_tokens
            and normalize_token(activity.get("position")) not in {
                normalize_token(value)
                for value in _constraint_values(task, ConstraintKind.ATTRACTION_NAME.value, forbid=False)
            }
        ]
        for day_index, activity_index, activity in soft_slots[:4]:
            replacement = _attraction_activity_from_candidate(candidate, task, activity)
            if not _candidate_open_for_activity(candidate, replacement):
                shifted = _shift_activity_inside_open_window(replacement, candidate)
                replacement = shifted or replacement
            neighbor = copy.deepcopy(dict(plan))
            neighbor["itinerary"][day_index]["activities"][activity_index] = replacement
            result.append(
                (
                    "repair_required_attraction_replace",
                    neighbor,
                    {
                        "requested_name": entity.requested_name,
                        "matched_name": _candidate_name(candidate),
                        "resolution": entity.to_dict(),
                    },
                )
            )
        if not soft_slots:
            neighbor = copy.deepcopy(dict(plan))
            _insert_activity_json(neighbor, _attraction_activity_from_candidate(candidate, task), prefer_day=1)
            result.append(
                (
                    "repair_required_attraction_insert",
                    neighbor,
                    {
                        "requested_name": entity.requested_name,
                        "matched_name": _candidate_name(candidate),
                        "resolution": entity.to_dict(),
                    },
                )
            )
    return result


def _repair_time_window_variants(
    plan: Mapping[str, Any],
    task: TaskIR,
    pool: CandidatePool,
    intent: RepairIntent,
) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    result = []
    targets = [intent.raw.get("window")] if isinstance(intent.raw.get("window"), Mapping) else _time_window_targets(task)
    for target in targets:
        if not isinstance(target, Mapping):
            continue
        poi = clean_text(target.get("poi") or intent.target_name)
        if intent.target_name and normalize_token(poi) != normalize_token(intent.target_name):
            continue
        start, end = _window_bounds(target)
        if not poi or not start:
            continue
        neighbor = copy.deepcopy(dict(plan))
        activity_ref = _find_activity_ref(neighbor, poi)
        if activity_ref is None:
            candidate = _candidate_by_name(pool.attraction_options, poi) or _candidate_by_name(pool.restaurant_options, poi)
            if not candidate:
                result.append(("time_window_infeasible_missing_candidate", dict(plan), {"poi": poi}))
                continue
            activity = (
                _restaurant_activity_from_candidate(candidate, task, "lunch")
                if candidate in pool.restaurant_options
                else _attraction_activity_from_candidate(candidate, task)
            )
            activity["start_time"] = start
            activity["end_time"] = end or add_minutes(start, 60)
            _insert_activity_json(neighbor, activity, prefer_day=1)
        else:
            day_index, activity_index, activity = activity_ref
            adjusted = copy.deepcopy(activity)
            duration = max(30, parse_time(activity.get("end_time")) - parse_time(activity.get("start_time")))
            adjusted["start_time"] = start
            adjusted["end_time"] = end or add_minutes(start, duration)
            adjusted["transports"] = []
            neighbor["itinerary"][day_index]["activities"][activity_index] = adjusted
        _sort_days_by_time(neighbor)
        result.append(("repair_time_window_anchor", neighbor, {"poi": poi, "start": start, "end": end}))
    return result


def _repair_transport_variants(
    plan: Mapping[str, Any],
    task: TaskIR,
    env_adapter: Optional[Any],
) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    result = []
    cleared = copy.deepcopy(dict(plan))
    for _, _, activity in _activities(cleared):
        if activity.get("type") not in {"train", "airplane"}:
            activity["transports"] = []
    result.append(("repair_transport_clear_and_rebuild", cleared, {"strategy": "clear_transports"}))

    if env_adapter is not None:
        mode_switched = copy.deepcopy(dict(plan))
        changed = False
        required, forbidden = _mode_constraints(task, ConstraintKind.INNERCITY_MODE.value)
        preferred_modes = list(required or {"metro", "walk", "taxi"})
        for _, _, activity in _activities(mode_switched):
            route = activity.get("transports") or []
            if not route:
                continue
            start = route[0].get("start")
            end = route[-1].get("end")
            start_time = route[0].get("start_time") or activity.get("start_time") or "08:30"
            for mode in preferred_modes:
                if mode in forbidden:
                    continue
                try:
                    raw = env_adapter.goto(task.target_city, start, end, start_time, mode)
                except Exception:
                    raw = []
                normalized = _normalize_route(raw, task.people_number, mode)
                if normalized:
                    activity["transports"] = normalized
                    changed = True
                    break
        if changed:
            result.append(("repair_transport_mode_budget", mode_switched, {"strategy": "mode_switch"}))
    return result


def _repair_hotel_variants(
    plan: Mapping[str, Any],
    task: TaskIR,
    pool: CandidatePool,
    target: Optional[str],
) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    result = []
    candidates: List[Mapping[str, Any]] = []
    unresolved: List[ResolvedEntity] = []
    for entity in _resolved_targets(task, pool, "hotel", target):
        if entity.match_type != "unresolved" and entity.candidate_object:
            candidates.append(entity.candidate_object)
        else:
            unresolved.append(entity)
    required_features = _constraint_values(task, ConstraintKind.HOTEL_FEATURE.value, forbid=False)
    required_room = _first_value(_constraint_values(task, ConstraintKind.ROOM_TYPE.value, forbid=False))
    for candidate in pool.hotel_options:
        if required_features and not _matches_any(_candidate_get(candidate, "feature", "featurehoteltype", "featureHotelType"), required_features):
            continue
        if required_room and normalize_token(_candidate_get(candidate, "room_type", "numbed", "numBed")) != normalize_token(required_room):
            continue
        candidates.append(candidate)
    for candidate in _dedupe_candidates(candidates)[:6]:
        neighbor = copy.deepcopy(dict(plan))
        _replace_all_hotels_json(neighbor, task, candidate)
        result.append(
            (
                "repair_hotel_requirement",
                neighbor,
                {"name": _candidate_name(candidate)},
            )
        )
    if not result and unresolved:
        for entity in unresolved:
            result.append(
                (
                    "hotel_requirement_unresolved",
                    dict(plan),
                    {
                        "requested_name": entity.requested_name,
                        "reason": entity.reason,
                        "candidates_considered": entity.candidates_considered,
                    },
                )
            )
    return result


def _repair_forbidden_variants(
    plan: Mapping[str, Any],
    task: TaskIR,
    pool: CandidatePool,
    intent: RepairIntent,
) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    result = []
    target_token = normalize_token(intent.target_name)
    type_map = {
        "remove_forbidden_attraction": {"attraction"},
        "remove_forbidden_restaurant": {"breakfast", "lunch", "dinner"},
        "remove_forbidden_hotel": {"accommodation"},
    }
    for day_index, activity_index, activity in _activities(plan):
        if activity.get("type") not in type_map.get(intent.action, set()):
            continue
        if target_token and normalize_token(activity.get("position")) != target_token:
            continue
        neighbor = copy.deepcopy(dict(plan))
        del neighbor["itinerary"][day_index]["activities"][activity_index]
        result.append(("repair_forbidden_drop", neighbor, {"name": activity.get("position")}))
    return result


def _duplicate_replacement_neighbors(
    plan: Mapping[str, Any],
    task: TaskIR,
    pool: CandidatePool,
) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    seen = set()
    result = []
    for day_index, activity_index, activity in _activities(plan):
        if activity.get("type") != "attraction":
            continue
        key = normalize_token(activity.get("position"))
        if key not in seen:
            seen.add(key)
            continue
        for candidate in pool.attraction_options[:20]:
            if normalize_token(_candidate_name(candidate)) not in seen:
                neighbor = copy.deepcopy(dict(plan))
                replacement = copy.deepcopy(activity)
                replacement["position"] = _candidate_name(candidate)
                replacement["price"] = _candidate_price(candidate)
                replacement["transports"] = []
                neighbor["itinerary"][day_index]["activities"][activity_index] = replacement
                result.append(("replace_duplicate_attraction", neighbor, {"name": replacement["position"]}))
                break
    return result


def _missing_required_neighbors(
    plan: Mapping[str, Any],
    task: TaskIR,
    pool: CandidatePool,
) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    result = []
    present_attractions = {
        normalize_token(activity.get("position"))
        for _, _, activity in _activities(plan)
        if activity.get("type") == "attraction"
    }
    for entity in _resolved_targets(task, pool, "attraction"):
        value = entity.matched_name or entity.requested_name
        if normalize_token(value) in present_attractions:
            continue
        candidate = entity.candidate_object if entity.match_type != "unresolved" else None
        if not candidate:
            continue
        neighbor = copy.deepcopy(dict(plan))
        if not neighbor.get("itinerary"):
            neighbor["itinerary"] = [{"day": 1, "activities": []}]
        activity = {
            "type": "attraction",
            "position": _candidate_name(candidate),
            "start_time": "09:30",
            "end_time": "10:30",
            "tickets": max(1, int(task.people_number or 1)),
            "price": _candidate_price(candidate),
            "cost": _candidate_price(candidate) * max(1, int(task.people_number or 1)),
            "transports": [],
        }
        neighbor["itinerary"][0].setdefault("activities", []).append(activity)
        result.append(("insert_required_attraction", neighbor, {"name": _candidate_name(candidate)}))
    return result


def _attraction_activity_from_candidate(
    candidate: Mapping[str, Any],
    task: TaskIR,
    template: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    template = template or {}
    start = clean_text(template.get("start_time")) or _candidate_get(candidate, "open_time", "opentime") or "09:30"
    duration = max(30, parse_time(template.get("end_time")) - parse_time(template.get("start_time")))
    if duration <= 30:
        duration = int(_as_float(_candidate_get(candidate, "recommend_min_time", "recommendmintime"), 1.0) * 60)
        duration = max(60, min(180, duration))
    price = _candidate_price(candidate)
    people = max(1, int(task.people_number or 1))
    return {
        "type": "attraction",
        "position": _candidate_name(candidate),
        "start_time": start,
        "end_time": add_minutes_safe(start, duration),
        "price": price,
        "cost": price * people,
        "tickets": people,
        "transports": [],
    }


def _restaurant_activity_from_candidate(
    candidate: Mapping[str, Any],
    task: TaskIR,
    meal: str,
    template: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    template = template or {}
    defaults = {
        "breakfast": ("07:30", "08:15"),
        "lunch": ("12:00", "13:00"),
        "dinner": ("18:00", "19:00"),
    }
    meal = meal if meal in defaults else "lunch"
    start, end = defaults[meal]
    start = clean_text(template.get("start_time")) or start
    end = clean_text(template.get("end_time")) or end
    price = _candidate_price(candidate)
    people = max(1, int(task.people_number or 1))
    return {
        "type": meal,
        "position": _candidate_name(candidate),
        "start_time": start,
        "end_time": end,
        "price": price,
        "cost": price * people,
        "tickets": people,
        "transports": [],
    }


def _hotel_activity_from_candidate(candidate: Mapping[str, Any], task: TaskIR) -> Dict[str, Any]:
    people = max(1, int(task.people_number or 1))
    room_type = int(_as_float(_candidate_get(candidate, "room_type", "numbed", "numBed"), 2) or 2)
    room_type = max(1, room_type)
    rooms = max(1, math.ceil(people / room_type))
    price = _candidate_price(candidate)
    return {
        "type": "accommodation",
        "position": _candidate_name(candidate),
        "start_time": "20:30",
        "end_time": "23:00",
        "room_type": room_type,
        "rooms": rooms,
        "price": price,
        "cost": price * rooms,
        "transports": [],
    }


def _insert_activity_json(plan: Dict[str, Any], activity: Dict[str, Any], prefer_day: int = 1) -> None:
    itinerary = plan.setdefault("itinerary", [])
    if not itinerary:
        itinerary.append({"day": 1, "activities": []})
    day_index = min(max(1, int(prefer_day or 1)), len(itinerary)) - 1
    activities = itinerary[day_index].setdefault("activities", [])
    insert_at = len(activities)
    for index, existing in enumerate(activities):
        if existing.get("type") in {"train", "airplane"} and index > 0:
            insert_at = index
            break
        if existing.get("type") == "accommodation" and index > 0:
            insert_at = index
            break
    activities.insert(insert_at, activity)


def _replace_all_hotels_json(plan: Dict[str, Any], task: TaskIR, candidate: Mapping[str, Any]) -> None:
    replacement = _hotel_activity_from_candidate(candidate, task)
    replaced = False
    for _, _, activity in _activities(plan):
        if activity.get("type") == "accommodation":
            start = activity.get("start_time", replacement["start_time"])
            end = activity.get("end_time", replacement["end_time"])
            activity.clear()
            activity.update(copy.deepcopy(replacement))
            activity["start_time"] = start
            activity["end_time"] = end
            replaced = True
    if not replaced and max(1, int(task.days or 1)) > 1:
        _insert_activity_json(plan, replacement, prefer_day=1)


def _sort_days_by_time(plan: Dict[str, Any]) -> None:
    for day in plan.get("itinerary", []) or []:
        activities = day.get("activities")
        if isinstance(activities, list):
            activities.sort(key=lambda activity: parse_time(activity.get("start_time")) if isinstance(activity, Mapping) else 9999)


def _shift_activity_inside_open_window(
    activity: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> Optional[Dict[str, Any]]:
    open_time = clean_text(_candidate_get(candidate, "open_time", "opentime"))
    close_time = clean_text(_candidate_get(candidate, "end_time", "endtime", "close_time"))
    if not open_time or not close_time:
        return None
    duration = max(30, parse_time(activity.get("end_time")) - parse_time(activity.get("start_time")))
    open_minutes = parse_time(open_time)
    close_minutes = parse_time(close_time)
    if close_minutes <= open_minutes:
        close_minutes += 24 * 60
    if open_minutes + duration > close_minutes:
        return None
    shifted = copy.deepcopy(dict(activity))
    shifted["start_time"] = open_time
    shifted["end_time"] = add_minutes_safe(open_time, duration)
    return shifted


def _candidate_open_for_activity(candidate: Mapping[str, Any], activity: Mapping[str, Any]) -> bool:
    open_time = clean_text(_candidate_get(candidate, "open_time", "opentime"))
    close_time = clean_text(_candidate_get(candidate, "end_time", "endtime", "close_time"))
    if not open_time or not close_time:
        return True
    start = parse_time(activity.get("start_time"))
    end = parse_time(activity.get("end_time"))
    open_minutes = parse_time(open_time)
    close_minutes = parse_time(close_time)
    if close_minutes <= open_minutes:
        close_minutes += 24 * 60
        if start < open_minutes:
            start += 24 * 60
        if end < open_minutes:
            end += 24 * 60
    return start >= open_minutes and end <= close_minutes


def _activity_named(plan: Mapping[str, Any], types: set, name: Any) -> bool:
    target = normalize_token(name)
    return any(
        activity.get("type") in types and normalize_token(activity.get("position")) == target
        for _, _, activity in _activities(plan)
    )


def _find_activity_ref(
    plan: Mapping[str, Any],
    name: Any,
) -> Optional[Tuple[int, int, Dict[str, Any]]]:
    target = normalize_token(name)
    for day_index, activity_index, activity in _activities(plan):
        if normalize_token(activity.get("position")) == target:
            return day_index, activity_index, activity
    return None


def _used_positions(plan: Mapping[str, Any], activity_types: set) -> set:
    return {
        normalize_token(activity.get("position"))
        for _, _, activity in _activities(plan)
        if activity.get("type") in activity_types
    }


def _dedupe_candidates(records: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    seen = set()
    result = []
    for record in records:
        token = normalize_token(_candidate_name(record))
        if not token or token in seen:
            continue
        seen.add(token)
        result.append(record)
    return result


def _first_value(values: Sequence[Any]) -> Any:
    for value in values:
        if value not in (None, ""):
            return value
    return None


def _normalize_route(raw: Any, people: int, requested_mode: str) -> List[Dict[str, Any]]:
    try:
        from .plan_builder import canonicalize_transport_route

        route = canonicalize_transport_route(raw, max(1, int(people or 1)))
    except Exception:
        route = []
    for segment in route:
        segment.setdefault("mode", requested_mode)
        segment.setdefault("type", requested_mode)
    return route


def add_minutes_safe(start: Any, minutes: int) -> str:
    try:
        from .plan_builder import add_minutes

        return add_minutes(start, minutes)
    except Exception:
        total = parse_time(start) + int(minutes)
        return "{:02d}:{:02d}".format((total // 60) % 24, total % 60)


def _select_best(
    candidates: Sequence[CandidatePlan],
    critic_report: Optional[CriticReport] = None,
) -> CandidatePlan:
    valid = [candidate for candidate in candidates if _non_empty(candidate.plan)]
    if not valid:
        valid = list(candidates)
    schema_valid = [candidate for candidate in valid if (candidate.evaluation or {}).get("schema_ok") is True]
    if schema_valid:
        valid = schema_valid

    ranking = {}
    if critic_report:
        for item in critic_report.candidate_ranking:
            try:
                ranking[clean_text(item.get("label"))] = int(item.get("rank", 999))
            except Exception:
                continue

    best = sorted(
        valid,
        key=lambda candidate: (_candidate_key(candidate), -ranking.get(candidate.label, 999)),
        reverse=True,
    )[0]
    tied = [
        candidate
        for candidate in valid
        if tuple(candidate.score or ()) == tuple(best.score or ())
    ]
    if len(tied) > 1 and ranking:
        best = sorted(tied, key=lambda candidate: ranking.get(candidate.label, 999))[0]
    return best


def _candidate_key(candidate: CandidatePlan) -> Tuple[Any, ...]:
    score = tuple(candidate.score or ())
    schema = 1 if (candidate.evaluation or {}).get("schema_ok") is True else 0
    non_empty = 1 if _non_empty(candidate.plan) else 0
    return (schema, non_empty) + score


def _score(query: Mapping[str, Any], plan: Mapping[str, Any]) -> Tuple[Any, ...]:
    try:
        return tuple(score_proxy(query, plan))
    except Exception:
        return (0, 0, 0, 0.0, 0.0, -10_000_000.0, -10_000_000.0)


def _compact_evaluation(evaluation: Optional[Mapping[str, Any]]) -> dict:
    evaluation = evaluation or {}
    return {
        "schema_ok": evaluation.get("schema_ok"),
        "commonsense_ok": evaluation.get("commonsense_ok"),
        "hard_logic_ok": evaluation.get("hard_logic_ok"),
        "error_summary": evaluation.get("error_summary", [])[:3]
        if isinstance(evaluation.get("error_summary"), list)
        else evaluation.get("error_summary"),
    }


def _pool_with_hints(pool: CandidatePool, hints: Mapping[str, Any]) -> Tuple[CandidatePool, List[str]]:
    log: List[str] = []
    result = copy.deepcopy(pool)
    if hints.get("forbidden_attraction_names"):
        result.attraction_options = [
            item for item in result.attraction_options
            if normalize_token(_candidate_name(item)) not in hints["forbidden_attraction_names"]
        ]
    if hints.get("forbidden_restaurant_names"):
        result.restaurant_options = [
            item for item in result.restaurant_options
            if normalize_token(_candidate_name(item)) not in hints["forbidden_restaurant_names"]
        ]
    if hints.get("forced_hotel_names"):
        filtered = [
            item for item in result.hotel_options
            if normalize_token(_candidate_name(item)) in hints["forced_hotel_names"]
        ]
        if filtered:
            result.hotel_options = filtered
        else:
            log.append("forced_hotel_names_not_found")
    if hints.get("required_hotel_features"):
        filtered = [
            item for item in result.hotel_options
            if _matches_any(_candidate_get(item, "feature", "featurehoteltype", "featureHotelType"), hints["required_hotel_features"])
        ]
        if filtered:
            result.hotel_options = filtered
        else:
            log.append("required_hotel_features_not_found")
    if hints.get("forced_attraction_names"):
        filtered = [
            item for item in result.attraction_options
            if normalize_token(_candidate_name(item)) in hints["forced_attraction_names"]
        ]
        if filtered:
            result.attraction_options = filtered
        else:
            log.append("forced_attraction_names_not_found")
    if hints.get("forced_restaurant_names"):
        filtered = [
            item for item in result.restaurant_options
            if normalize_token(_candidate_name(item)) in hints["forced_restaurant_names"]
        ]
        if filtered:
            result.restaurant_options = filtered
        else:
            log.append("forced_restaurant_names_not_found")
    if hints.get("forced_restaurant_types"):
        filtered = [
            item for item in result.restaurant_options
            if _matches_any(_candidate_get(item, "cuisine", "type", "restaurant_type"), hints["forced_restaurant_types"])
        ]
        if filtered:
            result.restaurant_options = filtered
        else:
            log.append("forced_restaurant_types_not_found")
    return result, log


def _hints_from_intents(intents: Sequence[RepairIntent]) -> dict:
    hints: Dict[str, set] = {
        "forced_attraction_names": set(),
        "forbidden_attraction_names": set(),
        "forced_restaurant_names": set(),
        "forced_restaurant_types": set(),
        "forbidden_restaurant_names": set(),
        "forced_hotel_names": set(),
        "required_hotel_features": set(),
        "required_room_type": set(),
        "forbidden_modes": set(),
        "required_modes": set(),
    }
    for intent in intents:
        name = normalize_token(intent.target_name)
        if intent.action in {"force_required_attraction", "replace_closed_attraction"} and name:
            hints["forced_attraction_names"].add(name)
        elif intent.action == "force_required_restaurant" and name:
            hints["forced_restaurant_names"].add(name)
        elif intent.action == "remove_forbidden_attraction" and name:
            hints["forbidden_attraction_names"].add(name)
        elif intent.action == "replace_restaurant_for_required_name" and name:
            hints["forced_restaurant_names"].add(name)
        elif intent.action == "replace_restaurant_for_required_type" and name:
            hints["forced_restaurant_types"].add(name)
        elif intent.action == "remove_forbidden_restaurant" and name:
            hints["forbidden_restaurant_names"].add(name)
        elif intent.action == "replace_hotel_for_required_name" and name:
            hints["forced_hotel_names"].add(name)
        elif intent.action in {"replace_hotel_for_feature", "replace_hotel_for_requirement"} and name:
            hints["required_hotel_features"].add(name)
        elif intent.action == "replace_hotel_for_room_type" and name:
            hints["required_room_type"].add(name)
    return {key: value for key, value in hints.items() if value}


def _transport_chain_issues(plan: Mapping[str, Any]) -> List[dict]:
    issues = []
    previous = ""
    for day_index, activity_index, activity in _activities(plan):
        current, next_previous = _activity_chain_positions(activity)
        transports = activity.get("transports")
        if previous and current and normalize_token(previous) != normalize_token(current):
            issue = {
                "day": day_index + 1,
                "index": activity_index + 1,
                "expected_start": previous,
                "expected_end": current,
                "missing_route": not transports,
            }
            if not isinstance(transports, list) or not transports:
                issues.append(issue)
            else:
                first = transports[0] if isinstance(transports[0], Mapping) else {}
                last = transports[-1] if isinstance(transports[-1], Mapping) else {}
                if normalize_token(first.get("start")) != normalize_token(previous) or normalize_token(last.get("end")) != normalize_token(current):
                    issue.update({"actual_start": first.get("start"), "actual_end": last.get("end")})
                    issues.append(issue)
        if next_previous:
            previous = next_previous
    return issues


def _activity_chain_positions(activity: Mapping[str, Any]) -> Tuple[str, str]:
    if activity.get("type") in {"train", "airplane"} or activity.get("TrainID") or activity.get("FlightID"):
        return clean_text(activity.get("start")), clean_text(activity.get("end"))
    position = clean_text(activity.get("position"))
    return position, position


def _closed_activity_names(
    plan: Mapping[str, Any],
    task: TaskIR,
    pool: Optional[CandidatePool],
    activity_types: set,
) -> List[str]:
    if pool is None:
        return []
    options = []
    if "attraction" in activity_types:
        options.extend(pool.attraction_options)
    if {"breakfast", "lunch", "dinner"} & activity_types:
        options.extend(pool.restaurant_options)
    result = []
    for _, _, activity in _activities(plan):
        if activity.get("type") not in activity_types:
            continue
        candidate = _candidate_by_name(options, activity.get("position"))
        if candidate and not _candidate_open_for_activity(candidate, activity):
            result.append(clean_text(activity.get("position")))
    return result


def _time_window_targets(task: TaskIR) -> List[dict]:
    targets = []
    for constraint in task.constraints:
        if constraint.kind != ConstraintKind.VISIT_TIME_WINDOW.value or not isinstance(constraint.value, Mapping):
            continue
        target = dict(constraint.value)
        if target.get("poi"):
            targets.append(target)
    return targets


def _window_bounds(value: Mapping[str, Any]) -> Tuple[str, str]:
    start = clean_text(value.get("start") or value.get("begin") or value.get("from") or value.get("earliest"))
    end = clean_text(value.get("end") or value.get("until") or value.get("latest"))
    if not start and isinstance(value.get("arrive"), Mapping):
        start = clean_text(value["arrive"].get("time"))
    if not end and isinstance(value.get("leave"), Mapping):
        end = clean_text(value["leave"].get("time"))
    return start, end


def _time_window_failure_count(plan: Mapping[str, Any], task: TaskIR) -> int:
    failures = 0
    for target in _time_window_targets(task):
        poi = clean_text(target.get("poi"))
        if not poi:
            continue
        ref = _find_activity_ref(plan, poi)
        if ref is None:
            failures += 1
            continue
        _, _, activity = ref
        start, end = _window_bounds(target)
        if start and parse_time(activity.get("start_time")) < parse_time(start):
            failures += 1
            continue
        if end and parse_time(activity.get("end_time")) > parse_time(end):
            failures += 1
    return failures


def _hard_logic_categories(query: Mapping[str, Any], hard_logic_issues: Sequence[str]) -> Dict[str, int]:
    hard_logic_py = query.get("hard_logic_py") or []
    result: Dict[str, int] = {}
    for key in hard_logic_issues:
        text = ""
        try:
            index = int(str(key).rsplit("_", 1)[-1])
            if 0 <= index < len(hard_logic_py):
                text = str(hard_logic_py[index])
        except Exception:
            text = str(key)
        category = _hard_logic_category(text or key)
        result[category] = result.get(category, 0) + 1
    return result


def _hard_logic_category(text: Any) -> str:
    lower = str(text).casefold()
    if "inner_city_transportation_cost" in lower or "innercity" in lower:
        if "cost" in lower or "budget" in lower:
            return "innercity_budget"
        return "innercity_mode"
    if "inter_city_transportation_cost" in lower:
        if "cost" in lower or "budget" in lower:
            return "intercity_budget"
        return "intercity_mode"
    if "restaurant_name_set" in lower:
        return "restaurant_name"
    if "restaurant_type_set" in lower:
        return "restaurant_type"
    if "attraction_name_set" in lower:
        return "attraction_name"
    if "attraction_type_set" in lower:
        return "attraction_type"
    if "accommodation_name_set" in lower or "accommodation_type_set" in lower:
        return "hotel_feature"
    if "activity_start_time" in lower or "activity_end_time" in lower or "time" in lower:
        return "time_window"
    if "total_cost" in lower:
        return "total_budget"
    return "other"


def _issue_contains(issues: Sequence[str], text: str) -> bool:
    needle = text.casefold()
    return any(needle in str(issue).casefold() for issue in issues)


def _used_forbidden(present: Sequence[str], forbidden: Sequence[Any]) -> List[str]:
    forbidden_tokens = {normalize_token(item) for item in forbidden}
    return [item for item in present if normalize_token(item) in forbidden_tokens]


def _forbidden_used_names(plan: Mapping[str, Any], task: TaskIR, domain: str) -> List[str]:
    if domain == "restaurant":
        present = [
            activity.get("position")
            for _, _, activity in _activities(plan)
            if activity.get("type") in {"breakfast", "lunch", "dinner"}
        ]
        forbidden = _constraint_values(task, ConstraintKind.RESTAURANT_NAME.value, forbid=True)
    elif domain == "attraction":
        present = [
            activity.get("position")
            for _, _, activity in _activities(plan)
            if activity.get("type") == "attraction"
        ]
        forbidden = _constraint_values(task, ConstraintKind.ATTRACTION_NAME.value, forbid=True)
    else:
        present = [
            activity.get("position")
            for _, _, activity in _activities(plan)
            if activity.get("type") == "accommodation"
        ]
        forbidden = _constraint_values(task, ConstraintKind.HOTEL_NAME.value, forbid=True)
    return _used_forbidden([clean_text(item) for item in present], forbidden)


def _mode_constraints(task: TaskIR, kind: str) -> Tuple[set, set]:
    required = {normalize_token(value) for value in _constraint_values(task, kind, forbid=False)}
    forbidden = {normalize_token(value) for value in _constraint_values(task, kind, forbid=True)}
    return {item for item in required if item}, {item for item in forbidden if item}


def _mode_failure_count(modes: Sequence[str], required: set, forbidden: set) -> int:
    mode_tokens = {normalize_token(mode) for mode in modes if mode}
    failures = 0
    if required and not (mode_tokens & required):
        failures += 1
    failures += len(mode_tokens & forbidden)
    return failures


def _bool_value(value: Any) -> int:
    if value is True:
        return 1
    if value is False:
        return 0
    return 0


def _weighted_shuffle(
    operators: Sequence[Tuple[str, Dict[str, Any], Dict[str, Any]]],
    vector: FailureVector,
    rng: random.Random,
) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    decorated = []
    for item in operators:
        operator = item[0]
        weight = _operator_weight(operator, vector)
        decorated.append((rng.random() / max(0.01, weight), item))
    decorated.sort(key=lambda item: item[0])
    return [item for _, item in decorated]


def _operator_weight(operator: str, vector: FailureVector) -> float:
    weight = 1.0
    if vector.closed_attractions and ("closed" in operator or "attraction" in operator):
        weight += 4.0
    if vector.missing_required_restaurants and "restaurant" in operator:
        weight += 5.0
    if vector.missing_required_attractions and "attraction" in operator:
        weight += 4.0
    if vector.time_window_failures and ("time_window" in operator or "shift" in operator or "swap" in operator):
        weight += 4.0
    if vector.innercity_budget_excess and ("transport" in operator or "mode" in operator):
        weight += 3.0
    if vector.invalid_transport_edges and ("transport" in operator or "route" in operator):
        weight += 4.0
    if vector.repeated_attractions and ("duplicate" in operator or "drop" in operator):
        weight += 4.0
    return weight


def _name_in_pool(name: str, target_type: Optional[str], pool: CandidatePool) -> bool:
    if not name:
        return True
    target = normalize_token(name)
    domains = []
    if target_type == "attraction":
        domains = [pool.attraction_options]
    elif target_type == "restaurant":
        domains = [pool.restaurant_options]
    elif target_type == "hotel":
        domains = [pool.hotel_options]
    else:
        domains = [pool.attraction_options, pool.restaurant_options, pool.hotel_options]
    return any(normalize_token(_candidate_name(item)) == target for records in domains for item in records)


def _candidate_by_name(records: Sequence[Mapping[str, Any]], name: Any) -> Optional[Mapping[str, Any]]:
    target = normalize_token(name)
    for record in records:
        if normalize_token(_candidate_name(record)) == target:
            return record
    return None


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
    return _as_float(_candidate_get(candidate, "price", "Price", "cost", "Cost", "avg_price"), 0.0)


def _activities(plan: Mapping[str, Any]) -> Iterable[Tuple[int, int, Dict[str, Any]]]:
    for day_index, day in enumerate(plan.get("itinerary", []) or []):
        if not isinstance(day, Mapping):
            continue
        for activity_index, activity in enumerate(day.get("activities", []) or []):
            if isinstance(activity, dict):
                yield day_index, activity_index, activity


def _plan_cost(plan: Mapping[str, Any]) -> float:
    total = 0.0
    for _, _, activity in _activities(plan):
        total += _as_float(activity.get("cost"), 0.0)
        for transport in activity.get("transports", []) or []:
            if isinstance(transport, Mapping):
                total += _as_float(transport.get("cost"), 0.0)
    return total


def _domain_cost(plan: Mapping[str, Any], activity_types: set) -> float:
    return sum(_as_float(activity.get("cost"), 0.0) for _, _, activity in _activities(plan) if activity.get("type") in activity_types)


def _innercity_cost(plan: Mapping[str, Any]) -> float:
    total = 0.0
    for _, _, activity in _activities(plan):
        for transport in activity.get("transports", []) or []:
            if isinstance(transport, Mapping):
                total += _as_float(transport.get("cost"), 0.0)
    return total


def _transport_modes(plan: Mapping[str, Any]) -> List[str]:
    modes = []
    for _, _, activity in _activities(plan):
        for transport in activity.get("transports", []) or []:
            if isinstance(transport, Mapping):
                mode = clean_text(transport.get("mode") or transport.get("type"))
                if mode:
                    modes.append(mode)
    return modes


def _budget_limits(task: TaskIR) -> dict:
    mapping = {
        ConstraintKind.BUDGET_TOTAL.value: "total",
        ConstraintKind.BUDGET_INTERCITY.value: "intercity",
        ConstraintKind.BUDGET_HOTEL.value: "hotel",
        ConstraintKind.BUDGET_RESTAURANT.value: "restaurant",
        ConstraintKind.BUDGET_ATTRACTION.value: "attraction",
        ConstraintKind.INNERCITY_BUDGET.value: "innercity",
    }
    result = {}
    for constraint in task.constraints:
        if constraint.kind in mapping and constraint.operator == Operator.LEQ.value:
            result[mapping[constraint.kind]] = _as_float(constraint.value, 0.0)
    return result


def _constraint_values(task: TaskIR, kind: str, forbid: bool) -> List[Any]:
    values = []
    for constraint in task.constraints:
        if constraint.kind != kind:
            continue
        is_forbid = constraint.operator == Operator.FORBID_ANY.value
        if is_forbid == forbid:
            values.extend(_flatten(constraint.value))
    return values


def _missing_names(required: Sequence[Any], present: Sequence[str]) -> List[str]:
    present_tokens = {normalize_token(item) for item in present}
    missing = []
    for item in required:
        if isinstance(item, Mapping):
            continue
        token = normalize_token(item)
        if token and token not in present_tokens:
            missing.append(clean_text(item))
    return missing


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


def _matches_any(value: Any, targets: Sequence[Any]) -> bool:
    text = normalize_token(value)
    if not text:
        return False
    for target in targets:
        target_text = normalize_token(target)
        if target_text and (text == target_text or target_text in text or text in target_text):
            return True
    return False


def _counts(values: Sequence[str]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for value in values:
        if not value:
            continue
        counts[value] = counts.get(value, 0) + 1
    return counts


def _dedupe(values: Sequence[str]) -> List[str]:
    seen = set()
    result = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _non_empty(plan: Mapping[str, Any]) -> bool:
    return any(True for _ in _activities(plan))


def _fingerprint(plan: Mapping[str, Any]) -> str:
    try:
        return json.dumps(plan, sort_keys=True, ensure_ascii=False)
    except Exception:
        return repr(plan)


def _expired(deadline: Optional[float]) -> bool:
    return deadline is not None and time.time() >= deadline


def _time_low(deadline: Optional[float], cushion: float = 3.0) -> bool:
    return deadline is not None and time.time() >= deadline - cushion


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in (None, ""):
            return default
        return float(str(value).replace(",", ""))
    except (TypeError, ValueError):
        return default


def _error_payload(exc: Exception) -> dict:
    return {"type": type(exc).__name__, "message": str(exc)}


def _jsonable(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "item"):
        try:
            return _jsonable(value.item())
        except Exception:
            pass
    return value
