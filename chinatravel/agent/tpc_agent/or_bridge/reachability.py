"""Reachability-aware local repairs for missing inner-city routes."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .entity_resolver import EntityResolver
from .ir import CandidatePool, ConstraintKind, Operator, TaskIR
from .plan_builder import canonicalize_transport_route
from .utils import clean_text, normalize_token


@dataclass
class RouteEdge:
    prev_day: int
    prev_index: int
    current_day: int
    current_index: int
    prev_position: str
    current_position: str
    modes_tested: List[str] = field(default_factory=list)
    routes_found: Dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prev_day": self.prev_day,
            "prev_index": self.prev_index,
            "current_day": self.current_day,
            "current_index": self.current_index,
            "prev_position": self.prev_position,
            "current_position": self.current_position,
            "modes_tested": list(self.modes_tested),
            "routes_found": dict(self.routes_found),
        }


class ReachabilityRepair:
    def repair_unreachable_edges(
        self,
        plan: Mapping[str, Any],
        task: TaskIR,
        pool: CandidatePool,
        env_adapter: Any,
        deadline: Optional[float],
        query: Optional[Mapping[str, Any]] = None,
        lang: str = "en",
        max_candidates: int = 4,
    ) -> List[Any]:
        if env_adapter is None:
            return []
        allowed_modes = _allowed_modes(task)
        edges = unreachable_edges(plan, env_adapter, allowed_modes, task=task)
        if not edges:
            return []

        from .refinement import _repair_evaluate_candidate

        variants: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
        for edge in edges:
            if _expired(deadline) or len(variants) >= max_candidates * 4:
                break
            variants.extend(
                _edge_repair_variants(
                    plan,
                    task,
                    pool,
                    env_adapter,
                    edge,
                    allowed_modes,
                    max_variants=max(2, max_candidates),
                )
            )
            if not variants:
                variants.append(
                    (
                        "reachability_unrepaired",
                        dict(plan),
                        {
                            "edge": edge.to_dict(),
                            "reason": "no_reachable_replacement_found",
                            "route_lookup_matrix": route_lookup_matrix(
                                env_adapter,
                                task.target_city,
                                [(edge.prev_position, edge.current_position)],
                                allowed_modes,
                            ),
                        },
                    )
                )

        results = []
        seen = set()
        for operator, neighbor, detail in variants:
            if _expired(deadline) or len(results) >= max_candidates:
                break
            _clear_non_intercity_transports(neighbor)
            fingerprint = _fingerprint(neighbor)
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            candidate = _repair_evaluate_candidate(
                query or (task.raw_query or {}),
                task,
                pool,
                neighbor,
                env_adapter,
                lang,
                "reachability_{}_{}".format(operator, len(results)),
                "reachability_repair",
                {
                    "operator": operator,
                    "detail": detail,
                    "unreachable_edges": [edge.to_dict() for edge in edges[:6]],
                },
            )
            if candidate is not None:
                results.append(candidate)
        return sorted(results, key=lambda item: tuple(item.score or ()), reverse=True)[:max_candidates]


def unreachable_edges(
    plan: Mapping[str, Any],
    env_adapter: Any,
    allowed_modes: Sequence[str],
    task: Optional[TaskIR] = None,
) -> List[RouteEdge]:
    if env_adapter is None:
        return []
    city = clean_text((task.target_city if task else "") or plan.get("target_city"))
    chain = _activity_chain(plan)
    result: List[RouteEdge] = []
    for previous, current in zip(chain, chain[1:]):
        prev_position = _activity_end_position(previous[2])
        current_position = _activity_start_position(current[2])
        if not prev_position or not current_position:
            continue
        if normalize_token(prev_position) == normalize_token(current_position):
            continue
        start_time = clean_text(previous[2].get("end_time") or current[2].get("start_time") or "08:30")
        routes = {}
        for mode in allowed_modes:
            routes[mode] = bool(_lookup_route(env_adapter, city, prev_position, current_position, start_time, mode, task))
        if not any(routes.values()):
            result.append(
                RouteEdge(
                    prev_day=previous[0] + 1,
                    prev_index=previous[1] + 1,
                    current_day=current[0] + 1,
                    current_index=current[1] + 1,
                    prev_position=prev_position,
                    current_position=current_position,
                    modes_tested=list(allowed_modes),
                    routes_found=routes,
                )
            )
    return result


def route_lookup_matrix(
    env_adapter: Any,
    city: str,
    pairs: Sequence[Tuple[str, str]],
    allowed_modes: Sequence[str],
    start_time: str = "08:30",
    task: Optional[TaskIR] = None,
) -> List[dict]:
    rows = []
    for start, end in pairs:
        row = {"start": start, "end": end, "modes": {}}
        for mode in allowed_modes:
            row["modes"][mode] = bool(_lookup_route(env_adapter, city, start, end, start_time, mode, task))
        rows.append(row)
    return rows


def _edge_repair_variants(
    plan: Mapping[str, Any],
    task: TaskIR,
    pool: CandidatePool,
    env_adapter: Any,
    edge: RouteEdge,
    allowed_modes: Sequence[str],
    max_variants: int,
) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    chain = _activity_chain(plan)
    current_ref = _find_chain_ref(chain, edge.current_day - 1, edge.current_index - 1)
    previous_ref = _find_chain_ref(chain, edge.prev_day - 1, edge.prev_index - 1)
    if current_ref is None or previous_ref is None:
        return []
    current_activity = current_ref[2]
    previous_activity = previous_ref[2]
    next_activity = _next_activity(chain, edge.current_day - 1, edge.current_index - 1)
    result: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []

    for replacement in _reachable_replacements(
        current_activity,
        task,
        pool,
        env_adapter,
        edge.prev_position,
        _activity_start_position(next_activity) if next_activity else "",
        allowed_modes,
    )[:max_variants]:
        neighbor = copy.deepcopy(dict(plan))
        _replace_activity(neighbor, edge.current_day - 1, edge.current_index - 1, replacement)
        result.append(
            (
                "replace_current_{}".format(current_activity.get("type")),
                neighbor,
                {"edge": edge.to_dict(), "replacement": replacement.get("position")},
            )
        )

    if len(result) < max_variants and _soft_activity(previous_activity, task):
        prev_prev = _previous_activity(chain, edge.prev_day - 1, edge.prev_index - 1)
        prev_start = _activity_end_position(prev_prev) if prev_prev else ""
        for replacement in _reachable_replacements(
            previous_activity,
            task,
            pool,
            env_adapter,
            prev_start,
            edge.current_position,
            allowed_modes,
        )[: max_variants - len(result)]:
            neighbor = copy.deepcopy(dict(plan))
            _replace_activity(neighbor, edge.prev_day - 1, edge.prev_index - 1, replacement)
            result.append(
                (
                    "replace_previous_{}".format(previous_activity.get("type")),
                    neighbor,
                    {"edge": edge.to_dict(), "replacement": replacement.get("position")},
                )
            )

    if len(result) < max_variants:
        for hotel in _reachable_hotel_replacements(plan, task, pool, env_adapter, edge, allowed_modes):
            neighbor = copy.deepcopy(dict(plan))
            _replace_hotels(neighbor, task, hotel)
            result.append(
                (
                    "replace_hotel_reachable",
                    neighbor,
                    {"edge": edge.to_dict(), "replacement": _candidate_name(hotel)},
                )
            )
            if len(result) >= max_variants:
                break

    if len(result) < max_variants and _soft_activity(current_activity, task):
        neighbor = copy.deepcopy(dict(plan))
        _drop_activity(neighbor, edge.current_day - 1, edge.current_index - 1)
        result.append(("drop_current_soft", neighbor, {"edge": edge.to_dict()}))

    return result[:max_variants]


def _reachable_replacements(
    activity: Mapping[str, Any],
    task: TaskIR,
    pool: CandidatePool,
    env_adapter: Any,
    prev_position: str,
    next_position: str,
    allowed_modes: Sequence[str],
) -> List[Dict[str, Any]]:
    activity_type = clean_text(activity.get("type"))
    if activity_type == "attraction":
        records = _rank_attractions(activity, task, pool)
    elif activity_type in {"breakfast", "lunch", "dinner"}:
        records = _rank_restaurants(activity, task, pool)
    elif activity_type == "accommodation":
        records = _rank_hotels(task, pool)
    else:
        return []

    from .refinement import (
        _attraction_activity_from_candidate,
        _hotel_activity_from_candidate,
        _restaurant_activity_from_candidate,
    )

    result = []
    city = task.target_city
    used = set()
    for record in records:
        name = _candidate_name(record)
        token = normalize_token(name)
        if not token or token in used:
            continue
        used.add(token)
        if activity_type == "attraction":
            replacement = _attraction_activity_from_candidate(record, task, activity)
        elif activity_type in {"breakfast", "lunch", "dinner"}:
            replacement = _restaurant_activity_from_candidate(record, task, activity_type, activity)
        else:
            replacement = _hotel_activity_from_candidate(record, task)
            replacement["start_time"] = activity.get("start_time", replacement["start_time"])
            replacement["end_time"] = activity.get("end_time", replacement["end_time"])
        if prev_position and not _has_route(env_adapter, city, prev_position, _activity_start_position(replacement), activity.get("start_time", "08:30"), allowed_modes, task):
            continue
        if next_position and not _has_route(env_adapter, city, _activity_end_position(replacement), next_position, replacement.get("end_time", "08:30"), allowed_modes, task):
            continue
        result.append(replacement)
    return result


def _reachable_hotel_replacements(
    plan: Mapping[str, Any],
    task: TaskIR,
    pool: CandidatePool,
    env_adapter: Any,
    edge: RouteEdge,
    allowed_modes: Sequence[str],
) -> List[Mapping[str, Any]]:
    if "hotel" not in normalize_token(edge.prev_position) and "hotel" not in normalize_token(edge.current_position):
        involved = False
        for _, _, activity in _activity_chain(plan):
            if activity.get("type") == "accommodation" and normalize_token(activity.get("position")) in {
                normalize_token(edge.prev_position),
                normalize_token(edge.current_position),
            }:
                involved = True
                break
        if not involved:
            return []
    return [
        record
        for record in _rank_hotels(task, pool)
        if _candidate_name(record)
        and (
            _has_route(env_adapter, task.target_city, edge.prev_position, _candidate_name(record), "08:30", allowed_modes, task)
            or _has_route(env_adapter, task.target_city, _candidate_name(record), edge.current_position, "08:30", allowed_modes, task)
        )
    ][:8]


def _rank_attractions(activity: Mapping[str, Any], task: TaskIR, pool: CandidatePool) -> List[Mapping[str, Any]]:
    current_type = normalize_token(_candidate_get(_candidate_by_name(pool.attraction_options, activity.get("position")) or {}, "type", "attraction_type", "category"))
    used_required = _required_tokens(task, "attraction")
    used = {normalize_token(activity.get("position"))}
    records = []
    for record in pool.attraction_options:
        name = normalize_token(_candidate_name(record))
        if not name or name in used or name in used_required:
            continue
        record_type = normalize_token(_candidate_get(record, "type", "attraction_type", "category"))
        priority = 0 if current_type and record_type == current_type else 1
        records.append((priority, _candidate_price(record), record))
    return [record for _, _, record in sorted(records, key=lambda item: (item[0], item[1]))]


def _rank_restaurants(activity: Mapping[str, Any], task: TaskIR, pool: CandidatePool) -> List[Mapping[str, Any]]:
    resolver = EntityResolver(task, pool)
    required = [
        entity.candidate_object
        for entity in resolver.resolve_many_required(task).get("restaurants", [])
        if entity.candidate_object
    ]
    current_cuisine = normalize_token(_candidate_get(_candidate_by_name(pool.restaurant_options, activity.get("position")) or {}, "cuisine", "type", "restaurant_type"))
    scored = []
    for record in list(required) + list(pool.restaurant_options):
        cuisine = normalize_token(_candidate_get(record, "cuisine", "type", "restaurant_type"))
        priority = 0 if normalize_token(_candidate_name(record)) in _required_tokens(task, "restaurant") else 1
        if current_cuisine and cuisine == current_cuisine:
            priority -= 0.25
        scored.append((priority, _candidate_price(record), record))
    return [record for _, _, record in sorted(scored, key=lambda item: (item[0], item[1]))]


def _rank_hotels(task: TaskIR, pool: CandidatePool) -> List[Mapping[str, Any]]:
    resolver = EntityResolver(task, pool)
    required = [
        entity.candidate_object
        for entity in resolver.resolve_many_required(task).get("hotels", [])
        if entity.candidate_object
    ]
    required_features = {
        normalize_token(item)
        for constraint in task.constraints
        if constraint.kind == ConstraintKind.HOTEL_FEATURE.value and constraint.operator != Operator.FORBID_ANY.value
        for item in _flatten(constraint.value)
    }
    scored = []
    for record in list(required) + list(pool.hotel_options):
        feature = normalize_token(_candidate_get(record, "feature", "featurehoteltype", "featureHotelType"))
        priority = 0 if normalize_token(_candidate_name(record)) in _required_tokens(task, "hotel") else 1
        if required_features and feature in required_features:
            priority -= 0.25
        scored.append((priority, _candidate_price(record), record))
    return [record for _, _, record in sorted(scored, key=lambda item: (item[0], item[1]))]


def _lookup_route(
    env_adapter: Any,
    city: str,
    start: str,
    end: str,
    start_time: str,
    mode: str,
    task: Optional[TaskIR],
) -> List[Dict[str, Any]]:
    if not start or not end or normalize_token(start) == normalize_token(end):
        return []
    try:
        raw = env_adapter.goto(city, start, end, start_time, mode)
    except Exception:
        return []
    people = max(1, int((task.people_number if task else 1) or 1))
    return canonicalize_transport_route(raw, people)


def _has_route(
    env_adapter: Any,
    city: str,
    start: str,
    end: str,
    start_time: str,
    allowed_modes: Sequence[str],
    task: Optional[TaskIR],
) -> bool:
    if not start or not end:
        return True
    if normalize_token(start) == normalize_token(end):
        return True
    return any(_lookup_route(env_adapter, city, start, end, start_time, mode, task) for mode in allowed_modes)


def _allowed_modes(task: TaskIR) -> List[str]:
    allowed = {"taxi", "metro", "walk"}
    required = set()
    for constraint in task.constraints:
        if constraint.kind != ConstraintKind.INNERCITY_MODE.value:
            continue
        values = {normalize_token(item) for item in _flatten(constraint.value)}
        if constraint.operator == Operator.FORBID_ANY.value:
            allowed -= values
        else:
            required |= values
    if required:
        allowed &= required
    return [mode for mode in ("taxi", "metro", "walk") if mode in allowed]


def _activity_chain(plan: Mapping[str, Any]) -> List[Tuple[int, int, Dict[str, Any]]]:
    result = []
    for day_index, day in enumerate(plan.get("itinerary", []) or []):
        if not isinstance(day, Mapping):
            continue
        for activity_index, activity in enumerate(day.get("activities", []) or []):
            if isinstance(activity, dict):
                result.append((day_index, activity_index, activity))
    return result


def _find_chain_ref(chain: Sequence[Tuple[int, int, Dict[str, Any]]], day: int, index: int) -> Optional[Tuple[int, int, Dict[str, Any]]]:
    return next((item for item in chain if item[0] == day and item[1] == index), None)


def _previous_activity(chain: Sequence[Tuple[int, int, Dict[str, Any]]], day: int, index: int) -> Optional[Dict[str, Any]]:
    for pos, item in enumerate(chain):
        if item[0] == day and item[1] == index:
            return chain[pos - 1][2] if pos > 0 else None
    return None


def _next_activity(chain: Sequence[Tuple[int, int, Dict[str, Any]]], day: int, index: int) -> Optional[Dict[str, Any]]:
    for pos, item in enumerate(chain):
        if item[0] == day and item[1] == index:
            return chain[pos + 1][2] if pos + 1 < len(chain) else None
    return None


def _activity_start_position(activity: Optional[Mapping[str, Any]]) -> str:
    if not activity:
        return ""
    if activity.get("position"):
        return clean_text(activity.get("position"))
    return clean_text(activity.get("start"))


def _activity_end_position(activity: Optional[Mapping[str, Any]]) -> str:
    if not activity:
        return ""
    if activity.get("position"):
        return clean_text(activity.get("position"))
    return clean_text(activity.get("end") or activity.get("start"))


def _replace_activity(plan: Dict[str, Any], day_index: int, activity_index: int, activity: Mapping[str, Any]) -> None:
    plan["itinerary"][day_index]["activities"][activity_index] = copy.deepcopy(dict(activity))


def _drop_activity(plan: Dict[str, Any], day_index: int, activity_index: int) -> None:
    del plan["itinerary"][day_index]["activities"][activity_index]


def _replace_hotels(plan: Dict[str, Any], task: TaskIR, candidate: Mapping[str, Any]) -> None:
    from .refinement import _replace_all_hotels_json

    _replace_all_hotels_json(plan, task, candidate)


def _soft_activity(activity: Mapping[str, Any], task: TaskIR) -> bool:
    activity_type = clean_text(activity.get("type"))
    if activity_type in {"train", "airplane"}:
        return False
    name = normalize_token(activity.get("position"))
    if not name:
        return True
    required = set()
    for domain in ("attraction", "restaurant", "hotel"):
        required |= _required_tokens(task, domain)
    return name not in required


def _required_tokens(task: TaskIR, domain: str) -> set:
    kind = {
        "attraction": ConstraintKind.ATTRACTION_NAME.value,
        "restaurant": ConstraintKind.RESTAURANT_NAME.value,
        "hotel": ConstraintKind.HOTEL_NAME.value,
    }[domain]
    values = []
    for constraint in task.constraints:
        if constraint.kind == kind and constraint.operator != Operator.FORBID_ANY.value:
            values.extend(_flatten(constraint.value))
    return {normalize_token(value) for value in values if clean_text(value)}


def _candidate_by_name(records: Sequence[Mapping[str, Any]], name: Any) -> Optional[Mapping[str, Any]]:
    target = normalize_token(name)
    for record in records:
        if normalize_token(_candidate_name(record)) == target:
            return record
    return None


def _candidate_name(record: Mapping[str, Any]) -> str:
    return clean_text(_candidate_get(record, "name", "position"))


def _candidate_get(record: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if record.get(key) not in (None, ""):
            return record.get(key)
    raw = record.get("raw")
    if isinstance(raw, Mapping):
        for key in keys:
            if raw.get(key) not in (None, ""):
                return raw.get(key)
    return ""


def _candidate_price(record: Mapping[str, Any]) -> float:
    try:
        return float(_candidate_get(record, "price", "Price", "cost", "Cost", "avg_price") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _clear_non_intercity_transports(plan: Dict[str, Any]) -> None:
    for _, _, activity in _activity_chain(plan):
        if activity.get("type") not in {"train", "airplane"}:
            activity["transports"] = []


def _flatten(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, Mapping):
        return [value]
    if isinstance(value, (list, tuple, set)):
        result = []
        for item in value:
            result.extend(_flatten(item))
        return result
    return [value]


def _fingerprint(plan: Mapping[str, Any]) -> str:
    import json

    try:
        return json.dumps(plan, ensure_ascii=False, sort_keys=True)
    except Exception:
        return repr(plan)


def _expired(deadline: Optional[float]) -> bool:
    return deadline is not None and time.time() >= deadline

