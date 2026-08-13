"""MILP optimization tool wrapper."""

from dataclasses import dataclass, field
import os
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ..core.ir import CandidatePlan, RepairIntent, ToolName, ToolResult
from .base import BaseTool, ToolContext


@dataclass
class MilpRequest:
    forced_hotels: List[str] = field(default_factory=list)
    forced_attractions: List[str] = field(default_factory=list)
    forced_restaurants: List[str] = field(default_factory=list)
    forbidden_hotels: List[str] = field(default_factory=list)
    forbidden_attractions: List[str] = field(default_factory=list)
    forbidden_restaurants: List[str] = field(default_factory=list)
    required_attraction_types: List[str] = field(default_factory=list)
    required_restaurant_cuisines: List[str] = field(default_factory=list)
    hotel_features: List[str] = field(default_factory=list)
    budget_limits: Dict[str, float] = field(default_factory=dict)
    intercity_modes: List[str] = field(default_factory=list)
    innercity_mode_preferences: List[str] = field(default_factory=list)
    visit_time_windows: List[Dict[str, Any]] = field(default_factory=list)
    template_hints: List[Dict[str, Any]] = field(default_factory=list)
    time_limit: int = 10

    @classmethod
    def from_intent(cls, intent: Optional[RepairIntent]) -> "MilpRequest":
        delta = dict((intent.constraint_delta if intent else {}) or {})
        force_names = delta.get("force_names") if isinstance(delta.get("force_names"), dict) else {}
        forbid_names = delta.get("forbid_names") if isinstance(delta.get("forbid_names"), dict) else {}
        budget_limits = _float_map(delta.get("budget_limits"))
        for key in ("total_budget", "intercity_budget", "hotel_budget", "restaurant_budget", "attraction_budget", "innercity_budget"):
            if key in delta:
                budget_limits[key.replace("_budget", "") if key != "innercity_budget" else "innercity"] = float(delta[key])
        required_modes = delta.get("required_modes", [])
        if isinstance(required_modes, Mapping):
            intercity_modes = _as_list(required_modes.get("intercity") or required_modes.get("mode") or required_modes.get("any"))
            innercity_modes = _as_list(required_modes.get("innercity"))
        else:
            intercity_modes = _as_list(required_modes)
            innercity_modes = []
        return cls(
            forced_hotels=_as_list(delta.get("forced_hotels") or force_names.get("hotels") or force_names.get("hotel")),
            forced_attractions=_as_list(delta.get("forced_attractions") or force_names.get("attractions") or force_names.get("attraction")),
            forced_restaurants=_as_list(delta.get("forced_restaurants") or force_names.get("restaurants") or force_names.get("restaurant")),
            forbidden_hotels=_as_list(delta.get("forbidden_hotels") or forbid_names.get("hotels") or forbid_names.get("hotel")),
            forbidden_attractions=_as_list(delta.get("forbidden_attractions") or forbid_names.get("attractions") or forbid_names.get("attraction")),
            forbidden_restaurants=_as_list(delta.get("forbidden_restaurants") or forbid_names.get("restaurants") or forbid_names.get("restaurant")),
            required_attraction_types=_as_list(delta.get("required_attraction_types")),
            required_restaurant_cuisines=_as_list(delta.get("required_restaurant_cuisines") or delta.get("required_cuisines")),
            hotel_features=_as_list(delta.get("hotel_features") or delta.get("required_hotel_features")),
            budget_limits=budget_limits,
            intercity_modes=_as_list(delta.get("intercity_modes")) or intercity_modes,
            innercity_mode_preferences=_as_list(delta.get("innercity_mode_preferences")) or innercity_modes,
            visit_time_windows=[dict(item) for item in _as_list(delta.get("visit_time_windows") or delta.get("time_windows")) if isinstance(item, Mapping)],
            template_hints=[dict(item) for item in _as_list(delta.get("template_hints")) if isinstance(item, Mapping)],
            time_limit=int(delta.get("time_limit") or 10),
        )

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


class MilpOptimizeTool(BaseTool):
    name = ToolName.MILP_OPTIMIZE.value
    tool_name = ToolName.MILP_OPTIMIZE.value

    def run(self, context: ToolContext, intent: Optional[RepairIntent] = None) -> ToolResult:
        if not _env_bool("TPC_V2_ENABLE_MILP_TOOL", True):
            return ToolResult(
                self.tool_name,
                status="skipped",
                logs={
                    "reason": "MILP/global-reselection tool disabled by formal profile",
                    "dp_enabled": False,
                    "gurobi_enabled": False,
                },
            )
        request = MilpRequest.from_intent(intent)
        try:
            use_dp = _env_bool("TPC_V2_USE_DP", True) and _dp_should_run(request, intent)
            use_gurobi = _env_bool("TPC_V2_USE_GUROBI", False)
            from ...or_bridge.plan_builder import build_plan_json

            legacy_env = getattr(context.env_adapter, "legacy", context.env_adapter)
            missing = _pool_missing_requirements(context.pool, request)
            if missing:
                return ToolResult(
                    self.tool_name,
                    status="skipped",
                    intents=_make_expand_intents(missing),
                    logs={"reason": "required candidate missing from pool", "missing": missing, "request": request.to_dict()},
                )
            draft_batches = []
            logs = {"request": request.to_dict(), "dp_enabled": use_dp, "gurobi_enabled": use_gurobi}
            if use_dp:
                from ...or_bridge.dp_planner import RouteDpPlanner

                dp_time_limit = _bounded_time_limit(request.time_limit, context.deadline, reserve_seconds=2.0)
                if dp_time_limit <= 0:
                    use_dp = False
                    logs["dp_skipped_reason"] = "too_little_time"
                else:
                    dp_planner = RouteDpPlanner(
                        time_limit=dp_time_limit,
                        label_limit=_env_int("TPC_V2_DP_LABEL_LIMIT", 16),
                        candidates_per_slot=_env_int("TPC_V2_DP_CANDIDATES_PER_SLOT", 6),
                    )
                    dp_drafts = dp_planner.solve_many(
                        context.task,
                        context.pool,
                        request=request.to_dict(),
                        env_adapter=legacy_env,
                        max_solutions=3,
                        deadline=(context.deadline - 2.0) if context.deadline else None,
                    )
                    draft_batches.append(("route_dp_optimized", dp_drafts))
                    logs["dp_candidate_count"] = len(dp_drafts)
                    logs["dp_diagnostics"] = dp_planner.diagnostics()
            if use_gurobi:
                milp_time_limit = _bounded_time_limit(request.time_limit, context.deadline, reserve_seconds=1.0)
                if milp_time_limit <= 0:
                    use_gurobi = False
                    logs["gurobi_skipped_reason"] = "too_little_time"
            if use_gurobi:
                from ...or_bridge.milp_planner import HAS_GUROBI, MilpPlanner

                if HAS_GUROBI:
                    if _env_bool("TPC_V2_USE_ROUTE_MILP", False) and legacy_env is not None:
                        from ...or_bridge.route_milp_planner import RouteMilpPlanner

                        seed_plan = _incumbent_plan(context)
                        logs["route_milp_seed_activity_count"] = _seed_activity_count(seed_plan or {})
                        logs["route_milp_seed_transport_count"] = _seed_transport_count(seed_plan or {})
                        default_route_milp_time = max(3, min(int(milp_time_limit), int(max(1, milp_time_limit) // 2 or 1)))
                        route_milp_time_limit = max(
                            1,
                            min(
                                int(milp_time_limit),
                                _env_int("TPC_V2_ROUTE_MILP_TIME_LIMIT", default_route_milp_time),
                            ),
                        )
                        route_planner = RouteMilpPlanner(
                            time_limit=route_milp_time_limit,
                            candidates_per_slot=_env_int("TPC_V2_ROUTE_MILP_CANDIDATES_PER_SLOT", 4),
                        )
                        route_drafts = route_planner.solve_many(
                            context.task,
                            context.pool,
                            request=request.to_dict(),
                            env_adapter=legacy_env,
                            seed_plan=seed_plan,
                            max_solutions=3,
                            deadline=(context.deadline - 1.0) if context.deadline else None,
                        )
                        draft_batches.append(("route_milp_optimized", route_drafts))
                        logs["route_milp_candidate_count"] = len(route_drafts)
                        logs["route_milp_diagnostics"] = route_planner.diagnostics()
                        milp_time_limit = _bounded_time_limit(request.time_limit, context.deadline, reserve_seconds=1.0)
                    elif legacy_env is None:
                        logs["route_milp_skipped_reason"] = "no_env_adapter"

                    if milp_time_limit <= 0:
                        logs["milp_skipped_reason"] = "too_little_time_after_route_milp"
                    else:
                        planner = MilpPlanner(time_limit=max(1, int(milp_time_limit)))
                        if hasattr(planner, "solve_many"):
                            milp_drafts = planner.solve_many(context.task, context.pool, request=request.to_dict(), max_solutions=3)
                        else:
                            draft = planner.solve(context.task, context.pool, request=request.to_dict())
                            milp_drafts = [draft] if draft is not None else []
                        draft_batches.append(("milp_optimized", milp_drafts))
                        logs["milp_candidate_count"] = len(milp_drafts)
                else:
                    logs["gurobi_unavailable"] = True
            drafts = [(label_prefix, draft) for label_prefix, batch in draft_batches for draft in (batch or []) if draft is not None]
            if not drafts:
                reason = "no dp/milp solution" if use_dp or use_gurobi else "dp and gurobi disabled"
                return ToolResult(self.tool_name, status="skipped", logs={**logs, "reason": reason})
            candidates = []
            for index, (label_prefix, draft) in enumerate(drafts):
                plan = build_plan_json(context.task, draft, env_adapter=legacy_env)
                label = label_prefix if index == 0 else "{}_{}".format(label_prefix, index + 1)
                candidates.append(
                    CandidatePlan(
                        label=label,
                        plan=dict(plan),
                        source=self.tool_name,
                        metadata={
                            "request": request.to_dict(),
                            "draft": draft.to_dict() if hasattr(draft, "to_dict") else {},
                            "requires_final_repair": True,
                            "requires_deterministic_score": True,
                        },
                    )
                )
            return ToolResult(self.tool_name, status="ok", candidates=candidates, plan=candidates[0].plan if candidates else None, logs={**logs, "candidate_count": len(candidates)})
        except Exception as exc:
            return ToolResult(self.tool_name, status="skipped", error="{}: {}".format(type(exc).__name__, exc), logs={"request": request.to_dict()})

    def execute_legacy_bridge(self, task: Any, pool: Any, time_limit: int = 10) -> Any:
        from ...or_bridge.milp_planner import MilpPlanner

        return MilpPlanner(time_limit=time_limit).solve(task, pool)


def _pool_has_all(records: List[Dict[str, Any]], names: List[str]) -> bool:
    haystack = " ".join(str(record.get("name") or record.get("position") or "") for record in records).casefold()
    return all(str(name).casefold() in haystack for name in names)


def _incumbent_plan(context: ToolContext) -> Optional[Mapping[str, Any]]:
    state = getattr(context, "state", None)
    plans: List[Mapping[str, Any]] = []
    best_plan = getattr(state, "best_plan", None)
    if best_plan is not None:
        plan = getattr(best_plan, "plan", None) or getattr(best_plan, "plan_json", None)
        if isinstance(plan, Mapping):
            plans.append(plan)
    for candidate in reversed(list(getattr(state, "candidate_plans", []) or [])[-8:]):
        plan = getattr(candidate, "plan", None) or getattr(candidate, "plan_json", None)
        if isinstance(plan, Mapping):
            plans.append(plan)
    if not plans:
        return None
    return max(plans, key=lambda plan: (_seed_activity_count(plan), _seed_transport_count(plan)))


def _seed_activity_count(plan: Mapping[str, Any]) -> int:
    count = 0
    for day in plan.get("itinerary", []) or []:
        for activity in day.get("activities", []) or []:
            if isinstance(activity, Mapping) and activity.get("type") in {"attraction", "breakfast", "lunch", "dinner"}:
                count += 1
    return count


def _seed_transport_count(plan: Mapping[str, Any]) -> int:
    count = 0
    for day in plan.get("itinerary", []) or []:
        for activity in day.get("activities", []) or []:
            if isinstance(activity, Mapping):
                count += len(activity.get("transports", []) or [])
    return count


def _pool_missing_requirements(pool: Any, request: MilpRequest) -> Dict[str, List[str]]:
    return {
        key: values
        for key, values in {
            "hotel": _missing_names(getattr(pool, "hotels", []), request.forced_hotels),
            "attraction": _missing_names(getattr(pool, "attractions", []), request.forced_attractions)
            + _missing_properties(getattr(pool, "attractions", []), request.required_attraction_types, ("type", "attraction_type", "category")),
            "restaurant": _missing_names(getattr(pool, "restaurants", []), request.forced_restaurants)
            + _missing_properties(getattr(pool, "restaurants", []), request.required_restaurant_cuisines, ("cuisine", "type", "restaurant_type")),
            "hotel_feature": _missing_properties(getattr(pool, "hotels", []), request.hotel_features, ("feature", "featurehoteltype", "featureHotelType")),
        }.items()
        if values
    }


def _make_expand_intents(missing: Mapping[str, Sequence[str]]) -> List[RepairIntent]:
    intents: List[RepairIntent] = []
    for domain, values in missing.items():
        target_domain = "hotel" if domain == "hotel_feature" else domain
        for value in values[:3]:
            filters = {"domain": target_domain}
            if domain == "hotel_feature":
                filters["feature"] = value
            elif domain in {"attraction", "restaurant", "hotel"}:
                filters["required_name"] = value
            intents.append(
                RepairIntent(
                    action="expand_candidates",
                    target_type=target_domain,
                    target_name=value if domain != "hotel_feature" else None,
                    candidate_filter=filters,
                    tool_hint="expand_candidates",
                    reason="MILP request needs candidate before global reselection.",
                    priority=1,
                )
            )
    return intents[:4]


def _missing_names(records: Sequence[Mapping[str, Any]], names: Sequence[str]) -> List[str]:
    haystack = " ".join(_record_name(record) for record in records).casefold()
    return [str(name) for name in names if str(name).strip() and str(name).casefold() not in haystack]


def _missing_properties(records: Sequence[Mapping[str, Any]], values: Sequence[str], keys: Sequence[str]) -> List[str]:
    result = []
    for value in values:
        token = str(value).strip().casefold()
        if not token:
            continue
        found = False
        for record in records:
            text = " ".join(str(_record_get(record, key)) for key in keys).casefold()
            if token in text or text in token:
                found = True
                break
        if not found:
            result.append(str(value))
    return result


def _record_name(record: Mapping[str, Any]) -> str:
    return str(_record_get(record, "name") or _record_get(record, "position") or "")


def _record_get(record: Mapping[str, Any], key: str) -> Any:
    if key in record and record[key] not in (None, ""):
        return record[key]
    raw = record.get("raw")
    if isinstance(raw, Mapping):
        return raw.get(key, "")
    return ""


def _as_list(value: Any) -> List[Any]:
    if value in (None, ""):
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, set):
        return list(value)
    return [value]


def _float_map(value: Any) -> Dict[str, float]:
    if not isinstance(value, Mapping):
        return {}
    result: Dict[str, float] = {}
    for key, item in value.items():
        try:
            result[str(key)] = float(item)
        except (TypeError, ValueError):
            pass
    return result


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    return str(value).strip().casefold() in {"1", "true", "yes", "y", "on"}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return int(default)


def _bounded_time_limit(requested: Any, deadline: Optional[float], reserve_seconds: float = 1.0) -> int:
    try:
        requested_seconds = max(1.0, float(requested or 1))
    except (TypeError, ValueError):
        requested_seconds = 1.0
    if deadline is None:
        return int(requested_seconds)
    try:
        remaining = float(deadline) - time.time() - float(reserve_seconds or 0.0)
    except (TypeError, ValueError):
        remaining = requested_seconds
    if remaining < 1.0:
        return 0
    return max(1, int(min(requested_seconds, remaining)))


def _dp_should_run(request: MilpRequest, intent: Optional[RepairIntent]) -> bool:
    if _env_bool("TPC_V2_DP_FOR_QUALITY", False):
        return True
    if not _request_has_repair_constraints(request):
        return _env_bool("TPC_V2_DP_FOR_EMPTY", False)
    return True


def _request_has_repair_constraints(request: MilpRequest) -> bool:
    return any(
        [
            request.forced_hotels,
            request.forced_attractions,
            request.forced_restaurants,
            request.forbidden_hotels,
            request.forbidden_attractions,
            request.forbidden_restaurants,
            request.required_attraction_types,
            request.required_restaurant_cuisines,
            request.hotel_features,
            request.budget_limits,
            request.intercity_modes,
            request.innercity_mode_preferences,
            request.visit_time_windows,
        ]
    )


__all__ = ["MilpOptimizeTool", "MilpRequest"]
