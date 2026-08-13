"""Deterministic scorer and heuristic auditor for V2 candidates."""

import ast
import copy
import hashlib
import json
import os
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..core.ir import CandidatePlan, CandidatePool, ConstraintIR, FailureVector, Issue, IssueCategory, ScoreDimension, ScoreReport, TaskIR
from .failure_vector import failure_vector_from_evaluation, merge_failure_vectors
from .official_wrapper import evaluate_official, hydrate_official_query
from .score_tuple import build_score_tuple


_OFFICIAL_EVAL_CACHE: Dict[str, Dict[str, Any]] = {}


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return float(default)


PREFERENCE_TARGET_ATTRACTIONS_PER_DAY = 4.0
PREFERENCE_TARGET_MEALS_PER_DAY = 3.0
PREFERENCE_TARGET_ATT_MINUTES = 15.0
PREFERENCE_WEIGHT_DDR = _env_float("TPC_V2_SCORE_WEIGHT_DDR", 2.2)
PREFERENCE_WEIGHT_DAV = _env_float("TPC_V2_SCORE_WEIGHT_DAV", 1.25)
PREFERENCE_WEIGHT_ATT = _env_float("TPC_V2_SCORE_WEIGHT_ATT", 1.0)


class DeterministicScorer:
    def __init__(self, lang: str = "en", use_official: bool = True):
        self.lang = lang
        self.use_official = bool(use_official)

    def score(
        self,
        query: Mapping[str, Any],
        task: TaskIR,
        pool: CandidatePool,
        candidate_plan: CandidatePlan,
    ) -> ScoreReport:
        plan = candidate_plan.plan_json if isinstance(candidate_plan, CandidatePlan) else dict(candidate_plan or {})
        official_query = hydrate_official_query(dict(query or {}), self.lang) if self.use_official else query
        evaluation = _evaluate_official_memoized(official_query, plan, self.lang) if self.use_official else {"official_available": False}
        internal_hard_logic = _evaluate_internal_hard_logic(official_query, plan, self.lang)
        evaluation.update(internal_hard_logic)
        official_vector = failure_vector_from_evaluation(evaluation)
        heuristic_vector, heuristic_issues, metrics = _heuristic_audit(task, pool, plan)
        supervisor_vector, supervisor_issues = _hard_logic_supervisor(official_query, task, pool, plan, evaluation)
        vector = merge_failure_vectors(official_vector, heuristic_vector, supervisor_vector)
        vector.issues = _dedupe_issues(list(official_vector.issues) + list(heuristic_issues) + list(supervisor_issues))
        vector.total_cost = metrics["total_cost"]
        issues = vector.issues

        schema_ok = _bool_score(evaluation.get("schema_ok"), default=1 if _schema_like(plan) else 0)
        commonsense_ok = _bool_score(evaluation.get("commonsense_ok"), default=1 if vector.commonsense_failures == 0 else 0)
        heuristic_logic_failures = _heuristic_logic_failure_count(vector)
        if evaluation.get("internal_hard_logic_ok") is False:
            hard_logic_ok = 0
        elif evaluation.get("hard_logic_ok") is False:
            hard_logic_ok = 0
        elif evaluation.get("hard_logic_ok") is True:
            hard_logic_ok = 1
        elif heuristic_logic_failures:
            hard_logic_ok = 0
        else:
            hard_logic_ok = _bool_score(evaluation.get("hard_logic_ok"), default=1)
        official_all_clear = bool(schema_ok and commonsense_ok and hard_logic_ok and evaluation.get("official_available"))
        critical_issue_count = 0 if official_all_clear else sum(1 for issue in issues if int(issue.severity or 3) <= 2)
        hard_failure_count = 0 if official_all_clear else vector.hard_failure_count() + heuristic_logic_failures
        budget_excess = max(
            vector.total_budget_excess,
            vector.intercity_budget_excess,
            vector.innercity_budget_excess,
            vector.hotel_budget_excess,
            vector.restaurant_budget_excess,
            vector.attraction_budget_excess,
        )
        if official_all_clear:
            budget_excess = 0.0
        dimensions: Dict[str, float] = {
            ScoreDimension.SCHEMA_OK.value: float(schema_ok),
            ScoreDimension.COMMONSENSE_OK.value: float(commonsense_ok),
            ScoreDimension.HARD_LOGIC_OK.value: float(hard_logic_ok),
            ScoreDimension.HARD_FAILURE_COUNT.value: float(hard_failure_count),
            ScoreDimension.CRITICAL_ISSUE_COUNT.value: float(critical_issue_count),
            ScoreDimension.BUDGET_EXCESS.value: float(budget_excess),
            ScoreDimension.DAV_CAPPED.value: metrics["dav"],
            ScoreDimension.DDR_CAPPED.value: metrics["ddr"],
            ScoreDimension.ATT.value: metrics["att"],
            ScoreDimension.TOTAL_COST.value: metrics["total_cost"],
            "att_score": metrics["att_score"],
            "preference_total": metrics["preference_total"],
            "avg_attractions_per_day": metrics["avg_attractions_per_day"],
            "avg_dining_per_day": metrics["avg_dining_per_day"],
            "dav_gap": metrics["dav_gap"],
            "ddr_gap": metrics["ddr_gap"],
            "att_gap": metrics["att_gap"],
            "neg_hard_failure_count": -float(hard_failure_count),
            "neg_critical_issue_count": -float(critical_issue_count),
            "neg_budget_excess": -float(budget_excess),
            "neg_att": -float(metrics["att"]),
            "neg_total_cost": -float(metrics["total_cost"]),
        }
        report = ScoreReport(
            dimensions=dimensions,
            score_tuple=build_score_tuple(dimensions),
            evaluation=evaluation,
            failure_vector=vector,
            issues=issues,
            dav=metrics["dav"],
            ddr=metrics["ddr"],
            att=metrics["att"],
            total_cost=metrics["total_cost"],
            official_available=bool(evaluation.get("official_available")),
            metadata={
                "scorer": "deterministic",
                "candidate_label": getattr(candidate_plan, "label", ""),
                "official_eval_cache_key": _stable_eval_key(official_query, plan, self.lang) if self.use_official else None,
                "official_query_hydrated": bool(isinstance(official_query, Mapping) and official_query.get("hard_logic_py") and not (query or {}).get("hard_logic_py")),
                "internal_hard_logic_available": bool(internal_hard_logic.get("internal_hard_logic_available")),
            },
        )
        candidate_plan.score = report
        candidate_plan.evaluation = evaluation
        return report


def _heuristic_audit(task: TaskIR, pool: CandidatePool, plan: Mapping[str, Any]) -> Tuple[FailureVector, List[Issue], Dict[str, float]]:
    vector = FailureVector()
    issues: List[Issue] = []
    activities = list(_activities(plan))
    total_cost = _plan_cost(activities)
    vector.total_cost = total_cost

    attraction_names = [_name(activity) for activity in activities if activity.get("type") == "attraction"]
    restaurant_names = [_name(activity) for activity in activities if activity.get("type") in {"breakfast", "lunch", "dinner"}]
    hotel_names = [_name(activity) for activity in activities if activity.get("type") == "accommodation"]

    repeated_attractions = _duplicates(attraction_names)
    vector.repeated_attractions = len(repeated_attractions)
    for name in repeated_attractions:
        issues.append(_issue(IssueCategory.ENTITY.value, "duplicate_attraction", "Duplicate attraction: {}".format(name), ["remove_duplicate_attraction"], "attraction", name, 2))

    repeated_restaurants = _duplicates(restaurant_names)
    for name in repeated_restaurants:
        issues.append(_issue(IssueCategory.ENTITY.value, "duplicate_restaurant", "Duplicate restaurant: {}".format(name), ["remove_forbidden_restaurant"], "restaurant", name, 3))

    _missing_required(task, pool, "attraction_name", attraction_names, "attraction", vector, issues)
    _missing_required(task, pool, "restaurant_name", restaurant_names, "restaurant", vector, issues)
    _missing_required(task, pool, "hotel_name", hotel_names, "hotel", vector, issues)
    _forbidden_used(task, "attraction_name", attraction_names, "attraction", vector, issues)
    _forbidden_used(task, "restaurant_name", restaurant_names, "restaurant", vector, issues)
    _forbidden_used(task, "hotel_name", hotel_names, "hotel", vector, issues)
    _property_constraint_audit(task, pool, attraction_names, restaurant_names, hotel_names, vector, issues)
    _room_count_constraint_audit(task, activities, vector, issues)
    _time_window_constraint_audit(task, pool, activities, vector, issues)
    _duration_constraint_audit(task, pool, activities, vector, issues)
    _visit_order_constraint_audit(task, activities, vector, issues)
    _opening_hours_audit(task, pool, activities, vector, issues)
    _mode_constraint_audit(task, activities, vector, issues)
    _or_group_audit(task, pool, activities, attraction_names, restaurant_names, hotel_names, vector, issues)

    missing_transports = _missing_transport_count(plan)
    vector.missing_transport_routes = missing_transports
    if missing_transports:
        issues.append(_issue(IssueCategory.TRANSPORT.value, "missing_transports", "One or more activities have missing transports.", ["repair_transport_chain"], "innercity", None, 1))

    meal_violations = sum(1 for activity in activities if _meal_time_violation(activity))
    vector.meal_time_violations = meal_violations
    if meal_violations:
        issues.append(_issue(IssueCategory.COMMONSENSE.value, "meal_time_violation", "Meal activity outside rough meal window.", ["enforce_time_window"], "restaurant", None, 2))

    _budget_audit(task, total_cost, activities, vector, issues)
    _parser_audit_uncertainty(task, vector, issues)

    attraction_count = sum(1 for activity in activities if activity.get("type") == "attraction")
    dining_count = sum(1 for activity in activities if activity.get("type") in {"breakfast", "lunch", "dinner"})
    days = max(1, int(task.days or len(plan.get("itinerary", []) or []) or 1))
    avg_attractions_per_day = attraction_count / float(days)
    avg_dining_per_day = dining_count / float(days)
    avg_transport_time = _rough_att(activities)
    att_score = _official_att_score(avg_transport_time)
    metrics = {
        "total_cost": total_cost,
        "dav": min(1.0, min(avg_attractions_per_day, 4.0) / 4.0),
        "ddr": min(1.0, min(avg_dining_per_day, 3.0) / 3.0),
        "att": avg_transport_time,
        "att_score": att_score,
        "avg_attractions_per_day": avg_attractions_per_day,
        "avg_dining_per_day": avg_dining_per_day,
        "attraction_count": float(attraction_count),
        "dining_count": float(dining_count),
        "preference_total": _preference_quality(
            dav=min(1.0, min(avg_attractions_per_day, 4.0) / 4.0),
            ddr=min(1.0, min(avg_dining_per_day, 3.0) / 3.0),
            att_score=att_score,
        ),
        "dav_gap": max(0.0, PREFERENCE_TARGET_ATTRACTIONS_PER_DAY - avg_attractions_per_day),
        "ddr_gap": max(0.0, PREFERENCE_TARGET_MEALS_PER_DAY - avg_dining_per_day),
        "att_gap": max(0.0, avg_transport_time - PREFERENCE_TARGET_ATT_MINUTES),
    }
    _preference_target_audit(metrics, issues)
    return vector, issues, metrics


def _parser_audit_uncertainty(task: TaskIR, vector: FailureVector, issues: List[Issue]) -> None:
    audit = dict((getattr(task, "metadata", {}) or {}).get("llm_parser_audit") or {})
    if not audit or not audit.get("blocking_uncertainty"):
        return
    vector.metadata["llm_failures"] = int(vector.metadata.get("llm_failures") or 0) + 1
    issues.append(
        _issue(
            IssueCategory.LLM.value,
            "llm_parser_audit_uncertain",
            "LLM parser audit found plausible missing or suspect constraints that were not safely merged.",
            ["expand_candidates", "use_local_search_for_point_repair"],
            "global",
            None,
            1,
            metadata={
                "missing_constraints": list(audit.get("uncertain_missing_constraints") or [])[:5],
                "suspect_constraints": list(audit.get("blocking_suspect_constraints") or [])[:5],
                "tool_gap": dict(audit.get("tool_gap") or {}),
                "summary": audit.get("summary"),
            },
        )
    )


def _evaluate_official_memoized(query: Mapping[str, Any], plan: Mapping[str, Any], lang: str) -> Dict[str, Any]:
    key = _stable_eval_key(query, plan, lang)
    if key not in _OFFICIAL_EVAL_CACHE:
        _OFFICIAL_EVAL_CACHE[key] = copy.deepcopy(evaluate_official(query, plan, lang))
    return copy.deepcopy(_OFFICIAL_EVAL_CACHE[key])


def _stable_eval_key(query: Mapping[str, Any], plan: Mapping[str, Any], lang: str) -> str:
    payload = {
        "lang": lang,
        "query": query,
        "plan": plan,
    }
    text = json.dumps(payload, sort_keys=True, ensure_ascii=True, default=str, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _evaluate_internal_hard_logic(query: Mapping[str, Any], plan: Mapping[str, Any], lang: str) -> Dict[str, Any]:
    hard_logic = _hard_logic_list(query)
    if not hard_logic:
        return {"internal_hard_logic_available": False}
    try:
        from chinatravel.symbol_verification.hard_constraint import _set_tool_lang, evaluate_constraints_py

        _set_tool_lang(lang)
        results = list(evaluate_constraints_py(list(hard_logic), dict(plan or {}), verbose=False))
        table = {"logic_py_{}".format(index): int(bool(value)) for index, value in enumerate(results)}
        return {
            "internal_hard_logic_available": True,
            "internal_hard_logic_ok": bool(results) and all(bool(value) for value in results),
            "internal_hard_logic_table": table,
        }
    except Exception as exc:
        return {
            "internal_hard_logic_available": True,
            "internal_hard_logic_ok": False,
            "internal_hard_logic_table": {},
            "internal_hard_logic_error": "{}: {}".format(type(exc).__name__, exc),
        }


def _heuristic_logic_failure_count(vector: FailureVector) -> int:
    return int(
        vector.hard_logic_failures
        + vector.missing_required_attractions
        + vector.missing_required_restaurants
        + vector.missing_required_hotels
        + vector.forbidden_attractions_used
        + vector.forbidden_restaurants_used
        + vector.forbidden_hotels_used
        + vector.attraction_type_failures
        + vector.restaurant_type_failures
        + vector.hotel_feature_failures
        + vector.time_window_failures
        + vector.innercity_mode_failures
        + vector.intercity_mode_failures
        + vector.accommodation_failures
        + vector.candidate_missing_count
    )


def _hard_logic_supervisor(
    query: Mapping[str, Any],
    task: TaskIR,
    pool: CandidatePool,
    plan: Mapping[str, Any],
    evaluation: Mapping[str, Any],
) -> Tuple[FailureVector, List[Issue]]:
    vector = FailureVector()
    issues: List[Issue] = []
    failed_indexes = _failed_hard_logic_indexes(evaluation)
    hard_logic = _hard_logic_list(query)
    if not failed_indexes or not hard_logic:
        return vector, issues
    activities = list(_activities(plan))
    attraction_names = [_name(activity) for activity in activities if activity.get("type") == "attraction"]
    restaurant_names = [_name(activity) for activity in activities if activity.get("type") in {"breakfast", "lunch", "dinner"}]
    hotel_names = [_name(activity) for activity in activities if activity.get("type") == "accommodation"]
    for index in failed_indexes:
        if index >= len(hard_logic):
            continue
        code = str(hard_logic[index] or "")
        syntax_issue = _hard_logic_syntax_issue(code, index)
        if syntax_issue is not None:
            _apply_issue_to_vector(vector, syntax_issue, pool)
            issues.append(syntax_issue)
            semantic_issues = _issues_from_hard_logic_code(code, task, pool, activities, attraction_names, restaurant_names, hotel_names)
            for issue in semantic_issues:
                issue.metadata.setdefault("official_syntax_blocked", True)
                _apply_issue_to_vector(vector, issue, pool)
                issues.append(issue)
            continue
        extracted = _issues_from_hard_logic_code(code, task, pool, activities, attraction_names, restaurant_names, hotel_names)
        if not extracted:
            extracted = [
                _issue(
                    IssueCategory.HARD_LOGIC.value,
                    "internal_hard_logic_failed",
                    "Executable hard-logic constraint failed but no dedicated repair issue matched it.",
                    ["use_local_search_for_point_repair", "use_milp_for_global_reselection"],
                    "global",
                    None,
                    1,
                    metadata={
                        "hard_logic_index": index,
                        "source_logic": code[:400],
                        "tool_gap": "add deterministic parser/scorer coverage for this hard-logic pattern",
                    },
                )
            ]
        for issue in extracted:
            _apply_issue_to_vector(vector, issue, pool)
            issues.append(issue)
    return vector, _dedupe_issues(issues)


def _failed_hard_logic_indexes(evaluation: Mapping[str, Any]) -> List[int]:
    tables = [
        dict((evaluation or {}).get("hard_logic_table") or {}),
        dict((evaluation or {}).get("internal_hard_logic_table") or {}),
    ]
    indexes: List[int] = []
    for table in tables:
        for key, value in table.items():
            if not str(key).startswith("logic_py_"):
                continue
            try:
                failed = int(float(value)) <= 0
                index = int(str(key).rsplit("_", 1)[-1])
            except (TypeError, ValueError):
                continue
            if failed:
                indexes.append(index)
    return sorted(set(indexes))


def _hard_logic_list(query: Mapping[str, Any]) -> List[str]:
    value = (query or {}).get("hard_logic_py")
    if value in (None, ""):
        return []
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
        except Exception:
            parsed = [value]
        value = parsed
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    return [str(value)]


def _hard_logic_syntax_issue(code: str, index: int) -> Optional[Issue]:
    try:
        compile(str(code or ""), "<hard_logic_py_{}>".format(index), "exec")
        return None
    except SyntaxError as exc:
        return _issue(
            IssueCategory.HARD_LOGIC.value,
            "official_hard_logic_syntax_error",
            "Official hard-logic Python does not compile for logic_py_{}: {}".format(index, exc.msg),
            [],
            None,
            None,
            1,
            metadata={
                "hard_logic_index": index,
                "exception": "SyntaxError",
                "message": exc.msg,
                "line": exc.lineno,
                "source_logic": str(code or "")[:400],
                "tool_gap": "requires evaluator/data correction; no registered itinerary repair tool can make invalid Python evaluate true",
            },
        )


def _issues_from_hard_logic_code(
    code: str,
    task: TaskIR,
    pool: CandidatePool,
    activities: Sequence[Mapping[str, Any]],
    attraction_names: Sequence[str],
    restaurant_names: Sequence[str],
    hotel_names: Sequence[str],
) -> List[Issue]:
    del task
    issues: List[Issue] = []
    branch_issues = _issues_from_result_list_logic(code, pool, activities, attraction_names, restaurant_names, hotel_names)
    if branch_issues:
        return _dedupe_issues(branch_issues)
    order = _logic_visit_order(code)
    if order:
        order_issues = _visit_order_issues_from_value(order, activities, source_logic=code)
        if order_issues:
            return _dedupe_issues(order_issues)
    position = _logic_activity_position(code)
    duration = _logic_activity_duration(code, position)
    if position and duration:
        domain = _infer_domain_from_activity_or_pool(pool, activities, position)
        activity = _find_activity_exact(activities, position)
        if activity is not None:
            domain = _domain_for_activity(activity) or domain
        code_name = "visit_duration_target_missing" if activity is None else "visit_duration_violation"
        issues.append(
            _issue(
                IssueCategory.TIME_WINDOW.value,
                code_name,
                (
                    "Duration target is missing from the plan: {}".format(position)
                    if activity is None
                    else "Activity duration is shorter than required: {}".format(position)
                ),
                _duration_actions(domain, missing=activity is None),
                domain,
                position,
                1,
                metadata={
                    "constraint_kind": "visit_duration",
                    "constraint_value": duration,
                    "source_logic": code[:400],
                },
            )
        )
        if activity is None and domain in {"attraction", "restaurant", "hotel"}:
            issues.append(_missing_name_issue(pool, domain, position, code, strict=True))
        return _dedupe_issues(issues)

    window = _logic_time_window(code, position)
    if position and window:
        domain = _infer_domain_from_activity_or_pool(pool, activities, position)
        activity = _find_activity_exact(activities, position)
        code_name = "time_window_target_missing" if activity is None else "time_window_violation"
        issues.append(
            _issue(
                IssueCategory.TIME_WINDOW.value,
                code_name,
                (
                    "Time-window target is missing from the plan: {}".format(position)
                    if activity is None
                    else "Activity is outside required time window: {}".format(position)
                ),
                _time_window_actions(domain, missing=activity is None),
                domain,
                position,
                1,
                metadata={"constraint_kind": "visit_time_window", "constraint_value": window, "source_logic": code[:400]},
            )
        )
        if activity is None and domain in {"attraction", "restaurant", "hotel"}:
            issues.append(_missing_name_issue(pool, domain, position, code, strict=True))
        return _dedupe_issues(issues)

    hotel_near_poi = _logic_hotel_near_poi(code)
    if hotel_near_poi:
        issues.append(
            _issue(
                IssueCategory.HARD_LOGIC.value,
                "hotel_near_poi_violation",
                "Hotel is not within {distance} km of {poi}.".format(**hotel_near_poi),
                ["expand_candidates", "replace_hotel_for_requirement", "use_milp_for_global_reselection"],
                "hotel",
                None,
                1,
                metadata={"constraint_kind": "hotel_near_poi", "constraint_value": hotel_near_poi, "source_logic": code[:400]},
            )
        )
        return issues

    values = _logic_set_values(code)
    if "restaurant_name_set" in code and values:
        issues.extend(_missing_name_issues(pool, "restaurant", values, restaurant_names, code, strict=True))
    elif "accommodation_name_set" in code and values:
        issues.extend(_missing_name_issues(pool, "hotel", values, hotel_names, code, strict=True))
    elif "attraction_name_set" in code and values:
        issues.extend(_missing_name_issues(pool, "attraction", values, attraction_names, code, strict=True))
    elif "restaurant_type_set" in code and values:
        issues.extend(_property_logic_issues(pool, "restaurant", values, restaurant_names, code))
    elif "accommodation_type_set" in code and values:
        issues.extend(_property_logic_issues(pool, "hotel", values, hotel_names, code))
    elif "attraction_type_set" in code and values:
        issues.extend(_property_logic_issues(pool, "attraction", values, attraction_names, code))
    elif "inner_city_transportation_set" in code and values:
        for value in values:
            issues.append(
                _issue(
                    IssueCategory.TRANSPORT.value,
                    "forbidden_innercity_mode_used" if _logic_is_forbid(code) else "missing_innercity_mode",
                    (
                        "Forbidden inner-city mode used: {}".format(value)
                        if _logic_is_forbid(code)
                        else "Required inner-city mode missing: {}".format(value)
                    ),
                    ["fix_innercity_mode", "use_local_search_for_point_repair"],
                    "innercity",
                    value,
                    1,
                    metadata={"constraint_kind": "innercity_mode", "constraint_value": [value], "operator": "forbid_any" if _logic_is_forbid(code) else "require_any", "source_logic": code[:400]},
                )
            )
    else:
        budget = _logic_budget(code)
        if budget:
            kind = budget["kind"]
            action = "reduce_innercity_budget" if kind == "innercity_budget" else "reduce_total_budget"
            issues.append(
                _issue(
                    IssueCategory.BUDGET.value,
                    "{}_excess".format(kind),
                    "{} hard-logic budget is exceeded.".format(kind),
                    [action, "use_milp_for_global_reselection"],
                    "budget",
                    kind,
                    1,
                    metadata={"constraint_kind": kind, "constraint_value": budget["limit"], "source_logic": code[:400]},
                )
            )
    return _dedupe_issues(issues)


def _issues_from_result_list_logic(
    code: str,
    pool: CandidatePool,
    activities: Sequence[Mapping[str, Any]],
    attraction_names: Sequence[str],
    restaurant_names: Sequence[str],
    hotel_names: Sequence[str],
) -> List[Issue]:
    if "result_list" not in str(code or ""):
        return []
    issues: List[Issue] = [
        _issue(
            IssueCategory.HARD_LOGIC.value,
            "or_group_unsatisfied",
            "No branch of a hidden OR hard-logic requirement is satisfied.",
            ["use_milp_for_global_reselection", "expand_candidates", "use_local_search_for_point_repair"],
            "global",
            None,
            1,
            metadata={"source_logic": str(code or "")[:400]},
        )
    ]
    chunks = re.split(r"result_list\.append\(result\)", str(code or ""))
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
        position = _logic_activity_position(chunk)
        window = _logic_time_window(chunk, position)
        if position and window:
            domain = _infer_domain_from_activity_or_pool(pool, activities, position)
            issues.append(
                _issue(
                    IssueCategory.TIME_WINDOW.value,
                    "or_branch_time_window",
                    "OR branch could be satisfied by time window: {}".format(position),
                    _time_window_actions(domain, missing=_find_activity_exact(activities, position) is None),
                    domain,
                    position,
                    1,
                    metadata={"constraint_kind": "visit_time_window", "constraint_value": window, "source_logic": chunk[:400], "or_branch": True},
                )
            )
            continue
        duration = _logic_activity_duration(chunk, position)
        if position and duration:
            domain = _infer_domain_from_activity_or_pool(pool, activities, position)
            issues.append(
                _issue(
                    IssueCategory.TIME_WINDOW.value,
                    "or_branch_visit_duration",
                    "OR branch could be satisfied by visit duration: {}".format(position),
                    _duration_actions(domain, missing=_find_activity_exact(activities, position) is None),
                    domain,
                    position,
                    1,
                    metadata={"constraint_kind": "visit_duration", "constraint_value": duration, "source_logic": chunk[:400], "or_branch": True},
                )
            )
            continue
        hotel_near_poi = _logic_hotel_near_poi(chunk)
        if hotel_near_poi:
            issues.append(
                _issue(
                    IssueCategory.HARD_LOGIC.value,
                    "or_branch_hotel_near_poi_violation",
                    "OR branch could be satisfied by replacing hotel near {}.".format(hotel_near_poi.get("poi") or "required POI"),
                    ["expand_candidates", "replace_hotel_for_requirement", "use_milp_for_global_reselection"],
                    "hotel",
                    None,
                    1,
                    metadata={"constraint_kind": "hotel_near_poi", "constraint_value": hotel_near_poi, "source_logic": chunk[:400], "or_branch": True},
                )
            )
            continue
        values = _logic_set_values(chunk)
        if "restaurant_name_set" in chunk and values:
            issues.extend(_missing_name_issues(pool, "restaurant", values, restaurant_names, chunk, strict=True))
        elif "accommodation_name_set" in chunk and values:
            issues.extend(_missing_name_issues(pool, "hotel", values, hotel_names, chunk, strict=True))
        elif "attraction_name_set" in chunk and values:
            issues.extend(_missing_name_issues(pool, "attraction", values, attraction_names, chunk, strict=True))
        elif "restaurant_type_set" in chunk and values:
            issues.extend(_property_logic_issues(pool, "restaurant", values, restaurant_names, chunk))
        elif "accommodation_type_set" in chunk and values:
            issues.extend(_property_logic_issues(pool, "hotel", values, hotel_names, chunk))
        elif "attraction_type_set" in chunk and values:
            issues.extend(_property_logic_issues(pool, "attraction", values, attraction_names, chunk))
        else:
            budget = _logic_budget(chunk)
            if budget:
                kind = budget["kind"]
                action = "reduce_innercity_budget" if kind == "innercity_budget" else "reduce_total_budget"
                issues.append(
                    _issue(
                        IssueCategory.BUDGET.value,
                        "or_branch_{}_excess".format(kind),
                        "OR branch budget is exceeded.",
                        [action, "use_milp_for_global_reselection"],
                        "budget",
                        kind,
                        1,
                        metadata={"constraint_kind": kind, "constraint_value": budget["limit"], "source_logic": chunk[:400], "or_branch": True},
                    )
                )
    return _dedupe_issues(issues)


def _missing_name_issues(
    pool: CandidatePool,
    domain: str,
    values: Sequence[str],
    present_names: Sequence[str],
    source_logic: str,
    strict: bool = False,
) -> List[Issue]:
    issues = []
    for value in values:
        present = _contains_name_exact(present_names, value) if strict else _contains_name(present_names, value)
        if present:
            continue
        issues.append(_missing_name_issue(pool, domain, value, source_logic, strict=strict))
    return issues


def _missing_name_issue(pool: CandidatePool, domain: str, value: str, source_logic: str, strict: bool = False) -> Issue:
    domain = _best_domain_for_name(pool, domain, value)
    pool_has_candidate = _pool_has_name_exact(pool, domain, value) if strict else _pool_has_name(pool, domain, value)
    action = {
        "attraction": "force_required_attraction",
        "restaurant": "force_required_restaurant",
        "hotel": "replace_hotel_for_requirement",
    }.get(domain, "use_local_search_for_point_repair")
    return _issue(
        IssueCategory.ENTITY.value,
        "missing_required_{}".format(domain),
        "Missing required {}: {}".format(domain, value),
        [action] if pool_has_candidate else ["expand_candidates", action],
        domain,
        value,
        1,
        metadata={
            "constraint_kind": "{}_name".format(domain),
            "constraint_value": value,
            "pool_has_candidate": pool_has_candidate,
            "strict_hard_logic_name": bool(strict),
            "source_logic": source_logic[:400],
        },
    )


def _best_domain_for_name(pool: CandidatePool, preferred: str, value: str) -> str:
    preferred = str(preferred or "").strip().casefold()
    if _pool_has_name(pool, preferred, value):
        return preferred
    for domain in ("restaurant", "hotel", "attraction"):
        if domain != preferred and _pool_has_name(pool, domain, value):
            return domain
    return preferred or "attraction"


def _property_logic_issues(
    pool: CandidatePool,
    domain: str,
    values: Sequence[str],
    present_names: Sequence[str],
    source_logic: str,
) -> List[Issue]:
    issues: List[Issue] = []
    forbid = _logic_is_forbid(source_logic)
    operator = "forbid_any" if forbid else ("require_all" if "<=" in source_logic else "require_any")
    kind = {"attraction": "attraction_type", "restaurant": "restaurant_cuisine", "hotel": "hotel_feature"}[domain]
    check_values = list(values)
    if not forbid and operator == "require_any":
        if any(_property_present(pool, domain, present_names, value) for value in values):
            return issues
        selected = _best_property_repair_value(pool, domain, values)
        check_values = [selected] if selected else list(values[:1])
    for value in check_values:
        present = _property_present(pool, domain, present_names, value)
        if forbid and not present:
            continue
        if not forbid and present:
            continue
        offenders = _property_offenders(pool, domain, present_names, value) if forbid else [value]
        pool_has_value = _pool_has_property(pool, domain, value)
        actions = _forbid_property_actions(domain) if forbid else _required_property_actions(domain, pool_has_value)
        for entity_name in offenders:
            issues.append(
                _issue(
                    IssueCategory.HARD_LOGIC.value,
                    "forbidden_{}_used".format(kind) if forbid else "missing_{}".format(kind),
                    (
                        "Forbidden {} appears in the plan: {} ({})".format(kind, entity_name, value)
                        if forbid
                        else "Missing required {}: {}".format(kind, value)
                    ),
                    actions,
                    domain,
                    entity_name,
                    1,
                    metadata={
                        "constraint_kind": kind,
                        "constraint_value": value,
                        "offending_entity": entity_name if forbid else None,
                        "operator": operator,
                        "pool_has_candidate": pool_has_value,
                        "source_logic": source_logic[:400],
                    },
                )
            )
    return issues


def _required_property_actions(domain: str, pool_has_value: bool) -> List[str]:
    if domain == "hotel":
        actions = ["replace_hotel_for_requirement", "use_milp_for_global_reselection"]
    else:
        actions = ["use_milp_for_global_reselection", "expand_candidates"]
    if not pool_has_value and "expand_candidates" in actions:
        actions = ["expand_candidates"] + [action for action in actions if action != "expand_candidates"]
    return actions


def _logic_activity_position(code: str) -> str:
    for line in str(code or "").splitlines():
        if "activity_position(activity)" not in line or "==" not in line:
            continue
        rhs = line.split("==", 1)[1].strip()
        if rhs.endswith(":"):
            rhs = rhs[:-1].strip()
        if len(rhs) >= 2 and rhs[0] in {"'", '"'} and rhs[-1] == rhs[0]:
            rhs = rhs[1:-1]
        return rhs.strip()
    block_match = re.search(
        r"activity_position\(activity\)\s*==\s*(['\"])(.*?)\1?\s*:\s*\n\s*if\s+activity_(?:start|end)_time\(activity\)",
        code,
        flags=re.DOTALL,
    )
    if block_match:
        return block_match.group(2).strip().rstrip("'\"").strip()
    match = re.search(r"activity_position\(activity\)\s*==\s*(['\"])(.*?)\1", code)
    return match.group(2).strip() if match else ""


def _logic_time_window(code: str, position: str) -> Dict[str, Any]:
    if not position or "activity_position(activity)" not in code:
        return {}
    start_match = re.search(r"activity_start_time\(activity\)\s*<=\s*(['\"])([0-2]?\d:[0-5]\d)\1", code)
    end_match = re.search(r"activity_end_time\(activity\)\s*>=\s*(['\"])([0-2]?\d:[0-5]\d)\1", code)
    arrive_match = re.search(r"activity_start_time\(activity\)\s*<=\s*(['\"])([0-2]?\d:[0-5]\d)\1", code)
    leave_match = re.search(r"activity_end_time\(activity\)\s*>=\s*(['\"])([0-2]?\d:[0-5]\d)\1", code)
    value: Dict[str, Any] = {"poi": position}
    if start_match and end_match:
        value["start"] = start_match.group(2)
        value["end"] = end_match.group(2)
    elif arrive_match:
        value["arrive"] = {"relation": "no_later_than", "time": arrive_match.group(2)}
    elif leave_match:
        value["leave"] = {"relation": "no_earlier_than", "time": leave_match.group(2)}
    return value if len(value) > 1 else {}


def _logic_activity_duration(code: str, position: str) -> Dict[str, Any]:
    if not position or "activity_time(activity)" not in code:
        return {}
    match = re.search(r"activity_time\(activity\)\s*>=\s*([0-9]+(?:\.[0-9]+)?)", code)
    if not match:
        return {}
    try:
        minutes = int(round(float(match.group(1))))
    except (TypeError, ValueError):
        return {}
    if minutes <= 0:
        return {}
    return {"poi": position, "minutes": minutes}


def _logic_hotel_near_poi(code: str) -> Dict[str, Any]:
    pattern = r"poi_distance\(\s*target_city\(plan\)\s*,\s*(.*?)\s*,\s*accommodation_position\s*\)\s*<=\s*([0-9]+(?:\.[0-9]+)?)"
    match = re.search(pattern, code, flags=re.DOTALL)
    if not match:
        return {}
    poi = _strip_logic_string(match.group(1))
    if not poi:
        return {}
    return {"poi": poi, "distance": float(match.group(2)), "unit": "km"}


def _logic_visit_order(code: str) -> Dict[str, str]:
    if "idx_activity0<idx_activity1" not in re.sub(r"\s+", "", str(code or "")):
        return {}
    values: Dict[str, str] = {}
    lines = str(code or "").splitlines()
    for index, line in enumerate(lines):
        name = _logic_activity_position_from_line(line)
        if not name:
            continue
        for follow in lines[index + 1 : index + 4]:
            match = re.search(r"idx_activity([01])\s*=\s*i", follow)
            if match:
                values[match.group(1)] = name
                break
    before = values.get("0")
    after = values.get("1")
    return {"before": before, "after": after} if before and after else {}


def _logic_activity_position_from_line(line: str) -> str:
    if "activity_position(activity)" not in line or "==" not in line:
        return ""
    match = re.search(r"activity_position\(activity\)\s*==\s*(['\"])(.*?)(?<!\\)\1\s*:", line)
    if match:
        return match.group(2).strip()
    rhs = line.split("==", 1)[1].strip()
    if rhs.endswith(":"):
        rhs = rhs[:-1].strip()
    return _strip_logic_string(rhs)


def _strip_logic_string(value: Any) -> str:
    text = str(value or "").strip()
    if len(text) >= 2 and text[0] in {"'", '"'} and text[-1] == text[0]:
        return text[1:-1].strip()
    return text


def _logic_set_values(code: str) -> List[str]:
    values: List[str] = []
    for body in re.findall(r"\{([^{}]*)\}", code):
        for match in re.finditer(r"(['\"])(.*?)\1", body):
            value = match.group(2).strip()
            if value:
                values.append(value)
    return values


def _logic_is_forbid(code: str) -> bool:
    compact = "".join(str(code or "").split())
    return "result=not(" in compact or "not({" in compact


def _logic_budget(code: str) -> Dict[str, Any]:
    variable_to_kind = {
        "total_cost": "budget_total",
        "inter_city_transportation_cost": "budget_intercity",
        "inner_city_transportation_cost": "innercity_budget",
        "accommodation_cost": "budget_hotel",
        "restaurant_cost": "budget_restaurant",
        "attraction_cost": "budget_attraction",
    }
    compact = re.sub(r"\s+", "", str(code or ""))
    for variable, kind in variable_to_kind.items():
        match = re.search(r"{}\s*<=\s*([0-9]+(?:\.[0-9]+)?)".format(re.escape(variable)), compact)
        if match:
            return {"kind": kind, "limit": float(match.group(1))}
    return {}


def _apply_issue_to_vector(vector: FailureVector, issue: Issue, pool: CandidatePool) -> None:
    code = str(issue.code or "")
    entity_type = str(issue.entity_type or "")
    if code.startswith("missing_required_attraction"):
        vector.missing_required_attractions += 1
        if issue.entity_name and not _pool_has_name(pool, "attraction", issue.entity_name):
            vector.candidate_missing_count += 1
    elif code.startswith("missing_required_restaurant"):
        vector.missing_required_restaurants += 1
        if issue.entity_name and not _pool_has_name(pool, "restaurant", issue.entity_name):
            vector.candidate_missing_count += 1
    elif code.startswith("missing_required_hotel"):
        vector.missing_required_hotels += 1
        if issue.entity_name and not _pool_has_name(pool, "hotel", issue.entity_name):
            vector.candidate_missing_count += 1
    elif code.startswith("forbidden_attraction"):
        vector.forbidden_attractions_used += 1
    elif code.startswith("forbidden_restaurant"):
        vector.forbidden_restaurants_used += 1
    elif code.startswith("forbidden_hotel"):
        vector.forbidden_hotels_used += 1
    elif "attraction_type" in code:
        vector.attraction_type_failures += 1
        if issue.entity_name and not _pool_has_property(pool, "attraction", issue.entity_name):
            vector.candidate_missing_count += 1
    elif "restaurant_cuisine" in code:
        vector.restaurant_type_failures += 1
        if issue.entity_name and not _pool_has_property(pool, "restaurant", issue.entity_name):
            vector.candidate_missing_count += 1
    elif "hotel_feature" in code:
        vector.hotel_feature_failures += 1
        if issue.entity_name and not _pool_has_property(pool, "hotel", issue.entity_name):
            vector.candidate_missing_count += 1
    elif "hotel_near_poi" in code:
        vector.accommodation_failures += 1
    elif "time_window" in code or "visit_duration" in code:
        vector.time_window_failures += 1
        if issue.entity_name and entity_type in {"attraction", "restaurant", "hotel"} and not _pool_has_name(pool, entity_type, issue.entity_name):
            vector.candidate_missing_count += 1
    elif "innercity_mode" in code:
        vector.innercity_mode_failures += 1
    elif "innercity_budget" in code:
        vector.innercity_budget_excess = max(float(vector.innercity_budget_excess or 0.0), 1.0)
    elif "budget_intercity" in code:
        vector.intercity_budget_excess = max(float(vector.intercity_budget_excess or 0.0), 1.0)
    elif "budget_hotel" in code:
        vector.hotel_budget_excess = max(float(vector.hotel_budget_excess or 0.0), 1.0)
    elif "budget_restaurant" in code:
        vector.restaurant_budget_excess = max(float(vector.restaurant_budget_excess or 0.0), 1.0)
    elif "budget_attraction" in code:
        vector.attraction_budget_excess = max(float(vector.attraction_budget_excess or 0.0), 1.0)
    elif "budget_total" in code:
        vector.total_budget_excess = max(float(vector.total_budget_excess or 0.0), 1.0)
    else:
        vector.hard_logic_failures += 1


def _dedupe_issues(issues: Sequence[Issue]) -> List[Issue]:
    seen = set()
    result = []
    for issue in issues:
        key = (issue.category, issue.code, issue.entity_type, _norm(issue.entity_name), json.dumps(issue.metadata.get("constraint_value") if issue.metadata else None, sort_keys=True, default=str))
        if key in seen:
            continue
        seen.add(key)
        result.append(issue)
    return result


def _missing_required(task: TaskIR, pool: CandidatePool, kind: str, present: Sequence[str], entity_type: str, vector: FailureVector, issues: List[Issue]) -> None:
    required = _constraint_values(task, kind, forbid=False)
    time_window_targets = _time_window_target_names(task)
    for name in required:
        if _norm(name) in time_window_targets:
            continue
        if _contains_name(present, name):
            continue
        if entity_type == "attraction":
            vector.missing_required_attractions += 1
            action = "force_required_attraction"
        elif entity_type == "restaurant":
            vector.missing_required_restaurants += 1
            action = "force_required_restaurant"
        else:
            vector.missing_required_hotels += 1
            action = "replace_hotel_for_requirement"
        pool_has_candidate = _pool_has_name(pool, entity_type, name)
        if not pool_has_candidate:
            vector.candidate_missing_count += 1
        issues.append(
            _issue(
                IssueCategory.ENTITY.value,
                "missing_required_{}".format(entity_type),
                "Missing required {}: {}".format(entity_type, name),
                [action] if pool_has_candidate else ["expand_candidates", action],
                entity_type,
                name,
                1,
        )
    )


def _time_window_target_names(task: TaskIR) -> set[str]:
    result = set()
    for constraint in getattr(task, "constraints", []) or []:
        if getattr(constraint, "kind", "") != "visit_time_window" or not isinstance(getattr(constraint, "value", None), Mapping):
            continue
        value = constraint.value
        name = value.get("poi") or value.get("target") or value.get("name")
        if name:
            result.add(_norm(name))
    return result


def _required_attraction_name_keys(task: TaskIR) -> set[str]:
    result = set(_time_window_target_names(task))
    for constraint in getattr(task, "constraints", []) or []:
        if getattr(constraint, "kind", "") != "attraction_name":
            continue
        operator = str(getattr(constraint, "operator", "") or "")
        if "forbid" in operator:
            continue
        for value in _value_list(getattr(constraint, "value", None)):
            if value:
                result.add(_norm(value))
    for group in getattr(task, "or_groups", []) or []:
        for constraint in getattr(group, "constraints", []) or []:
            if getattr(constraint, "kind", "") != "attraction_name":
                continue
            operator = str(getattr(constraint, "operator", "") or "")
            if "forbid" in operator:
                continue
            for value in _value_list(getattr(constraint, "value", None)):
                if value:
                    result.add(_norm(value))
    return {item for item in result if item}


def _forbidden_used(task: TaskIR, kind: str, present: Sequence[str], entity_type: str, vector: FailureVector, issues: List[Issue]) -> None:
    forbidden = _constraint_values(task, kind, forbid=True)
    for name in forbidden:
        if not _contains_name(present, name):
            continue
        if entity_type == "attraction":
            vector.forbidden_attractions_used += 1
            action = "remove_forbidden_attraction"
        elif entity_type == "restaurant":
            vector.forbidden_restaurants_used += 1
            action = "remove_forbidden_restaurant"
        else:
            vector.forbidden_hotels_used += 1
            action = "remove_forbidden_hotel"
        issues.append(_issue(IssueCategory.ENTITY.value, "forbidden_{}_used".format(entity_type), "Forbidden {} used: {}".format(entity_type, name), [action], entity_type, name, 1))


def _budget_audit(task: TaskIR, total_cost: float, activities: Sequence[Mapping[str, Any]], vector: FailureVector, issues: List[Issue]) -> None:
    budgets = {
        "budget_total": total_cost,
        "budget_intercity": sum(_activity_cost(activity) for activity in activities if activity.get("type") in {"train", "airplane"}),
        "innercity_budget": sum(_transport_cost(activity) for activity in activities),
        "budget_hotel": sum(_activity_cost(activity) for activity in activities if activity.get("type") == "accommodation"),
        "budget_restaurant": sum(_activity_cost(activity) for activity in activities if activity.get("type") in {"breakfast", "lunch", "dinner"}),
        "budget_attraction": sum(_activity_cost(activity) for activity in activities if activity.get("type") == "attraction"),
    }
    field_for_kind = {
        "budget_total": "total_budget_excess",
        "budget_intercity": "intercity_budget_excess",
        "innercity_budget": "innercity_budget_excess",
        "budget_hotel": "hotel_budget_excess",
        "budget_restaurant": "restaurant_budget_excess",
        "budget_attraction": "attraction_budget_excess",
    }
    for kind, actual in budgets.items():
        limit = _budget_limit(task, kind)
        if limit is None or actual <= limit:
            continue
        excess = actual - limit
        setattr(vector, field_for_kind[kind], excess)
        if kind == "innercity_budget":
            action = "reduce_innercity_budget"
        else:
            action = "reduce_total_budget" if kind == "budget_total" else "use_milp_for_global_reselection"
        issues.append(_issue(IssueCategory.BUDGET.value, "{}_excess".format(kind), "{} exceeds budget by {:.2f}".format(kind, excess), [action, "use_milp_for_global_reselection"], "budget", kind, 2))


def _constraint_values(task: TaskIR, kind: str, forbid: bool) -> List[str]:
    values = []
    for constraint in task.constraints or []:
        if constraint.kind != kind:
            continue
        operator = str(constraint.operator or "")
        is_forbid = operator == "forbid_any" or "forbid" in operator
        if is_forbid != forbid:
            continue
        raw = constraint.value
        if isinstance(raw, (list, tuple, set)):
            values.extend(str(item) for item in raw)
        elif isinstance(raw, Mapping):
            for key in ("name", "poi", "target"):
                if raw.get(key):
                    values.append(str(raw[key]))
        elif raw not in (None, ""):
            values.append(str(raw))
    return [item.strip() for item in values if str(item).strip()]


def _budget_limit(task: TaskIR, kind: str) -> Optional[float]:
    for constraint in task.constraints or []:
        if constraint.kind == kind and str(constraint.operator) == "leq":
            try:
                return float(constraint.value)
            except (TypeError, ValueError):
                return None
    return None


def _activities(plan: Mapping[str, Any]) -> Iterable[Mapping[str, Any]]:
    for day in plan.get("itinerary", []) or []:
        if not isinstance(day, Mapping):
            continue
        for activity in day.get("activities", []) or []:
            if isinstance(activity, Mapping):
                yield activity


def _missing_transport_count(plan: Mapping[str, Any]) -> int:
    missing = 0
    for day in plan.get("itinerary", []) or []:
        if not isinstance(day, Mapping):
            continue
        previous = None
        for activity in day.get("activities", []) or []:
            if not isinstance(activity, Mapping):
                continue
            current_location = _activity_location(activity)
            previous_location = _activity_location(previous) if previous is not None else ""
            if previous_location and current_location and _norm(previous_location) != _norm(current_location):
                transports = activity.get("transports", [])
                if not any(_valid_transport_segment(segment) for segment in transports or []):
                    missing += 1
            previous = activity
    return missing


def _activity_location(activity: Optional[Mapping[str, Any]]) -> str:
    if not isinstance(activity, Mapping):
        return ""
    for key in ("position", "end", "name"):
        if activity.get(key):
            return str(activity[key]).strip()
    return ""


def _valid_transport_segment(segment: Any) -> bool:
    if not isinstance(segment, Mapping):
        return False
    start = str(segment.get("start") or "").strip()
    end = str(segment.get("end") or "").strip()
    mode = str(segment.get("mode") or segment.get("type") or "").strip()
    if not start or not end or not mode:
        return False
    if _norm(start) == _norm(end):
        return False
    return True


def _property_constraint_audit(
    task: TaskIR,
    pool: CandidatePool,
    attraction_names: Sequence[str],
    restaurant_names: Sequence[str],
    hotel_names: Sequence[str],
    vector: FailureVector,
    issues: List[Issue],
) -> None:
    specs = {
        "attraction_type": {
            "domain": "attraction",
            "present": attraction_names,
            "field": "attraction_type_failures",
            "actions": ["use_milp_for_global_reselection", "expand_candidates"],
            "target": "attraction",
            "delta": "required_attraction_types",
        },
        "restaurant_cuisine": {
            "domain": "restaurant",
            "present": restaurant_names,
            "field": "restaurant_type_failures",
            "actions": ["use_milp_for_global_reselection", "expand_candidates"],
            "target": "restaurant",
            "delta": "required_restaurant_cuisines",
        },
        "hotel_feature": {
            "domain": "hotel",
            "present": hotel_names,
            "field": "hotel_feature_failures",
            "actions": ["replace_hotel_for_requirement", "use_milp_for_global_reselection"],
            "target": "hotel",
            "delta": "hotel_features",
        },
    }
    for constraint in task.constraints or []:
        spec = specs.get(constraint.kind)
        if not spec:
            continue
        operator = str(constraint.operator or "")
        values = [str(value).strip() for value in _value_list(constraint.value) if str(value).strip()]
        if not values:
            continue
        if "forbid" in operator:
            used = [
                (value, offender)
                for value in values
                for offender in _property_offenders(pool, spec["domain"], spec["present"], value)
            ]
            for value, offender in used:
                setattr(vector, spec["field"], int(getattr(vector, spec["field"])) + 1)
                issues.append(
                    _issue(
                        IssueCategory.HARD_LOGIC.value,
                        "forbidden_{}_used".format(constraint.kind),
                        "Forbidden {} appears in the plan: {} ({})".format(constraint.kind, offender, value),
                        _forbid_property_actions(spec["target"]),
                        spec["target"],
                        offender,
                        1,
                        metadata={
                            "constraint_kind": constraint.kind,
                            "constraint_value": value,
                            "offending_entity": offender,
                            "operator": operator,
                        },
                    )
                )
            continue
        if operator == "require_any":
            if any(_property_present(pool, spec["domain"], spec["present"], value) for value in values):
                continue
            selected = _best_property_repair_value(pool, spec["domain"], values)
            missing = [selected] if selected else values[:1]
        elif operator == "require_all":
            missing = [value for value in values if not _property_present(pool, spec["domain"], spec["present"], value)]
        else:
            continue
        for value in missing:
            setattr(vector, spec["field"], int(getattr(vector, spec["field"])) + 1)
            pool_has_value = _pool_has_property(pool, spec["domain"], value)
            if not pool_has_value:
                vector.candidate_missing_count += 1
            actions = list(spec["actions"])
            if not pool_has_value and "expand_candidates" in actions:
                actions = ["expand_candidates"] + [action for action in actions if action != "expand_candidates"]
            issues.append(
                _issue(
                    IssueCategory.HARD_LOGIC.value,
                    "missing_{}".format(constraint.kind),
                    "Missing required {}: {}".format(constraint.kind, value),
                    actions,
                    spec["target"],
                    value,
                    1,
                    metadata={
                        "constraint_kind": constraint.kind,
                        "constraint_value": value,
                        "operator": operator,
                        "constraint_delta_key": spec["delta"],
                        "pool_has_candidate": pool_has_value,
                    },
                )
            )


def _time_window_constraint_audit(task: TaskIR, pool: CandidatePool, activities: Sequence[Mapping[str, Any]], vector: FailureVector, issues: List[Issue]) -> None:
    for constraint in task.constraints or []:
        if constraint.kind != "visit_time_window" or not isinstance(constraint.value, Mapping):
            continue
        value = dict(constraint.value)
        poi = str(value.get("poi") or value.get("target") or value.get("name") or "").strip()
        if not poi:
            continue
        domain = str(
            value.get("activity_domain")
            or (getattr(constraint, "metadata", {}) or {}).get("activity_domain")
            or _infer_domain_from_activity_or_pool(pool, activities, poi)
        )
        activity = _find_activity_for_domain(activities, poi, domain)
        if activity is not None:
            domain = _domain_for_activity(activity) or domain
        if activity is None:
            vector.time_window_failures += 1
            issues.append(
                _issue(
                    IssueCategory.TIME_WINDOW.value,
                    "time_window_target_missing",
                    "Time-window target is missing from the plan: {}".format(poi),
                    _time_window_actions(domain, missing=True),
                    domain,
                    poi,
                    1,
                    metadata={"constraint_kind": constraint.kind, "constraint_value": value},
                )
            )
            continue
        if not _activity_satisfies_time_window(activity, value):
            vector.time_window_failures += 1
            issues.append(
                _issue(
                    IssueCategory.TIME_WINDOW.value,
                    "time_window_violation",
                    "Activity is outside required time window: {}".format(poi),
                    ["enforce_time_window", "use_local_search_for_point_repair", "use_milp_for_global_reselection"],
                    domain,
                    poi,
                    1,
                    metadata={"constraint_kind": constraint.kind, "constraint_value": value},
                )
            )


def _duration_constraint_audit(task: TaskIR, pool: CandidatePool, activities: Sequence[Mapping[str, Any]], vector: FailureVector, issues: List[Issue]) -> None:
    for constraint in task.constraints or []:
        if constraint.kind != "visit_duration" or not isinstance(constraint.value, Mapping):
            continue
        value = dict(constraint.value)
        poi = str(value.get("poi") or value.get("target") or value.get("name") or "").strip()
        required_minutes = _required_duration_minutes(value)
        if not poi or required_minutes <= 0:
            continue
        domain = _infer_domain_from_activity_or_pool(pool, activities, poi)
        activity = _find_activity(activities, poi)
        if activity is not None:
            domain = _domain_for_activity(activity) or domain
        if activity is None:
            vector.time_window_failures += 1
            issues.append(
                _issue(
                    IssueCategory.TIME_WINDOW.value,
                    "visit_duration_target_missing",
                    "Duration target is missing from the plan: {}".format(poi),
                    _duration_actions(domain, missing=True),
                    domain,
                    poi,
                    1,
                    metadata={"constraint_kind": constraint.kind, "constraint_value": value},
                )
            )
            if domain in {"attraction", "restaurant", "hotel"}:
                issues.append(_missing_name_issue(pool, domain, poi, constraint.raw_text or constraint.text or ""))
            continue
        actual = _activity_duration_minutes(activity)
        if actual >= required_minutes:
            continue
        vector.time_window_failures += 1
        issues.append(
            _issue(
                IssueCategory.TIME_WINDOW.value,
                "visit_duration_violation",
                "Activity duration is shorter than required: {} ({} < {} minutes)".format(poi, actual, required_minutes),
                ["enforce_time_window", "use_local_search_for_point_repair", "use_milp_for_global_reselection"],
                domain,
                poi,
                1,
                metadata={"constraint_kind": constraint.kind, "constraint_value": value, "actual_minutes": actual},
            )
        )


def _visit_order_constraint_audit(task: TaskIR, activities: Sequence[Mapping[str, Any]], vector: FailureVector, issues: List[Issue]) -> None:
    for constraint in task.constraints or []:
        if str(constraint.kind or "") != "visit_order" or not isinstance(constraint.value, Mapping):
            continue
        order_issues = _visit_order_issues_from_value(dict(constraint.value), activities, source_logic=constraint.raw_text or constraint.text or "")
        if not order_issues:
            continue
        vector.hard_logic_failures += 1
        issues.extend(order_issues)


def _opening_hours_audit(task: TaskIR, pool: CandidatePool, activities: Sequence[Mapping[str, Any]], vector: FailureVector, issues: List[Issue]) -> None:
    required_names = _required_attraction_name_keys(task)
    for activity in activities:
        if activity.get("type") != "attraction":
            continue
        name = _name(activity)
        record = _find_pool_record(pool, "attraction", name)
        if not record:
            continue
        open_time = _record_clock(record, ("open_time", "opentime", "start_time"))
        close_time = _record_clock(record, ("end_time", "endtime", "close_time"))
        if not open_time or not close_time:
            continue
        start = _parse_time(activity.get("start_time"))
        end = _parse_time(activity.get("end_time"))
        if start >= _parse_time(open_time) and end <= _parse_time(close_time):
            continue
        vector.closed_attractions += 1
        required = _norm(name) in required_names
        actions = (
            ["enforce_time_window", "use_local_search_for_point_repair"]
            if required
            else ["remove_activity", "replace_closed_attraction", "use_local_search_for_point_repair"]
        )
        issues.append(
            _issue(
                IssueCategory.COMMONSENSE.value,
                "closed_attraction_time",
                "Attraction is scheduled outside opening hours: {}".format(name),
                actions,
                "attraction",
                name,
                1,
                metadata={
                    "open_time": open_time,
                    "close_time": close_time,
                    "start_time": activity.get("start_time"),
                    "end_time": activity.get("end_time"),
                },
            )
        )


def _mode_constraint_audit(task: TaskIR, activities: Sequence[Mapping[str, Any]], vector: FailureVector, issues: List[Issue]) -> None:
    innercity_modes = [
        mode
        for mode in (_activity_innercity_mode(activity.get("transports", [])) for activity in activities)
        if mode
    ]
    intercity = [_intercity_record(activity) for activity in activities if activity.get("type") in {"train", "airplane", "flight"}]
    for constraint in task.constraints or []:
        operator = str(constraint.operator or "")
        if constraint.kind == "innercity_mode":
            modes = [_normal_mode(value) for value in _value_list(constraint.value)]
            if "forbid" in operator:
                bad = [mode for mode in modes if mode and mode in innercity_modes]
                if bad:
                    vector.innercity_mode_failures += len(bad)
                    issues.append(
                        _issue(
                            IssueCategory.TRANSPORT.value,
                            "forbidden_innercity_mode_used",
                            "Forbidden inner-city mode used: {}".format(", ".join(sorted(set(bad)))),
                            ["fix_innercity_mode", "use_local_search_for_point_repair"],
                            "innercity",
                            bad[0],
                            1,
                            metadata={"constraint_kind": constraint.kind, "constraint_value": bad, "operator": operator},
                        )
                    )
            elif operator in {"require_any", "require_all"} and modes and not any(mode in innercity_modes for mode in modes):
                vector.innercity_mode_failures += 1
                issues.append(
                    _issue(
                        IssueCategory.TRANSPORT.value,
                        "missing_innercity_mode",
                        "Required inner-city mode missing: {}".format(", ".join(modes)),
                        ["fix_innercity_mode", "use_local_search_for_point_repair"],
                        "innercity",
                        modes[0],
                        1,
                        metadata={"constraint_kind": constraint.kind, "constraint_value": modes, "operator": operator},
                    )
                )
        elif constraint.kind == "intercity_mode":
            failures = _intercity_mode_failures(intercity, constraint.value, operator)
            if failures:
                vector.intercity_mode_failures += len(failures)
                issues.append(
                    _issue(
                        IssueCategory.TRANSPORT.value,
                        "intercity_mode_violation",
                        "Intercity mode requirement failed: {}".format(", ".join(failures)),
                        ["fix_intercity_mode_or_budget", "use_milp_for_global_reselection"],
                        "intercity",
                        failures[0],
                        1,
                        metadata={"constraint_kind": constraint.kind, "constraint_value": constraint.value, "operator": operator},
                    )
                )


def _room_count_constraint_audit(
    task: TaskIR,
    activities: Sequence[Mapping[str, Any]],
    vector: FailureVector,
    issues: List[Issue],
) -> None:
    accommodations = [activity for activity in activities if activity.get("type") == "accommodation"]
    for constraint in task.constraints or []:
        if str(constraint.kind or "") != "room_count":
            continue
        try:
            expected = int(constraint.value)
        except (TypeError, ValueError):
            continue
        bad = [activity for activity in accommodations if int(activity.get("rooms") or 0) != expected]
        if not accommodations or bad:
            vector.hard_logic_failures += 1
            issues.append(
                _issue(
                    IssueCategory.HARD_LOGIC.value,
                    "room_count_violation",
                    "Accommodation room count must equal {}.".format(expected),
                    ["use_local_search_for_point_repair"],
                    "hotel",
                    None,
                    1,
                    metadata={"constraint_kind": "room_count", "constraint_value": expected},
                )
            )


def _activity_innercity_mode(transports: Any) -> str:
    modes = [
        _normal_mode(segment.get("mode") or segment.get("type"))
        for segment in transports or []
        if isinstance(segment, Mapping)
    ]
    if not modes:
        return ""
    if "taxi" in modes:
        return "taxi"
    if "metro" in modes:
        return "metro"
    if "bus" in modes:
        return "bus"
    if "walk" in modes:
        distance = sum(
            _money(segment.get("distance"))
            for segment in transports or []
            if isinstance(segment, Mapping) and _normal_mode(segment.get("mode") or segment.get("type")) == "walk"
        )
        if distance <= 2.0:
            return ""
        return "walk"
    return modes[0]


def _or_group_audit(
    task: TaskIR,
    pool: CandidatePool,
    activities: Sequence[Mapping[str, Any]],
    attraction_names: Sequence[str],
    restaurant_names: Sequence[str],
    hotel_names: Sequence[str],
    vector: FailureVector,
    issues: List[Issue],
) -> None:
    for group in task.or_groups or []:
        constraints = list(group.constraints or [])
        if not constraints:
            continue
        if any(_constraint_satisfied(constraint, pool, activities, attraction_names, restaurant_names, hotel_names) for constraint in constraints):
            continue
        vector.hard_logic_failures += 1
        first = constraints[0]
        issues.append(
            _issue(
                IssueCategory.HARD_LOGIC.value,
                "or_group_unsatisfied",
                "No branch of an OR requirement is satisfied.",
                ["expand_candidates", "use_milp_for_global_reselection", "use_local_search_for_point_repair"],
                _entity_type_for_kind(first.kind),
                None,
                1,
                metadata={
                    "or_group_id": group.id,
                    "constraint_count": len(constraints),
                    "operator": group.operator,
                },
            )
        )
        for branch_issue in _or_branch_issues(group.id, constraints, pool, activities, attraction_names, restaurant_names, hotel_names):
            issues.append(branch_issue)


def _or_branch_issues(
    group_id: str,
    constraints: Sequence[ConstraintIR],
    pool: CandidatePool,
    activities: Sequence[Mapping[str, Any]],
    attraction_names: Sequence[str],
    restaurant_names: Sequence[str],
    hotel_names: Sequence[str],
) -> List[Issue]:
    issues: List[Issue] = []
    present_by_kind = {
        "attraction_name": ("attraction", attraction_names),
        "restaurant_name": ("restaurant", restaurant_names),
        "hotel_name": ("hotel", hotel_names),
    }
    budget_kinds = {
        "budget_total",
        "budget_intercity",
        "innercity_budget",
        "budget_hotel",
        "budget_restaurant",
        "budget_attraction",
    }
    for constraint in constraints[:4]:
        if _constraint_satisfied(constraint, pool, activities, attraction_names, restaurant_names, hotel_names):
            continue
        kind = str(constraint.kind or "")
        operator = str(constraint.operator or "")
        values = [str(value).strip() for value in _value_list(constraint.value) if str(value).strip()]
        metadata = {
            "or_group_id": group_id,
            "constraint_kind": kind,
            "constraint_value": constraint.value,
            "operator": operator,
            "or_branch": True,
        }
        if kind in present_by_kind and "forbid" not in operator:
            domain, present = present_by_kind[kind]
            for value in values[:3]:
                if _contains_name(present, value):
                    continue
                pool_has_candidate = _pool_has_name(pool, domain, value)
                action = {
                    "attraction": "force_required_attraction",
                    "restaurant": "force_required_restaurant",
                    "hotel": "replace_hotel_for_requirement",
                }[domain]
                actions = [action] if pool_has_candidate else ["expand_candidates", action]
                issues.append(
                    _issue(
                        IssueCategory.ENTITY.value,
                        "or_branch_missing_required_{}".format(domain),
                        "OR branch could be satisfied by required {}: {}".format(domain, value),
                        actions,
                        domain,
                        value,
                        1,
                        metadata={**metadata, "pool_has_candidate": pool_has_candidate},
                    )
                )
        elif kind in present_by_kind and "forbid" in operator:
            domain, present = present_by_kind[kind]
            for value in values[:3]:
                if not _contains_name(present, value):
                    continue
                action = {
                    "attraction": "remove_forbidden_attraction",
                    "restaurant": "remove_forbidden_restaurant",
                    "hotel": "remove_forbidden_hotel",
                }[domain]
                issues.append(
                    _issue(
                        IssueCategory.ENTITY.value,
                        "or_branch_forbidden_{}_used".format(domain),
                        "OR branch could be satisfied by removing forbidden {}: {}".format(domain, value),
                        [action, "use_local_search_for_point_repair"],
                        domain,
                        value,
                        1,
                        metadata=metadata,
                    )
                )
        elif kind in {"attraction_type", "restaurant_cuisine", "hotel_feature"} and "forbid" not in operator:
            domain = {"attraction_type": "attraction", "restaurant_cuisine": "restaurant", "hotel_feature": "hotel"}[kind]
            present = {"attraction": attraction_names, "restaurant": restaurant_names, "hotel": hotel_names}[domain]
            for value in values[:3]:
                if _property_present(pool, domain, present, value):
                    continue
                pool_has_candidate = _pool_has_property(pool, domain, value)
                actions = _required_property_actions(domain, pool_has_candidate)
                issues.append(
                    _issue(
                        IssueCategory.HARD_LOGIC.value,
                        "or_branch_missing_{}".format(kind),
                        "OR branch could be satisfied by {}: {}".format(kind, value),
                        actions,
                        domain,
                        value,
                        1,
                        metadata={**metadata, "pool_has_candidate": pool_has_candidate},
                    )
                )
        elif kind in {"attraction_type", "restaurant_cuisine", "hotel_feature"} and "forbid" in operator:
            domain = {"attraction_type": "attraction", "restaurant_cuisine": "restaurant", "hotel_feature": "hotel"}[kind]
            present = {"attraction": attraction_names, "restaurant": restaurant_names, "hotel": hotel_names}[domain]
            for value in values[:3]:
                offenders = _property_offenders(pool, domain, present, value)
                for offender in offenders[:3]:
                    issues.append(
                        _issue(
                            IssueCategory.HARD_LOGIC.value,
                            "or_branch_forbidden_{}_used".format(kind),
                            "OR branch could be satisfied by removing forbidden {}: {} ({})".format(kind, offender, value),
                            _forbid_property_actions(domain),
                            domain,
                            offender,
                            1,
                            metadata={**metadata, "offending_entity": offender},
                        )
                    )
        elif kind == "visit_time_window" and isinstance(constraint.value, Mapping):
            poi = str(constraint.value.get("poi") or constraint.value.get("target") or constraint.value.get("name") or "").strip()
            if not poi:
                continue
            domain = _infer_domain_from_activity_or_pool(pool, activities, poi)
            issues.append(
                _issue(
                    IssueCategory.TIME_WINDOW.value,
                    "or_branch_time_window",
                    "OR branch could be satisfied by time window: {}".format(poi),
                    _time_window_actions(domain, missing=_find_activity(activities, poi) is None),
                    domain,
                    poi,
                    1,
                    metadata={**metadata, "constraint_value": dict(constraint.value)},
                )
            )
        elif kind == "visit_duration" and isinstance(constraint.value, Mapping):
            poi = str(constraint.value.get("poi") or constraint.value.get("target") or constraint.value.get("name") or "").strip()
            if not poi:
                continue
            domain = _infer_domain_from_activity_or_pool(pool, activities, poi)
            issues.append(
                _issue(
                    IssueCategory.TIME_WINDOW.value,
                    "or_branch_visit_duration",
                    "OR branch could be satisfied by visit duration: {}".format(poi),
                    _duration_actions(domain, missing=_find_activity(activities, poi) is None),
                    domain,
                    poi,
                    1,
                    metadata={**metadata, "constraint_value": dict(constraint.value)},
                )
            )
        elif kind == "hotel_near_poi" and isinstance(constraint.value, Mapping):
            issues.append(
                _issue(
                    IssueCategory.HARD_LOGIC.value,
                    "or_branch_hotel_near_poi_violation",
                    "OR branch could be satisfied by replacing hotel near {}.".format(constraint.value.get("poi") or "required POI"),
                    ["expand_candidates", "replace_hotel_for_requirement", "use_milp_for_global_reselection"],
                    "hotel",
                    None,
                    1,
                    metadata={**metadata, "constraint_value": dict(constraint.value)},
                )
            )
        elif kind in budget_kinds:
            actual = _budget_actual(kind, activities)
            try:
                limit = float(constraint.value)
            except (TypeError, ValueError):
                limit = 0.0
            action = "reduce_innercity_budget" if kind == "innercity_budget" else "reduce_total_budget"
            issues.append(
                _issue(
                    IssueCategory.BUDGET.value,
                    "or_branch_{}_excess".format(kind),
                    "OR branch budget is exceeded: {} actual {:.2f} > {:.2f}".format(kind, actual, limit),
                    [action, "use_milp_for_global_reselection"],
                    "budget",
                    kind,
                    1,
                    metadata={**metadata, "actual": actual, "limit": limit},
                )
            )
    return _dedupe_issues(issues)


def _constraint_satisfied(
    constraint: ConstraintIR,
    pool: CandidatePool,
    activities: Sequence[Mapping[str, Any]],
    attraction_names: Sequence[str],
    restaurant_names: Sequence[str],
    hotel_names: Sequence[str],
) -> bool:
    kind = constraint.kind
    operator = str(constraint.operator or "")
    values = [str(value).strip() for value in _value_list(constraint.value) if str(value).strip()]
    if kind in {"attraction_name", "restaurant_name", "hotel_name"}:
        present = {"attraction_name": attraction_names, "restaurant_name": restaurant_names, "hotel_name": hotel_names}[kind]
        if "forbid" in operator:
            if kind == "attraction_name" and _all_values_are_type_like(values):
                return False
            return not any(_contains_name(present, value) for value in values)
        if operator == "require_any":
            return any(_contains_name(present, value) for value in values)
        if operator == "require_all":
            return all(_contains_name(present, value) for value in values)
    property_specs = {
        "attraction_type": ("attraction", attraction_names),
        "restaurant_cuisine": ("restaurant", restaurant_names),
        "hotel_feature": ("hotel", hotel_names),
    }
    if kind in property_specs:
        domain, present = property_specs[kind]
        if "forbid" in operator:
            return not any(_property_present(pool, domain, present, value) for value in values)
        if operator == "require_any":
            return any(_property_present(pool, domain, present, value) for value in values)
        if operator == "require_all":
            return all(_property_present(pool, domain, present, value) for value in values)
    if kind == "visit_time_window" and isinstance(constraint.value, Mapping):
        poi = str(constraint.value.get("poi") or constraint.value.get("target") or constraint.value.get("name") or "")
        domain = str(
            constraint.value.get("activity_domain")
            or (getattr(constraint, "metadata", {}) or {}).get("activity_domain")
            or ""
        )
        activity = _find_activity_for_domain(activities, poi, domain)
        return activity is not None and _activity_satisfies_time_window(activity, constraint.value)
    if kind == "visit_duration" and isinstance(constraint.value, Mapping):
        poi = str(constraint.value.get("poi") or constraint.value.get("target") or constraint.value.get("name") or "")
        activity = _find_activity(activities, poi)
        return activity is not None and _activity_duration_minutes(activity) >= _required_duration_minutes(constraint.value)
    if kind == "visit_order" and isinstance(constraint.value, Mapping):
        return not _visit_order_issues_from_value(dict(constraint.value), activities, source_logic=constraint.raw_text or constraint.text or "")
    if kind == "innercity_mode":
        innercity_modes = [
            mode
            for activity in activities
            for mode in [_activity_innercity_mode(activity.get("transports", []))]
            if mode
        ]
        modes = [_normal_mode(value) for value in values]
        if "forbid" in operator:
            return not any(mode in innercity_modes for mode in modes)
        return any(mode in innercity_modes for mode in modes)
    if kind == "intercity_mode":
        records = [_intercity_record(activity) for activity in activities if activity.get("type") in {"train", "airplane", "flight"}]
        return not _intercity_mode_failures(records, constraint.value, operator)
    if kind == "room_count":
        try:
            expected = int(constraint.value)
        except (TypeError, ValueError):
            return False
        accommodations = [activity for activity in activities if activity.get("type") == "accommodation"]
        return bool(accommodations) and all(int(activity.get("rooms") or 0) == expected for activity in accommodations)
    if kind in {"budget_total", "budget_intercity", "innercity_budget", "budget_hotel", "budget_restaurant", "budget_attraction"}:
        if operator != "leq":
            return False
        try:
            return _budget_actual(kind, activities) <= float(constraint.value)
        except (TypeError, ValueError):
            return False
    return False


def _budget_actual(kind: str, activities: Sequence[Mapping[str, Any]]) -> float:
    if kind == "budget_total":
        return _plan_cost(activities)
    if kind == "budget_intercity":
        return sum(_activity_cost(activity) for activity in activities if activity.get("type") in {"train", "airplane"})
    if kind == "innercity_budget":
        return sum(_transport_cost(activity) for activity in activities)
    if kind == "budget_hotel":
        return sum(_activity_cost(activity) for activity in activities if activity.get("type") == "accommodation")
    if kind == "budget_restaurant":
        return sum(_activity_cost(activity) for activity in activities if activity.get("type") in {"breakfast", "lunch", "dinner"})
    if kind == "budget_attraction":
        return sum(_activity_cost(activity) for activity in activities if activity.get("type") == "attraction")
    return 0.0


def _all_values_are_type_like(values: Sequence[str]) -> bool:
    return bool(values) and all(_looks_like_attraction_type_value(value) for value in values)


def _looks_like_attraction_type_value(value: Any) -> bool:
    text = re.sub(r"^(?:a|an|any|the)\s+", "", str(value or "").casefold().strip())
    text = re.sub(r"[^a-z0-9]+", " ", text).strip()
    generic = {
        "art museum",
        "cultural landscape",
        "cultural landscapes",
        "cultural tourism area",
        "cultural tourism areas",
        "garden",
        "gardens",
        "museum",
        "museum memorial hall",
        "memorial hall",
        "other",
        "park",
        "parks",
        "red tourism site",
        "red tourism sites",
        "university campus",
        "campus",
        "historical site",
        "historical sites",
        "natural scenery",
        "natural sceneries",
        "commercial district",
        "commercial districts",
        "amusement park",
        "amusement parks",
        "sports entertainment",
    }
    return text in generic


def _entity_type_for_kind(kind: str) -> Optional[str]:
    if kind.startswith("attraction"):
        return "attraction"
    if kind.startswith("restaurant"):
        return "restaurant"
    if kind.startswith("hotel"):
        return "hotel"
    if kind in {"innercity_mode", "intercity_mode"}:
        return "transport"
    if kind in {"visit_time_window", "visit_duration", "visit_order"}:
        return "time"
    return None


def _issue(
    category: str,
    code: str,
    message: str,
    actions: List[str],
    entity_type: Optional[str],
    entity_name: Optional[str],
    severity: int,
    metadata: Optional[Dict[str, Any]] = None,
) -> Issue:
    return Issue(
        category=category,
        code=code,
        message=message,
        severity=severity,
        entity_type=entity_type,
        entity_name=entity_name,
        suggested_actions=actions,
        source="deterministic_scorer",
        metadata=dict(metadata or {}),
    )


def _forbid_property_actions(entity_type: str) -> List[str]:
    if entity_type == "hotel":
        return ["remove_forbidden_hotel", "use_milp_for_global_reselection"]
    if entity_type == "restaurant":
        return ["remove_forbidden_restaurant", "use_milp_for_global_reselection"]
    return ["remove_forbidden_attraction", "use_milp_for_global_reselection"]


def _property_present(pool: CandidatePool, domain: str, present_names: Sequence[str], value: str) -> bool:
    if not _norm(value):
        return False
    matched = _matched_pool_records(pool, domain, present_names)
    return any(_record_property_matches(record, domain, value) for record in matched)


def _pool_has_property(pool: CandidatePool, domain: str, value: str) -> bool:
    if not _norm(value):
        return False
    return any(_record_property_matches(record, domain, value) for record in pool.records_for_domain(domain))


def _property_offenders(pool: CandidatePool, domain: str, present_names: Sequence[str], value: str) -> List[str]:
    if not _norm(value):
        return []
    offenders: List[str] = []
    for record in _matched_pool_records(pool, domain, present_names):
        if not _record_property_matches(record, domain, value):
            continue
        name = _candidate_name(record)
        if name and not _contains_name(offenders, name):
            offenders.append(name)
    return offenders


def _matched_pool_records(pool: CandidatePool, domain: str, names: Sequence[str]) -> List[Mapping[str, Any]]:
    records = []
    for record in pool.records_for_domain(domain):
        record_name = _candidate_name(record)
        if any(_contains_name([record_name], name) for name in names):
            records.append(record)
    return records


def _record_contains(record: Mapping[str, Any], token: str) -> bool:
    haystack = _norm(_record_text(record))
    return any(candidate and candidate in haystack for candidate in _property_tokens(token))


def _record_property_matches(record: Mapping[str, Any], domain: str, value: str) -> bool:
    if domain == "hotel" and _norm(value) == _norm("homestay") and _norm("homestay") in _norm(_candidate_name(record)):
        return True
    if domain == "attraction":
        fields = ("type", "category", "attraction_type")
    elif domain == "restaurant":
        fields = ("cuisine", "type", "restaurant_type")
    elif domain == "hotel":
        fields = ("feature", "featurehoteltype", "featureHotelType", "hotel_type")
    else:
        fields = ("type", "category", "feature", "cuisine")
    wanted = _canonical_property_value(value)
    return any(
        _canonical_property_value(_record_get_deep(record, key)) == wanted
        for key in fields
        if _record_get_deep(record, key) not in (None, "")
    )


def _best_property_repair_value(pool: CandidatePool, domain: str, values: Sequence[str]) -> str:
    scored = []
    for value in values:
        records = [record for record in pool.records_for_domain(domain) if _record_property_matches(record, domain, value)]
        if not records:
            continue
        scored.append((min(_money(_record_get_deep(record, "price") or _record_get_deep(record, "cost") or 10**9) for record in records), value))
    if scored:
        return sorted(scored, key=lambda item: item[0])[0][1]
    return str(values[0]) if values else ""


def _canonical_property_value(value: Any) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    key = text.casefold()
    aliases = {
        "asian": "asian cuisine",
        "beijing": "beijing cuisine",
        "cantonese": "cantonese cuisine",
        "fujian": "fujian cuisine",
        "hainan": "hainan cuisine",
        "hakka": "hakka cuisine",
        "halal": "halal cuisine",
        "hot pot": "hot pot",
        "hubei": "hubei cuisine",
        "huizhou": "huizhou cuisine",
        "hunan": "hunan cuisine",
        "japanese": "japanese cuisine",
        "korean": "korean cuisine",
        "sichuan": "sichuan cuisine",
        "western": "western cuisine",
        "cultural attractions": "cultural landscape",
        "coffee shop": "cafe",
        "parking lot": "parking lot",
        "free parking": "free parking",
        "swimming pool": "swimming pool",
        "pool": "swimming pool",
        "family room": "family room",
        "family rooms": "family room",
        "multifunction hall": "multifunction hall",
        "homestay": "homestay",
    }
    return aliases.get(key, key)


def _record_get_deep(record: Mapping[str, Any], key: str) -> Any:
    if key in record and record[key] not in (None, ""):
        return record[key]
    raw = record.get("raw")
    if isinstance(raw, Mapping):
        return raw.get(key)
    return None


def _record_text(value: Any) -> str:
    if isinstance(value, Mapping):
        parts = []
        for key, item in value.items():
            if key in {"embedding", "vector"}:
                continue
            parts.append(str(key))
            parts.append(_record_text(item))
        return " ".join(parts)
    if isinstance(value, (list, tuple, set)):
        return " ".join(_record_text(item) for item in value)
    return str(value or "")


def _find_activity(activities: Sequence[Mapping[str, Any]], name: str) -> Optional[Mapping[str, Any]]:
    for activity in activities:
        if _contains_name([_name(activity)], name):
            return activity
    return None


def _find_activity_for_domain(
    activities: Sequence[Mapping[str, Any]],
    name: str,
    domain: str,
) -> Optional[Mapping[str, Any]]:
    allowed_types = {
        "attraction": {"attraction"},
        "restaurant": {"breakfast", "lunch", "dinner"},
        "hotel": {"accommodation"},
    }.get(str(domain or "").casefold())
    if not allowed_types:
        return _find_activity(activities, name)
    return _find_activity(
        [activity for activity in activities if activity.get("type") in allowed_types],
        name,
    )


def _find_activity_exact(activities: Sequence[Mapping[str, Any]], name: str) -> Optional[Mapping[str, Any]]:
    target = _norm(name)
    if not target:
        return None
    for activity in activities:
        if _norm(_name(activity)) == target:
            return activity
    return None


def _activity_index_by_name(activities: Sequence[Mapping[str, Any]], name: str) -> Optional[int]:
    for index, activity in enumerate(activities):
        if _contains_name([_name(activity)], name):
            return index
    return None


def _visit_order_issues_from_value(value: Mapping[str, Any], activities: Sequence[Mapping[str, Any]], source_logic: str = "") -> List[Issue]:
    before = str(value.get("before") or "").strip()
    after = str(value.get("after") or "").strip()
    if not before or not after:
        return []
    before_index = _activity_index_by_name(activities, before)
    after_index = _activity_index_by_name(activities, after)
    issues: List[Issue] = []
    metadata = {"constraint_kind": "visit_order", "constraint_value": {"before": before, "after": after}, "source_logic": source_logic[:400]}
    if before_index is None:
        issues.append(
            _issue(
                IssueCategory.HARD_LOGIC.value,
                "visit_order_before_missing",
                "Visit-order source is missing from the plan: {}".format(before),
                ["expand_candidates", "use_local_search_for_point_repair", "use_milp_for_global_reselection"],
                "entity",
                before,
                1,
                metadata=metadata,
            )
        )
    if after_index is None:
        issues.append(
            _issue(
                IssueCategory.HARD_LOGIC.value,
                "visit_order_after_missing",
                "Visit-order target is missing from the plan: {}".format(after),
                ["expand_candidates", "use_local_search_for_point_repair", "use_milp_for_global_reselection"],
                "entity",
                after,
                1,
                metadata=metadata,
            )
        )
    if issues:
        return issues
    if before_index >= after_index:
        return [
            _issue(
                IssueCategory.HARD_LOGIC.value,
                "visit_order_violation",
                "Required visit order is violated: {} must be before {}.".format(before, after),
                ["use_local_search_for_point_repair", "use_milp_for_global_reselection"],
                "entity",
                before,
                1,
                metadata=metadata,
            )
        ]
    return []


def _infer_domain_from_activity_or_pool(pool: Optional[CandidatePool], activities: Sequence[Mapping[str, Any]], name: str) -> str:
    activity = _find_activity(activities, name)
    if activity is not None:
        domain = _domain_for_activity(activity)
        if domain:
            return domain
    if pool is not None:
        for domain in ("restaurant", "attraction", "hotel"):
            if _pool_has_name(pool, domain, name):
                return domain
    return "attraction"


def _domain_for_activity(activity: Mapping[str, Any]) -> str:
    activity_type = str(activity.get("type") or "")
    if activity_type in {"breakfast", "lunch", "dinner"}:
        return "restaurant"
    if activity_type == "accommodation":
        return "hotel"
    if activity_type == "attraction":
        return "attraction"
    if activity_type in {"train", "airplane", "flight"}:
        return "intercity"
    return ""


def _time_window_actions(domain: str, missing: bool = False) -> List[str]:
    actions = []
    if missing:
        actions.append("expand_candidates")
        if domain == "restaurant":
            actions.append("force_required_restaurant")
        elif domain == "hotel":
            actions.append("replace_hotel_for_requirement")
        else:
            actions.append("force_required_attraction")
    actions.extend(["enforce_time_window", "use_local_search_for_point_repair"])
    return actions


def _duration_actions(domain: str, missing: bool = False) -> List[str]:
    return _time_window_actions(domain, missing=missing)


def _required_duration_minutes(value: Mapping[str, Any]) -> int:
    raw = value.get("minutes") or value.get("duration") or value.get("min_minutes")
    try:
        return int(round(float(raw)))
    except (TypeError, ValueError):
        return 0


def _activity_duration_minutes(activity: Mapping[str, Any]) -> int:
    start = _parse_time(activity.get("start_time"))
    end = _parse_time(activity.get("end_time"))
    if end < start:
        return 0
    return max(0, end - start)


def _property_tokens(value: str) -> List[str]:
    token = _norm(value)
    aliases = {
        _norm("amusement park"): [_norm("Amusement Park/Sports Entertainment")],
        _norm("sports entertainment"): [_norm("Amusement Park/Sports Entertainment")],
        _norm("amusement park sports entertainment"): [_norm("Amusement Park/Sports Entertainment")],
        _norm("Cultural Landscape"): [_norm("Cultural Attractions")],
        _norm("other"): [_norm("Other")],
        _norm("homestay"): [_norm("homestay")],
    }
    result = [token]
    result.extend(aliases.get(token, []))
    return [item for item in result if item]


def _activity_satisfies_time_window(activity: Mapping[str, Any], value: Mapping[str, Any]) -> bool:
    start = _parse_time(activity.get("start_time"))
    end = _parse_time(activity.get("end_time"))
    if value.get("start") and value.get("end"):
        if value.get("window_semantics") == "activity_covers":
            return start <= _parse_time(value.get("start")) and end >= _parse_time(value.get("end"))
        return start >= _parse_time(value.get("start")) and end <= _parse_time(value.get("end"))
    for event in ("arrive", "leave"):
        rule = value.get(event)
        if not isinstance(rule, Mapping):
            continue
        relation = str(rule.get("relation") or "")
        expected = _parse_time(rule.get("time"))
        observed = start if event == "arrive" else end
        if relation == "no_later_than" and observed > expected:
            return False
        if relation == "no_earlier_than" and observed < expected:
            return False
    return True


def _intercity_record(activity: Mapping[str, Any]) -> Dict[str, str]:
    return {
        "direction": str(activity.get("direction") or ""),
        "mode": _normal_mode(activity.get("type")),
    }


def _intercity_mode_failures(records: Sequence[Mapping[str, str]], value: Any, operator: str) -> List[str]:
    by_direction = {str(record.get("direction") or ""): _normal_mode(record.get("mode")) for record in records}
    used_modes = {_normal_mode(record.get("mode")) for record in records}
    failures: List[str] = []
    if isinstance(value, Mapping):
        for direction, required in value.items():
            required_mode = _normal_mode(required)
            actual = by_direction.get(str(direction))
            if "forbid" in operator:
                if actual == required_mode:
                    failures.append("{}:{}".format(direction, required_mode))
            elif actual != required_mode:
                failures.append("{}:{}".format(direction, required_mode))
        return failures
    modes = [_normal_mode(item) for item in _value_list(value) if _normal_mode(item)]
    if "forbid" in operator:
        return [mode for mode in modes if mode in used_modes]
    if operator == "require_any" and modes and not any(mode in used_modes for mode in modes):
        return modes
    if operator == "require_all":
        return [mode for mode in modes if mode not in used_modes]
    return failures


def _normal_mode(value: Any) -> str:
    text = str(value or "").casefold().strip()
    if text in {"flight", "plane", "air"}:
        return "airplane"
    if text in {"taxis", "cab", "cabs"}:
        return "taxi"
    if text in {"trains"}:
        return "train"
    return text


def _value_list(value: Any) -> List[Any]:
    if value in (None, ""):
        return []
    if isinstance(value, Mapping):
        return [item for item in value.values() if item not in (None, "")]
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, set):
        return list(value)
    return [value]


def _schema_like(plan: Mapping[str, Any]) -> bool:
    return isinstance(plan, Mapping) and isinstance(plan.get("itinerary"), list) and plan.get("people_number") is not None


def _bool_score(value: Any, default: int = 0) -> int:
    if value is None:
        return int(default)
    return 1 if bool(value) else 0


def _name(activity: Mapping[str, Any]) -> str:
    return str(activity.get("position") or activity.get("name") or "").strip()


def _activity_type(activity: Mapping[str, Any]) -> str:
    return str(activity.get("type") or "").strip()


def _duplicates(items: Sequence[str]) -> List[str]:
    counts = {}
    for item in items:
        key = _norm(item)
        if not key:
            continue
        counts.setdefault(key, [item, 0])
        counts[key][1] += 1
    return [value[0] for value in counts.values() if value[1] > 1]


def _contains_name(items: Sequence[str], target: str) -> bool:
    for item in items:
        if _name_match(item, target):
            return True
    return False


def _contains_name_exact(items: Sequence[str], target: str) -> bool:
    target_norm = _norm(target)
    return bool(target_norm) and any(_norm(item) == target_norm for item in items)


def _name_match(item: Any, target: Any) -> bool:
    item_norm = _norm(item)
    target_norm = _norm(target)
    if not item_norm or not target_norm:
        return False
    if item_norm == target_norm:
        return True
    if _token_signature(item) == _token_signature(target):
        return True
    shorter = min(len(item_norm), len(target_norm))
    longer = max(len(item_norm), len(target_norm))
    if shorter < 10:
        return False
    return (item_norm in target_norm or target_norm in item_norm) and (shorter / float(longer)) >= 0.85


def _token_signature(value: Any) -> tuple:
    tokens = []
    current = []
    for char in str(value or "").casefold():
        if char.isalnum():
            current.append(char)
        elif current:
            tokens.append("".join(current))
            current = []
    if current:
        tokens.append("".join(current))
    return tuple(sorted(token for token in tokens if len(token) > 1))


def _pool_has_name(pool: CandidatePool, entity_type: str, name: str) -> bool:
    return any(_contains_name([_candidate_name(record)], name) for record in pool.records_for_domain(entity_type))


def _pool_has_name_exact(pool: CandidatePool, entity_type: str, name: str) -> bool:
    target = _norm(name)
    return bool(target) and any(_norm(_candidate_name(record)) == target for record in pool.records_for_domain(entity_type))


def _find_pool_record(pool: CandidatePool, entity_type: str, name: str) -> Optional[Mapping[str, Any]]:
    exact = None
    fuzzy = None
    target = _norm(name)
    for record in pool.records_for_domain(entity_type):
        candidate = _candidate_name(record)
        if _norm(candidate) == target:
            exact = record
            break
        if fuzzy is None and _name_match(candidate, name):
            fuzzy = record
    return exact or fuzzy


def _candidate_name(record: Mapping[str, Any]) -> str:
    for key in ("name", "position", "hotelname_en", "hotelName", "attraction_name", "restaurant_name"):
        if record.get(key):
            return str(record[key])
    return ""


def _record_clock(record: Mapping[str, Any], keys: Sequence[str]) -> str:
    for key in keys:
        value = record.get(key)
        if value not in (None, ""):
            return str(value)
    raw = record.get("raw")
    if isinstance(raw, Mapping):
        for key in keys:
            value = raw.get(key)
            if value not in (None, ""):
                return str(value)
    return ""


def _norm(value: Any) -> str:
    return "".join(ch for ch in str(value or "").casefold() if ch.isalnum())


def _needs_inntercity_transport(activity: Mapping[str, Any]) -> bool:
    return activity.get("type") in {"attraction", "breakfast", "lunch", "dinner", "accommodation"}


def _meal_time_violation(activity: Mapping[str, Any]) -> bool:
    activity_type = activity.get("type")
    if activity_type not in {"breakfast", "lunch", "dinner"}:
        return False
    start = _parse_time(activity.get("start_time"))
    windows = {"breakfast": (6 * 60, 9 * 60), "lunch": (11 * 60, 14 * 60), "dinner": (17 * 60, 20 * 60)}
    lo, hi = windows[activity_type]
    return start < lo or start > hi


def _parse_time(value: Any) -> int:
    text = str(value or "00:00")
    try:
        hour, minute = text.split(":", 1)
        return int(hour) * 60 + int(minute)
    except Exception:
        return 0


def _plan_cost(activities: Sequence[Mapping[str, Any]]) -> float:
    return sum(_activity_cost(activity) for activity in activities)


def _activity_cost(activity: Mapping[str, Any]) -> float:
    total = _money(activity.get("cost", activity.get("price", 0.0)))
    for segment in activity.get("transports", []) or []:
        if isinstance(segment, Mapping):
            total += _money(segment.get("cost", segment.get("price", 0.0)))
    return total


def _transport_cost(activity: Mapping[str, Any]) -> float:
    return sum(_money(segment.get("cost", segment.get("price", 0.0))) for segment in activity.get("transports", []) or [] if isinstance(segment, Mapping))


def _money(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _rough_att(activities: Sequence[Mapping[str, Any]]) -> float:
    transport_count = 0
    total_minutes = 0.0
    for activity in activities:
        transports = [segment for segment in activity.get("transports", []) or [] if isinstance(segment, Mapping)]
        if not transports:
            continue
        transport_count += 1
        for segment in transports:
            if not isinstance(segment, Mapping):
                continue
            total_minutes += max(0, _parse_time(segment.get("end_time")) - _parse_time(segment.get("start_time")))
    return total_minutes / float(transport_count) if transport_count else -1.0


def _official_att_score(avg_transport_minutes: float) -> float:
    try:
        value = float(avg_transport_minutes)
    except (TypeError, ValueError):
        value = 120.0
    score = (-1.0 / 105.0) * value + (8.0 / 7.0)
    return max(0.0, min(1.0, score))


def _preference_target_audit(metrics: Mapping[str, float], issues: List[Issue]) -> None:
    gaps = {
        "dav_gap": float(metrics.get("dav_gap", 0.0) or 0.0),
        "ddr_gap": float(metrics.get("ddr_gap", 0.0) or 0.0),
        "att_gap": float(metrics.get("att_gap", 0.0) or 0.0),
    }
    if not any(value > 1e-6 for value in gaps.values()):
        return
    issues.append(
        _issue(
            IssueCategory.UNKNOWN.value,
            "preference_targets_unmet",
            "Preference targets unmet: aim for 4 attractions/day, 3 meals/day, and average inner-city transport time near 15 minutes.",
            ["improve_dav_ddr", "use_local_search_for_point_repair"],
            "global",
            None,
            5,
            metadata={
                "preference_targets": {
                    "attractions_per_day": PREFERENCE_TARGET_ATTRACTIONS_PER_DAY,
                    "meals_per_day": PREFERENCE_TARGET_MEALS_PER_DAY,
                    "avg_transport_minutes": PREFERENCE_TARGET_ATT_MINUTES,
                },
                "preference_gaps": gaps,
                "preference_metrics": {
                    "dav": metrics.get("dav"),
                    "ddr": metrics.get("ddr"),
                    "att_minutes": metrics.get("att"),
                    "att_score": metrics.get("att_score"),
                    "preference_total": metrics.get("preference_total"),
                },
            },
        )
    )


def _preference_quality(dav: float, ddr: float, att_score: float) -> float:
    return (
        PREFERENCE_WEIGHT_DDR * float(ddr or 0.0)
        + PREFERENCE_WEIGHT_DAV * float(dav or 0.0)
        + PREFERENCE_WEIGHT_ATT * float(att_score or 0.0)
    )


__all__ = ["DeterministicScorer"]
