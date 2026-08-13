"""Scoring and local evaluator helpers for OR-bridge plans."""

from __future__ import annotations

import json
import os
import contextlib
import io
import ast
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

from .ir import ConstraintKind, Operator, PlanDraft, TaskIR


_SCHEMA_CACHE: Optional[Dict[str, Any]] = None


def load_output_schema() -> Dict[str, Any]:
    """Load the official evaluator output schema."""

    global _SCHEMA_CACHE
    if _SCHEMA_CACHE is None:
        schema_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))),
            "evaluation",
            "output_schema.json",
        )
        with open(schema_path, "r", encoding="utf-8") as handle:
            _SCHEMA_CACHE = json.load(handle)
    return dict(_SCHEMA_CACHE)


def evaluate_one(query: Any, plan: Any, lang: str = "en") -> Dict[str, Any]:
    """Run available official validators for one query/plan pair.

    The official wrappers are intentionally imported lazily because they load
    environment tables at import time. Any validator failure is summarized in
    the return value instead of being raised.
    """

    uid = _query_uid(query)
    query_eval = _query_for_eval(query, uid)
    summary: Dict[str, Any] = {
        "schema_ok": False,
        "commonsense_ok": None,
        "hard_logic_ok": None,
        "error_summary": [],
    }

    schema = None
    try:
        schema = load_output_schema()
        from chinatravel.evaluation.schema_constraint import validate_json

        summary["schema_ok"] = bool(validate_json(plan, schema))
        if not summary["schema_ok"]:
            summary["error_summary"].append("schema_validation_failed")
    except Exception as exc:
        summary["schema_ok"] = False
        summary["error_summary"].append(_error_item("schema", exc))

    try:
        from chinatravel.evaluation.commonsense_constraint import (
            evaluate_commonsense_constraints,
        )

        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            macro, micro, result_agg, pass_id = evaluate_commonsense_constraints(
                [uid],
                {uid: query_eval},
                {uid: plan},
                verbose=False,
                lang=lang,
            )
        summary["commonsense_ok"] = uid in set(pass_id)
        summary["commonsense_macro"] = float(macro)
        summary["commonsense_micro"] = float(micro)
        summary["commonsense_table"] = _df_row_summary(result_agg)
        if not summary["commonsense_ok"]:
            summary["error_summary"].append(
                {"commonsense_failed": _positive_columns(result_agg)}
            )
    except Exception as exc:
        summary["commonsense_ok"] = None
        summary["error_summary"].append(_error_item("commonsense", exc))

    hard_logic_py = query_eval.get("hard_logic_py")
    if hard_logic_py:
        try:
            from chinatravel.evaluation.hard_constraint import evaluate_hard_constraints_v2

            env_pass_id = [uid] if summary.get("commonsense_ok") is True else []
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                macro, micro, c_macro, c_micro, result_agg, pass_id = evaluate_hard_constraints_v2(
                    [uid],
                    {uid: query_eval},
                    {uid: plan},
                    env_pass_id=env_pass_id,
                    verbose=False,
                    lang=lang,
                )
            summary["hard_logic_ok"] = uid in set(pass_id)
            summary["hard_logic_macro"] = float(macro)
            summary["hard_logic_micro"] = float(micro)
            summary["hard_logic_conditional_macro"] = float(c_macro)
            summary["hard_logic_conditional_micro"] = float(c_micro)
            summary["hard_logic_table"] = _df_row_summary(result_agg)
            if not summary["hard_logic_ok"]:
                summary["error_summary"].append(
                    {"hard_logic_failed": _zero_logic_columns(result_agg)}
                )
        except Exception as exc:
            summary["hard_logic_ok"] = None
            summary["error_summary"].append(_error_item("hard_logic", exc))
    else:
        summary["hard_logic_ok"] = None

    return summary


def score_proxy(query: Any, plan: Mapping[str, Any]) -> Tuple[Any, ...]:
    """Return a lexicographic score tuple for comparing plan variants."""

    lang = "en" if _query_mapping(query).get("target_city") in _english_cities() else "zh"
    evaluation = evaluate_one(query, plan, lang=lang)
    avg_attractions_per_day = _avg_attractions_per_day(plan)
    avg_meals_per_day = _avg_meals_per_day(plan)
    dav = _capped_ratio(avg_attractions_per_day, 4.0)
    ddr = _capped_ratio(avg_meals_per_day, 3.0)
    att = _estimated_att(plan)
    att_score = _att_score(att)
    preference_total = _preference_quality(dav=dav, ddr=ddr, att_score=att_score)
    return (
        _bool_score(evaluation.get("schema_ok")),
        _bool_score(evaluation.get("commonsense_ok")),
        _bool_score(evaluation.get("hard_logic_ok")),
        preference_total,
        ddr,
        dav,
        att_score,
        min(3.0, avg_meals_per_day),
        min(4.0, avg_attractions_per_day),
        -att,
        -_plan_cost(plan),
    )


def total_cost(plan: PlanDraft) -> float:
    return sum(float(value) for value in plan.cost_breakdown.values() if value is not None)


def score_plan(plan: PlanDraft, task: TaskIR) -> Dict[str, Any]:
    """Return a transparent score summary for ranking draft plans."""

    cost = total_cost(plan)
    budget = _budget_total(task)
    budget_slack = None if budget is None else budget - cost
    hard_violations = []
    if budget_slack is not None and budget_slack < 0:
        hard_violations.append("budget_total")

    score = 0.0
    if budget_slack is not None:
        score += max(0.0, budget_slack)
    score -= 10000.0 * len(hard_violations)

    return {
        "score": score,
        "total_cost": cost,
        "budget_total": budget,
        "budget_slack": budget_slack,
        "hard_violations": hard_violations,
    }


def _budget_total(task: TaskIR) -> Optional[float]:
    for constraint in task.constraints:
        if (
            constraint.kind == ConstraintKind.BUDGET_TOTAL.value
            and constraint.operator == Operator.LEQ.value
        ):
            try:
                return float(constraint.value)
            except (TypeError, ValueError):
                return None
    return None


def _query_mapping(query: Any) -> Dict[str, Any]:
    return dict(query) if isinstance(query, Mapping) else {}


def _query_for_eval(query: Any, uid: str) -> Dict[str, Any]:
    mapping = _query_mapping(query)
    mapping.setdefault("uid", uid)
    hard_logic_py = mapping.get("hard_logic_py")
    if isinstance(hard_logic_py, str):
        try:
            parsed = ast.literal_eval(hard_logic_py)
        except Exception:
            parsed = [hard_logic_py]
        mapping["hard_logic_py"] = parsed if isinstance(parsed, list) else [parsed]
    return mapping


def _query_uid(query: Any) -> str:
    mapping = _query_mapping(query)
    for key in ("uid", "id", "query_id", "prob_idx"):
        if mapping.get(key):
            return str(mapping[key])
    return "or_bridge_eval"


def _error_item(stage: str, exc: Exception) -> Dict[str, str]:
    return {"stage": stage, "type": type(exc).__name__, "message": str(exc)}


def _df_row_summary(df: Any) -> Dict[str, Any]:
    try:
        if df is None or df.empty:
            return {}
        return {
            str(key): _json_scalar(value)
            for key, value in df.iloc[0].to_dict().items()
        }
    except Exception:
        return {}


def _positive_columns(df: Any) -> Iterable[str]:
    row = _df_row_summary(df)
    return [key for key, value in row.items() if key != "data_id" and _as_float(value, 0.0) > 0]


def _zero_logic_columns(df: Any) -> Iterable[str]:
    row = _df_row_summary(df)
    return [
        key
        for key, value in row.items()
        if key != "data_id" and key.startswith("logic_py_") and _as_float(value, 0.0) <= 0
    ]


def _json_scalar(value: Any) -> Any:
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


def _bool_score(value: Any) -> int:
    if value is None:
        return 0
    return 1 if bool(value) else 0


def _estimated_dav(plan: Mapping[str, Any]) -> float:
    """Official-style DAV proxy: attractions per day normalized by 4."""

    return _capped_ratio(_avg_attractions_per_day(plan), 4.0)


def _estimated_ddr(plan: Mapping[str, Any]) -> float:
    """Official-style DDR proxy: meal recommendations per day normalized by 3."""

    return _capped_ratio(_avg_meals_per_day(plan), 3.0)


def _avg_attractions_per_day(plan: Mapping[str, Any]) -> float:
    days = _day_count(plan)
    attraction_count = sum(1 for activity in _activities(plan) if activity.get("type") == "attraction")
    return attraction_count / float(days)


def _avg_meals_per_day(plan: Mapping[str, Any]) -> float:
    days = _day_count(plan)
    meal_count = sum(1 for activity in _activities(plan) if activity.get("type") in {"breakfast", "lunch", "dinner"})
    return meal_count / float(days)


def _capped_ratio(value: float, target: float) -> float:
    if target <= 0:
        return 0.0
    return max(0.0, min(1.0, float(value or 0.0) / float(target)))


def _preference_quality(dav: float, ddr: float, att_score: float) -> float:
    ddr_weight = _env_float("TPC_V2_SCORE_WEIGHT_DDR", 2.2)
    dav_weight = _env_float("TPC_V2_SCORE_WEIGHT_DAV", 1.25)
    att_weight = _env_float("TPC_V2_SCORE_WEIGHT_ATT", 1.0)
    return ddr_weight * float(ddr or 0.0) + dav_weight * float(dav or 0.0) + att_weight * float(att_score or 0.0)


def _estimated_att(plan: Mapping[str, Any]) -> float:
    """Official-style average inner-city transport time per routed activity."""

    total = 0.0
    count = 0
    for activity in _activities(plan):
        transports = [transport for transport in activity.get("transports", []) or [] if isinstance(transport, Mapping)]
        if not transports:
            continue
        count += 1
        for transport in transports:
            total += max(0.0, _minutes(transport.get("end_time")) - _minutes(transport.get("start_time")))
    return total / float(count) if count else -1.0


def _att_score(avg_transport_minutes: float) -> float:
    if avg_transport_minutes < 0:
        return 1.0
    score = (-1.0 / 105.0) * float(avg_transport_minutes or 0.0) + (8.0 / 7.0)
    return max(0.0, min(1.0, score))


def _plan_cost(plan: Mapping[str, Any]) -> float:
    total = 0.0
    for activity in _activities(plan):
        total += _as_float(activity.get("cost"), 0.0)
        for transport in activity.get("transports", []) or []:
            total += _as_float(transport.get("cost"), 0.0)
    return total


def _activities(plan: Mapping[str, Any]) -> Iterable[Mapping[str, Any]]:
    if not isinstance(plan, Mapping):
        return []
    result = []
    for day in plan.get("itinerary", []) or []:
        if not isinstance(day, Mapping):
            continue
        for activity in day.get("activities", []) or []:
            if isinstance(activity, Mapping):
                result.append(activity)
    return result


def _day_count(plan: Mapping[str, Any]) -> int:
    itinerary = plan.get("itinerary") if isinstance(plan, Mapping) else []
    return max(1, len(itinerary) if isinstance(itinerary, list) else 1)


def _minutes(value: Any) -> float:
    text = str(value or "")
    if ":" not in text:
        return 0.0
    try:
        hour, minute = text.split(":", 1)
        return int(hour) * 60 + int(minute)
    except Exception:
        return 0.0


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value in (None, ""):
        return float(default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _english_cities() -> set:
    return {
        "Shanghai",
        "Beijing",
        "Shenzhen",
        "Guangzhou",
        "Chongqing",
        "Chengdu",
        "Hangzhou",
        "Wuhan",
        "Nanjing",
        "Suzhou",
    }
