"""FailureVector derivation helpers."""

from typing import Any, Mapping, Optional

from ..core.ir import FailureVector, Issue, IssueCategory


def failure_vector_from_evaluation(evaluation: Optional[Mapping[str, Any]]) -> FailureVector:
    evaluation = dict(evaluation or {})
    issues = []
    vector = FailureVector()

    if evaluation.get("schema_ok") is False:
        vector.schema_failures = 1
        issues.append(
            Issue(
                IssueCategory.SCHEMA.value,
                "schema_failed",
                "Schema validation failed.",
                severity=1,
                source="official_evaluator",
                suggested_actions=["final_repair"],
            )
        )
    if evaluation.get("commonsense_ok") is False:
        vector.commonsense_failures = 1
        failed_commonsense = _failed_commonsense_columns(evaluation)
        if any("Accommodation" in column for column in failed_commonsense):
            vector.accommodation_failures = 1
        if any("Chronological Order" in column for column in failed_commonsense):
            vector.chronological_violations = 1
        if any("Inner-City Transport" in column or "Transport information across positions" in column for column in failed_commonsense):
            vector.invalid_transport_edges = 1
        if any("closed time" in column or "Meal Times" in column for column in failed_commonsense):
            vector.time_window_failures = 1
        issues.append(
            Issue(
                IssueCategory.COMMONSENSE.value,
                "commonsense_failed",
                "Commonsense validation failed.",
                severity=1,
                source="official_evaluator",
                suggested_actions=["repair_transport_chain", "enforce_time_window", "final_repair"],
            )
        )
        if any("Accommodation" in column for column in failed_commonsense):
            issues.append(
                Issue(
                    IssueCategory.ENTITY.value,
                    "official_accommodation_mismatch",
                    "Official evaluator reported invalid accommodation facts.",
                    severity=1,
                    source="official_evaluator",
                    suggested_actions=["final_repair", "replace_hotel_for_requirement"],
                    entity_type="hotel",
                    metadata={"commonsense_columns": failed_commonsense},
                )
            )
        if any("Chronological Order" in column for column in failed_commonsense):
            issues.append(
                Issue(
                    IssueCategory.TIME_WINDOW.value,
                    "official_chronology_failed",
                    "Official evaluator reported a chronological-order failure.",
                    severity=1,
                    source="official_evaluator",
                    suggested_actions=["repair_transport_chain", "final_repair"],
                    metadata={"commonsense_columns": failed_commonsense},
                )
            )
    if evaluation.get("hard_logic_ok") is False:
        vector.hard_logic_failures = 1
        issues.append(
            Issue(
                IssueCategory.HARD_LOGIC.value,
                "hard_logic_failed",
                "Hard-logic validation failed.",
                severity=1,
                source="official_evaluator",
                suggested_actions=["use_milp_for_global_reselection"],
            )
        )

    vector.issues = issues
    vector.metadata["evaluation_summary"] = {
        "schema_ok": evaluation.get("schema_ok"),
        "commonsense_ok": evaluation.get("commonsense_ok"),
        "hard_logic_ok": evaluation.get("hard_logic_ok"),
    }
    return vector


def _failed_commonsense_columns(evaluation: Mapping[str, Any]) -> list:
    table = dict((evaluation or {}).get("commonsense_table") or {})
    failed = []
    for column, value in table.items():
        if column == "data_id":
            continue
        try:
            if int(float(value)) > 0:
                failed.append(str(column))
        except (TypeError, ValueError):
            continue
    if failed:
        return failed
    for item in (evaluation or {}).get("error_summary") or []:
        if isinstance(item, Mapping):
            failed.extend(str(value) for value in item.get("commonsense_failed") or [])
    return failed


def merge_failure_vectors(*vectors: FailureVector) -> FailureVector:
    merged = FailureVector()
    for vector in vectors:
        if vector is None:
            continue
        for field_name in (
            "schema_failures",
            "commonsense_failures",
            "hard_logic_failures",
            "invalid_transport_edges",
            "missing_transport_routes",
            "closed_attractions",
            "repeated_attractions",
            "chronological_violations",
            "meal_time_violations",
            "intercity_fidelity_failures",
            "accommodation_failures",
            "wrong_cost_count",
            "missing_required_attractions",
            "missing_required_restaurants",
            "missing_required_hotels",
            "forbidden_attractions_used",
            "forbidden_restaurants_used",
            "forbidden_hotels_used",
            "attraction_type_failures",
            "restaurant_type_failures",
            "hotel_feature_failures",
            "time_window_failures",
            "innercity_mode_failures",
            "intercity_mode_failures",
            "candidate_missing_count",
        ):
            setattr(merged, field_name, getattr(merged, field_name) + getattr(vector, field_name))
        for field_name in (
            "total_budget_excess",
            "intercity_budget_excess",
            "innercity_budget_excess",
            "hotel_budget_excess",
            "restaurant_budget_excess",
            "attraction_budget_excess",
            "total_cost",
        ):
            setattr(merged, field_name, getattr(merged, field_name) + getattr(vector, field_name))
        merged.issues.extend(vector.issues)
    return merged


__all__ = ["FailureVector", "failure_vector_from_evaluation", "merge_failure_vectors"]
