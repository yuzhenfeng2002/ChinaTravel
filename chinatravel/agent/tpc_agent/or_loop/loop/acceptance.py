"""Candidate acceptance helpers for V2 loop."""

from typing import Optional

from ..core.ir import CandidatePlan
from ..scoring.score_tuple import as_tuple


def should_accept(current: Optional[CandidatePlan], candidate: CandidatePlan) -> bool:
    if not _non_empty(candidate):
        return False
    if current is None:
        return True
    if candidate.score is None:
        return False
    if current.score is None:
        return True
    current_hard_pass = _hard_pass(current.score)
    candidate_hard_pass = _hard_pass(candidate.score)
    if current_hard_pass and not candidate_hard_pass:
        return False
    if candidate_hard_pass and not current_hard_pass:
        return True
    return as_tuple(candidate.score) > as_tuple(current.score)


def _non_empty(candidate: Optional[CandidatePlan]) -> bool:
    if candidate is None or not isinstance(candidate.plan_json, dict):
        return False
    itinerary = candidate.plan_json.get("itinerary")
    return isinstance(itinerary, list) and any(day.get("activities") for day in itinerary if isinstance(day, dict))


def _hard_pass(score) -> bool:
    evaluation = dict(getattr(score, "evaluation", None) or {})
    official_available = bool(evaluation.get("official_available"))
    if (
        official_available
        and not (
            evaluation.get("schema_ok") is True
            and evaluation.get("commonsense_ok") is True
            and evaluation.get("hard_logic_ok") is True
        )
    ):
        return False
    dimensions = dict(getattr(score, "dimensions", None) or {})
    if dimensions.get("schema_ok", 0.0) < 1.0:
        return False
    if dimensions.get("commonsense_ok", 0.0) < 1.0:
        return False
    if dimensions.get("hard_logic_ok", 0.0) < 1.0:
        return False
    vector = getattr(score, "failure_vector", None)
    if vector and (vector.total_failures() or vector.solver_failures or vector.llm_failures):
        return False
    if any(int(getattr(issue, "severity", 3) or 3) <= 2 for issue in getattr(score, "issues", None) or []):
        return False
    return True


__all__ = ["should_accept"]
