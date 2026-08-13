"""Lexicographic score tuple helpers."""

from typing import Any, Iterable, List, Mapping, Tuple

from ..core.ir import ScoreDimension, ScoreReport


DEFAULT_SCORE_ORDER = [
    ScoreDimension.SCHEMA_OK.value,
    ScoreDimension.HARD_LOGIC_OK.value,
    ScoreDimension.COMMONSENSE_OK.value,
    "neg_hard_failure_count",
    "neg_critical_issue_count",
    "neg_budget_excess",
    ScoreDimension.DDR_CAPPED.value,
    ScoreDimension.DAV_CAPPED.value,
    "att_score",
    "preference_total",
    "neg_att",
    "neg_total_cost",
]


def build_score_tuple(dimensions: Mapping[str, Any], order: Iterable[str] = DEFAULT_SCORE_ORDER) -> List[Any]:
    return [dimensions.get(name, 0) for name in order]


def compare_score(left: ScoreReport, right: ScoreReport) -> int:
    left_tuple = tuple(left.score_tuple or build_score_tuple(left.dimensions))
    right_tuple = tuple(right.score_tuple or build_score_tuple(right.dimensions))
    return (left_tuple > right_tuple) - (left_tuple < right_tuple)


def as_tuple(report: ScoreReport) -> Tuple[Any, ...]:
    return tuple(report.score_tuple or build_score_tuple(report.dimensions))


__all__ = ["DEFAULT_SCORE_ORDER", "as_tuple", "build_score_tuple", "compare_score"]
