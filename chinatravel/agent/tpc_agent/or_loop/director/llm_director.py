"""High-level LLM director that merges deterministic and LLM intents."""

from typing import Any, Dict, List, Mapping, Sequence

from ..core.ir import Issue, IssueCategory, LoopState, RepairIntent, ScoreReport
from ..critique.llm_critic import LLMCritic


class LLMDirector:
    def __init__(self, backbone_llm: Any = None, enabled: bool = False):
        self.critic = LLMCritic(backbone_llm=backbone_llm, enabled=enabled)

    def generate(
        self,
        state: LoopState,
        score_report: ScoreReport,
        deterministic_intents: Sequence[RepairIntent],
    ) -> List[RepairIntent]:
        payload = {
            "natural_language_query": state.task.nature_language,
            "parsed_task": state.task.to_dict(),
            "best_candidate_summary": _candidate_summary(state.best_plan),
            "top_candidate_summaries": [_candidate_summary(candidate) for candidate in state.candidate_plans[:4]],
            "deterministic_score_report": score_report.to_dict(),
            "failure_packet": _failure_packet(state, score_report),
            "candidate_pool_summary": _candidate_pool_summary(state),
        }
        report = self.critic.critique(payload)
        state.metadata.setdefault("llm_supervision_reports", []).append(_compact_report(report))
        _apply_tool_gap_report(state, score_report, report)
        llm_intents = [RepairIntent.from_dict(item) for item in report.get("intents", []) or [] if isinstance(item, Mapping)]
        merged = list(deterministic_intents)
        low_priority = [intent for intent in merged if int(intent.priority or 3) > 1]
        high_priority = [intent for intent in merged if int(intent.priority or 3) <= 1]
        merged = high_priority + _dedupe(llm_intents + low_priority)
        return _dedupe(merged)[:10]


def _dedupe(intents: Sequence[RepairIntent]) -> List[RepairIntent]:
    seen = set()
    result = []
    for intent in intents:
        key = (intent.action, intent.target_type, intent.target_name, intent.tool_hint)
        if key in seen:
            continue
        seen.add(key)
        result.append(intent)
    return result


def _failure_packet(state: LoopState, score_report: ScoreReport) -> Dict[str, Any]:
    plan = state.best_plan.plan_json if state.best_plan else {}
    return {
        "uid": state.task.uid,
        "evaluation": score_report.evaluation,
        "failed_hard_logic": _failed_hard_logic(state.task.raw_query, score_report.evaluation),
        "score_dimensions": score_report.dimensions,
        "failure_vector": score_report.failure_vector.to_dict() if score_report.failure_vector else {},
        "issues": [issue.to_dict() for issue in list(score_report.issues or [])[:8]],
        "timeline": _timeline(plan),
        "transport_cost_breakdown": _transport_cost_breakdown(plan),
        "recent_tool_calls": _recent_tool_calls(state),
        "rejected_candidates": _rejected_candidates(state),
    }


def _failed_hard_logic(query: Mapping[str, Any], evaluation: Mapping[str, Any]) -> List[Dict[str, Any]]:
    hard_logic = query.get("hard_logic_py") if isinstance(query, Mapping) else None
    if not hard_logic:
        return []
    if isinstance(hard_logic, str):
        hard_logic = [hard_logic]
    failed = []
    table = dict((evaluation or {}).get("hard_logic_table") or {})
    for key, value in table.items():
        if not str(key).startswith("logic_py_"):
            continue
        try:
            index = int(str(key).rsplit("_", 1)[-1])
            is_failed = int(float(value)) <= 0
        except (TypeError, ValueError):
            continue
        if is_failed and 0 <= index < len(hard_logic):
            failed.append({"index": index, "code": str(hard_logic[index])[:1200]})
    return failed


def _timeline(plan: Mapping[str, Any]) -> List[Dict[str, Any]]:
    days = []
    for day in list((plan or {}).get("itinerary") or [])[:6]:
        if not isinstance(day, Mapping):
            continue
        activities = []
        for activity in list(day.get("activities") or [])[:12]:
            if not isinstance(activity, Mapping):
                continue
            transports = [segment for segment in activity.get("transports") or [] if isinstance(segment, Mapping)]
            activities.append(
                {
                    "type": activity.get("type"),
                    "position": activity.get("position") or activity.get("end"),
                    "start_time": activity.get("start_time"),
                    "end_time": activity.get("end_time"),
                    "cost": activity.get("cost"),
                    "incoming_end": transports[-1].get("end_time") if transports else None,
                    "incoming_modes": [segment.get("mode") or segment.get("type") for segment in transports],
                }
            )
        days.append({"day": day.get("day"), "activities": activities})
    return days


def _transport_cost_breakdown(plan: Mapping[str, Any]) -> Dict[str, Any]:
    by_mode: Dict[str, float] = {}
    expensive = []
    for day in (plan or {}).get("itinerary") or []:
        if not isinstance(day, Mapping):
            continue
        for activity in day.get("activities") or []:
            if not isinstance(activity, Mapping):
                continue
            target = activity.get("position") or activity.get("end")
            for segment in activity.get("transports") or []:
                if not isinstance(segment, Mapping):
                    continue
                mode = str(segment.get("mode") or segment.get("type") or "unknown")
                cost = _float(segment.get("cost", segment.get("price", 0.0)))
                by_mode[mode] = by_mode.get(mode, 0.0) + cost
                if cost >= 100:
                    expensive.append(
                        {
                            "day": day.get("day"),
                            "target": target,
                            "mode": mode,
                            "start": segment.get("start"),
                            "end": segment.get("end"),
                            "start_time": segment.get("start_time"),
                            "end_time": segment.get("end_time"),
                            "cost": round(cost, 2),
                            "distance": segment.get("distance"),
                        }
                    )
    return {
        "by_mode": {mode: round(cost, 2) for mode, cost in by_mode.items()},
        "total": round(sum(by_mode.values()), 2),
        "expensive_segments": sorted(expensive, key=lambda item: item["cost"], reverse=True)[:8],
    }


def _recent_tool_calls(state: LoopState) -> List[Dict[str, Any]]:
    result = []
    for item in list(state.tool_results or [])[-8:]:
        result.append(
            {
                "tool": item.tool_name,
                "status": item.status,
                "error": item.error,
                "candidate_count": len(item.candidates or []),
                "changes": list(item.changes or [])[:6],
                "logs": _small_dict(item.logs),
            }
        )
    return result


def _rejected_candidates(state: LoopState) -> List[Dict[str, Any]]:
    result = []
    for candidate in list(state.rejected_candidates or [])[-6:]:
        score = candidate.score
        result.append(
            {
                "label": candidate.label,
                "source": candidate.source,
                "score_tuple": list(score.score_tuple or []) if score else [],
                "issues": [issue.code for issue in list(score.issues or [])[:5]] if score else [],
            }
        )
    return result


def _candidate_summary(candidate) -> Dict[str, Any]:
    if candidate is None:
        return {}
    score = candidate.score
    return {
        "label": candidate.label,
        "source": candidate.source,
        "score_tuple": list(score.score_tuple or []) if score else [],
        "dimensions": dict(score.dimensions or {}) if score else {},
        "issues": [issue.to_dict() for issue in list(score.issues or [])[:5]] if score else [],
        "timeline": _timeline(candidate.plan_json),
    }


def _apply_tool_gap_report(state: LoopState, score_report: ScoreReport, report: Mapping[str, Any]) -> None:
    tool_gap = dict(report.get("tool_gap") or {})
    if not tool_gap or not tool_gap.get("needed"):
        return
    issue = Issue(
        IssueCategory.SOLVER.value,
        "llm_tool_gap",
        str(tool_gap.get("reason") or tool_gap.get("missing_capability") or "LLM supervisor reported a missing repair capability."),
        severity=1,
        source="llm_supervisor",
        entity_type="global",
        suggested_actions=[],
        metadata=tool_gap,
    )
    score_report.issues.append(issue)
    if score_report.failure_vector:
        score_report.failure_vector.issues.append(issue)
        score_report.failure_vector.metadata["solver_failures"] = int(score_report.failure_vector.metadata.get("solver_failures") or 0) + 1
    state.issues.append(issue)


def _compact_report(report: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "status": report.get("status"),
        "summary": report.get("summary"),
        "diagnosis": report.get("diagnosis"),
        "root_cause": report.get("root_cause"),
        "tool_gap": report.get("tool_gap"),
        "intent_count": len(report.get("intents") or []),
        "warnings": list(report.get("warnings") or []),
    }


def _small_dict(value: Mapping[str, Any], max_items: int = 8) -> Dict[str, Any]:
    result = {}
    for index, (key, item) in enumerate(dict(value or {}).items()):
        if index >= max_items:
            break
        text = str(item)
        result[str(key)] = text[:300] if len(text) > 300 else item
    return result


def _float(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _candidate_pool_summary(state: LoopState) -> dict:
    pool = state.candidate_pool
    return {
        "counts": pool.counts(),
        "metadata": pool.metadata,
        "hotels": _names(pool.hotels),
        "attractions": _names(pool.attractions),
        "restaurants": _names(pool.restaurants),
        "intercity": _names(pool.intercity),
    }


def _names(records) -> List[dict]:
    result = []
    for record in list(records or [])[:80]:
        name = ""
        for key in ("name", "position", "hotelname_en", "restaurant_name", "attraction_name", "id", "TrainID", "FlightID"):
            if record.get(key):
                name = str(record[key])
                break
        if name:
            result.append({"name": name})
    return result


__all__ = ["LLMDirector"]
