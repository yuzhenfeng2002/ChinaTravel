"""LLM parser audit for comparing raw query text with TaskIR constraints."""

import copy
import json
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ..core.ir import ConstraintIR, OrGroupIR, TaskIR


ALLOWED_KINDS = {
    "unknown",
    "budget_total",
    "budget_intercity",
    "budget_hotel",
    "budget_restaurant",
    "budget_attraction",
    "innercity_budget",
    "attraction_name",
    "attraction_type",
    "restaurant_name",
    "restaurant_cuisine",
    "hotel_name",
    "hotel_feature",
    "hotel_near_poi",
    "room_type",
    "room_count",
    "visit_time_window",
    "visit_duration",
    "innercity_mode",
    "intercity_mode",
    "if_distance_gt_mode",
}
ALLOWED_OPERATORS = {"require_any", "require_all", "forbid_any", "leq", "eq", "prefer", "unknown"}
ENTITY_NAME_KINDS = {"attraction_name", "restaurant_name", "hotel_name"}


def audit_and_apply(
    query: Mapping[str, Any],
    task: TaskIR,
    backbone_llm: Any = None,
    enabled: bool = False,
    merge_confidence: float = 0.82,
    block_confidence: float = 0.55,
) -> Tuple[TaskIR, Dict[str, Any]]:
    report = audit_parser(query, task, backbone_llm=backbone_llm, enabled=enabled)
    if not report.get("called"):
        task.metadata = {**dict(task.metadata or {}), "llm_parser_audit": report}
        return task, report

    applied: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    for item in list(report.get("missing_constraints") or []):
        constraint, reason = _constraint_from_audit_item(item, query)
        confidence = _float(item.get("confidence"), 0.0)
        if constraint is not None and confidence >= merge_confidence:
            appended, target = _append_constraint_to_task(task, constraint)
            if appended:
                applied_item = constraint.to_dict()
                applied_item["merge_target"] = target
                applied.append(applied_item)
            continue
        rejected.append({"item": dict(item), "reason": reason or "below_merge_confidence"})

    uncertain_missing = [
        dict(item)
        for item in list(report.get("missing_constraints") or [])
        if block_confidence <= _float(item.get("confidence"), 0.0) < merge_confidence
    ]
    high_suspect = [
        dict(item)
        for item in list(report.get("suspect_constraints") or [])
        if _float(item.get("confidence"), 0.0) >= block_confidence
        and str(item.get("severity") or "medium").casefold() in {"high", "critical", "blocker", "medium"}
    ]
    tool_gap = dict(report.get("tool_gap") or {})
    blocking = bool(uncertain_missing or high_suspect or tool_gap.get("needed"))
    report.update(
        {
            "applied_missing_constraints": applied,
            "rejected_missing_constraints": rejected,
            "uncertain_missing_constraints": uncertain_missing,
            "blocking_suspect_constraints": high_suspect,
            "blocking_uncertainty": blocking,
            "merge_confidence": float(merge_confidence),
            "block_confidence": float(block_confidence),
        }
    )
    task.metadata = {**dict(task.metadata or {}), "llm_parser_audit": report}
    return task, report


def audit_parser(
    query: Mapping[str, Any],
    task: TaskIR,
    backbone_llm: Any = None,
    enabled: bool = False,
) -> Dict[str, Any]:
    if not enabled:
        return {"enabled": False, "called": False, "status": "skipped", "reason": "disabled"}
    if backbone_llm is None or _is_dummy_llm(backbone_llm):
        return {"enabled": True, "called": False, "status": "skipped", "reason": "no_usable_llm"}
    messages = build_messages(query, task)
    try:
        response = backbone_llm(messages, one_line=False, json_mode=True)
        parsed = _json_object(response)
        return _sanitize_report(parsed, response=response, called=True)
    except Exception as exc:
        return {
            "enabled": True,
            "called": True,
            "status": "warning",
            "reason": "llm_parser_audit_error",
            "error": "{}: {}".format(type(exc).__name__, exc),
            "missing_constraints": [],
            "suspect_constraints": [],
            "tool_gap": {},
        }


def build_messages(query: Mapping[str, Any], task: TaskIR) -> List[Dict[str, str]]:
    raw_text = _query_text(query, task)
    payload = {
        "task": "Audit parser output. Return JSON only. Do not create an itinerary.",
        "rules": [
            "Compare the raw query against parsed_task.",
            "Report only constraints explicitly supported by raw_query_text.",
            "Do not invent POIs, restaurants, hotels, prices, or transportation IDs.",
            "If a missing entity/name constraint is reported, its value must be an exact substring of raw_query_text.",
            "If a missing constraint belongs to an existing parsed OR branch, make raw_text the smallest exact substring inside that branch.",
            "Free attractions means budget_attraction <= 0 CNY, not attraction_type=free.",
            "Sightseeing/ticket budget maps to budget_attraction; intra-city/city transportation/getting around city maps to innercity_budget.",
            "Use confidence in [0,1]. High-confidence missing constraints may be merged automatically.",
            "Use suspect_constraints for parsed constraints that appear wrong, too broad, or unsupported.",
            "Use tool_gap only when a real deterministic parser/scorer/tool capability is missing.",
        ],
        "allowed_constraint_kinds": sorted(ALLOWED_KINDS),
        "allowed_operators": sorted(ALLOWED_OPERATORS),
        "raw_query": {
            "uid": query.get("uid") or query.get("id") or query.get("query_id"),
            "people_number": query.get("people_number"),
            "days": query.get("days"),
            "start_city": query.get("start_city"),
            "target_city": query.get("target_city"),
            "raw_query_text": raw_text,
        },
        "parsed_task": task.to_dict(),
        "output_schema": {
            "status": "ok|warning",
            "summary": "short text",
            "missing_constraints": [
                {
                    "kind": "allowed kind",
                    "operator": "allowed operator",
                    "value": "array/object/string/number",
                    "unit": "string or null",
                    "scope": "string or null",
                    "day": "integer or null",
                    "raw_text": "exact supporting query substring",
                    "reason": "why parser missed it",
                    "confidence": 0.0,
                }
            ],
            "suspect_constraints": [
                {
                    "constraint_key": "kind/operator/value",
                    "reason": "why it may be wrong or incomplete",
                    "severity": "low|medium|high",
                    "confidence": 0.0,
                }
            ],
            "tool_gap": {
                "needed": False,
                "reason": "string",
                "missing_capability": "string",
                "suggested_tool_name": "string or null",
            },
        },
    }
    return [
        {
            "role": "system",
            "content": (
                "You are a conservative parser auditor for ChinaTravel. "
                "Your job is to find parser omissions or suspicious parsed constraints. "
                "Return strict JSON. Do not solve the trip."
            ),
        },
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def _sanitize_report(payload: Mapping[str, Any], response: Any = None, called: bool = True) -> Dict[str, Any]:
    missing = [
        _small_constraint_item(item)
        for item in list(payload.get("missing_constraints") or [])
        if isinstance(item, Mapping)
    ]
    suspect = [
        {
            "constraint_key": str(item.get("constraint_key") or "")[:240],
            "reason": str(item.get("reason") or "")[:500],
            "severity": str(item.get("severity") or "medium")[:40],
            "confidence": max(0.0, min(1.0, _float(item.get("confidence"), 0.0))),
        }
        for item in list(payload.get("suspect_constraints") or [])
        if isinstance(item, Mapping)
    ]
    tool_gap = dict(payload.get("tool_gap") or {})
    if tool_gap:
        tool_gap = {
            "needed": bool(tool_gap.get("needed")),
            "reason": str(tool_gap.get("reason") or "")[:500],
            "missing_capability": str(tool_gap.get("missing_capability") or "")[:500],
            "suggested_tool_name": str(tool_gap.get("suggested_tool_name") or "")[:120] or None,
        }
    return {
        "enabled": True,
        "called": bool(called),
        "status": str(payload.get("status") or "ok")[:40],
        "summary": str(payload.get("summary") or "")[:800],
        "missing_constraints": [item for item in missing if item],
        "suspect_constraints": suspect,
        "tool_gap": tool_gap,
        "raw_response": response,
    }


def _small_constraint_item(item: Mapping[str, Any]) -> Dict[str, Any]:
    kind = str(item.get("kind") or "unknown")
    operator = str(item.get("operator") or "unknown")
    if kind not in ALLOWED_KINDS:
        kind = "unknown"
    if operator not in ALLOWED_OPERATORS:
        operator = "unknown"
    return {
        "kind": kind,
        "operator": operator,
        "value": copy.deepcopy(item.get("value", item.get("values"))),
        "unit": item.get("unit"),
        "scope": item.get("scope"),
        "day": _int_or_none(item.get("day")),
        "raw_text": str(item.get("raw_text") or item.get("text") or "")[:800],
        "reason": str(item.get("reason") or "")[:500],
        "confidence": max(0.0, min(1.0, _float(item.get("confidence"), 0.0))),
    }


def _constraint_from_audit_item(item: Mapping[str, Any], query: Mapping[str, Any]) -> Tuple[Optional[ConstraintIR], str]:
    kind = str(item.get("kind") or "unknown")
    operator = str(item.get("operator") or "unknown")
    value = copy.deepcopy(item.get("value"))
    raw_text = str(item.get("raw_text") or "").strip()
    if kind not in ALLOWED_KINDS:
        return None, "invalid_kind"
    if operator not in ALLOWED_OPERATORS:
        return None, "invalid_operator"
    if kind == "unknown" or operator == "unknown":
        return None, "unknown_kind_or_operator"
    query_text = _query_text(query, None)
    if raw_text and _norm(raw_text) not in _norm(query_text):
        return None, "supporting_text_not_in_query"
    if kind in ENTITY_NAME_KINDS:
        values = [str(item).strip() for item in _as_list(value) if str(item).strip()]
        if not values:
            return None, "missing_name_value"
        for name in values:
            if _norm(name) not in _norm(query_text):
                return None, "entity_name_not_in_query"
    return (
        ConstraintIR(
            kind=kind,
            operator=operator,
            value=value,
            unit=item.get("unit"),
            scope=item.get("scope"),
            text=raw_text,
            raw_text=raw_text,
            source="llm_parser_auditor",
            confidence=_float(item.get("confidence"), 0.0),
            day=_int_or_none(item.get("day")),
            metadata={"llm_parser_audit": True, "reason": str(item.get("reason") or "")[:500]},
        ),
        "",
    )


def _append_constraint_to_task(task: TaskIR, incoming: ConstraintIR) -> Tuple[bool, str]:
    group = _matching_or_group(task, incoming)
    if group is not None:
        incoming.metadata = {
            **dict(incoming.metadata or {}),
            "or_group_id": group.id or "",
            "llm_parser_audit_or_group": True,
        }
        return _append_unique_constraint(group.constraints, incoming), "or_group:{}".format(group.id or "")
    return _append_unique_constraint(task.constraints, incoming), "global"


def _matching_or_group(task: TaskIR, incoming: ConstraintIR) -> Optional[OrGroupIR]:
    groups = list(getattr(task, "or_groups", []) or [])
    if not groups:
        return None
    raw = _norm(incoming.raw_text or incoming.text)
    if not raw:
        return None
    matches: List[OrGroupIR] = []
    for group in groups:
        text = _norm("{} {}".format(group.raw_text or "", group.text or ""))
        if not text:
            continue
        if raw and (raw in text or text in raw):
            matches.append(group)
    return matches[0] if len(matches) == 1 else None


def _append_unique_constraint(constraints: List[ConstraintIR], incoming: ConstraintIR) -> bool:
    key = _constraint_key(incoming)
    if any(_constraint_key(item) == key for item in constraints or []):
        return False
    constraints.append(incoming)
    return True


def _constraint_key(constraint: ConstraintIR) -> Tuple[str, str, str, str]:
    return (
        str(constraint.kind or ""),
        str(constraint.operator or ""),
        _normal_value(constraint.value),
        str(constraint.scope or ""),
    )


def _normal_value(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=True, default=str)
    except TypeError:
        return str(value)


def _query_text(query: Mapping[str, Any], task: Optional[TaskIR]) -> str:
    if isinstance(query, Mapping):
        for key in ("nature_language", "natural_language", "query", "text", "prompt"):
            if query.get(key):
                return str(query.get(key) or "")
    return str(getattr(task, "nature_language", "") or "")


def _json_object(response: Any) -> Dict[str, Any]:
    if isinstance(response, Mapping):
        return dict(response)
    text = str(response or "").strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except Exception:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            return {}
        try:
            return json.loads(match.group(0))
        except Exception:
            return {}


def _is_dummy_llm(backbone_llm: Any) -> bool:
    name = str(getattr(backbone_llm, "name", "") or "")
    class_name = str(getattr(getattr(backbone_llm, "__class__", None), "__name__", "") or "")
    return name in {"EmptyLLM", "TPCLLM"} or class_name in {"EmptyLLM", "TPCLLM"}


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


def _norm(value: Any) -> str:
    return "".join(ch for ch in str(value or "").casefold() if ch.isalnum())


def _float(value: Any, default: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed == parsed else default


def _int_or_none(value: Any) -> Optional[int]:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


__all__ = ["audit_and_apply", "audit_parser", "build_messages"]
