"""Sanitizers for LLM critic responses."""

import json
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set

from ..core.ir import ACTION_NAMES, RepairIntent


VALID_TARGET_TYPES = {"attraction", "restaurant", "hotel", "intercity", "innercity", "budget", "time", "candidate_pool", "global", "unknown", None}
VALID_TOOL_HINTS = {
    "expand_candidates",
    "replace_entity",
    "add_activity",
    "remove_activity",
    "add_remove_activity",
    "transport_repair",
    "time_window_repair",
    "budget_repair",
    "local_search",
    "milp",
    "milp_optimize",
    "final_repair",
    "none",
    "",
}
ENTITY_TARGET_TYPES = {"attraction", "restaurant", "hotel"}


def parse_json_object(value: Any) -> Dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    text = str(value or "").strip()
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


def sanitize_text(value: Any, max_chars: int = 4000) -> str:
    text = str(value or "").strip()
    return text[: max(0, int(max_chars))]


def sanitize_intents(
    payload: Mapping[str, Any],
    allowed_names: Optional[Set[str]] = None,
    max_intents: int = 4,
) -> List[RepairIntent]:
    allowed_names = allowed_names or set()
    result: List[RepairIntent] = []
    raw_intents = list(payload.get("repair_intents") or []) + list(payload.get("intents") or [])
    for item in raw_intents:
        if not isinstance(item, Mapping):
            continue
        action = str(item.get("action") or "")
        if action not in ACTION_NAMES:
            continue
        target_type = item.get("target_type") if item.get("target_type") in VALID_TARGET_TYPES else "unknown"
        target_name = item.get("target_name")
        if target_name and allowed_names and _norm(target_name) not in allowed_names:
            continue
        tool_hint = str(item.get("tool_hint") or "none")
        if tool_hint not in VALID_TOOL_HINTS:
            tool_hint = "none"
        candidate_filter = dict(item.get("candidate_filter") or {})
        constraint_delta = dict(item.get("constraint_delta") or {})
        if target_type in ENTITY_TARGET_TYPES:
            candidate_filter.setdefault("domain", target_type)
            if target_name:
                candidate_filter.setdefault("required_name", target_name)
                if tool_hint == "milp":
                    key = {"attraction": "attraction", "restaurant": "restaurant", "hotel": "hotel"}[target_type]
                    force_names = constraint_delta.get("force_names")
                    if not isinstance(force_names, dict):
                        force_names = {}
                        constraint_delta["force_names"] = force_names
                    force_names.setdefault(key, [target_name])
        if action == "expand_candidates" and target_type in ENTITY_TARGET_TYPES:
            candidate_filter.setdefault("domain", target_type)
        if action in {"force_required_attraction", "force_required_restaurant", "replace_hotel_for_requirement"} and not target_name:
            continue
        result.append(
            RepairIntent(
                action=action,
                target_type=target_type,
                target_name=target_name,
                day=_int_or_none(item.get("day")),
                slot=item.get("slot"),
                candidate_filter=candidate_filter,
                local_edit=dict(item.get("local_edit") or {}),
                constraint_delta=constraint_delta,
                tool_hint=tool_hint,
                reason=sanitize_text(item.get("reason"), 800),
                priority=max(1, min(5, int(item.get("priority") or 3))),
                confidence=max(0.0, min(1.0, _float(item.get("confidence"), 0.0))),
                source="llm_critic",
                metadata={"raw": dict(item)},
            )
        )
        if len(result) >= max_intents:
            break
    return result


def collect_allowed_names(*sections: Any) -> Set[str]:
    names = set()
    for section in sections:
        _collect_names(section, names)
    return {_norm(name) for name in names if _norm(name)}


def _collect_names(value: Any, names: Set[str]) -> None:
    if isinstance(value, Mapping):
        for key in ("name", "position", "target_name", "matched_name", "requested_name", "poi", "target", "value"):
            if value.get(key):
                _collect_names(value[key], names)
        for item in value.values():
            _collect_names(item, names)
    elif isinstance(value, list):
        for item in value:
            _collect_names(item, names)
    elif isinstance(value, str):
        for span in _entity_spans(value):
            names.add(span)


def _norm(value: Any) -> str:
    return "".join(ch for ch in str(value or "").casefold() if ch.isalnum())


def _entity_spans(text: str) -> List[str]:
    result: List[str] = []
    value = str(text or "")
    quoted = re.findall(r"['\"]([^'\"]{2,120})['\"]", value)
    result.extend(quoted)
    phrase_patterns = (
        r"(?:visit|try|stay at|dine at|leave|arrive at)\s+([^.;\n]{2,120})",
        r"(?:restaurant|hotel|attraction)\s*[:：]\s*([^.;\n]{2,120})",
    )
    for pattern in phrase_patterns:
        for match in re.finditer(pattern, value, flags=re.IGNORECASE):
            result.extend(_split_entity_phrase(match.group(1)))
    for match in re.finditer(r"\b([A-Z][A-Za-z0-9'&·-]*(?:\s+[A-Z][A-Za-z0-9'&·()/-]*){0,8})\b", value):
        span = match.group(1).strip(" .,:;")
        if len(span) >= 3:
            result.append(span)
    return [_clean_span(item) for item in result if _clean_span(item)]


def _split_entity_phrase(text: str) -> List[str]:
    text = re.split(r"\s+(?:between|no earlier than|no later than|by|with|for)\b", str(text), maxsplit=1, flags=re.IGNORECASE)[0]
    parts = re.split(r"\s*,\s*|\s+and\s+|\s+or\s+", text)
    return [part for part in parts if part.strip()]


def _clean_span(value: str) -> str:
    text = re.sub(r"^\s*(?:the|a|an|one of the following|following)\s+", "", str(value), flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip(" .,:;-")
    if text.casefold() in {"want", "wish", "hope", "prefer", "requirements", "we", "i"}:
        return ""
    return text


def _int_or_none(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


__all__ = ["collect_allowed_names", "parse_json_object", "sanitize_intents", "sanitize_text"]
