"""Optional LLM-assisted constraint extraction for the OR bridge.

This module is deliberately dependency-light: it never imports a model SDK, and
it only calls a user-supplied ``backbone_llm`` callable when ``parser.py`` asks
for help with uncovered natural-language constraints.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .ir import ALL_CONSTRAINT_KINDS, ALL_OPERATORS, ConstraintIR, ConstraintKind, Operator, OrGroupIR
from .utils import clean_text


SOURCE_LLM = "nature_language_regex"
SOURCE_LLM_DETAIL = "nature_language_llm"
ALLOWED_KINDS = set(ALL_CONSTRAINT_KINDS)
ALLOWED_OPERATORS = set(ALL_OPERATORS)
_BUDGET_KINDS = {
    ConstraintKind.BUDGET_TOTAL.value,
    ConstraintKind.BUDGET_INTERCITY.value,
    ConstraintKind.BUDGET_HOTEL.value,
    ConstraintKind.BUDGET_RESTAURANT.value,
    ConstraintKind.BUDGET_ATTRACTION.value,
    ConstraintKind.INNERCITY_BUDGET.value,
}


def build_messages(query: Mapping[str, Any], regex_constraints: Sequence[ConstraintIR]) -> List[Dict[str, str]]:
    """Build the runtime prompt for strict constraint-only extraction."""

    nature_language = clean_text(
        query.get("nature_language")
        or query.get("natural_language")
        or query.get("query")
        or query.get("text")
        or query.get("prompt")
        or ""
    )
    deterministic = [
        {
            "kind": constraint.kind,
            "operator": constraint.operator,
            "value": constraint.value,
            "raw_text": constraint.raw_text,
        }
        for constraint in regex_constraints
        if constraint.kind != ConstraintKind.UNKNOWN.value
    ]

    system = (
        "You extract travel-planning constraints into strict JSON IR. "
        "Do not generate an itinerary. Do not recommend places. "
        "Only extract constraints explicitly present in the query. "
        "Preserve exact names as strings copied from the query. "
        "Use unknown for uncertain constraints. "
        "Do not infer POI, hotel, restaurant, or attraction names not present in the query."
    )
    user = {
        "task": "Extract constraints only. Return JSON and no prose.",
        "allowed_constraint_kinds": sorted(ALLOWED_KINDS),
        "allowed_operators": sorted(ALLOWED_OPERATORS),
        "required_output_schema": {
            "people_number": "integer or null",
            "days": "integer or null",
            "start_city": "string or null",
            "target_city": "string or null",
            "constraints": [
                {
                    "kind": "one allowed kind or unknown",
                    "operator": "require_any, require_all, forbid_any, leq, eq, prefer, or unknown",
                    "values": "array/object/string/number/null",
                    "threshold": "number or null",
                    "unit": "string or null",
                    "time_window": "object or null",
                    "applies_to": "string/object/null",
                    "is_or_group": "boolean",
                    "raw_text": "exact supporting text from query",
                }
            ],
        },
        "rules": [
            "Never generate an itinerary.",
            "Never invent POI names. Names must be exact substrings from the query.",
            "Use budget_* kinds with operator leq and threshold for budget limits.",
            "Use *_name for exact named hotels, attractions, or restaurants.",
            "Use *_type or restaurant_cuisine/hotel_feature for categories/features.",
            "Use visit_time_window with time_window for visit/arrive/leave times.",
            "Use hotel_near_poi with threshold, unit km, and values/applies_to containing the exact POI.",
            "Use if_distance_gt_mode with threshold and applies_to/mode if explicitly stated.",
            "Use unknown when uncertain.",
        ],
        "query": {
            "people_number": query.get("people_number"),
            "days": query.get("days"),
            "start_city": query.get("start_city"),
            "target_city": query.get("target_city"),
            "nature_language": nature_language,
        },
        "deterministic_regex_constraints_already_found": deterministic,
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, ensure_ascii=False, indent=2)},
    ]


def build_llm_prompt(
    query: Mapping[str, Any],
    regex_constraints: Sequence[ConstraintIR],
) -> List[Dict[str, str]]:
    """Backward-friendly alias for the runtime prompt builder."""

    return build_messages(query, regex_constraints)


def should_call_llm_parser(
    nature_language: str,
    regex_constraints: Sequence[ConstraintIR],
    confidence_threshold: float = 0.7,
) -> bool:
    """Return True when deterministic parsing likely missed a requirement."""

    text = clean_text(nature_language)
    if not text:
        return False

    if any(
        constraint.kind == ConstraintKind.UNKNOWN.value
        or float(getattr(constraint, "confidence", 0.0) or 0.0) < confidence_threshold
        for constraint in regex_constraints
    ):
        return True

    covered_kinds = {constraint.kind for constraint in regex_constraints}
    requirement_text = _requirement_tail(text).casefold()
    if not _contains_requirement_language(requirement_text):
        return False
    if not regex_constraints:
        return True

    phrase_specs = (
        (
            r"\b(?:total|trip|travel)\s+budget\b",
            {ConstraintKind.BUDGET_TOTAL.value},
        ),
        (
            r"\b(?:intercity|inter-city|cross-city)\s+(?:transport|transportation|budget)\b",
            {ConstraintKind.BUDGET_INTERCITY.value, ConstraintKind.INTERCITY_MODE.value},
        ),
        (
            r"\b(?:inner-city|intra-city|local|city)\s+(?:transport|transportation|travel|budget)\b",
            {ConstraintKind.INNERCITY_BUDGET.value, ConstraintKind.INNERCITY_MODE.value},
        ),
        (
            r"\b(?:hotel|accommodation|lodging|room)\b",
            {
                ConstraintKind.BUDGET_HOTEL.value,
                ConstraintKind.HOTEL_FEATURE.value,
                ConstraintKind.HOTEL_NAME.value,
                ConstraintKind.HOTEL_NEAR_POI.value,
                ConstraintKind.ROOM_TYPE.value,
            },
        ),
        (
            r"\b(?:restaurant|restaurants|cuisine|meal|meals|dining|food)\b",
            {
                ConstraintKind.BUDGET_RESTAURANT.value,
                ConstraintKind.RESTAURANT_CUISINE.value,
                ConstraintKind.RESTAURANT_NAME.value,
            },
        ),
        (
            r"\b(?:visit|attraction|attractions|sightseeing|poi)\b",
            {
                ConstraintKind.BUDGET_ATTRACTION.value,
                ConstraintKind.ATTRACTION_TYPE.value,
                ConstraintKind.ATTRACTION_NAME.value,
                ConstraintKind.VISIT_TIME_WINDOW.value,
            },
        ),
        (
            r"\b(?:between|arrive|arrival|leave|depart|departure|no earlier|no later)\b",
            {ConstraintKind.VISIT_TIME_WINDOW.value},
        ),
        (
            r"\b(?:near|close to|within\s+\d|walking distance)\b",
            {ConstraintKind.HOTEL_NEAR_POI.value},
        ),
        (
            r"\bif\s+the\s+distance\s+between\s+two\s+locations\s+exceeds\b",
            {ConstraintKind.IF_DISTANCE_GT_MODE.value},
        ),
        (
            r"\b(?:taxi|taxis|metro|subway|walk|walking)\b",
            {ConstraintKind.INNERCITY_MODE.value, ConstraintKind.IF_DISTANCE_GT_MODE.value},
        ),
    )
    for pattern, kinds in phrase_specs:
        if re.search(pattern, requirement_text, flags=re.IGNORECASE) and not (covered_kinds & kinds):
            return True

    broad_markers = (
        "must",
        "need",
        "required",
        "require",
        "prefer",
        "avoid",
        "do not",
        "one of the following",
        "any one of the following",
        "either",
        "satisfy",
        "meet",
    )
    return any(marker in requirement_text for marker in broad_markers) and not _raw_text_covers_requirement(
        requirement_text,
        regex_constraints,
    )


def parse_with_llm(
    query: Mapping[str, Any],
    backbone_llm: Any,
    regex_constraints: Sequence[ConstraintIR],
) -> Tuple[List[ConstraintIR], List[OrGroupIR], Dict[str, Any]]:
    """Call an LLM and convert strict JSON output into ConstraintIR objects."""

    metadata: Dict[str, Any] = {
        "called": False,
        "raw_response": None,
        "error": None,
        "accepted_constraints": 0,
        "rejected_constraints": 0,
    }
    if backbone_llm is None:
        metadata["error"] = "no_backbone_llm"
        return [], [], metadata
    if _is_dummy_llm(backbone_llm):
        metadata["error"] = "dummy_llm_skipped"
        return [], [], metadata

    messages = build_messages(query, regex_constraints)
    metadata["model_name"] = clean_text(getattr(backbone_llm, "name", ""))
    try:
        response = backbone_llm(messages, one_line=False, json_mode=True)
        metadata["called"] = True
        metadata["raw_response"] = response
    except Exception as exc:
        metadata["error"] = "{}: {}".format(type(exc).__name__, exc)
        return [], [], metadata

    parsed = _loads_json_object(response)
    if not isinstance(parsed, Mapping):
        metadata["error"] = "dummy_llm_response" if _looks_like_dummy_response(response) else "response_not_json_object"
        return [], [], metadata
    metadata["parsed_json"] = parsed

    constraints: List[ConstraintIR] = []
    or_groups: List[OrGroupIR] = []
    raw_constraints = parsed.get("constraints")
    if not isinstance(raw_constraints, list):
        metadata["error"] = "constraints_not_list"
        return [], [], metadata

    nature_language = clean_text(
        query.get("nature_language")
        or query.get("natural_language")
        or query.get("query")
        or query.get("text")
        or query.get("prompt")
        or ""
    )

    or_members: List[ConstraintIR] = []
    for index, item in enumerate(raw_constraints, start=1):
        constraint = _constraint_from_llm_item(item, nature_language)
        if constraint is None:
            metadata["rejected_constraints"] += 1
            continue
        constraint.metadata["llm_index"] = index
        constraints.append(constraint)
        if isinstance(item, Mapping) and item.get("is_or_group"):
            constraint.metadata.setdefault("or_group_id", "llm_or_group_1")
            constraint.metadata.setdefault("or_index", len(or_members) + 1)
            or_members.append(constraint)

    if or_members:
        or_groups.append(
            OrGroupIR(
                id="llm_or_group_1",
                constraints=or_members,
                operator=Operator.REQUIRE_ANY.value,
                text=nature_language,
                raw_text=nature_language,
                source=SOURCE_LLM,
                confidence=min([constraint.confidence for constraint in or_members] or [0.65]),
                metadata={"source_detail": SOURCE_LLM_DETAIL},
            )
        )

    metadata["accepted_constraints"] = len(constraints)
    return constraints, or_groups, metadata


def extract_constraints_with_llm(
    query: Mapping[str, Any],
    backbone_llm: Any,
    regex_constraints: Sequence[ConstraintIR],
) -> Tuple[List[ConstraintIR], List[OrGroupIR], Dict[str, Any]]:
    """Alias with a more descriptive name for parser integration."""

    return parse_with_llm(query, backbone_llm, regex_constraints)


def merge_llm_constraints(
    regex_constraints: Sequence[ConstraintIR],
    regex_or_groups: Sequence[OrGroupIR],
    llm_constraints: Sequence[ConstraintIR],
    llm_or_groups: Sequence[OrGroupIR],
) -> Tuple[List[ConstraintIR], List[OrGroupIR]]:
    """Merge deterministic and LLM constraints with regex precedence."""

    llm_has_concrete = any(constraint.kind != ConstraintKind.UNKNOWN.value for constraint in llm_constraints)
    merged: List[ConstraintIR] = [
        constraint
        for constraint in regex_constraints
        if not (llm_has_concrete and constraint.kind == ConstraintKind.UNKNOWN.value)
    ]
    regex_numeric_keys = {
        constraint.kind
        for constraint in regex_constraints
        if constraint.kind in _BUDGET_KINDS
        and constraint.operator == Operator.LEQ.value
    }

    for constraint in llm_constraints:
        if constraint.kind in regex_numeric_keys:
            continue
        if constraint.kind != ConstraintKind.UNKNOWN.value and _duplicate_constraint(constraint, merged):
            continue
        merged.append(constraint)

    or_groups = list(regex_or_groups)
    for group in llm_or_groups:
        if not any(existing.id == group.id for existing in or_groups):
            or_groups.append(group)

    return _dedupe_constraints_local(merged), or_groups


def _constraint_from_llm_item(item: Any, nature_language: str) -> Optional[ConstraintIR]:
    if not isinstance(item, Mapping):
        return None
    kind = clean_text(item.get("kind") or ConstraintKind.UNKNOWN.value)
    if kind not in ALLOWED_KINDS:
        kind = ConstraintKind.UNKNOWN.value
    operator = clean_text(item.get("operator") or Operator.UNKNOWN.value)
    if operator not in ALLOWED_OPERATORS:
        operator = Operator.UNKNOWN.value
    if kind in _BUDGET_KINDS and operator == Operator.UNKNOWN.value:
        operator = Operator.LEQ.value

    raw_text = clean_text(item.get("raw_text") or "")
    if raw_text and raw_text.casefold() not in nature_language.casefold():
        raw_text = ""
    if not raw_text:
        raw_text = nature_language

    unit = clean_text(item.get("unit") or "") or None
    value = _normalized_value(kind, item, nature_language)
    if value is _REJECT:
        return None

    confidence = 0.68 if kind != ConstraintKind.UNKNOWN.value else 0.3
    return ConstraintIR(
        kind=kind,
        operator=operator,
        value=value,
        unit=unit,
        scope=_scope_from_applies_to(item.get("applies_to")),
        text=raw_text,
        raw_text=raw_text,
        source=SOURCE_LLM,
        confidence=confidence,
        metadata={
            "llm_threshold": item.get("threshold"),
            "llm_time_window": item.get("time_window"),
            "llm_applies_to": item.get("applies_to"),
            "is_or_group": bool(item.get("is_or_group")),
            "source_detail": SOURCE_LLM_DETAIL,
        },
    )


_REJECT = object()


def _normalized_value(kind: str, item: Mapping[str, Any], nature_language: str) -> Any:
    values = item.get("values")
    threshold = item.get("threshold")
    time_window = item.get("time_window")
    applies_to = item.get("applies_to")

    if kind in _BUDGET_KINDS:
        return _float_or_none(threshold if threshold is not None else values)

    if kind == ConstraintKind.HOTEL_NEAR_POI.value:
        poi = _first_text_value(values) or _poi_from_applies_to(applies_to)
        if poi and not _appears_in_text(poi, nature_language):
            return _REJECT
        return {
            "poi": poi,
            "distance": _float_or_none(threshold),
            "unit": clean_text(item.get("unit") or "km") or "km",
        }

    if kind == ConstraintKind.VISIT_TIME_WINDOW.value:
        window = dict(time_window) if isinstance(time_window, Mapping) else {}
        poi = clean_text(window.get("poi") or _first_text_value(values) or _poi_from_applies_to(applies_to))
        if poi and not _appears_in_text(poi, nature_language):
            return _REJECT
        if poi:
            window["poi"] = poi
        return window or values

    if kind == ConstraintKind.IF_DISTANCE_GT_MODE.value:
        mode = _first_text_value(values) or _poi_from_applies_to(applies_to)
        if isinstance(applies_to, Mapping) and applies_to.get("mode"):
            mode = applies_to.get("mode")
        return {
            "distance": _float_or_none(threshold),
            "unit": clean_text(item.get("unit") or "km") or "km",
            "mode": clean_text(mode),
        }

    if kind in {
        ConstraintKind.HOTEL_NAME.value,
        ConstraintKind.ATTRACTION_NAME.value,
        ConstraintKind.RESTAURANT_NAME.value,
    }:
        exact_values = _text_values(values)
        kept = [value for value in exact_values if _appears_in_text(value, nature_language)]
        if not kept and exact_values:
            return _REJECT
        return kept

    if kind in {
        ConstraintKind.HOTEL_FEATURE.value,
        ConstraintKind.ROOM_TYPE.value,
        ConstraintKind.ATTRACTION_TYPE.value,
        ConstraintKind.RESTAURANT_CUISINE.value,
        ConstraintKind.INNERCITY_MODE.value,
        ConstraintKind.INTERCITY_MODE.value,
    }:
        return _text_values(values) or clean_text(values)

    return values


def _loads_json_object(response: Any) -> Optional[Mapping[str, Any]]:
    if isinstance(response, Mapping):
        return response
    text = clean_text(response)
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            return None
    return None


def _looks_like_dummy_response(response: Any) -> bool:
    return clean_text(response).casefold() in {
        "empty llm response",
        '{"error": "request failed, please try again."}',
    }


def _is_dummy_llm(backbone_llm: Any) -> bool:
    name = clean_text(getattr(backbone_llm, "name", ""))
    class_name = clean_text(getattr(getattr(backbone_llm, "__class__", None), "__name__", ""))
    return name in {"EmptyLLM", "TPCLLM"} or class_name in {"EmptyLLM", "TPCLLM"}


def _requirement_tail(text: str) -> str:
    parts = re.split(
        r"\brequirements?\s*(?:\([^)]*\))?\s*[:：]|\bconditions?\s*[:：]",
        text,
        flags=re.IGNORECASE,
        maxsplit=1,
    )
    return clean_text(parts[1] if len(parts) > 1 else text)


def _contains_requirement_language(text: str) -> bool:
    return any(
        token in text
        for token in (
            "require",
            "requirement",
            "condition",
            "must",
            "need",
            "want",
            "wish",
            "hope",
            "prefer",
            "avoid",
            "do not",
            "budget",
            "within",
            "near",
            "between",
            "no earlier",
            "no later",
            "one of",
            "following",
            "either",
            "satisfy",
            "meet",
        )
    )


def _raw_text_covers_requirement(
    requirement_text: str,
    regex_constraints: Sequence[ConstraintIR],
) -> bool:
    compact_requirement = re.sub(r"[^a-z0-9]+", " ", requirement_text.casefold()).strip()
    if not compact_requirement:
        return True
    for constraint in regex_constraints:
        raw = re.sub(r"[^a-z0-9]+", " ", clean_text(constraint.raw_text).casefold()).strip()
        if raw and (raw in compact_requirement or compact_requirement in raw):
            return True
    return False


def _text_values(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [clean_text(item) for item in value if clean_text(item)]
    if isinstance(value, tuple):
        return [clean_text(item) for item in value if clean_text(item)]
    if isinstance(value, set):
        return [clean_text(item) for item in value if clean_text(item)]
    if isinstance(value, Mapping):
        result = []
        for item in value.values():
            result.extend(_text_values(item))
        return result
    text = clean_text(value)
    return [text] if text else []


def _first_text_value(value: Any) -> str:
    values = _text_values(value)
    return values[0] if values else ""


def _poi_from_applies_to(value: Any) -> str:
    if isinstance(value, Mapping):
        for key in ("poi", "position", "name", "hotel_near_poi", "attraction", "restaurant"):
            if value.get(key):
                return clean_text(value.get(key))
    return clean_text(value)


def _scope_from_applies_to(value: Any) -> Optional[str]:
    if isinstance(value, Mapping):
        for key in ("scope", "direction", "applies_to"):
            if value.get(key):
                return clean_text(value.get(key))
        return None
    text = clean_text(value)
    return text or None


def _appears_in_text(value: Any, text: str) -> bool:
    value_text = clean_text(value)
    return bool(value_text and value_text.casefold() in text.casefold())


def _float_or_none(value: Any) -> Optional[float]:
    if isinstance(value, list) and value:
        value = value[0]
    try:
        if value in (None, ""):
            return None
        return float(str(value).replace(",", ""))
    except (TypeError, ValueError):
        return None


def _duplicate_constraint(candidate: ConstraintIR, constraints: Sequence[ConstraintIR]) -> bool:
    key = (candidate.kind, candidate.operator, repr(candidate.value), candidate.scope)
    return any((constraint.kind, constraint.operator, repr(constraint.value), constraint.scope) == key for constraint in constraints)


def _dedupe_constraints_local(constraints: Iterable[ConstraintIR]) -> List[ConstraintIR]:
    seen = set()
    result = []
    for constraint in constraints:
        key = (
            constraint.kind,
            constraint.operator,
            repr(constraint.value),
            constraint.unit,
            constraint.scope,
            constraint.metadata.get("or_group_id"),
            constraint.metadata.get("or_index"),
        )
        if key not in seen:
            seen.add(key)
            result.append(constraint)
    return result
