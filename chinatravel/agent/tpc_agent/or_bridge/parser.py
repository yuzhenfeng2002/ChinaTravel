"""Parser from ChinaTravel query dictionaries to TaskIR.

The parser has two modes:

* oracle mode: when ``hard_logic_py`` is present, parse executable-constraint
  templates without executing them.
* no-oracle mode: otherwise, parse ``nature_language`` with conservative regex
  and template rules first, then optionally ask a supplied LLM to extract only
  missed constraints.

No solver packages or environment databases are imported here. LLM use is
strictly optional and only occurs through a caller-provided backbone callable.
"""

from __future__ import annotations

import ast
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .ir import ConstraintIR, ConstraintKind, Operator, OrGroupIR, TaskIR
from .llm_parser import extract_constraints_with_llm, merge_llm_constraints, should_call_llm_parser
from .utils import clean_text, coerce_float, coerce_int, ensure_list, first_present, make_id


SOURCE_HARD_LOGIC = "hard_logic_py"
SOURCE_NATURE_LANGUAGE = "nature_language_regex"
SOURCE_UNKNOWN = "unknown"

UNKNOWN_KIND = ConstraintKind.UNKNOWN.value
_NUMBER = r"([0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?)"
_TIME = r"([0-2]?\d:[0-5]\d)"

_HARD_BUDGET_VARS = {
    "total_cost": ConstraintKind.BUDGET_TOTAL.value,
    "inter_city_transportation_cost": ConstraintKind.BUDGET_INTERCITY.value,
    "inner_city_transportation_cost": ConstraintKind.INNERCITY_BUDGET.value,
    "accommodation_cost": ConstraintKind.BUDGET_HOTEL.value,
    "restaurant_cost": ConstraintKind.BUDGET_RESTAURANT.value,
    "attraction_cost": ConstraintKind.BUDGET_ATTRACTION.value,
}

_HARD_SET_VARS = {
    "accommodation_type_set": ConstraintKind.HOTEL_FEATURE.value,
    "accommodation_name_set": ConstraintKind.HOTEL_NAME.value,
    "attraction_type_set": ConstraintKind.ATTRACTION_TYPE.value,
    "attraction_name_set": ConstraintKind.ATTRACTION_NAME.value,
    "restaurant_type_set": ConstraintKind.RESTAURANT_CUISINE.value,
    "restaurant_name_set": ConstraintKind.RESTAURANT_NAME.value,
    "inner_city_transportation_set": ConstraintKind.INNERCITY_MODE.value,
}

_ROOM_TYPE_BY_CODE = {
    "1": "single",
    "2": "twin",
    "3": "family",
}

_ATTRACTION_TYPE_ALIASES = {
    "amusement park/sports entertainment": "Amusement Park/Sports Entertainment",
    "art museum": "Art Museum",
    "commercial district": "commercial district",
    "cultural tourism area": "Cultural Tourism Area",
    "museum/memorial hall": "Museum/Memorial Hall",
    "museums or memorial halls": "Museum/Memorial Hall",
    "museum or memorial hall": "Museum/Memorial Hall",
    "natural scenery": "natural scenery",
    "park": "park",
    "parks": "park",
    "other": "Other",
}

_MODE_ALIASES = {
    "taxi": "taxi",
    "taxis": "taxi",
    "cab": "taxi",
    "cabs": "taxi",
    "metro": "metro",
    "subway": "metro",
    "walk": "walk",
    "walking": "walk",
    "bus": "bus",
}

_INTERCITY_MODE_ALIASES = {
    "train": "train",
    "rail": "train",
    "airplane": "airplane",
    "airplanes": "airplane",
    "plane": "airplane",
    "planes": "airplane",
    "flight": "airplane",
    "flights": "airplane",
    "fly": "airplane",
    "flying": "airplane",
}


def parse_query(query: Any, backbone_llm: Any = None, use_llm: bool = True) -> TaskIR:
    """Parse a ChinaTravel query dictionary into TaskIR.

    This function is defensive by design. Malformed inputs return a TaskIR with
    an ``unknown`` constraint instead of raising.
    """

    raw_query = _safe_raw_query(query)
    llm_metadata: Optional[Dict[str, Any]] = None
    try:
        query_dict = dict(query) if isinstance(query, Mapping) else {}
        text = clean_text(
            first_present(
                query_dict,
                ("nature_language", "natural_language", "query", "text", "prompt"),
                "",
            )
        )

        uid = clean_text(first_present(query_dict, ("uid", "id", "query_id", "prob_idx"), ""))
        days = _parse_days(query_dict, text)
        people_number = _parse_people(query_dict, text)
        start_city, target_city = _parse_cities(query_dict, text)

        hard_logic = _hard_logic_items(query_dict.get("hard_logic_py"))
        if hard_logic:
            constraints, or_groups = parse_hard_logic(hard_logic)
            if not constraints and not or_groups:
                constraints = [_unknown_constraint("\n".join(hard_logic), SOURCE_HARD_LOGIC)]
        else:
            constraints, or_groups = parse_constraints(text)
            if not constraints and not or_groups and _looks_like_requirement(text):
                constraints = [_unknown_constraint(text, SOURCE_UNKNOWN)]
            if not constraints and not or_groups and not isinstance(query, Mapping):
                constraints = [_unknown_constraint(repr(query), SOURCE_UNKNOWN)]
            if use_llm and backbone_llm is not None:
                llm_metadata = _maybe_parse_with_llm(
                    query_dict,
                    text,
                    constraints,
                    or_groups,
                    backbone_llm,
                )
                llm_constraints = llm_metadata.pop("_constraints", [])
                llm_or_groups = llm_metadata.pop("_or_groups", [])
                if llm_constraints or llm_or_groups:
                    before_count = len(constraints)
                    constraints, or_groups = merge_llm_constraints(
                        constraints,
                        or_groups,
                        llm_constraints,
                        llm_or_groups,
                    )
                    llm_metadata["merged_constraint_count"] = len(constraints)
                    llm_metadata["added_constraint_count"] = max(0, len(constraints) - before_count)

        metadata = {}
        if llm_metadata is not None:
            metadata["llm_parser"] = llm_metadata
        return TaskIR(
            uid=uid,
            days=days,
            people_number=people_number,
            start_city=start_city,
            target_city=target_city,
            nature_language=text,
            constraints=_dedupe_constraints(constraints),
            or_groups=or_groups,
            raw_query=raw_query,
            metadata=metadata,
        )
    except Exception as exc:  # pragma: no cover - the contract is no-raise.
        return TaskIR(
            raw_query=raw_query,
            constraints=[
                _unknown_constraint(
                    repr(query),
                    SOURCE_UNKNOWN,
                    confidence=0.0,
                    metadata={"parser_error": "{}: {}".format(type(exc).__name__, exc)},
                )
            ],
        )


def parse_task_query(query: Any, backbone_llm: Any = None, use_llm: bool = True) -> TaskIR:
    """Backward-compatible alias for parse_query."""

    return parse_query(query, backbone_llm=backbone_llm, use_llm=use_llm)


def _maybe_parse_with_llm(
    query_dict: Mapping[str, Any],
    text: str,
    constraints: Sequence[ConstraintIR],
    or_groups: Sequence[OrGroupIR],
    backbone_llm: Any,
) -> Dict[str, Any]:
    metadata: Dict[str, Any] = {
        "eligible": True,
        "called": False,
        "should_call": False,
        "reason": "regex_confident",
        "regex_constraint_count": len(constraints),
        "regex_or_group_count": len(or_groups),
        "_constraints": [],
        "_or_groups": [],
    }
    try:
        should_call = should_call_llm_parser(text, constraints)
        metadata["should_call"] = bool(should_call)
        if not should_call:
            return metadata
        metadata["reason"] = "unknown_or_uncovered_constraints"
        llm_constraints, llm_or_groups, llm_metadata = extract_constraints_with_llm(
            query_dict,
            backbone_llm,
            constraints,
        )
        metadata.update(llm_metadata)
        metadata["_constraints"] = llm_constraints
        metadata["_or_groups"] = llm_or_groups
        metadata["llm_constraint_count"] = len(llm_constraints)
        metadata["llm_or_group_count"] = len(llm_or_groups)
    except Exception as exc:
        metadata.update(
            {
                "called": False,
                "error": "{}: {}".format(type(exc).__name__, exc),
                "_constraints": [],
                "_or_groups": [],
            }
        )
    return metadata


def parse_constraints(text: str) -> Tuple[List[ConstraintIR], List[OrGroupIR]]:
    """Parse natural language constraints only."""

    text = clean_text(text)
    if not text:
        return [], []

    constraints: List[ConstraintIR] = []
    or_groups: List[OrGroupIR] = []
    or_items = _extract_or_items(text)
    if or_items:
        group_constraints: List[ConstraintIR] = []
        group_id = make_id("or_group", 1)
        for index, item in enumerate(or_items, start=1):
            parsed = _parse_nature_clause(item)
            if not parsed and _looks_like_requirement(item):
                parsed = [_unknown_constraint(item, SOURCE_UNKNOWN)]
            for constraint in parsed:
                constraint.metadata.setdefault("or_group_id", group_id)
                constraint.metadata.setdefault("or_index", index)
            group_constraints.extend(parsed)
        if group_constraints:
            constraints.extend(group_constraints)
            or_groups.append(
                OrGroupIR(
                    id=group_id,
                    constraints=group_constraints,
                    operator=Operator.REQUIRE_ANY.value,
                    text=_after_requirement(text),
                    raw_text=_after_requirement(text),
                    source=SOURCE_NATURE_LANGUAGE,
                    confidence=min(
                        [constraint.confidence for constraint in group_constraints] or [0.75]
                    ),
                )
            )
    else:
        # Phase 2 uses a stable numbered-requirements format.  Parse each item
        # independently so a POI name or value in one item cannot bleed into
        # the next after whitespace normalization has removed newlines.
        numbered_items = _extract_numbered_items(_after_requirement(text))
        if numbered_items:
            for item in numbered_items:
                parsed = _parse_nature_clause(item)
                if not parsed and _looks_like_requirement(item) and not _is_structural_requirement(item):
                    parsed = [_unknown_constraint(item, SOURCE_UNKNOWN)]
                constraints.extend(parsed)
        else:
            constraints = _parse_nature_clause(text)

    return _dedupe_constraints(constraints), or_groups


def parse_hard_logic(hard_logic_py: Any) -> Tuple[List[ConstraintIR], List[OrGroupIR]]:
    """Parse oracle hard_logic_py templates without executing code."""

    constraints: List[ConstraintIR] = []
    or_groups: List[OrGroupIR] = []
    scripts = _hard_logic_items(hard_logic_py)

    for script_index, script in enumerate(scripts, start=1):
        if _has_or_result_list(script):
            group_id = make_id("or_group", len(or_groups) + 1)
            group_constraints: List[ConstraintIR] = []
            for item_index, block in enumerate(_result_list_blocks(script), start=1):
                parsed = _parse_hard_block(block)
                if not parsed and not _is_boilerplate_hard(block):
                    parsed = [_unknown_constraint(block, SOURCE_HARD_LOGIC, confidence=0.25)]
                for constraint in parsed:
                    constraint.metadata.setdefault("or_group_id", group_id)
                    constraint.metadata.setdefault("or_index", item_index)
                    constraint.metadata.setdefault("hard_logic_index", script_index)
                group_constraints.extend(parsed)

            if group_constraints:
                constraints.extend(group_constraints)
                or_groups.append(
                    OrGroupIR(
                        id=group_id,
                        constraints=group_constraints,
                        operator=Operator.REQUIRE_ANY.value,
                        text=script,
                        raw_text=script,
                        source=SOURCE_HARD_LOGIC,
                        confidence=min(
                            [constraint.confidence for constraint in group_constraints] or [0.95]
                        ),
                    )
                )
            continue

        parsed = _parse_hard_block(script)
        if not parsed and not _is_boilerplate_hard(script):
            parsed = [_unknown_constraint(script, SOURCE_HARD_LOGIC, confidence=0.25)]
        for constraint in parsed:
            constraint.metadata.setdefault("hard_logic_index", script_index)
        constraints.extend(parsed)

    return _dedupe_constraints(constraints), or_groups


def _parse_hard_block(block: str) -> List[ConstraintIR]:
    constraints: List[ConstraintIR] = []
    constraints.extend(_parse_hard_budgets(block))
    constraints.extend(_parse_hard_set_constraints(block))
    constraints.extend(_parse_hard_hotel_near_poi(block))
    constraints.extend(_parse_hard_room_type(block))
    constraints.extend(_parse_hard_innercity_distance_mode(block))
    constraints.extend(_parse_hard_intercity_modes(block))
    constraints.extend(_parse_hard_time_constraints(block))
    constraints.extend(_parse_hard_visit_order(block))
    return _dedupe_constraints(constraints)


def _parse_hard_budgets(block: str) -> List[ConstraintIR]:
    constraints: List[ConstraintIR] = []
    for variable, kind in _HARD_BUDGET_VARS.items():
        pattern = r"\b{}\b\s*<=\s*{}".format(re.escape(variable), _NUMBER)
        for match in re.finditer(pattern, block):
            constraints.append(
                _constraint(
                    kind=kind,
                    operator=Operator.LEQ.value,
                    value=coerce_float(match.group(1).replace(",", "")),
                    unit="CNY",
                    text=_hard_context(block, match),
                    source=SOURCE_HARD_LOGIC,
                    confidence=0.98,
                )
            )
    return constraints


def _parse_hard_set_constraints(block: str) -> List[ConstraintIR]:
    constraints: List[ConstraintIR] = []
    pattern = (
        r"result\s*=\s*(not\s*)?\(\s*"
        r"(\{[^}]*\})\s*(<=|&)\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)"
    )
    for match in re.finditer(pattern, block, flags=re.DOTALL):
        set_values = _parse_python_string_set(match.group(2))
        variable = match.group(4)
        kind = _HARD_SET_VARS.get(variable)
        if not kind or not set_values:
            continue

        is_forbidden = bool(match.group(1))
        operator = Operator.FORBID_ANY.value
        if not is_forbidden:
            operator = Operator.REQUIRE_ALL.value if match.group(3) == "<=" else Operator.REQUIRE_ANY.value

        constraints.append(
            _constraint(
                kind=kind,
                operator=operator,
                value=_normalize_mode_values(kind, set_values),
                text=_hard_context(block, match),
                source=SOURCE_HARD_LOGIC,
                confidence=0.98,
            )
        )
    return constraints


def _parse_hard_hotel_near_poi(block: str) -> List[ConstraintIR]:
    constraints: List[ConstraintIR] = []
    pattern = (
        r"poi_distance\(\s*target_city\(plan\)\s*,\s*(.*?)\s*,\s*"
        r"accommodation_position\s*\)\s*<=\s*{}"
    ).format(_NUMBER)
    for match in re.finditer(pattern, block, flags=re.DOTALL):
        poi = _strip_python_string_literal(match.group(1))
        if not poi:
            continue
        constraints.append(
            _constraint(
                kind=ConstraintKind.HOTEL_NEAR_POI.value,
                operator=Operator.LEQ.value,
                value={
                    "poi": poi,
                    "distance": coerce_float(match.group(2).replace(",", "")),
                    "unit": "km",
                },
                unit="km",
                text=_hard_context(block, match),
                source=SOURCE_HARD_LOGIC,
                confidence=0.98,
            )
        )
    return constraints


def _parse_hard_visit_order(block: str) -> List[ConstraintIR]:
    compact = re.sub(r"\s+", "", str(block or ""))
    if "idx_activity0<idx_activity1" not in compact:
        return []
    values: Dict[str, str] = {}
    lines = str(block or "").splitlines()
    for index, line in enumerate(lines):
        name = _hard_activity_position_from_line(line)
        if not name:
            continue
        for follow in lines[index + 1 : index + 4]:
            match = re.search(r"idx_activity([01])\s*=\s*i", follow)
            if match:
                values[match.group(1)] = name
                break
    before = values.get("0")
    after = values.get("1")
    if not before or not after:
        return []
    return [
        _constraint(
            kind=ConstraintKind.VISIT_ORDER.value,
            operator="before",
            value={"before": before, "after": after},
            text=clean_text(block),
            source=SOURCE_HARD_LOGIC,
            confidence=0.94,
        )
    ]


def _parse_hard_room_type(block: str) -> List[ConstraintIR]:
    constraints: List[ConstraintIR] = []
    for match in re.finditer(r"room_type\(activity\)\s*!=\s*(\d+)", block):
        code = match.group(1)
        constraints.append(
            _constraint(
                kind=ConstraintKind.ROOM_TYPE.value,
                operator=Operator.EQ.value,
                value=_ROOM_TYPE_BY_CODE.get(code, code),
                text=_hard_context(block, match),
                source=SOURCE_HARD_LOGIC,
                confidence=0.95 if code in _ROOM_TYPE_BY_CODE else 0.7,
                metadata={"room_type_code": code},
            )
        )
    return constraints


def _parse_hard_innercity_distance_mode(block: str) -> List[ConstraintIR]:
    pattern = (
        r"innercity_transport_type\(activity_transports\(activity\)\)\s*!=\s*['\"]([^'\"]+)['\"]"
        r"\s*and\s*innercity_transport_distance\(activity_transports\(activity\)\)\s*>\s*{}"
    ).format(_NUMBER)
    constraints: List[ConstraintIR] = []
    for match in re.finditer(pattern, block):
        constraints.append(
            _constraint(
                kind=ConstraintKind.IF_DISTANCE_GT_MODE.value,
                operator=Operator.EQ.value,
                value={
                    "distance": coerce_float(match.group(2).replace(",", "")),
                    "unit": "km",
                    "mode": _normalize_mode(match.group(1)),
                },
                text=_hard_context(block, match),
                source=SOURCE_HARD_LOGIC,
                confidence=0.96,
            )
        )
    return constraints


def _parse_hard_intercity_modes(block: str) -> List[ConstraintIR]:
    pattern = (
        r"allactivities\(plan\)\[(0|-1)\]\['type'\]\s*([=!]=)\s*['\"]"
        r"(train|airplane)['\"]"
    )
    matches = list(re.finditer(pattern, block))
    if not matches:
        return []

    by_operator: Dict[str, Dict[str, str]] = {}
    for match in matches:
        scope = "outbound" if match.group(1) == "0" else "return"
        operator = Operator.REQUIRE_ALL.value if match.group(2) == "==" else Operator.FORBID_ANY.value
        by_operator.setdefault(operator, {})[scope] = _normalize_intercity_mode(match.group(3))

    constraints = []
    for operator, value in by_operator.items():
        constraints.append(
            _constraint(
                kind=ConstraintKind.INTERCITY_MODE.value,
                operator=operator,
                value=value,
                text=clean_text(block),
                source=SOURCE_HARD_LOGIC,
                confidence=0.95,
            )
        )
    return constraints


def _parse_hard_time_constraints(block: str) -> List[ConstraintIR]:
    poi = _hard_activity_position(block)
    if not poi:
        return []
    constraints: List[ConstraintIR] = []

    between = re.search(
        r"activity_start_time\(activity\)\s*<=\s*['\"]([0-2]?\d:[0-5]\d)['\"]"
        r"\s*and\s*activity_end_time\(activity\)\s*>=\s*['\"]([0-2]?\d:[0-5]\d)['\"]",
        block,
    )
    if between:
        constraints.append(
            _constraint(
                kind=ConstraintKind.VISIT_TIME_WINDOW.value,
                operator=Operator.REQUIRE_ALL.value,
                value={
                    "poi": poi,
                    "start": between.group(1),
                    "end": between.group(2),
                    "window_semantics": "activity_covers",
                },
                text=clean_text(block),
                source=SOURCE_HARD_LOGIC,
                confidence=0.96,
            )
        )
        return constraints

    time_patterns = (
        ("arrive", "no_later_than", r"activity_start_time\(activity\)\s*<=\s*['\"]{}['\"]"),
        ("arrive", "no_earlier_than", r"activity_start_time\(activity\)\s*>=\s*['\"]{}['\"]"),
        ("leave", "no_earlier_than", r"activity_end_time\(activity\)\s*>=\s*['\"]{}['\"]"),
        ("leave", "no_later_than", r"activity_end_time\(activity\)\s*<=\s*['\"]{}['\"]"),
    )
    for event, relation, pattern_template in time_patterns:
        pattern = pattern_template.format(_TIME)
        for match in re.finditer(pattern, block):
            constraints.append(
                _constraint(
                    kind=ConstraintKind.VISIT_TIME_WINDOW.value,
                    operator=Operator.REQUIRE_ALL.value,
                    value={"poi": poi, event: {"relation": relation, "time": match.group(1)}},
                    text=clean_text(block),
                    source=SOURCE_HARD_LOGIC,
                    confidence=0.94,
                )
            )
    return constraints


def _hard_activity_position(block: str) -> str:
    match = re.search(
        r"activity_position\(activity\)\s*==\s*(['\"])(.*?)(?<!\\)\1\s*:",
        str(block or ""),
        flags=re.DOTALL,
    )
    if match:
        return clean_text(match.group(2))
    for line in str(block or "").splitlines():
        if "activity_position(activity)" not in line or "==" not in line:
            continue
        match = re.search(r"activity_position\(activity\)\s*==\s*(['\"])(.*?)(?<!\\)\1\s*:", line)
        if match:
            return clean_text(match.group(2))
        rhs = line.split("==", 1)[1].strip()
        if rhs.endswith(":"):
            rhs = rhs[:-1].strip()
        if len(rhs) >= 2 and rhs[0] in {"'", '"'} and rhs[-1] == rhs[0]:
            rhs = rhs[1:-1]
        return clean_text(rhs)
    match = re.search(r"activity_position\(activity\)\s*==\s*(['\"])(.*?)\1", block)
    return clean_text(match.group(2)) if match else ""


def _hard_activity_position_from_line(line: str) -> str:
    if "activity_position(activity)" not in line or "==" not in line:
        return ""
    match = re.search(r"activity_position\(activity\)\s*==\s*(['\"])(.*?)(?<!\\)\1\s*:", line)
    if match:
        return clean_text(match.group(2))
    rhs = line.split("==", 1)[1].strip()
    if rhs.endswith(":"):
        rhs = rhs[:-1].strip()
    return _strip_python_string_literal(rhs)


def _strip_python_string_literal(value: Any) -> str:
    text = clean_text(value).strip()
    if len(text) >= 2 and text[0] in {"'", '"'} and text[-1] == text[0]:
        return clean_text(text[1:-1])
    return text


def _parse_nature_clause(text: str) -> List[ConstraintIR]:
    standardized = _parse_standardized_phase2_clause(text)
    if standardized is not None:
        return _dedupe_constraints(standardized)
    constraints: List[ConstraintIR] = []
    constraints.extend(_parse_nl_budgets(text))
    constraints.extend(_parse_nl_hotel_near_poi(text))
    constraints.extend(_parse_nl_time_constraints(text))
    constraints.extend(_parse_nl_if_distance_mode(text))
    constraints.extend(_parse_nl_room_type(text))
    constraints.extend(_parse_nl_hotel_constraints(text))
    constraints.extend(_parse_nl_visit_order(text))
    constraints.extend(_parse_nl_attraction_constraints(text))
    constraints.extend(_parse_nl_restaurant_constraints(text))
    constraints.extend(_parse_nl_innercity_modes(text))
    constraints.extend(_parse_nl_intercity_modes(text))
    return _dedupe_constraints(constraints)


def _parse_standardized_phase2_clause(text: str) -> Optional[List[ConstraintIR]]:
    """Parse the organizer's English Phase 2 requirement templates.

    ``None`` means the clause did not match a known template.  An empty list
    means it is a structural requirement already enforced by top-level plan
    fields (days, people, tickets, or taxi-car count).
    """

    clause = clean_text(text).strip(" .")
    if not clause:
        return None

    budget_specs = (
        (ConstraintKind.BUDGET_TOTAL.value, r"(?:the\s+)?total\s+activity\s+and\s+in-city\s+transportation\s+cost"),
        (ConstraintKind.BUDGET_INTERCITY.value, r"(?:the\s+)?intercity\s+transportation\s+cost"),
        (ConstraintKind.INNERCITY_BUDGET.value, r"transportation\s+within\s+the\s+destination\s+city"),
        (ConstraintKind.BUDGET_HOTEL.value, r"(?:the\s+)?accommodation\s+cost"),
        (ConstraintKind.BUDGET_RESTAURANT.value, r"(?:the\s+)?dining\s+cost"),
        (ConstraintKind.BUDGET_ATTRACTION.value, r"(?:the\s+)?attraction\s+ticket\s+cost"),
    )
    for kind, subject in budget_specs:
        match = re.fullmatch(
            r"Keep\s+{}\s+within\s+{}".format(subject, _NUMBER),
            clause,
            flags=re.IGNORECASE,
        )
        if match:
            return [
                _constraint(
                    kind=kind,
                    operator=Operator.LEQ.value,
                    value=coerce_float(match.group(1).replace(",", "")),
                    unit="CNY",
                    text=clause,
                    source=SOURCE_NATURE_LANGUAGE,
                    confidence=0.99,
                    metadata={"phase2_template": "budget"},
                )
            ]

    list_match = re.fullmatch(
        r"(Do\s+not\s+include\s+any\s+of\s+these|Include\s+the\s+following|Visit\s+the\s+following|Dine\s+at\s+the\s+following|Stay\s+at\s+the\s+following)\s+"
        r"(attraction\s+types|hotel\s+feature\s+types|restaurant\s+types|attractions|restaurants|hotels)\s*:\s*(.+)",
        clause,
        flags=re.IGNORECASE,
    )
    if list_match:
        action = list_match.group(1).casefold()
        label = re.sub(r"\s+", " ", list_match.group(2).casefold())
        raw_values = list_match.group(3).strip(" .")
        type_kinds = {
            "attraction types": ConstraintKind.ATTRACTION_TYPE.value,
            "hotel feature types": ConstraintKind.HOTEL_FEATURE.value,
            "restaurant types": ConstraintKind.RESTAURANT_CUISINE.value,
        }
        name_kinds = {
            "attractions": ConstraintKind.ATTRACTION_NAME.value,
            "restaurants": ConstraintKind.RESTAURANT_NAME.value,
            "hotels": ConstraintKind.HOTEL_NAME.value,
        }
        kind = type_kinds.get(label) or name_kinds.get(label)
        values = _split_phase2_type_values(raw_values) if label in type_kinds else _split_name_values(raw_values)
        if kind and values:
            operator = (
                Operator.FORBID_ANY.value
                if action.startswith("do not")
                else Operator.REQUIRE_ALL.value
            )
            return [
                _constraint(
                    kind=kind,
                    operator=operator,
                    value=values,
                    text=clause,
                    source=SOURCE_NATURE_LANGUAGE,
                    confidence=0.99,
                    metadata={"phase2_template": "entity_or_type_list"},
                )
            ]

    window_match = re.fullmatch(
        r"(Visit|Dine\s+at|Stay\s+at)\s+(.+?)\s+between\s+{}\s+and\s+{}".format(
            _TIME, _TIME
        ),
        clause,
        flags=re.IGNORECASE,
    )
    if window_match:
        action = window_match.group(1).casefold()
        name = clean_text(window_match.group(2)).strip(" .")
        start, end = window_match.group(3), window_match.group(4)
        domain, name_kind = {
            "visit": ("attraction", ConstraintKind.ATTRACTION_NAME.value),
            "dine at": ("restaurant", ConstraintKind.RESTAURANT_NAME.value),
            "stay at": ("hotel", ConstraintKind.HOTEL_NAME.value),
        }[action]
        metadata = {
            "phase2_template": "contained_time_window",
            "activity_domain": domain,
            "window_semantics": "activity_inside",
        }
        return [
            _constraint(
                kind=name_kind,
                operator=Operator.REQUIRE_ALL.value,
                value=[name],
                text=clause,
                source=SOURCE_NATURE_LANGUAGE,
                confidence=0.99,
                metadata=dict(metadata),
            ),
            _constraint(
                kind=ConstraintKind.VISIT_TIME_WINDOW.value,
                operator=Operator.REQUIRE_ALL.value,
                value={
                    "poi": name,
                    "start": start,
                    "end": end,
                    "activity_domain": domain,
                },
                text=clause,
                source=SOURCE_NATURE_LANGUAGE,
                confidence=0.99,
                metadata=dict(metadata),
            ),
        ]

    room_count_match = re.fullmatch(
        r"Each\s+accommodation\s+stay\s+must\s+reserve\s+(\d+)\s+rooms?",
        clause,
        flags=re.IGNORECASE,
    )
    if room_count_match:
        return [
            _constraint(
                kind=ConstraintKind.ROOM_COUNT.value,
                operator=Operator.EQ.value,
                value=int(room_count_match.group(1)),
                text=clause,
                source=SOURCE_NATURE_LANGUAGE,
                confidence=0.99,
                metadata={"phase2_template": "room_count"},
            )
        ]

    room_type_match = re.fullmatch(
        r"Each\s+accommodation\s+stay\s+must\s+use\s+(single|twin)(?:-bed)?\s+rooms?",
        clause,
        flags=re.IGNORECASE,
    )
    if room_type_match:
        return [
            _constraint(
                kind=ConstraintKind.ROOM_TYPE.value,
                operator=Operator.EQ.value,
                value=room_type_match.group(1).casefold(),
                text=clause,
                source=SOURCE_NATURE_LANGUAGE,
                confidence=0.99,
                metadata={"phase2_template": "room_type"},
            )
        ]

    forbidden_mode_match = re.fullmatch(
        r"Do\s+not\s+use\s+(.+?)\s+for\s+transportation\s+within\s+the\s+destination\s+city",
        clause,
        flags=re.IGNORECASE,
    )
    if forbidden_mode_match:
        modes = _extract_modes(forbidden_mode_match.group(1))
        if modes:
            return [
                _constraint(
                    kind=ConstraintKind.INNERCITY_MODE.value,
                    operator=Operator.FORBID_ANY.value,
                    value=modes,
                    text=clause,
                    source=SOURCE_NATURE_LANGUAGE,
                    confidence=0.99,
                    metadata={"phase2_template": "forbidden_innercity_modes"},
                )
            ]

    allowed_mode_match = re.fullmatch(
        r"Use\s+only\s+(.+?)\s+for\s+transportation\s+within\s+the\s+destination\s+city",
        clause,
        flags=re.IGNORECASE,
    )
    if allowed_mode_match:
        allowed = set(_extract_modes(allowed_mode_match.group(1)))
        forbidden = [mode for mode in ("taxi", "metro", "walk") if mode not in allowed]
        if not forbidden:
            return []
        return [
            _constraint(
                kind=ConstraintKind.INNERCITY_MODE.value,
                operator=Operator.FORBID_ANY.value,
                value=forbidden,
                text=clause,
                source=SOURCE_NATURE_LANGUAGE,
                confidence=0.99,
                metadata={
                    "phase2_template": "allowed_only_innercity_modes",
                    "allowed_modes": sorted(allowed),
                },
            )
        ]

    intercity_match = re.fullmatch(
        r"The\s+intercity\s+itinerary\s+must\s+include\s+(.+)",
        clause,
        flags=re.IGNORECASE,
    )
    if intercity_match:
        modes = _dedupe_strings(
            _normalize_intercity_mode(value)
            for value in _split_phase2_type_values(intercity_match.group(1))
        )
        modes = [mode for mode in modes if mode in {"train", "airplane"}]
        if modes:
            return [
                _constraint(
                    kind=ConstraintKind.INTERCITY_MODE.value,
                    operator=Operator.REQUIRE_ALL.value,
                    value=modes,
                    text=clause,
                    source=SOURCE_NATURE_LANGUAGE,
                    confidence=0.99,
                    metadata={"phase2_template": "intercity_mode_set"},
                )
            ]

    if _is_structural_requirement(clause):
        return []
    return None


def _is_structural_requirement(text: str) -> bool:
    clause = clean_text(text).strip(" .")
    return any(
        re.fullmatch(pattern, clause, flags=re.IGNORECASE)
        for pattern in (
            r"The\s+trip\s+must\s+last\s+\d+\s+days?",
            r"The\s+plan\s+must\s+be\s+for\s+\d+\s+travelers?",
            r"Tickets\s+for\s+attractions,\s+intercity\s+transport,\s+and\s+metro\s+rides\s+must\s+match\s+\d+\s+travelers?",
            r"Whenever\s+taking\s+a\s+taxi,\s+use\s+\d+\s+taxis?",
        )
    )


def _parse_nl_budgets(text: str) -> List[ConstraintIR]:
    pattern_groups = (
        (
            ConstraintKind.BUDGET_TOTAL.value,
            (
                r"(?:total\s+(?:travel|trip)\s+budget|total\s+budget|trip\s+budget|travel\s+budget|total\s+budget\s+for\s+the\s+trip)\s*(?:is|of|:)?\s*(?:rmb|cny|¥|￥)?\s*{}",
                r"(?:total\s+travel\s+budget|total\s+budget)\s*[:：]\s*(?:rmb|cny|¥|￥)?\s*{}",
            ),
        ),
        (
            ConstraintKind.BUDGET_INTERCITY.value,
            (
                r"(?:intercity|inter-city|cross-city)\s+(?:transportation|transport)?\s*budget\s*(?:is|of|:)?\s*(?:rmb|cny|¥|￥)?\s*{}",
                r"budget\s+for\s+(?:intercity|inter-city|cross-city)\s+(?:transportation|transport)\s*(?:is|of|:)?\s*(?:rmb|cny|¥|￥)?\s*{}",
            ),
        ),
        (
            ConstraintKind.INNERCITY_BUDGET.value,
            (
                r"(?:intra-city|inner-city|in-city|local|city)\s+(?:transportation|transport|travel)\s+budget\s*(?:is|of|:)?\s*(?:rmb|cny|¥|￥)?\s*{}",
                r"budget\s+for\s+(?:intra-city|inner-city|in-city|local)\s+(?:transportation|transport|travel)\s*(?:within\s+the\s+city\s*)?(?:is|of|:)?\s*(?:rmb|cny|¥|￥)?\s*{}",
                r"budget\s+for\s+local\s+transportation\s+within\s+the\s+city\s*(?:is|of|:)?\s*(?:rmb|cny|¥|￥)?\s*{}",
            ),
        ),
        (
            ConstraintKind.BUDGET_HOTEL.value,
            (
                r"(?:accommodation|hotel|lodging)\s+budget\s*(?:is|of|:)?\s*(?:rmb|cny|¥|￥)?\s*{}",
                r"budget\s+for\s+(?:accommodation|hotels?|lodging)\s*(?:is|of|:)?\s*(?:rmb|cny|¥|￥)?\s*{}",
            ),
        ),
        (
            ConstraintKind.BUDGET_RESTAURANT.value,
            (
                r"(?:dining|restaurant|meal|meals|food)\s+budget\s*(?:is|of|:)?\s*(?:rmb|cny|¥|￥)?\s*{}",
                r"budget\s+for\s+(?:meals|meal|dining|restaurants?|food)\s*(?:is|of|:)?\s*(?:rmb|cny|¥|￥)?\s*{}",
            ),
        ),
        (
            ConstraintKind.BUDGET_ATTRACTION.value,
            (
                r"(?:attraction|sightseeing|ticket)\s+budget\s*(?:is|of|:)?\s*(?:rmb|cny|¥|￥)?\s*{}",
                r"budget\s+for\s+(?:sightseeing|attractions?|tickets?)\s*(?:is|of|:)?\s*(?:rmb|cny|¥|￥)?\s*{}",
            ),
        ),
    )

    constraints: List[ConstraintIR] = []
    for kind, patterns in pattern_groups:
        for pattern_template in patterns:
            pattern = pattern_template.format(_NUMBER)
            for match in re.finditer(pattern, text, flags=re.IGNORECASE):
                if kind == ConstraintKind.BUDGET_TOTAL.value and _budget_match_in_innercity_context(text, match):
                    continue
                constraints.append(
                    _constraint(
                        kind=kind,
                        operator=Operator.LEQ.value,
                        value=coerce_float(match.group(1).replace(",", "")),
                        unit="CNY",
                        text=_sentence_for_match(text, match),
                        source=SOURCE_NATURE_LANGUAGE,
                        confidence=0.92,
                    )
                )
    return constraints


def _parse_nl_visit_order(text: str) -> List[ConstraintIR]:
    constraints: List[ConstraintIR] = []
    patterns = (
        r"\bfirst\s+(?:go\s+to|visit|try|eat\s+at|dine\s+at)\s+(.+?)\s*,?\s+then\s+(?:(?:go\s+to|visit|try|eat\s+at|dine\s+at)\s+)?([^.;\n]+)",
        r"\b(?:go\s+to|visit|try|eat\s+at|dine\s+at)\s+(.+?)\s+before\s+(?:going\s+to|visiting|trying|eating\s+at|dining\s+at)\s+([^.;\n]+)",
    )
    for pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            before = _strip_trailing_connectors(match.group(1)).strip(" .,:;")
            after = _strip_trailing_connectors(match.group(2)).strip(" .,:;")
            if not before or not after:
                continue
            constraints.append(
                _constraint(
                    kind=ConstraintKind.VISIT_ORDER.value,
                    operator="before",
                    value={"before": clean_text(before), "after": clean_text(after)},
                    text=_sentence_for_match(text, match),
                    source=SOURCE_NATURE_LANGUAGE,
                    confidence=0.9,
                    metadata={"inferred_from": "visit_order_phrase"},
                )
            )
    return constraints


def _budget_match_in_innercity_context(text: str, match: re.Match) -> bool:
    window = text[max(0, match.start() - 32) : match.end()]
    return bool(
        re.search(
            r"(?:intra-city|inner-city|in-city|local|within\s+the\s+city|city)\s+(?:transportation|transport|travel)\s+budget",
            window,
            flags=re.IGNORECASE,
        )
    )


def _parse_nl_room_type(text: str) -> List[ConstraintIR]:
    constraints: List[ConstraintIR] = []
    room_patterns = (
        ("twin", r"\btwin(?:\s+beds?)?\s+rooms?\b|\btwin-bed\s+rooms?\b|\btwin\s+beds?\s+room\b"),
        ("single", r"\bsingle(?:\s+beds?)?\s+rooms?\b|\bsingle-bed\s+rooms?\b|\broom\s+with\s+a\s+single\s+bed\b"),
        ("family", r"\bfamily\s+rooms?\b"),
        ("double", r"\bdouble(?:\s+beds?)?\s+rooms?\b"),
    )
    lowered = text.casefold()
    for room_type, pattern in room_patterns:
        if re.search(pattern, lowered, flags=re.IGNORECASE):
            constraints.append(
                _constraint(
                    kind=ConstraintKind.ROOM_TYPE.value,
                    operator=Operator.EQ.value,
                    value=room_type,
                    text=_matching_sentence(text, pattern),
                    source=SOURCE_NATURE_LANGUAGE,
                    confidence=0.92,
                )
            )
    return constraints


def _parse_nl_hotel_near_poi(text: str) -> List[ConstraintIR]:
    constraints: List[ConstraintIR] = []
    patterns = (
        r"(?:accommodation|hotel|lodging)\s+(?:is|must\s+be|should\s+be|should\s+be\s+located|within)?\s*(?:located\s+)?within\s+{}\s*(?:km|kilometers?)\s+of\s+([^.;,\n]+)",
        r"(?:want|wish|hope|prefer)?\s*(?:the\s+)?accommodation\s+within\s+{}\s*(?:km|kilometers?)\s+of\s+([^.;,\n]+)",
    )
    for pattern_template in patterns:
        pattern = pattern_template.format(_NUMBER)
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            poi = clean_text(match.group(2)).strip(" .")
            if not poi:
                continue
            constraints.append(
                _constraint(
                    kind=ConstraintKind.HOTEL_NEAR_POI.value,
                    operator=Operator.LEQ.value,
                    value={
                        "distance": coerce_float(match.group(1).replace(",", "")),
                        "unit": "km",
                        "poi": poi,
                    },
                    unit="km",
                    text=_sentence_for_match(text, match),
                    source=SOURCE_NATURE_LANGUAGE,
                    confidence=0.9,
                )
            )
    return constraints


def _parse_nl_hotel_constraints(text: str) -> List[ConstraintIR]:
    constraints: List[ConstraintIR] = []

    feature_patterns = (
        (Operator.REQUIRE_ALL.value, r"(?:wish|want|hope|prefer|would\s+like)\s+to\s+stay\s+at\s+(?:a\s+|an\s+)?([^.;,\n]+?)[-\s]+type\s+hotels?"),
        (Operator.REQUIRE_ALL.value, r"(?:wish|want|hope|prefer|would\s+like)\s+to\s+stay\s+at\s+(?:a\s+|an\s+)?([^.;,\n]+?)\s+type\s+hotels?"),
        (Operator.REQUIRE_ANY.value, r"(?:hotel|accommodation)\s+types?\s*[:：]\s*([^.;\n]+)"),
        (Operator.REQUIRE_ALL.value, r"(?:the\s+)?following\s+(?:hotel|accommodation)\s+types?\s*[:：]\s*([^.;\n]+)"),
        (Operator.REQUIRE_ANY.value, r"(?:hotel|accommodation)\s+(?:of\s+type|with)\s+([^.;,\n]+)"),
        (Operator.REQUIRE_ANY.value, r"stay\s+at\s+a\s+hotel\s+with\s+([^.;,\n]+)"),
        (Operator.REQUIRE_ANY.value, r"stay\s+in\s+([^.;,\n]+?)\s+type\s+hotels?"),
        (Operator.FORBID_ANY.value, r"do\s+not\s+(?:want\s+to\s+|wish\s+to\s+)?stay\s+in\s+([^.;,\n]+?)\s+hotels?"),
        (Operator.FORBID_ANY.value, r"do\s+not\s+(?:want\s+to\s+|wish\s+to\s+)?stay\s+at\s+(?:one\s+of\s+the\s+following\s+)?hotel\s+types?\s*[:：]\s*([^.;\n]+)"),
    )
    for operator, pattern in feature_patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            raw = clean_text(match.group(1)).strip(" .")
            if _looks_like_hotel_name(raw):
                continue
            values = _split_type_values(raw)
            if values:
                constraints.append(
                    _constraint(
                        kind=ConstraintKind.HOTEL_FEATURE.value,
                        operator=operator,
                        value=values,
                        text=_sentence_for_match(text, match),
                        source=SOURCE_NATURE_LANGUAGE,
                        confidence=0.82,
                    )
                )

    name_patterns = (
        (Operator.REQUIRE_ANY.value, r"(?:wish|want|hope|prefer)\s+to\s+stay\s+at\s+(?:one\s+of\s+the\s+following\s+hotels?\s*[:：]\s*)?([^.;\n]+)"),
        (Operator.REQUIRE_ANY.value, r"stay\s+at\s+(?:the\s+following\s+hotel\s*[:：]\s*|one\s+of\s+the\s+following\s+hotels?\s*[:：]\s*)([^.;\n]+)"),
        (Operator.REQUIRE_ANY.value, r"\bstay\s+at\s+([^.;\n]*\b(?:Hotel|Inn|Resort|Hostel|Suites?)\b[^.;\n]*)"),
        (Operator.FORBID_ANY.value, r"do\s+not\s+(?:want\s+to\s+|wish\s+to\s+)?stay\s+at\s+(?:the\s+following\s+hotels?\s*[:：]\s*)?([^.;\n]+)"),
        (Operator.FORBID_ANY.value, r"avoid\s+(?:the\s+)?hotels?\s*[:：]?\s*([^.;\n]+)"),
    )
    for operator, pattern in name_patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            raw = clean_text(match.group(1)).strip(" .")
            raw = re.sub(
                r"^(?:one\s+of\s+the\s+following\s+hotels?|the\s+following\s+hotel|the\s+following\s+hotels?)\s*[:：]\s*",
                "",
                raw,
                flags=re.IGNORECASE,
            )
            if re.search(r"\bhotel\s+types?\s*[:：]", raw, flags=re.IGNORECASE):
                continue
            if _looks_like_duration_visit(raw) or _looks_like_hotel_feature(raw):
                continue
            names = _split_name_values(raw)
            if names:
                constraints.append(
                    _constraint(
                        kind=ConstraintKind.HOTEL_NAME.value,
                        operator=operator,
                        value=names,
                        text=_sentence_for_match(text, match),
                        source=SOURCE_NATURE_LANGUAGE,
                        confidence=0.85,
                    )
                )

    return constraints


def _parse_nl_attraction_constraints(text: str) -> List[ConstraintIR]:
    constraints: List[ConstraintIR] = []
    lowered = text.casefold()

    if "only visit free attractions" in lowered or "only want to visit free attractions" in lowered:
        constraints.append(
            _constraint(
                kind=ConstraintKind.ATTRACTION_TYPE.value,
                operator=Operator.EQ.value,
                value="free",
                text=_matching_sentence(text, r"free\s+attractions?"),
                source=SOURCE_NATURE_LANGUAGE,
                confidence=0.9,
            )
        )

    forbidden_patterns = (
        r"do\s+not\s+(?:want\s+to\s+|wish\s+to\s+)?visit\s+(?:any\s+)?([^.;\n]+)",
        r"avoid\s+visiting\s+([^.;\n]+)",
    )
    for pattern in forbidden_patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            raw = _strip_trailing_connectors(match.group(1))
            kind, values = _classify_attraction_values(raw, allow_names=True)
            if values:
                constraints.append(
                    _constraint(
                        kind=kind,
                        operator=Operator.FORBID_ANY.value,
                        value=values,
                        text=_sentence_for_match(text, match),
                        source=SOURCE_NATURE_LANGUAGE,
                        confidence=0.84 if kind == ConstraintKind.ATTRACTION_NAME.value else 0.9,
                    )
                )

    required_patterns = (
        r"(?:want|wish|hope|prefer|would\s+like)\s+to\s+visit\s+([^.;\n]+)",
        r"\bvisit\s+([^.;\n]+?)\s*(?:and\s+stay|$|[.;])",
    )
    for pattern in required_patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            if re.search(r"\bdo\s+not\b", _sentence_for_match(text, match), flags=re.IGNORECASE):
                continue
            raw = _strip_trailing_connectors(match.group(1))
            if re.search(r"\bbetween\s+" + _TIME, raw, flags=re.IGNORECASE):
                raw = re.split(r"\bbetween\b", raw, flags=re.IGNORECASE, maxsplit=1)[0]
            if not raw:
                continue
            kind, values = _classify_attraction_values(raw, allow_names=True)
            if values:
                constraints.append(
                    _constraint(
                        kind=kind,
                        operator=Operator.REQUIRE_ANY.value if kind == ConstraintKind.ATTRACTION_TYPE.value else Operator.REQUIRE_ALL.value,
                        value=values,
                        text=_sentence_for_match(text, match),
                        source=SOURCE_NATURE_LANGUAGE,
                        confidence=0.8 if kind == ConstraintKind.ATTRACTION_NAME.value else 0.88,
                    )
                )

    return constraints


def _parse_nl_restaurant_constraints(text: str) -> List[ConstraintIR]:
    constraints: List[ConstraintIR] = []

    cuisine_patterns = (
        (
            Operator.REQUIRE_ALL.value,
            r"(?:want|wish|hope|prefer|would\s+like)\s+to\s+try\s+(?:the\s+following\s+)?(?:restaurant\s+types?|types\s+of\s+restaurants?|cuisine\s+types?)\s*[:：]\s*([^.;\n]+)",
        ),
        (
            Operator.REQUIRE_ANY.value,
            r"(?:want|wish|hope|prefer|would\s+like)\s+to\s+try\s+(?:one\s+of\s+the\s+following\s+)(?:restaurant\s+types?|types\s+of\s+restaurants?|cuisine\s+types?)\s*[:：]\s*([^.;\n]+)",
        ),
        (
            Operator.REQUIRE_ANY.value,
            r"(?:want|wish|hope|prefer|would\s+like)\s+to\s+try\s+(?:a\s+|an\s+)?([^.;,\n]+?\s+cuisine)(?:\s+restaurant)?\b",
        ),
        (
            Operator.REQUIRE_ANY.value,
            r"(?:want|wish|hope|prefer|would\s+like)\s+to\s+try\s+(?:a\s+|an\s+)?([^.;,\n]+?)\s+restaurant\b",
        ),
        (
            Operator.FORBID_ANY.value,
            r"do\s+not\s+(?:want\s+to\s+|wish\s+to\s+)?try\s+(?:the\s+following\s+)?(?:type\s+of\s+restaurant|restaurant\s+types?|cuisine\s+types?)\s*[:：]\s*([^.;\n]+)",
        ),
        (
            Operator.FORBID_ANY.value,
            r"do\s+not\s+(?:want\s+to\s+|wish\s+to\s+)?try\s+(?:a\s+|an\s+)?([^.;,\n]+?\s+cuisine)\b",
        ),
    )
    for operator, pattern in cuisine_patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            if operator != Operator.FORBID_ANY.value and re.search(
                r"\bdo\s+not\b", _sentence_for_match(text, match), flags=re.IGNORECASE
            ):
                continue
            raw = _strip_trailing_connectors(match.group(1))
            if ":" in raw and "cuisine" not in raw.casefold():
                continue
            if re.search(r"\b(?:restaurant|cuisine)\s+types?\s*:", raw, flags=re.IGNORECASE):
                continue
            values = _split_type_values(raw)
            if values:
                constraints.append(
                    _constraint(
                        kind=ConstraintKind.RESTAURANT_CUISINE.value,
                        operator=operator,
                        value=values,
                        text=_sentence_for_match(text, match),
                        source=SOURCE_NATURE_LANGUAGE,
                        confidence=0.86,
                    )
                )

    name_patterns = (
        (
            Operator.REQUIRE_ALL.value,
            r"(?:want|wish|hope|prefer|would\s+like)\s+to\s+try\s+(?:one\s+of\s+)?(?:the\s+following\s+)?restaurants?\s*[:：]\s*([^.;\n]+)",
        ),
        (
            Operator.FORBID_ANY.value,
            r"(?:do\s+not\s+(?:want\s+to\s+|wish\s+to\s+)?(?:dine\s+at|try)|avoid)\s+(?:the\s+)?restaurants?\s*[:：]?\s*([^.;\n]+)",
        ),
    )
    for operator, pattern in name_patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            names = _split_name_values(_strip_trailing_connectors(match.group(1)), conservative=True)
            if names:
                constraints.append(
                    _constraint(
                        kind=ConstraintKind.RESTAURANT_NAME.value,
                        operator=operator,
                        value=names,
                        text=_sentence_for_match(text, match),
                        source=SOURCE_NATURE_LANGUAGE,
                        confidence=0.82,
                    )
                )
    return constraints


def _parse_nl_innercity_modes(text: str) -> List[ConstraintIR]:
    constraints: List[ConstraintIR] = []
    forbidden_pattern = (
        r"do\s+not\s+(?:want\s+to\s+|wish\s+to\s+)?(?:use|take)\s+"
        r"([^.;\n]+?)\s+for\s+(?:inner-city|intra-city|city|local|travel\s+within\s+the\s+city|get(?:ting)?\s+around|transportation\s+within\s+the\s+city)"
    )
    for match in re.finditer(forbidden_pattern, text, flags=re.IGNORECASE):
        modes = _extract_modes(match.group(1))
        if modes:
            constraints.append(
                _constraint(
                    kind=ConstraintKind.INNERCITY_MODE.value,
                    operator=Operator.FORBID_ANY.value,
                    value=modes,
                    text=_sentence_for_match(text, match),
                    source=SOURCE_NATURE_LANGUAGE,
                    confidence=0.88,
                )
            )

    required_pattern = (
        r"(?:want|wish|hope|prefer|would\s+like)\s+to\s+(?:use|take)\s+"
        r"([^.;\n]+?)\s+for\s+(?:inner-city|intra-city|city|local|travel\s+within\s+the\s+city|get(?:ting)?\s+around|transportation\s+within\s+the\s+city)"
    )
    for match in re.finditer(required_pattern, text, flags=re.IGNORECASE):
        modes = _extract_modes(match.group(1))
        if modes:
            constraints.append(
                _constraint(
                    kind=ConstraintKind.INNERCITY_MODE.value,
                    operator=Operator.REQUIRE_ANY.value,
                    value=modes,
                    text=_sentence_for_match(text, match),
                    source=SOURCE_NATURE_LANGUAGE,
                    confidence=0.78,
                )
            )
    return constraints


def _parse_nl_intercity_modes(text: str) -> List[ConstraintIR]:
    constraints: List[ConstraintIR] = []

    if re.search(r"(?:travel|go)\s+by\s+(train|airplane|plane|flight)\s+both\s+ways", text, flags=re.IGNORECASE):
        mode = _normalize_intercity_mode(
            re.search(
                r"(?:travel|go)\s+by\s+(train|airplane|plane|flight)\s+both\s+ways",
                text,
                flags=re.IGNORECASE,
            ).group(1)
        )
        constraints.append(
            _constraint(
                kind=ConstraintKind.INTERCITY_MODE.value,
                operator=Operator.REQUIRE_ALL.value,
                value={"outbound": mode, "return": mode},
                text=_matching_sentence(text, r"both\s+ways"),
                source=SOURCE_NATURE_LANGUAGE,
                confidence=0.88,
            )
        )

    pair_patterns = (
        r"(?:take|travel\s+by|travel\s+to\s+the\s+destination\s+by|wish\s+to\s+take|prefer\s+to\s+take)\s+(?:a\s+|an\s+|the\s+)?(train|airplane|plane|flight)\s+(?:to\s+the\s+destination|there).*?(?:return|back).*?(?:by|take|taking|return\s+by)?\s*(?:a\s+|an\s+|the\s+)?(train|airplane|plane|flight)",
        r"(?:fly)\s+to\s+the\s+destination\s+and\s+fly\s+back",
    )
    for pattern in pair_patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            if re.search(r"\bdo\s+not\b", _sentence_for_match(text, match), flags=re.IGNORECASE):
                continue
            if match.lastindex and match.lastindex >= 2:
                outbound = _normalize_intercity_mode(match.group(1))
                inbound = _normalize_intercity_mode(match.group(2))
            else:
                outbound = inbound = "airplane"
            constraints.append(
                _constraint(
                    kind=ConstraintKind.INTERCITY_MODE.value,
                    operator=Operator.REQUIRE_ALL.value,
                    value={"outbound": outbound, "return": inbound},
                    text=_sentence_for_match(text, match),
                    source=SOURCE_NATURE_LANGUAGE,
                    confidence=0.84,
                )
            )

    forbid_patterns = (
        ("outbound", r"do\s+not\s+(?:want\s+to\s+|wish\s+to\s+)?(?:take|use|fly)\s+(?:a\s+|an\s+|the\s+)?(train|airplane|plane|flight)?\s*(?:train|airplane|plane|flight)?\s+to\s+the\s+destination"),
        ("return", r"do\s+not\s+(?:want\s+to\s+|wish\s+to\s+)?(?:take|use|fly)\s+(?:a\s+|an\s+|the\s+)?(train|airplane|plane|flight)?\s*(?:train|airplane|plane|flight)?\s+(?:for\s+the\s+return|back|to\s+return)"),
    )
    for scope, pattern in forbid_patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            mode = _first_intercity_mode(match.group(0))
            if not mode:
                continue
            constraints.append(
                _constraint(
                    kind=ConstraintKind.INTERCITY_MODE.value,
                    operator=Operator.FORBID_ANY.value,
                    value={scope: mode},
                    scope=scope,
                    text=_sentence_for_match(text, match),
                    source=SOURCE_NATURE_LANGUAGE,
                    confidence=0.82,
                )
            )
    return _dedupe_constraints(constraints)


def _parse_nl_if_distance_mode(text: str) -> List[ConstraintIR]:
    constraints: List[ConstraintIR] = []
    pattern = (
        r"if\s+the\s+distance\s+between\s+two\s+locations\s+exceeds\s+{}\s*(?:km|kilometers?)"
        r"\s*,?\s*(?:take|use)\s+(?:a\s+)?([a-zA-Z -]+)"
    ).format(_NUMBER)
    for match in re.finditer(pattern, text, flags=re.IGNORECASE):
        constraints.append(
            _constraint(
                kind=ConstraintKind.IF_DISTANCE_GT_MODE.value,
                operator=Operator.EQ.value,
                value={
                    "distance": coerce_float(match.group(1).replace(",", "")),
                    "unit": "km",
                    "mode": _normalize_mode(match.group(2)),
                },
                text=_sentence_for_match(text, match),
                source=SOURCE_NATURE_LANGUAGE,
                confidence=0.92,
            )
        )
    return constraints


def _parse_nl_time_constraints(text: str) -> List[ConstraintIR]:
    constraints: List[ConstraintIR] = []
    between_pattern = r"visit\s+([^.;\n]+?)\s+between\s+{}\s+and\s+{}".format(_TIME, _TIME)
    for match in re.finditer(between_pattern, text, flags=re.IGNORECASE):
        poi = clean_text(match.group(1)).strip(" .,:;")
        if poi:
            constraints.append(
                _constraint(
                    kind=ConstraintKind.VISIT_TIME_WINDOW.value,
                    operator=Operator.REQUIRE_ALL.value,
                    value={"poi": poi, "start": match.group(2), "end": match.group(3)},
                    text=_sentence_for_match(text, match),
                    source=SOURCE_NATURE_LANGUAGE,
                    confidence=0.9,
                )
            )

    time_patterns = (
        ("leave", "no_earlier_than", r"(?:leave|depart\s+from)\s+(.+?)\s+no\s+earlier\s+than\s+{}".format(_TIME)),
        ("leave", "no_later_than", r"(?:leave|depart\s+from)\s+(.+?)\s+no\s+later\s+than\s+{}".format(_TIME)),
        ("arrive", "no_later_than", r"arrive\s+at\s+(.+?)\s+(?:no\s+later\s+than|by)\s+{}".format(_TIME)),
        ("arrive", "no_earlier_than", r"arrive\s+at\s+(.+?)\s+no\s+earlier\s+than\s+{}".format(_TIME)),
    )
    for event, relation, pattern in time_patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            poi = clean_text(match.group(1)).strip(" .,:;")
            if not poi:
                continue
            constraints.append(
                _constraint(
                    kind=ConstraintKind.VISIT_TIME_WINDOW.value,
                    operator=Operator.REQUIRE_ALL.value,
                    value={"poi": poi, event: {"relation": relation, "time": match.group(2)}},
                    text=_sentence_for_match(text, match),
                    source=SOURCE_NATURE_LANGUAGE,
                    confidence=0.86,
                )
            )
    return constraints


def _safe_raw_query(query: Any) -> Dict[str, Any]:
    if isinstance(query, Mapping):
        try:
            return dict(query)
        except Exception:
            return {"_raw": repr(query)}
    return {"_raw": repr(query)}


def _parse_days(query: Mapping[str, Any], text: str) -> int:
    days = coerce_int(first_present(query, ("days", "day", "trip_days")), 0)
    if days:
        return days
    return _parse_int_from_patterns(
        text,
        (
            r"for\s+(\d+)\s*days?",
            r"(\d+)[-\s]*day\s+trip",
            r"taking\s+a\s+(\d+)[-\s]*day\s+trip",
        ),
        0,
    )


def _parse_people(query: Mapping[str, Any], text: str) -> int:
    people = coerce_int(
        first_present(query, ("people_number", "people", "num_people", "group_size")), 0
    )
    if people:
        return people
    lowered = text.casefold()
    word_numbers = {
        "one person": 1,
        "traveling alone": 1,
        "i am traveling alone": 1,
        "two of us": 2,
        "three of us": 3,
        "four of us": 4,
        "five of us": 5,
    }
    for phrase, value in word_numbers.items():
        if phrase in lowered:
            return value
    return _parse_int_from_patterns(
        text,
        (
            r"we\s+are\s+(?:a\s+group\s+of\s+)?(\d+)",
            r"group\s+of\s+(\d+)",
            r"(\d+)\s+people",
            r"there\s+are\s+(\d+)\s+of\s+us",
            r"(\d+)\s+of\s+us",
        ),
        1,
    )


def _parse_cities(query: Mapping[str, Any], text: str) -> Tuple[str, str]:
    start_city = clean_text(first_present(query, ("start_city", "origin_city", "from_city"), ""))
    target_city = clean_text(
        first_present(query, ("target_city", "destination_city", "to_city"), "")
    )
    if start_city and target_city:
        return start_city, target_city
    parsed_start, parsed_target = _parse_city_pair(text)
    return start_city or parsed_start, target_city or parsed_target


def _parse_city_pair(text: str) -> Tuple[str, str]:
    patterns = (
        r"from\s+([A-Z][A-Za-z .'-]+?)\s+to\s+([A-Z][A-Za-z .'-]+?)\s+for",
        r"departing\s+from\s+([A-Z][A-Za-z .'-]+?),?\s+(?:traveling\s+)?to\s+([A-Z][A-Za-z .'-]+?)\s+for",
        r"departing\s+from\s+([A-Z][A-Za-z .'-]+?)\s+for\s+a\s+\d+[-\s]*day\s+trip\s+to\s+([A-Z][A-Za-z .'-]+)",
        r"traveling\s+from\s+([A-Z][A-Za-z .'-]+?)\s+to\s+([A-Z][A-Za-z .'-]+?)\s+for",
    )
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return clean_text(match.group(1)), clean_text(match.group(2)).rstrip(".")
    return "", ""


def _hard_logic_items(value: Any) -> List[str]:
    items = ensure_list(value)
    scripts = []
    for item in items:
        if item is None:
            continue
        script = str(item).replace("\\n", "\n").replace("\r\n", "\n").strip()
        if script:
            scripts.append(script)
    return scripts


def _has_or_result_list(script: str) -> bool:
    return "result_list.append(result)" in script


def _result_list_blocks(script: str) -> List[str]:
    lines = script.splitlines()
    blocks: List[str] = []
    current: List[str] = []
    for line in lines:
        if "result_list=[]" in line:
            continue
        if "result_list.append(result)" in line:
            block = clean_text("\n".join(current))
            if block:
                blocks.append(block)
            current = []
            continue
        current.append(line)
    return blocks


def _is_boilerplate_hard(block: str) -> bool:
    normalized = clean_text(block)
    if not normalized:
        return True
    meaningful_tokens = (
        "total_cost",
        "inter_city_transportation_cost",
        "inner_city_transportation_cost",
        "accommodation_cost",
        "restaurant_cost",
        "attraction_cost",
        "_set",
        "poi_distance",
        "room_type(activity)",
        "innercity_transport_distance",
        "activity_start_time",
        "activity_end_time",
        "activity_time",
        "allactivities(plan)[0]['type']",
    )
    if any(token in normalized for token in meaningful_tokens):
        return False
    boilerplate_tokens = (
        "day_count(plan)",
        "people_count(plan)",
        "activity_tickets(activity)",
        "metro_tickets",
        "taxi_cars",
        "result=True",
        "result=False",
    )
    return any(token in normalized for token in boilerplate_tokens)


def _parse_python_string_set(set_literal: str) -> List[str]:
    try:
        parsed = ast.literal_eval(set_literal)
        if isinstance(parsed, set):
            return [clean_text(value) for value in parsed if clean_text(value)]
    except (SyntaxError, ValueError):
        pass
    return [clean_text(value) for value in re.findall(r"['\"]([^'\"]+)['\"]", set_literal)]


def _normalize_mode_values(kind: str, values: List[str]) -> List[str]:
    if kind == ConstraintKind.INNERCITY_MODE.value:
        return [_normalize_mode(value) for value in values]
    return values


def _normalize_mode(value: str) -> str:
    token = clean_text(value).casefold().strip(" .")
    return _MODE_ALIASES.get(token, token)


def _normalize_intercity_mode(value: str) -> str:
    token = clean_text(value).casefold().strip(" .")
    return _INTERCITY_MODE_ALIASES.get(token, token)


def _extract_modes(text: str) -> List[str]:
    values = _split_type_values(text)
    modes = []
    for value in values:
        mode = _normalize_mode(value)
        if mode in set(_MODE_ALIASES.values()):
            modes.append(mode)
    return _dedupe_strings(modes)


def _first_intercity_mode(text: str) -> str:
    lowered = text.casefold()
    for alias, mode in _INTERCITY_MODE_ALIASES.items():
        if re.search(r"\b{}\b".format(re.escape(alias)), lowered):
            return mode
    return ""


def _extract_or_items(text: str) -> List[str]:
    lowered = text.casefold()
    if not any(
        marker in lowered
        for marker in (
            "meet any one of the following",
            "meet at least one of the following",
            "meet either",
            "satisfy either",
            "satisfy at least one",
            "satisfy any one",
            "satisfy any of",
            "either of the following",
            "one of the following",
            "any one of the following",
            "require any one of the following",
            "requirements (any one of the following)",
        )
    ):
        return []

    requirement_text = _after_requirement(text)
    numbered = _extract_numbered_items(requirement_text)
    if numbered:
        return numbered

    bullet_items = re.findall(r"(?:^|\s)[\-•]\s*(.*?)(?=(?:\s+[\-•]\s*)|$)", requirement_text)
    return [clean_text(item).strip(" ;.") for item in bullet_items if clean_text(item).strip(" ;.")]


def _extract_numbered_items(text: str) -> List[str]:
    markers = list(re.finditer(r"(?<!\S)(\d{1,2})\.\s+", text))
    sequential: List[re.Match[str]] = []
    expected = 1
    for marker in markers:
        if int(marker.group(1)) != expected:
            # Numeric requirement values such as ``within 74.`` resemble list
            # markers after whitespace normalization.  Only accept the next
            # sequential requirement number.
            continue
        sequential.append(marker)
        expected += 1
    items: List[str] = []
    for index, marker in enumerate(sequential):
        end = sequential[index + 1].start(1) if index + 1 < len(sequential) else len(text)
        item = clean_text(text[marker.end() : end]).strip(" ;.,")
        if item:
            items.append(item)
    return items


def _after_requirement(text: str) -> str:
    parts = re.split(
        r"\brequirements?\s*(?:\([^)]*\))?\s*[:：]|\bconditions?\s*[:：]",
        text,
        flags=re.IGNORECASE,
        maxsplit=1,
    )
    return clean_text(parts[1] if len(parts) > 1 else text)


def _classify_attraction_values(raw: str, allow_names: bool) -> Tuple[str, List[str]]:
    raw = clean_text(raw).strip(" .")
    if not raw:
        return ConstraintKind.ATTRACTION_NAME.value, []
    type_values = _known_attraction_types(raw)
    if type_values:
        return ConstraintKind.ATTRACTION_TYPE.value, type_values
    if allow_names and not _looks_like_type_placeholder(raw):
        return ConstraintKind.ATTRACTION_NAME.value, _split_name_values(raw)
    return UNKNOWN_KIND, [raw]


def _known_attraction_types(raw: str) -> List[str]:
    lowered = raw.casefold().strip(" .")
    values = []
    for alias, canonical in _ATTRACTION_TYPE_ALIASES.items():
        if re.search(r"\b{}\b".format(re.escape(alias)), lowered):
            values.append(canonical)
    return _dedupe_strings(values)


def _looks_like_type_placeholder(raw: str) -> bool:
    lowered = raw.casefold()
    return bool(re.search(r"\b(types?|categories|attractions?)\b", lowered))


def _strip_trailing_connectors(raw: str) -> str:
    value = clean_text(raw).strip(" .,:;")
    value = re.split(
        r"\s*,?\s+and\s+(?:the\s+)?(?:budget|we\s+want|we\s+wish|we\s+hope|prefer|do\s+not|want\s+to|wish\s+to)\b",
        value,
        flags=re.IGNORECASE,
        maxsplit=1,
    )[0]
    value = re.split(
        r"\s*;\s*(?:and\s+)?(?:the\s+)?(?:budget|we\s+want|we\s+wish|we\s+hope|prefer|do\s+not)\b",
        value,
        flags=re.IGNORECASE,
        maxsplit=1,
    )[0]
    return clean_text(value).strip(" .,:;")


def _split_type_values(raw: str) -> List[str]:
    cleaned = clean_text(raw).strip(" .,:;")
    if not cleaned:
        return []
    cleaned = re.sub(r"\bone\s+of\s+the\s+following\b", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(?:or|and)\s+other\b", "Other", cleaned, flags=re.IGNORECASE)
    parts = re.split(r"\s*(?:,|;|\bor\b|\band\b|/)\s*", cleaned)
    return _dedupe_strings([clean_text(part).strip(" .,:;") for part in parts if clean_text(part).strip(" .,:;")])


def _split_phase2_type_values(raw: str) -> List[str]:
    """Split Phase 2 type lists without breaking official compound labels."""

    cleaned = clean_text(raw).strip(" .,:;")
    if not cleaned:
        return []
    protected = {
        "Bakery and Desserts": "Bakery__AND__Desserts",
        "Fast food and casual dining": "Fast food__AND__casual dining",
        "Mahjong and Card Game Room": "Mahjong__AND__Card Game Room",
    }
    for phrase, placeholder in protected.items():
        cleaned = re.sub(re.escape(phrase), placeholder, cleaned, flags=re.IGNORECASE)
    parts = re.split(r"\s*(?:,|;|\bor\b|\band\b)\s*", cleaned, flags=re.IGNORECASE)
    restored = []
    for part in parts:
        value = clean_text(part).strip(" .,:;").replace("__AND__", " and ")
        if value:
            restored.append(value)
    return _dedupe_strings(restored)


def _split_name_values(raw: str, conservative: bool = False) -> List[str]:
    cleaned = clean_text(raw).strip(" .,:;")
    if not cleaned:
        return []
    parts = [part.strip(" .,:;") for part in re.split(r"\s*(?:,|;|\bor\b)\s*", cleaned) if part.strip(" .,:;")]
    parts = [re.sub(r"^and\s+", "", part, flags=re.IGNORECASE).strip() for part in parts]
    if len(parts) == 1 and " and " in parts[0]:
        candidate = parts[0]
        if not conservative or re.search(r"\b[A-Z]\s+and\s+[A-Z]\b", candidate):
            parts = [part.strip(" .,:;") for part in re.split(r"\s+\band\b\s+", candidate) if part.strip(" .,:;")]
    return _dedupe_strings(parts)


def _looks_like_hotel_name(raw: str) -> bool:
    return bool(re.search(r"\b(Hotel|Inn|Resort|Hostel|Suites?|Atour|Banyan|Holiday)\b", raw))


def _looks_like_hotel_feature(raw: str) -> bool:
    lowered = raw.casefold()
    return any(
        token in lowered
        for token in (
            "free parking",
            "swimming pool",
            "river view",
            "family room",
            "single bed",
            "twin room",
            "sauna",
            "smart toilet",
            "butler",
        )
    )


def _looks_like_duration_visit(raw: str) -> bool:
    return bool(re.search(r"\b(?:minutes?|for\s+at\s+least|for\s+no\s+less\s+than)\b", raw, re.IGNORECASE))


def _parse_int_from_patterns(text: str, patterns: Iterable[str], default: int) -> int:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return coerce_int(match.group(1), default)
    return default


def _sentence_for_match(text: str, match: re.Match[str]) -> str:
    start = max(text.rfind(".", 0, match.start()), text.rfind("\n", 0, match.start())) + 1
    end_candidates = [pos for pos in (text.find(".", match.end()), text.find("\n", match.end())) if pos != -1]
    end = min(end_candidates) if end_candidates else len(text)
    return clean_text(text[start:end].strip(" ."))


def _matching_sentence(text: str, pattern: str) -> str:
    match = re.search(pattern, text, flags=re.IGNORECASE)
    if not match:
        return clean_text(text)
    return _sentence_for_match(text, match)


def _hard_context(block: str, match: re.Match[str]) -> str:
    start = max(0, block.rfind("\n", 0, match.start()) + 1)
    end = block.find("\n", match.end())
    if end == -1:
        end = len(block)
    return clean_text(block[start:end])


def _looks_like_requirement(text: str) -> bool:
    lowered = clean_text(text).casefold()
    return any(
        token in lowered
        for token in (
            "requirement",
            "requirements",
            "want",
            "wish",
            "hope",
            "prefer",
            "do not",
            "budget",
            "within",
            "between",
            "satisfy",
            "meet",
        )
    )


def _constraint(
    kind: str,
    operator: str,
    value: Any,
    text: str,
    source: str,
    confidence: float,
    unit: Optional[str] = None,
    scope: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> ConstraintIR:
    raw_text = clean_text(text)
    return ConstraintIR(
        kind=kind,
        operator=operator,
        value=value,
        unit=unit,
        scope=scope,
        text=raw_text,
        raw_text=raw_text,
        source=source,
        confidence=confidence,
        metadata=dict(metadata or {}),
    )


def _unknown_constraint(
    raw_text: str,
    source: str,
    confidence: float = 0.2,
    metadata: Optional[Dict[str, Any]] = None,
) -> ConstraintIR:
    return _constraint(
        kind=UNKNOWN_KIND,
        operator=Operator.UNKNOWN.value,
        value=None,
        text=raw_text,
        source=source,
        confidence=confidence,
        metadata=metadata,
    )


def _dedupe_strings(values: Iterable[str]) -> List[str]:
    seen = set()
    result = []
    for value in values:
        cleaned = clean_text(value)
        key = cleaned.casefold()
        if key and key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result


def _dedupe_constraints(constraints: Iterable[ConstraintIR]) -> List[ConstraintIR]:
    seen = set()
    result = []
    for constraint in constraints:
        key = (
            constraint.kind,
            constraint.operator,
            repr(constraint.value),
            constraint.unit,
            constraint.scope,
            constraint.day,
            constraint.metadata.get("or_group_id"),
            constraint.metadata.get("or_index"),
        )
        if key not in seen:
            seen.add(key)
            result.append(constraint)
    return result
